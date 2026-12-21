"""Native graph aggregation, fresh storage, and zero-distance derivatives."""
import copy
import math
import struct

import pytest

from openassembler.modelfront.graph import ModelGraphError, capture_model, extract_weights
from openassembler.modelfront.kernels import emit_kernel, prepare
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.reference import CPUReference
from tests.test_model_gather import _emulate


def test_checked_device_sum_duplicate_and_invalid_indices():
    inputs = [{"shape": [4, 2]}, {"shape": [4], "dtype": "i64"}]
    kernel = emit_kernel("index_sum", inputs, {"shape": [3, 2]}, {"dim": 0})
    vals = struct.pack("<8f", 1, 3, 4, 5, 8, 9, -2, 10)
    data, status = _emulate(kernel, [vals, struct.pack("<4q", 1, 2, 1, 1)], 24, status=True)
    assert status == 0 and struct.unpack("<6f", data) == (0, 0, 7, 22, 4, 5)
    for invalid in (-1, 3, 1 << 32):
        data, status = _emulate(kernel, [vals, struct.pack("<4q", 0, invalid, 2, 2)], 24, status=True)
        assert status == 1 and all(math.isnan(x) for x in struct.unpack("<6f", data))
    for flags in ({"wrap_negative": True}, {"wide_fiber": True}, {"shared_columns": 4}):
        with pytest.raises(ValueError):
            emit_kernel("index_sum", inputs, {"shape": [3, 2]}, {"dim": 0, **flags})


def test_sorted_index_sum_retains_addition_order_and_checks_the_tail():
    inputs = [{"shape": [5, 2]}, {"shape": [5], "dtype": "i64"}]
    kernel = emit_kernel("index_sum_sorted", inputs, {"shape": [3, 2]}, {"dim": 0})
    vals = struct.pack("<10f", 1e20, 1, -1e20, 2, 3, 4, 5, 6, 7, 8)
    data, status = _emulate(kernel, [vals, struct.pack("<5q", 0, 0, 0, 2, 2)], 24, status=True)
    assert status == 0 and struct.unpack("<6f", data) == (3, 7, 0, 0, 12, 14)
    for bad in ([-1, 0, 0, 2, 2], [0, 1, 2, 2, 1], [0, 0, 0, 2, 1 << 32]):
        _, status = _emulate(kernel, [vals, struct.pack("<5q", *bad)], 24, status=True)
        assert status == 1


def test_ordered_scatter_add_preserves_base_and_checks_indices():
    base = {"shape": [3, 4]}
    kernel = emit_kernel("scatter_add", [{"shape": [2, 3]}, {"shape": [2, 3], "dtype": "i64"}, base],
                         base, {"dim": 1})
    contributions = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
    initial = struct.pack("<12f", *range(12))
    data, status = _emulate(kernel, [contributions, struct.pack("<6q", 1, 1, 3, 0, 3, 3), initial], 48, status=True)
    assert status == 0 and struct.unpack("<12f", data) == (0, 4, 2, 6, 8, 5, 6, 18, 8, 9, 10, 11)
    _, status = _emulate(kernel, [contributions, struct.pack("<6q", 1 << 32, 1, 3, 0, 3, 3), initial], 48, status=True)
    assert status == 1


def _compare(module, inputs, *, optimize=False):
    torch = pytest.importorskip("torch")
    plan = capture_model(module, inputs, allow_inplace=True)
    if optimize:
        plan = optimize_plan(plan, storage_views=True, reuse_storage=True)
    prepare(plan)
    ref = CPUReference(plan, extract_weights(module, plan))
    for _ in range(2):
        for value in inputs:
            value.grad = None
        expected = module(*inputs)
        actual = ref.forward(inputs)
        out, = plan["outputs"]
        torch.testing.assert_close(actual[out], expected)
        seed = torch.linspace(-1, 2, expected.numel()).reshape(expected.shape)
        expected.backward(seed)
        gradients = ref.backward({out: seed})
        for spec, value in zip(plan["inputs"], inputs):
            if value.grad is not None:
                torch.testing.assert_close(gradients["inputs"][spec["name"]], value.grad)
        inputs = tuple(x.flip(-1).detach().requires_grad_(x.requires_grad) for x in inputs)
    return plan


def test_repeated_scatter_add_into_fresh_scratch_preserves_gradients():
    torch = pytest.importorskip("torch")

    class Sum(torch.nn.Module):
        def forward(self, values, indices, base):
            scratch = torch.zeros((2, 3))
            scratch.scatter_add_(1, indices, values)
            scratch.scatter_add_(1, indices, values * 2)
            return base.scatter_add(1, indices, values) + scratch

    indices = torch.tensor([[0, 1, 1, 2], [2, 0, 2, 1]])
    values = torch.randn(2, 4, requires_grad=True)
    base = torch.randn(2, 3, requires_grad=True)
    plan = _compare(Sum(), (values, indices, base), optimize=True)
    assert sum(step["kernel"] == "scatter_add" for step in plan["steps"]) == 3


@pytest.mark.parametrize("optimize", [False, True])
def test_batched_graph_with_self_edges_and_repeated_destinations(optimize):
    torch = pytest.importorskip("torch")

    class Graph(torch.nn.Module):
        def forward(self, x, edge):
            result = []
            for b in range(x.size(0)):
                src, dst = edge[b, 0], edge[b, 1]
                delta = x[b, dst] - x[b, src]
                lengths = torch.norm(delta, dim=-1, keepdim=True)
                messages = torch.cat([delta, lengths], dim=-1)
                agg = torch.zeros((x.shape[1], x.shape[2] + 1), dtype=x.dtype, device=x.device)
                agg.index_add_(0, dst, messages)
                result.append(agg + 2.0)
            return torch.stack(result)

    x = torch.randn(2, 4, 3, requires_grad=True)
    edge = torch.tensor([[[1, 0, 2, 1], [1, 1, 0, 3]], [[0, 1, 0, 2], [2, 1, 2, 2]]])
    plan = _compare(Graph(), (x, edge), optimize=optimize)
    assert sum(s["kernel"] == "index_sum" for s in plan["steps"]) == 2


@pytest.mark.parametrize("api", ["tensor", "vector", "linalg"])
def test_euclidean_norm_zero_gradient(api):
    torch = pytest.importorskip("torch")

    class Length(torch.nn.Module):
        def forward(self, x):
            if api == "tensor":
                return x.norm(2, dim=-2)
            if api == "vector":
                return torch.linalg.vector_norm(x, ord=2, dim=0)
            return torch.linalg.norm(x, dim=0)

    _compare(Length(), (torch.tensor([[0., 3., 5.], [0., -4., 1.]], requires_grad=True),))


def test_scratch_return_and_external_index_bounds():
    torch = pytest.importorskip("torch")

    class Sum(torch.nn.Module):
        def forward(self, x, ids):
            agg = torch.zeros(2, 3)
            agg.index_add_(-1, ids, x)
            return agg

    inputs = torch.randn(2, 4, requires_grad=True), torch.tensor([0, 1, 1, 2])
    with pytest.raises(ModelGraphError):
        capture_model(Sum(), inputs)
    plan = _compare(Sum(), inputs)
    assert plan["index_domains"] == [{"name": "ids", "lower": 0, "upper": 3}]
    bad = copy.deepcopy(plan)
    bad["index_domains"][0]["upper"] = 4
    with pytest.raises(ValueError, match="index domains"):
        prepare(bad)


@pytest.mark.parametrize("kind", ["buffer", "input", "nonzero", "alias", "twice", "alpha", "other_norm"])
def test_unsupported_mutation_and_norm_are_rejected(kind):
    torch = pytest.importorskip("torch")

    class Bad(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("acc", torch.zeros(3, 2))

        def forward(self, x, ids):
            if kind == "other_norm":
                return torch.norm(x, 1, dim=0)
            dest = torch.zeros(3, 2)
            if kind == "buffer":
                dest = self.acc
            if kind == "input":
                dest = x
            if kind == "nonzero":
                dest = torch.ones(3, 2)
            if kind == "alias":
                dest = dest.view(3, 2)
            if kind == "alpha":
                return dest.index_add_(0, ids, x, alpha=2.0)
            dest.index_add_(0, ids, x)
            if kind == "twice":
                dest.index_add_(0, ids, x)
            return dest

    model = Bad()
    with pytest.raises(ModelGraphError):
        capture_model(model, (torch.randn(3, 2), torch.tensor([0, 1, 1])), allow_inplace=True)
    assert not torch.count_nonzero(model.acc)


def test_transpose_property_for_normalized_weight():
    torch = pytest.importorskip("torch")

    class Projection(torch.nn.Module):
        def forward(self, x, w):
            u = w / (torch.linalg.norm(w, dim=0, keepdim=True) + 1e-6)
            return u.T @ x @ u

    _compare(Projection(), (torch.randn(2, 5, 5, requires_grad=True),
                            torch.randn(5, 3, requires_grad=True)), optimize=True)
