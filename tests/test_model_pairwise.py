"""Typed integer, one-hot and distance operators at the native boundary."""
import struct

import pytest

from openassembler.modelfront.graph import capture_model, extract_weights, ModelGraphError
from openassembler.modelfront.kernels import emit_kernel, prepare
from openassembler.modelfront.reference import CPUReference
from tests.test_model_gather import _emulate


def _int_spec(*dims):
    return {"shape": list(dims), "dtype": "i64"}


@pytest.mark.parametrize("op", ["i64_add", "i64_sub", "i64_mul"])
def test_int64_broadcast_native(op):
    kernel = emit_kernel(op, [_int_spec(2, 1), _int_spec(1, 3)], _int_spec(2, 3))
    a, b = [-2**63, 2**55], [3, -11, 2**62]
    data, _ = _emulate(kernel, [struct.pack("<2q", *a), struct.pack("<3q", *b)], 48)
    from operator import add, mul, sub
    operation = {"i64_add": add, "i64_sub": sub, "i64_mul": mul}[op]
    expected = [operation(x, y) % (1 << 64) for x in a for y in b]
    assert list(struct.unpack("<6Q", data)) == expected


def test_signed_clamp_native():
    kernel = emit_kernel("i64_clamp", [_int_spec(7)], _int_spec(7), {"min": -9, "max": 17})
    values = [-2**63, -9, -4, 0, 7, 18, 2**63-1]
    data, _ = _emulate(kernel, [struct.pack("<7q", *values)], 56)
    assert list(struct.unpack("<7q", data)) == [-9, -9, -4, 0, 7, 17, 17]


def test_checked_one_hot_native():
    kernel = emit_kernel("one_hot", [_int_spec(2)], _int_spec(2, 3))
    data, status = _emulate(kernel, [struct.pack("<2q", 1, 0)], 48, status=True)
    assert not status and struct.unpack("<6q", data) == (0, 1, 0, 1, 0, 0)
    for invalid in [-1, 3, 1 << 32]:
        data, status = _emulate(kernel, [struct.pack("<2q", 2, invalid)], 48, status=True)
        assert status and struct.unpack("<6q", data) == (0, 0, 1, 0, 0, 0)


def test_pairwise_offsets_exact_on_large_integers():
    torch = pytest.importorskip("torch")

    class Offsets(torch.nn.Module):
        def forward(self, x):
            delta = (x.unsqueeze(2) - x.unsqueeze(1)).clamp(-2, 1) + 2
            return torch.nn.functional.one_hot(delta, 4).float()

    x = torch.tensor([[2**53, 2**53 + 1, 2**53 - 5], [0, -1, 3]])
    model = Offsets()
    plan = capture_model(model, (x,))
    prepare(plan)
    cpu = CPUReference(plan, extract_weights(model, plan))
    torch.testing.assert_close(cpu.forward((x,))[plan["outputs"][0]], model(x))


@pytest.mark.parametrize("mode,count", [
    ("use_mm_for_euclid_dist_if_necessary", 25),
    ("use_mm_for_euclid_dist_if_necessary", 26),
    ("use_mm_for_euclid_dist", 5),
    ("donot_use_mm_for_euclid_dist", 32),
])
def test_cdist_broadcast_and_gradient(mode, count):
    torch = pytest.importorskip("torch")
    from tests.test_model_operators import compare

    class Distances(torch.nn.Module):
        def forward(self, a, b):
            return torch.cdist(a, b, compute_mode=mode)

    torch.manual_seed(452)
    a = torch.randn(2, count, 3)
    b = torch.randn(4, 3)
    a[0, 0].zero_()
    b[0].zero_()
    p = compare(Distances(), (a, b), True, True)
    assert any(s["kernel"] == "bmm" for s in p["steps"]) == (mode == "use_mm_for_euclid_dist" or count == 26)


def test_normalization_zero_vector_and_gradient():
    torch = pytest.importorskip("torch")
    from tests.test_model_operators import compare

    class Unit(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.normalize(x, dim=-1, eps=0.01)

    x = torch.randn(2, 3, 4)
    x[0, 0].zero_()
    compare(Unit(), (x,), False, False)


@pytest.mark.parametrize("case", ["class_count", "fractional_norm", "distance", "float_bound", "integer_scale"])
def test_unsupported_pairwise_contracts(case):
    torch = pytest.importorskip("torch")

    class Unsupported(torch.nn.Module):
        def forward(self, x, idx):
            if case == "class_count":
                return torch.nn.functional.one_hot(idx)
            if case == "fractional_norm":
                return torch.nn.functional.normalize(x, p=1.5)
            if case == "distance":
                return torch.cdist(x, x, p=1)
            if case == "float_bound":
                return idx.clamp(0.1, 1.25)
            return torch.add(idx, idx, alpha=2)

    with pytest.raises(ModelGraphError):
        capture_model(Unsupported(), (torch.ones(3, 4), torch.tensor([1, 3])))


def test_inference_kernel_selection_ignores_training_policy():
    torch = pytest.importorskip("torch")
    from openassembler.modelfront.worker import _apply_training_policy

    class TwoOutputs(torch.nn.Module):
        def forward(self, x):
            return x + 1, x - 1

    plan = capture_model(TwoOutputs(), (torch.ones(3, 4),))
    options = dict(loss="cross_entropy", ignore_index=0, label_smoothing=0.1,
                   optimizer_policy={"name": "adam"}, optimizer_fusion=True, clip_grad_norm=1)
    _apply_training_policy(plan, dict(mode="inference", **options))
    assert not set(plan).intersection({*options, "optimizer"})
    prepare(plan)
    _apply_training_policy(plan, dict(mode="training", **options))
    assert plan["optimizer"] == options.pop("optimizer_policy")
    assert all(plan[k] == v for k, v in options.items())
    with pytest.raises(ValueError, match="requires one logits output"):
        prepare(plan)
