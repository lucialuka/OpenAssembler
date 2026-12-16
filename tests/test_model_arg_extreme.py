"""Index reductions through FX capture, native planning, and the CPU oracle."""
import pytest

torch = pytest.importorskip("torch")

from openassembler.backend.ra import compile_kernel
from openassembler.modelfront.graph import capture_model, extract_weights, ModelGraphError
from openassembler.modelfront.kernels import emit_kernel, prepare
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.reference import CPUReference
from openassembler.ptx.parse import parse_module


class IndexExtrema(torch.nn.Module):
    def __init__(self, dim, keepdim):
        super().__init__()
        self.dim, self.keepdim = dim, keepdim

    def forward(self, x):
        return {"largest": torch.argmax(input=x, dim=self.dim, keepdim=self.keepdim),
                "smallest": x.argmin(self.dim, self.keepdim)}


@pytest.mark.parametrize("shape,dim,keepdim,split", [
    ((), -1, True, False), ((19, 17), None, True, False), ((17, 257), -1, False, False),
    ((3, 5, 153), 1, True, False), ((17, 7), 0, False, False),
    ((2, 8193), -1, False, True), ((73, 129), None, False, True),
])
def test_index_extrema_matches_torch(shape, dim, keepdim, split):
    x = torch.randint(-5, 6, shape).float()
    model = IndexExtrema(dim, keepdim)
    plan = optimize_plan(capture_model(model, (x,)), reuse_storage=True)
    _, _, kernels = prepare(plan)
    for kernel in kernels.values():
        parsed = parse_module(kernel.ptx).kernels[kernel.name]
        code, _ = compile_kernel(parsed)
        assert code
    assert ("arg_extreme_finish" in {step["kernel"] for step in plan["steps"]}) is split
    assert not plan["backward"]["steps"] and not plan["backward"]["seed_grads"]
    reference = CPUReference(plan, extract_weights(model, plan))
    for value in (x, x.clone()):
        if value is not x:
            # Exceptional intermediates can reach a reduction even when the
            # example batch admitted at capture contains only finite values.
            value.flatten()[::177] = float("nan")
        for actual, expected in zip(reference.forward((value,)).values(), model(value).values()):
            assert actual.dtype == torch.int64
            assert actual.shape == expected.shape and torch.equal(actual, expected)


def test_argmax_blocks_gradient_to_router_scores_only():
    class RoutedEmbedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(13, 4)

        def forward(self, scores):
            return self.table(scores.argmax(-1))

    model = RoutedEmbedding()
    x = torch.randn(5, 13, requires_grad=True)
    plan = capture_model(model, (x,))
    prepare(plan)
    reference = CPUReference(plan, extract_weights(model, plan))
    expected = model(x)
    result, = reference.forward((x,)).values()
    assert torch.equal(result, expected)
    expected.sum().backward()
    assert x.grad is None
    grads = reference.backward({plan["outputs"][0]: torch.ones_like(result)})
    assert not grads["inputs"]
    assert torch.equal(grads["parameters"]["parameter:table.weight"], model.table.weight.grad)


def test_index_extrema_rejects_out_mutation_and_malformed_native_shapes():
    class Mutates(torch.nn.Module):
        def forward(self, values, indices):
            return torch.argmax(values, dim=-1, out=indices)

    with pytest.raises(ModelGraphError, match="out= mutation"):
        capture_model(Mutates(), (torch.ones(3, 5), torch.zeros(3, dtype=torch.int64)))
    with pytest.raises(ValueError, match="shape disagrees"):
        emit_kernel("argmin", [{"shape": [4, 7]}], {"shape": [7], "dtype": "i64"},
                    {"dim": -1, "keepdim": False})
    with pytest.raises(ValueError, match="tile winners"):
        emit_kernel("arg_extreme_finish", [{"shape": [4, 2], "dtype": "i64"}],
                    {"shape": [4], "dtype": "i64"}, {"width": 8193})
