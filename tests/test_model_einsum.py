"""Verify Einstein summation capture, native code generation and gradients."""

import pytest

torch = pytest.importorskip("torch")

from openassembler.backend.ra import compile_kernel
from openassembler.modelfront.graph import capture_model
from openassembler.modelfront.kernels import prepare
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.precision import BF16_MATH
from openassembler.modelfront.reference import CPUReference
from openassembler.ptx.parse import parse_module


class Contraction(torch.nn.Module):
    def __init__(self, equation):
        super().__init__()
        self.equation = equation

    def forward(self, a, b=None, c=None):
        if c is not None:
            return torch.einsum(self.equation, a, b, c)
        if b is not None:
            return torch.einsum(self.equation, (a, b))
        return torch.einsum(self.equation, a)


class SublistContraction(torch.nn.Module):
    def forward(self, x, weight):
        return torch.einsum(x, [..., 0, 1], weight, [..., 1, 2], [..., 0, 2])


def _check_forward_and_backward(model, shapes):
    generator = torch.Generator().manual_seed(416)
    inputs = tuple((torch.randn(shape, generator=generator) * 0.3).requires_grad_() for shape in shapes)
    plan = optimize_plan(capture_model(model, inputs), reuse_storage=True)
    _, _, kernels = prepare(plan)
    for kernel in kernels.values():
        instructions, _ = compile_kernel(parse_module(kernel.ptx).kernels[kernel.name])
        assert instructions
    expected = model(*inputs)
    seed = torch.randn(expected.shape, generator=generator)
    gradients = torch.autograd.grad(expected, inputs, seed)
    reference = CPUReference(plan, {})
    (name, prediction), = reference.forward(inputs).items()
    torch.testing.assert_close(prediction, expected, rtol=2e-5, atol=4e-6)
    actual = reference.backward({name: seed})["inputs"]
    for spec, gradient in zip(plan["inputs"], gradients):
        torch.testing.assert_close(actual[spec["name"]], gradient, rtol=2e-5, atol=4e-6)
    return plan


@pytest.mark.parametrize("equation,shapes,required", [
    ("bnij,bnkj->bnki", [(2, 5, 3, 3), (2, 5, 19, 3)], {"bmm_tiny"}),
    ("bnij,bnkj->bnki", [(2, 5, 13, 17), (2, 5, 19, 17)], {"bmm", "permute"}),
    ("...mk,...nk->...mn", [(8, 1025, 8), (8, 8, 8)], {"bmm_tiny"}),
    ("bl,d->bld", [(3, 11), (7,)], {"broadcast_mul"}),
    ("ij,jk->ik", [(4, 33), (1, 7)], {"sum_to", "broadcast_mul"}),
    ("...i,...i->", [(3, 1, 6), (2, 6)], {"linear"}),
    ("  Zx, xC  ", [(4, 7), (7, 5)], {"linear"}),
    ("abcaac->cb", [(3, 4, 2, 3, 3, 2)], {"basic_slice", "sum_to", "permute"}),
    ("ii->", [(5, 5)], {"basic_slice", "sum_to"}),
    ("ij,jk,kl->il", [(31, 4), (4, 25), (25, 3)], {"linear"}),
    ("abcdefgh->hgfedcba", [(2, 2, 2, 2, 2, 2, 2, 2)], {"permute"}),
    (",i->i", [(), (5,)], {"broadcast_mul"}),
])
def test_einsum_uses_native_ops_and_matches_autograd(equation, shapes, required):
    plan = _check_forward_and_backward(Contraction(equation), shapes)
    assert required <= {step["kernel"] for step in plan["steps"]}
    if equation == "bnij,bnkj->bnki" and shapes[0][-2:] == (3, 3):
        # Points, coefficients and result are all already in the tiny BMM layout.
        ops = [step["kernel"] for step in plan["steps"] if not step.get("view")]
        assert ops == ["bmm_tiny"]
    if equation == "ij,jk,kl->il":
        first = next(step for step in plan["steps"] if step["kernel"] == "linear")
        # The right-hand pair produces a 4 x 3 intermediate. The left-hand pair would produce 31 x 25.
        assert sorted(plan["buffers"][first["output"]]["shape"]) == [3, 4]


def test_einsum_sublist_does_not_duplicate_a_shared_weight_across_batches():
    plan = _check_forward_and_backward(SublistContraction(), [(3, 5, 4, 7), (1, 1, 7, 6)])
    ops = [step["kernel"] for step in plan["steps"] if not step.get("view")]
    assert ops == ["permute", "linear"]
    product = next(step for step in plan["steps"] if step["kernel"] == "linear")
    assert product["attrs"]["m"] == 60


def test_einsum_preserves_reduced_precision_matrix_dispatch():
    model = Contraction("...mk,...nk->...mn")
    inputs = (torch.randn(2, 19, 8), torch.randn(2, 4, 8))
    reduced = capture_model(model, inputs, math_mode=BF16_MATH)
    assert "bmm" in {step["kernel"] for step in reduced["steps"]}
    assert "bmm_tiny" not in {step["kernel"] for step in reduced["steps"]}
    fp32 = capture_model(model, inputs)
    assert "bmm_tiny" in {step["kernel"] for step in fp32["steps"]}
    fp32["math"] = BF16_MATH
    with pytest.raises(ValueError, match="tiny BMM requires FP32"):
        prepare(fp32)
