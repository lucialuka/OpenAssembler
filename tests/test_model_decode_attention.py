"""Capture, native assembly, and numerical checks for short-query attention."""
import copy

import pytest

torch = pytest.importorskip("torch")

from openassembler.backend.ra import compile_kernel
from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.kernels import emit_kernel, prepare
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.reference import CPUReference
from openassembler.ptx.parse import parse_module


class Attention(torch.nn.Module):
    def __init__(self, *, causal=False, grouped=False, scale=None, dropout=0.0):
        super().__init__()
        self.causal, self.grouped, self.scale, self.dropout = causal, grouped, scale, dropout

    def forward(self, query, key, value, mask=None):
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=self.causal, enable_gqa=self.grouped,
            scale=self.scale, dropout_p=self.dropout)


@pytest.mark.parametrize("batch,heads,groups,rows,keys,depth,features,mask_kind", [
    (None, 4, 4, 1, 23, 8, 3, "none"),
    (1, 8, 2, 1, 257, 64, 64, "none"),
    (2, 8, 2, 3, 129, 40, 31, "bool"),
    (1, 4, 2, 4, 513, 64, 96, "additive"),
    (None, 4, 2, 3, 257, 32, 24, "causal"),
])
def test_fused_decode_shape_storage_and_cpu_reference(batch, heads, groups, rows, keys, depth, features, mask_kind):
    prefix = () if batch is None else (batch,)
    gen = torch.Generator().manual_seed(307)
    values = tuple(torch.randn(*prefix, count, length, width, generator=gen) * 0.375
                   for count, length, width in ((heads, rows, depth), (groups, keys, depth), (groups, keys, features)))
    if mask_kind == "bool":
        mask = torch.rand(batch, 1, rows, keys, generator=gen) > 0.5
        mask[:, :, 0] = False
        mask[..., :64] = False
        values += (mask,)
    elif mask_kind == "additive":
        mask = torch.randn(heads, rows, keys, generator=gen)
        mask[:, 0] = float("-inf")
        mask[..., 64:128] = float("-inf")
        values += (mask,)
    model = Attention(causal=mask_kind == "causal", grouped=heads != groups,
                      scale=-0.25 if mask_kind == "additive" else None).eval()
    original = capture_model(model, values)
    prior = copy.deepcopy(original)
    plan = optimize_plan(original, inference=True, reuse_storage=True)
    assert original == prior and plan["inference_only"] and "backward" not in plan
    ops = [step["kernel"] for step in plan["steps"]]
    assert "bmm" not in ops and "masked_softmax" not in ops
    assert ("decode_attention_merge" in ops) == (keys > 64 and mask_kind != "causal")
    assert all(spec["shape"][-1:] != [keys] for name, spec in plan["buffers"].items()
               if name not in {s["name"] for s in plan["inputs"]})
    _, _, kernels = prepare(plan)
    for kernel in kernels.values():
        if kernel.op.startswith("decode_attention"):
            code, _ = compile_kernel(parse_module(kernel.ptx).kernels[kernel.name])
            assert code
    expected = model(*values)
    reference = CPUReference(plan, extract_weights(model, plan))
    actual, = reference.forward(values).values()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=8e-6)
    if mask_kind in ("bool", "additive"):
        assert actual[..., 0, :].count_nonzero() == 0


def test_training_and_dropout_keep_the_existing_attention_graph():
    q, k, v = (torch.randn(1, 2, length, 32, requires_grad=True) for length in (1, 65, 65))
    model = Attention()
    original = capture_model(model, (q, k, v))
    plan = optimize_plan(original)
    assert plan["backward"]["grad_inputs"]
    assert any(step["kernel"] == "masked_softmax" for step in plan["steps"])
    dropout = optimize_plan(capture_model(Attention(dropout=0.125), (q, k, v), dropout="rng"), inference=True)
    assert any(step["kernel"] == "dropout_rng" for step in dropout["steps"])
    assert "inference_only" not in dropout


def test_decode_rejects_mismatched_mask_and_partial_shape():
    inputs = [{"shape": [1, 8, 1, 64]}, {"shape": [1, 2, 257, 64]}, {"shape": [1, 2, 257, 32]}]
    policy = {"repeat": 4, "causal": False, "scale": 0.125}
    with pytest.raises(ValueError, match="output shape"):
        emit_kernel("decode_attention_partials", inputs, {"shape": [8, 4, 34]}, policy)
    with pytest.raises(ValueError, match="not broadcastable"):
        emit_kernel("decode_attention_partials", [*inputs, {"shape": [3, 1, 257], "dtype": "bool"}],
                    {"shape": [8, 5, 34]}, policy)
