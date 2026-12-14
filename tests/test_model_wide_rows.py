"""Softmax / LayerNorm rows wider than one warp's registers (> 1024).

Kernels run on the PTX interpreter, OA SASS and poisoned SASS (bit-identical)
and are compared with float64 references; the LayerNorm affine gradients use
the parallel column reduction.
"""
import math
import struct

import pytest

torch = pytest.importorskip("torch")

from openassembler.modelfront import capture_model, extract_weights
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.reference import CPUReference
from tests.test_model_kernels import run

ROWS, WIDTH = 3, 1100


def data(*shape, scale=1.0, shift=0.0):
    generator = torch.Generator().manual_seed(math.prod(shape))
    return torch.randn(shape, generator=generator, dtype=torch.float64) * scale + shift


def close(got, expected, tolerance=5e-7):
    assert max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(got, expected.flatten().tolist())) < tolerance


def flat(x):
    return x.flatten().tolist()


@pytest.mark.parametrize("training,threads", [(False, 1024), (True, 512)])
def test_wide_layernorm_capture_preserves_training_reduction_order(training, threads):
    width = 16384
    model = torch.nn.Sequential(torch.nn.LayerNorm(width, elementwise_affine=False)).train(training)
    plan = capture_model(model, (torch.ones(2, width),))
    spec = {"shape": [2, width]}
    step, = [step for step in plan["steps"] if step["kernel"] == "layernorm"]
    backward, = [step for step in plan["backward"]["steps"] if step["kernel"] == "layernorm_backward"]
    assert emit_kernel("layernorm", [spec], spec, step["attrs"]).threads == threads
    assert emit_kernel("layernorm_backward", [spec, spec], spec, backward["attrs"]).threads == 512


def test_wide_softmax_and_backward():
    spec = {"shape": [ROWS, WIDTH]}
    x, dy = data(ROWS, WIDTH, scale=3), data(ROWS, WIDTH)
    forward = emit_kernel("softmax", [spec], spec)
    assert forward.name.startswith("oa_wide_rows_") and forward.grid == (ROWS, 1, 1)
    y = torch.softmax(x, -1)
    close(run(forward, [flat(x)]), y)
    backward = emit_kernel("softmax_backward", [spec, spec], spec)
    close(run(backward, [flat(dy), flat(y)]), y * (dy - (dy * y).sum(-1, keepdim=True)))


def test_wide_layernorm_and_backward():
    spec = {"shape": [ROWS, WIDTH]}
    x, dy = data(ROWS, WIDTH, scale=3, shift=5), data(ROWS, WIDTH)
    forward = emit_kernel("layernorm", [spec], spec, {"epsilon": 1e-5})
    close(run(forward, [flat(x)]), torch.nn.functional.layer_norm(x, (WIDTH,), eps=1e-5))
    centered = x - x.mean(-1, keepdim=True)
    inverse = torch.rsqrt((centered * centered).mean(-1, keepdim=True) + 1e-5)
    normalized = centered * inverse
    expected = inverse * (dy - dy.mean(-1, keepdim=True) - normalized * (dy * normalized).mean(-1, keepdim=True))
    backward = emit_kernel("layernorm_backward", [spec, spec], spec, {"epsilon": 1e-5})
    close(run(backward, [flat(dy), flat(x)]), expected)


def test_wide_causal_and_boolean_masked_softmax():
    length = 1030
    spec = {"shape": [1, 2, length]}
    x = data(1, 2, length)
    causal = torch.arange(length)[None, :] <= torch.arange(2)[:, None]
    kernel = emit_kernel("masked_softmax", [spec], spec, {"causal": True})
    close(run(kernel, [flat(x)]), torch.softmax(x.masked_fill(~causal, -math.inf), -1))
    mask = (torch.arange(length) % 3 != 0)[None, None, :]  # broadcast over rows
    raw = bytes(mask.flatten().tolist()) + bytes(-length % 4)
    words = [struct.unpack("<f", raw[i:i + 4])[0] for i in range(0, len(raw), 4)]
    kernel = emit_kernel("masked_softmax", [spec, {"shape": [1, 1, length], "dtype": "bool"}], spec,
                         {"causal": False})
    close(run(kernel, [flat(x), words]), torch.softmax(x.masked_fill(~mask, -math.inf), -1))


@pytest.mark.parametrize("op", ["channel_sum", "channel_grad"])
def test_layernorm_affine_gradients_use_the_parallel_column_reduction(op):
    rows, width = 37, 70
    a, b = data(rows, width), data(rows, width, shift=1)
    inputs = [{"shape": [rows, width]}] * (2 if op == "channel_grad" else 1)
    kernel = emit_kernel(op, inputs, {"shape": [width]})
    assert kernel.name.startswith("oa_column_sum_")
    expected = (a * b).sum(0) if op == "channel_grad" else a.sum(0)
    close(run(kernel, [flat(a), flat(b)][:len(inputs)]), expected, 2e-5)


def test_wide_transformer_block_captures_and_matches_autograd():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(WIDTH)
            self.proj = torch.nn.Linear(WIDTH, WIDTH)

        def forward(self, x):
            return torch.softmax(self.proj(self.norm(x)), dim=-1)

    model, x = Block(), torch.randn(2, WIDTH)
    plan = capture_model(model, (x,))
    reference = CPUReference(plan, extract_weights(model, plan))
    output = reference.forward((x,))[plan["outputs"][0]]
    torch.testing.assert_close(output, model(x))
    seed = torch.randn(2, WIDTH)
    gradients = reference.backward({plan["outputs"][0]: seed})
    model(x).backward(seed)
    for spec in plan["parameters"]:
        torch.testing.assert_close(gradients["parameters"][spec["name"]], model.get_parameter(spec["target"]).grad)
