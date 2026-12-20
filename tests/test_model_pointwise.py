"""Elementwise math (tanh, exp, log, pow, clamp, GELU-erf, ...) end to end.

Kernels must agree bit-for-bit on the PTX interpreter, OA SASS and poisoned
SASS and stay within a few ulps of float64. Captured models using the ops
must match PyTorch forward and autograd through the CPU reference.
"""
import math

import pytest

torch = pytest.importorskip("torch")

from openassembler.modelfront import capture_model, extract_weights
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_pointwise import TABLE, reference
from openassembler.modelfront.reference import CPUReference
from tests.test_model_kernels import run

XS = [-9.5, -4.0, -2.5, -1.0, -0.6, -0.39, -0.1, -1e-3, 0.0, 1e-3, 0.05, 0.3, 0.41, 0.7, 1.0, 2.2, 3.0, 5.5,
      9.0, 15.0, 25.0]
POSITIVE = [1e-3, 0.05, 0.3, 0.5, 0.9, 1.0, 1.5, 2.2, 3.0, 7.5, 40.0, 1e4]
CASES = [("tanh", {}, XS), ("exp", {}, XS), ("log", {}, POSITIVE), ("log10", {}, POSITIVE), ("abs", {}, XS),
         ("sinh", {}, [-89.25, -80.0, *XS, 80.0, 89.25]),
         ("cosh", {}, [-89.25, -80.0, *XS, 80.0, 89.25]),
         ("log1p", {}, [-1 + 2**-20, -0.875, -0.25, -2**-26, 0.0, 2**-26, 0.5, 4.0, 2**28]),
         ("acosh", {}, [1 + 2**-23, 1 + 2**-10, 1.5, 2.0, 2.25, 100.0, 2**24, 2**126]),
         ("clamp", {"min": -1.0, "max": 2.2}, XS), ("clamp", {"min": 0.0}, XS), ("clamp", {"max": 0.5}, XS),
         ("leaky_relu", {"slope": 0.01}, XS), ("softplus", {}, XS),
         ("softplus", {"beta": 2.0, "threshold": 10.0}, XS), ("gelu_erf", {}, XS),
         ("pow", {"exponent": 3.0}, XS), ("pow", {"exponent": -2.0}, POSITIVE),
         ("pow", {"exponent": 0.5}, POSITIVE), ("pow", {"exponent": 1.7}, POSITIVE),
         ("sin", {}, XS), ("cos", {}, XS), ("logical_not", {}, XS)]
# Several-input mask operators (and from_bool, which reads Boolean bytes; it runs on
# the A100 in testcases/05) have their own tests below.
MULTI = ("lt", "le", "gt", "ge", "eq", "ne", "select", "select_true_grad", "select_false_grad")


def error(got, expected):
    return max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(got, expected))


@pytest.mark.parametrize("op,attrs,data", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_pointwise_forward_and_backward_kernels(op, attrs, data):
    spec = {"shape": [len(data)]}
    forward = emit_kernel(op, [spec], spec, attrs)
    expected = reference(op, [torch.tensor(data, dtype=torch.float64)], attrs).tolist()
    assert error(run(forward, [data]), expected) < 4e-7
    if op + "_backward" not in TABLE:
        return  # exp/log derivatives reuse the mul/divide kernels
    upstream = [((i * 7) % 5 - 2) * 0.75 + 0.1 for i in range(len(data))]
    saved = [math.tanh(x) for x in data] if op == "tanh" else data
    backward = emit_kernel(op + "_backward", [spec, spec], spec, attrs)
    expected = reference(op + "_backward", [torch.tensor(upstream, dtype=torch.float64),
                                            torch.tensor(saved, dtype=torch.float64)], attrs).tolist()
    assert error(run(backward, [upstream, saved]), expected) < 4e-7


def test_every_pointwise_op_has_a_case():
    covered = {op for op, _, _ in CASES} | {op + "_backward" for op, _, _ in CASES if op + "_backward" in TABLE}
    assert covered | set(MULTI) | {"from_bool"} == set(TABLE)


@pytest.mark.parametrize("op", MULTI)
def test_mask_operators(op):
    left = [-1.0, 0.0, 0.5, 2.0, float("nan"), 3.0, -0.0, 7.0]
    right = [0.0, 0.0, 0.25, 2.0, 1.0, 3.5, 0.0, float("inf")]
    condition = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    inputs = {"select": [condition, left, right], "select_true_grad": [left, condition],
              "select_false_grad": [left, condition]}.get(op, [left, right])
    spec = {"shape": [len(left)]}
    kernel = emit_kernel(op, [spec] * len(inputs), spec)
    expected = reference(op, [torch.tensor(x, dtype=torch.float64) for x in inputs], {}).tolist()
    got = run(kernel, inputs)
    assert all((math.isnan(a) and math.isnan(b)) or a == b for a, b in zip(got, expected)), (got, expected)


def test_pointwise_attribute_contracts():
    spec = {"shape": [4]}
    with pytest.raises(ValueError, match="attributes"):
        emit_kernel("leaky_relu", [spec], spec, {})
    with pytest.raises(ValueError, match="min or max"):
        emit_kernel("clamp", [spec], spec, {})
    with pytest.raises(ValueError, match="exceeds"):
        emit_kernel("clamp", [spec], spec, {"min": 2.0, "max": 1.0})


class Activations(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(6, 6)
        self.layers = torch.nn.ModuleList([torch.nn.GELU(), torch.nn.Tanh(), torch.nn.LeakyReLU(0.2),
                                           torch.nn.Softplus(beta=1.5), torch.nn.ReLU6(), torch.nn.Hardswish(),
                                           torch.nn.Hardsigmoid(), torch.nn.Hardtanh(-0.5, 0.75),
                                           torch.nn.Dropout(0.0)])

    def forward(self, x):
        y = self.linear(x)
        parts = [layer(y) for layer in self.layers]
        parts += [torch.exp(y * 0.5), torch.log(y.abs() + 1.0), y.pow(3), (y * y + 1).pow(-0.5),
                  torch.clamp(y, min=-0.3), y.clamp_max(0.4), torch.tanh(y).unsqueeze(1).squeeze(1)]
        return sum(part.sum(dim=-1, keepdim=True) * (i + 1) for i, part in enumerate(parts))


class Pooled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.head = torch.nn.Linear(4, 2)

    def forward(self, x):
        y = self.pool(torch.nn.functional.gelu(self.conv(x)))
        bias = self.head.bias.unsqueeze(0).expand(x.shape[0], 2)
        return self.head(y.flatten(1)) + bias


@pytest.mark.parametrize("model,shape", [
    (Activations(), (5, 6)), (Pooled().eval(), (2, 3, 5, 6)),
    (torch.nn.Sequential(torch.nn.BatchNorm2d(4), torch.nn.GroupNorm(2, 4)).eval(), (2, 4, 3, 3)),
])
def test_captured_models_match_pytorch_forward_and_autograd(model, shape):
    torch.manual_seed(3)
    x = torch.randn(shape)
    plan = capture_model(model, (x,))
    reference_model = CPUReference(plan, extract_weights(model, plan))
    output = reference_model.forward((x,))[plan["outputs"][0]]
    probe = x.clone().requires_grad_()
    expected = model(probe)
    torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-5)
    seed = torch.randn(expected.shape)
    gradients = reference_model.backward({plan["outputs"][0]: seed})
    expected.backward(seed)
    torch.testing.assert_close(gradients["inputs"][plan["inputs"][0]["name"]], probe.grad, rtol=2e-5, atol=2e-5)
    for spec in plan["parameters"]:
        if spec["requires_grad"]:
            torch.testing.assert_close(gradients["parameters"][spec["name"]],
                                       model.get_parameter(spec["target"]).grad, rtol=2e-5, atol=2e-5)


POOLS = [((1, 2, 7, 9), (3, 3), (2, 2), (1, 1), True), ((2, 1, 6, 6), (2, 2), (2, 2), (0, 0), True),
         ((1, 2, 7, 9), (3, 3), (1, 2), (1, 1), False), ((1, 1, 5, 8), (3, 2), (2, 1), (1, 0), False)]


@pytest.mark.parametrize("kind", ["max", "avg"])
@pytest.mark.parametrize("shape,kernel,stride,padding,include", POOLS)
def test_pooling_kernels_match_pytorch_including_ties_and_overlap(kind, shape, kernel, stride, padding, include):
    from openassembler.modelfront.kernels_pool import pool_output, reference as pool_reference
    generator = torch.Generator().manual_seed(len(shape) + kernel[0])
    x = (torch.randn(shape, generator=generator) * 4).round() / 4  # exact in FP32, with ties
    attrs = {"kernel": list(kernel), "stride": list(stride), "padding": list(padding)}
    if kind == "avg":
        attrs["count_include_pad"] = include
    out = pool_output(shape, attrs)
    forward = emit_kernel(f"{kind}_pool2d", [{"shape": list(shape)}], {"shape": list(out)}, attrs)
    expected = pool_reference(f"{kind}_pool2d", [x.double()], attrs, shape).flatten().tolist()
    assert error(run(forward, [x.flatten().tolist()]), expected) < 2e-7
    dy = torch.randn(out, generator=generator)
    inputs = [{"shape": list(out)}] + ([{"shape": list(shape)}] if kind == "max" else [])
    backward = emit_kernel(f"{kind}_pool2d_backward", inputs, {"shape": list(shape)}, attrs)
    data = [dy.flatten().tolist()] + ([x.flatten().tolist()] if kind == "max" else [])
    expected = pool_reference(f"{kind}_pool2d_backward", [dy.double()] + ([x.double()] if kind == "max" else []),
                              attrs, shape).flatten().tolist()
    assert error(run(backward, data), expected) < 4e-7


class ConvNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.norm = torch.nn.BatchNorm2d(4)
        self.pool = torch.nn.MaxPool2d(3, 2, padding=1)
        self.head = torch.nn.Linear(4 * 2 * 3, 3)
        self.norm1d = torch.nn.BatchNorm1d(3)
        with torch.no_grad():
            self.norm.running_mean.copy_(torch.linspace(-0.2, 0.3, 4))
            self.norm.running_var.copy_(torch.linspace(0.5, 2.0, 4))

    def forward(self, x):
        y = self.pool(torch.relu(self.norm(self.conv(x))))
        y = torch.nn.functional.avg_pool2d(y, 2, 1, count_include_pad=False)
        return self.norm1d(self.head(y.flatten(1)))


def test_eval_batchnorm_and_pooling_cnn_matches_pytorch_forward_and_autograd():
    model = ConvNet().eval()
    test_captured_models_match_pytorch_forward_and_autograd(model, (2, 3, 6, 7))
    plan = capture_model(model, (torch.randn(2, 3, 6, 7),))
    assert {"max_pool2d", "avg_pool2d"} <= {s["kernel"] for s in plan["steps"]}
    assert {"max_pool2d_backward", "avg_pool2d_backward"} <= {s["kernel"] for s in plan["backward"]["steps"]}
    trainable = {s["target"] for s in plan["parameters"] if s["requires_grad"]}
    assert "norm.weight" in trainable and "norm.running_mean" not in trainable


def test_training_mode_batchnorm_uses_batch_statistics():
    plan = capture_model(ConvNet(), (torch.randn(2, 3, 6, 7),))
    assert set(plan["state_updates"]) == {
        f"parameter:{norm}.{stat}" for norm in ("norm", "norm1d")
        for stat in ("running_mean", "running_var", "num_batches_tracked")
    }


@pytest.mark.parametrize("name", ["log1p", "sinh", "cosh", "acosh"])
def test_captured_hyperbolic_math_matches_pytorch_gradients(name):
    from tests.test_model_operators import compare

    class Apply(torch.nn.Module):
        def forward(self, x):
            return getattr(torch, name)(x)

    x = torch.linspace(1.01, 4.0, 18).reshape(3, 6)
    compare(Apply(), (x,), False, False)
