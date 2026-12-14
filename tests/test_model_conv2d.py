"""Exact-shape FP32 convolution forward and first-order gradients."""
import pytest

torch = pytest.importorskip("torch")
from openassembler.modelfront.graph import ModelGraphError, capture_model, extract_weights
from openassembler.modelfront.kernels import emit_kernel, prepare
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.reference import CPUReference


class ConvModel(torch.nn.Module):
    def __init__(self, *, bias=True, stride=1, padding=0, dilation=1):
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 3, 3, stride=stride, padding=padding,
                                    dilation=dilation, bias=bias)
        self.activation = torch.nn.ReLU()

    def forward(self, x):
        return self.activation(self.conv(x))


@pytest.mark.parametrize("batch,tile_width", [(8, 32), (16, 64)])
def test_short_k_forward_dispatch_uses_measured_tile_width(batch, tile_width):
    model = torch.nn.Sequential(torch.nn.Conv2d(48, 96, 1, bias=False))
    plan = capture_model(model, (torch.zeros(batch, 48, 32, 32),))
    step, = [step for step in plan["steps"] if step["kernel"] == "conv2d"]
    inputs = [plan["buffers"][name] for name in step["inputs"]]
    output = plan["buffers"][step["output"]]
    kernel = emit_kernel("conv2d", inputs, output, step["attrs"])
    assert kernel.grid == (1024 // tile_width, -(-96 // tile_width), batch)
    # Plans captured before tile selection was recorded still emit their old geometry.
    original = {key: value for key, value in step["attrs"].items() if key != "forward_tile"}
    legacy = emit_kernel("conv2d", inputs, output, original)
    legacy_tile = 64 if batch == 8 else 128
    assert legacy.grid == (1024 // legacy_tile, -(-96 // legacy_tile), batch)


@pytest.mark.parametrize("shape,stride,padding,dilation", [
    ((1, 2, 5, 6), 1, 1, 1),
    ((2, 2, 7, 8), 2, 1, 1),
    ((1, 2, 8, 9), 1, 2, 2),
])
@pytest.mark.parametrize("bias", [False, True])
def test_conv2d_forward_and_all_parameter_gradients(shape, stride, padding, dilation, bias):
    torch.manual_seed(73571)
    model = ConvModel(bias=bias, stride=stride, padding=padding, dilation=dilation)
    x = torch.randn(shape, requires_grad=True)
    plan = optimize_plan(capture_model(model, (x,)))
    prepare(plan)
    reference = CPUReference(plan, extract_weights(model, plan))
    actual = reference.forward((x,))
    expected = model(x)
    torch.testing.assert_close(actual[plan["outputs"][0]], expected.detach(), rtol=2e-5, atol=2e-6)
    seed = torch.randn_like(expected)
    expected.backward(seed)
    gradients = reference.backward({plan["outputs"][0]: seed})
    torch.testing.assert_close(gradients["inputs"][plan["inputs"][0]["name"]], x.grad,
                               rtol=3e-5, atol=3e-6)
    for spec in plan["parameters"]:
        parameter = dict(model.named_parameters())[spec["target"]]
        torch.testing.assert_close(gradients["parameters"][spec["name"]], parameter.grad,
                                   rtol=3e-5, atol=3e-6)
    convolution_steps = [step for step in plan["steps"] + plan["backward"]["steps"]
                         if step["kernel"].startswith("conv2d")]
    assert {step["kernel"] for step in convolution_steps} == {"conv2d", "conv2d_dx", "conv2d_dw"}
    for step in convolution_steps:
        specs = [plan["buffers"][name] for name in step["inputs"]]
        kernel = emit_kernel(step["kernel"], specs, plan["buffers"][step["output"]], step["attrs"])
        assert kernel.ptx and kernel.grid[0] > 0


def test_conv2d_functional_route_and_shape_contract():
    class Functional(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(3, 2, 1, 1))

        def forward(self, x):
            return torch.nn.functional.conv2d(x, self.weight, stride=(2, 1), padding=(1, 0))

    model = Functional()
    plan = capture_model(model, (torch.ones(1, 2, 4, 5),))
    step, = [step for step in plan["steps"] if step["kernel"] == "conv2d"]
    assert step["attrs"] == {"stride": [2, 1], "padding": [1, 0], "dilation": [1, 1]}
    assert plan["buffers"][step["output"]]["shape"] == [1, 3, 3, 5]


@pytest.mark.parametrize("rank", [1, 2])
def test_transposed_convolution_forward_and_first_order_gradients(rank):
    class Upsample(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if rank == 1:
                self.weight = torch.nn.Parameter(torch.randn(4, 3, 3))
            else:
                self.layer = torch.nn.ConvTranspose2d(4, 6, 3, padding=1, stride=2, groups=2)

        def forward(self, x):
            if rank == 1:
                return torch.nn.functional.conv_transpose1d(
                    x, self.weight, stride=1, padding=1, output_padding=2, dilation=3, groups=2)
            return self.layer(x, output_size=(2, 6, 10, 8))

    torch.manual_seed(123)
    model = Upsample()
    x = torch.randn((4, 8) if rank == 1 else (2, 4, 5, 4), requires_grad=True)
    plan = optimize_plan(capture_model(model, (x,)))
    prepare(plan)
    assert any(step["kernel"] == "conv2d_dx" for step in plan["steps"])
    assert any(step["kernel"] == "pad" for step in plan["steps"]) is (rank == 1)
    assert {"conv2d", "conv2d_dw"}.issubset(step["kernel"] for step in plan["backward"]["steps"])
    reference = CPUReference(plan, extract_weights(model, plan))
    output, = plan["outputs"]
    eager = model(x)
    torch.testing.assert_close(reference.forward((x,))[output], eager, atol=2e-6, rtol=2e-5)
    seed = torch.randn_like(eager)
    eager.backward(seed)
    gradients = reference.backward({output: seed})
    torch.testing.assert_close(gradients["inputs"][plan["inputs"][0]["name"]], x.grad, atol=3e-6, rtol=3e-5)
    for spec in plan["parameters"]:
        torch.testing.assert_close(gradients["parameters"][spec["name"]], model.get_parameter(spec["target"]).grad,
                                   atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("kwargs", [
    {"padding_mode": "reflect"}, {"padding_mode": "replicate"},
])
def test_unsupported_conv2d_modes_fail_during_capture(kwargs):
    class Unsupported(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 4, 3, **kwargs)

        def forward(self, x):
            return self.conv(x)

    with pytest.raises(ModelGraphError):
        capture_model(Unsupported(), (torch.ones(1, 2, 5, 5),))


@pytest.mark.parametrize("rank,shape,kernel,padding,uses_pad", [
    (1, (4, 13), 4, "same", True),
    (1, (2, 4, 13), 3, "valid", False),
    (2, (4, 6, 7), (2, 3), "same", True),
    (2, (2, 4, 6, 7), (3, 3), "same", False),
])
def test_convolution_accepts_pytorch_padding_strings_and_optional_batch(rank, shape, kernel, padding, uses_pad):
    conv = torch.nn.Conv1d if rank == 1 else torch.nn.Conv2d
    model = torch.nn.Sequential(conv(4, 6, kernel, groups=2, padding=padding))
    x = torch.randn(shape, requires_grad=True)
    plan = optimize_plan(capture_model(model, (x,)))
    assert any(step["kernel"] == "pad" for step in plan["steps"]) is uses_pad
    assert sum(step["kernel"] == "conv2d" for step in plan["steps"]) == 1
    prepare(plan)
    ref = CPUReference(plan, extract_weights(model, plan))
    y = model(x)
    out, = plan["outputs"]
    torch.testing.assert_close(ref.forward((x,))[out], y)
    seed = torch.randn_like(y)
    y.backward(seed)
    grads = ref.backward({out: seed})
    torch.testing.assert_close(grads["inputs"][plan["inputs"][0]["name"]], x.grad)
    for spec in plan["parameters"]:
        torch.testing.assert_close(grads["parameters"][spec["name"]], model.get_parameter(spec["target"]).grad)


@pytest.mark.parametrize("attrs", [
    {"stride": 1, "padding": [0, 0], "dilation": [1, 1]},
    {"stride": [True, 1], "padding": [0, 0], "dilation": [1, 1]},
    {"stride": [0, 1], "padding": [0, 0], "dilation": [1, 1]},
    {"stride": [1, 1], "padding": [-1, 0], "dilation": [1, 1]},
    {"stride": [1, 1], "padding": [0, 0], "dilation": [0, 1]},
    {"stride": [1, 1], "padding": [0, 0], "dilation": [1, 1], "groups": True},
    {"stride": [1, 1], "padding": [0, 0], "dilation": [1, 1], "groups": 2},
])
def test_conv2d_malformed_kernel_contract_rejects(attrs):
    with pytest.raises(ValueError):
        emit_kernel("conv2d", [{"shape": [1, 2, 5, 5]}, {"shape": [3, 2, 3, 3]}],
                    {"shape": [1, 3, 3, 3]}, attrs)


@pytest.mark.parametrize("op,shapes,output", [
    ("conv2d", [[1, 2, 5, 5], [3, 1, 3, 3]], [1, 3, 3, 3]),
    ("conv2d", [[1, 2, 5, 5], [3, 2, 3, 3], [2]], [1, 3, 3, 3]),
    ("conv2d", [[1, 2, 5, 5], [3, 2, 3, 3]], [1, 3, 4, 3]),
    ("conv2d_dx", [[1, 3, 3, 3], [3, 2, 3, 3]], [1, 2, 6, 5]),
    ("conv2d_dw", [[1, 3, 3, 3], [2, 2, 5, 5]], [3, 2, 3, 3]),
])
def test_conv2d_shape_metadata_must_match_formula(op, shapes, output):
    with pytest.raises(ValueError):
        emit_kernel(op, [{"shape": shape} for shape in shapes], {"shape": output},
                    {"stride": [1, 1], "padding": [0, 0], "dilation": [1, 1]})
