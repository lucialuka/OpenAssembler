"""openassembler.ops.custom_op: user kernels as native model graph operations.

CPU-only: capture, launch binding, gradient wiring and error messages. The bundle
test needs ptxas (the OA build keeps ptxas only as the container donor); GPU
execution and verification are exercised on an A100 (see testcases/)."""
from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from openassembler import oracle  # noqa: E402
from openassembler.modelfront.graph import ModelGraphError, capture_model  # noqa: E402

KERNELS = '''
from openassembler.pyfront import Array, f32, i32, kernel, ctaid_x, ntid_x, tid_x, tanh, atomic_add

@kernel
def scale(x: Array(f32), out: Array(f32), n: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        out[i] = x[i] * 2.0

@kernel
def bias_act(x: Array(f32), bias: Array(f32), out: Array(f32), rows: i32, cols: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < rows * cols:
        out[i] = tanh(x[i] + bias[i % cols])

@kernel
def bias_act_backward(grad: Array(f32), x: Array(f32), bias: Array(f32), gx: Array(f32), gb: Array(f32),
                      rows: i32, cols: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < rows * cols:
        t = tanh(x[i] + bias[i % cols])
        g = grad[i] * (1.0 - t * t)
        gx[i] = g
        atomic_add(gb, i % cols, g)

@kernel
def split2(x: Array(f32), a: Array(f32), b: Array(f32), n: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        a[i] = x[i] + 1.0
        b[i] = x[i] - 1.0
'''


def load(tmp_path, body):
    (tmp_path / "kernels").mkdir(exist_ok=True)
    (tmp_path / "kernels" / "k.py").write_text(KERNELS)
    path = tmp_path / "model.py"
    path.write_text("import torch\nfrom torch import nn\nfrom openassembler.ops import custom_op\n"
                    + textwrap.dedent(body))
    spec = importlib.util.spec_from_file_location(f"custom_model_{abs(hash(str(tmp_path)))}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def capture(module, tmp_path, *shape):
    torch.manual_seed(0)
    return capture_model(module.create_model(), (torch.randn(*shape),), source_root=tmp_path)


BASIC = """
@custom_op("kernels/k.py:scale")
def double(x):
    return x * 2.0

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 6)
    def forward(self, x):
        return double(self.fc(x))

def create_model():
    return Net()
"""


def test_reference_runs_outside_capture(tmp_path):
    module = load(tmp_path, BASIC)
    x = torch.randn(3)
    assert torch.equal(module.double(x), x * 2.0)
    assert repr(module.double).startswith("<custom_op double")


def test_custom_step_with_inferred_arguments_and_derived_backward(tmp_path):
    module = load(tmp_path, BASIC)
    plan = capture(module, tmp_path, 5, 4)
    custom = [s for s in plan["steps"] if s["kernel"] == "custom"]
    assert len(custom) == 1
    attrs = custom[0]["attrs"]
    # x <- input, out <- output, n <- element count of the output
    assert attrs["args"] == [{"in": 0}, {"out": 0}, {"int": 30, "type": "s32"}]
    assert attrs["grid"] == [1, 1, 1] and attrs["block"] == [256, 1, 1]
    assert attrs["backward"] == {"derive": "0"}
    record = plan["custom_kernels"][attrs["entry"]]
    assert record["kernel"] == "scale" and record["source"] == "kernels/k.py"
    assert f".entry {attrs['entry']}(" in record["ptx"] and ".entry scale(" not in record["ptx"]
    # backward: d(2x)/dx recomputed from the reference sub-plan
    assert "mul" in [s["kernel"] for s in plan["backward"]["steps"]]
    assert "backward_unavailable" not in plan


def test_custom_workspace_uses_a_distinct_aligned_region(tmp_path):
    from openassembler.modelfront.kernels import prepare
    from openassembler.modelfront.registry import apply, validate
    from openassembler.modelfront.worker import _custom_op_checks

    mod = load(tmp_path, """
    def add_one(x):
        return x + 1.0

    class Model(nn.Module):
        def forward(self, x):
            return add_one(x)
    """)
    bindings = validate([{"replace": "model.py:add_one", "kernel": "kernels/k.py:split2", "backward": "none",
                          "args": ["x", "out", "work0", "x.numel()"], "workspaces": ["x.shape"]}])
    apply(tmp_path, bindings)
    x = torch.arange(5, dtype=torch.float32)
    plan = capture_model(mod.Model().eval(), x, source_root=tmp_path)
    prepare(plan)
    step = next(step for step in plan["steps"] if step["kernel"] == "custom")
    assert step["attrs"]["args"][:3] == [{"in": 0}, {"out": 0}, {"out": 32}]
    assert step["attrs"]["workspace_sizes"] == [5]
    assert plan["buffers"][step["output"]]["shape"] == [16]
    assert plan["buffers"][plan["outputs"][0]]["shape"] == [5]
    packed = torch.full((16,), float("nan"))
    packed[:5] = x + 1.0
    runtime = SimpleNamespace(_last={step["inputs"][0]: x, step["output"]: packed})
    checks = _custom_op_checks(plan, runtime, {"atol": 0., "rtol": 0.})
    assert len(checks) == 1 and checks[0]["passed"] and checks[0]["elements"] == 5


BACKWARD = """
@custom_op("kernels/k.py:bias_act_backward", zero_outputs=True,
           args=lambda g, x, b, gx, gb: (g, x, b, gx, gb, x.shape[0], x.shape[1]))
def bias_act_backward(grad, x, bias):
    t = torch.tanh(x + bias)
    gx = grad * (1 - t * t)
    return gx, gx.sum(0)

@custom_op("kernels/k.py:bias_act", backward=bias_act_backward,
           args=lambda x, bias, out: (x, bias, out, x.shape[0], x.shape[1]))
def bias_act(x, bias):
    return torch.tanh(x + bias)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 6)
        self.bias = nn.Parameter(torch.zeros(6))
    def forward(self, x):
        return bias_act(self.fc(x), self.bias)

def create_model():
    return Net()
"""


def test_backward_kernel_gradients_reach_inputs_and_parameters(tmp_path):
    module = load(tmp_path, BACKWARD)
    plan = capture(module, tmp_path, 5, 4)
    backward = [s for s in plan["backward"]["steps"] if s["kernel"] == "custom"]
    assert len(backward) == 1
    step = backward[0]
    assert step["attrs"]["zero_outputs"] is True
    # packed [5*6 rounded to 4, then 6] gradient buffer; gb starts at a 16-byte boundary
    assert plan["buffers"][step["output"]]["shape"] == [32 + 8]
    words = step["attrs"]["args"]
    assert words[3] == {"out": 0} and words[4] == {"out": 32 * 4}
    grads = plan["backward"]["grad_parameters"]
    assert "parameter:bias" in grads and "parameter:fc.weight" in grads


def test_bundle_builds_and_validates(tmp_path):
    if not oracle.available("ptxas"):
        pytest.skip("needs the CUDA toolkit (ptxas is the container donor)")
    from openassembler.modelfront.graph import extract_weights
    from openassembler.modelfront.kernels import build_bundle
    from openassembler.modelfront.optimization import optimize_plan
    from openassembler.modelfront.runtime import validate_bundle
    module = load(tmp_path, BACKWARD)
    model = module.create_model()
    plan = optimize_plan(capture_model(model, (torch.randn(5, 4),), source_root=tmp_path))
    out = tmp_path / "bundle"
    ledger = build_bundle(plan, extract_weights(model, plan), out, cache=False, sass_listings=False)
    assert sorted(r["kernel"] for r in ledger["custom_kernels"].values()) == ["bias_act", "bias_act_backward"]
    assert all(r["compiled_by"] == "openassembler" for r in ledger["custom_kernels"].values())
    validate_bundle(out)
    (out / ledger["custom_kernels"][next(iter(ledger["custom_kernels"]))]["module"]).write_bytes(b"x")
    with pytest.raises(ValueError):
        validate_bundle(out)


def test_multiple_outputs_are_sliced_from_one_launch(tmp_path):
    module = load(tmp_path, """
    @custom_op("kernels/k.py:split2", backward=None)
    def split2(x):
        return x + 1.0, x - 1.0

    class Net(nn.Module):
        def forward(self, x):
            a, b = split2(x)
            return a * b

    def create_model():
        return Net()
    """)
    plan = capture(module, tmp_path, 3, 5)
    kernels = [s["kernel"] for s in plan["steps"]]
    assert kernels[0] == "custom" and kernels.count("basic_slice") == 2
    assert plan["steps"][0]["attrs"]["args"][:3] == [{"in": 0}, {"out": 0}, {"out": 16 * 4}]
    assert plan["backward_unavailable"]


def test_autograd_function_class_is_intercepted(tmp_path):
    module = load(tmp_path, """
    class Double(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2.0
        @staticmethod
        def backward(ctx, grad):
            return grad * 2.0

    Double = custom_op("kernels/k.py:scale")(Double)

    class Net(nn.Module):
        def forward(self, x):
            return Double.apply(x)

    def create_model():
        return Net()
    """)
    x = torch.randn(4, requires_grad=True)
    module.Double.apply(x).sum().backward()          # eager autograd unchanged
    assert torch.equal(x.grad, torch.full((4,), 2.0))
    plan = capture(module, tmp_path, 2, 3)
    assert [s["kernel"] for s in plan["steps"]] == ["custom"]
    assert "autograd_functions" not in plan


def test_unregistered_autograd_function_is_recorded_and_refused_for_training(tmp_path):
    from openassembler.modelfront.worker import _check_training_contract
    module = load(tmp_path, """
    class Ste(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 3.0
        @staticmethod
        def backward(ctx, grad):
            return grad

    class Net(nn.Module):
        def forward(self, x):
            return Ste.apply(x)

    def create_model():
        return Net()
    """)
    plan = capture(module, tmp_path, 2, 3)
    assert plan["autograd_functions"][0]["name"] == "Ste"
    assert plan["autograd_functions"][0]["where"].endswith("model.py:15")
    _check_training_contract(plan, {"mode": "inference"})
    with pytest.raises(ValueError, match="your backward would be ignored"):
        _check_training_contract(plan, {"mode": "training"})
    _check_training_contract(plan, {"mode": "training", "autograd_functions": "differentiate"})


@pytest.mark.parametrize("decorator,message", [
    ('@custom_op("kernels/k.py:bias_act")', r"cannot infer which tensors go to bias_act\(x, bias, out, rows, cols\)"),
    ('@custom_op("kernels/k.py:bias_act", args=None, backward=None)', "pointer parameter\\(s\\) \\(bias, out\\) for 1 output"),
    ('@custom_op("kernels/k.py:missing")', "no kernel 'missing'"),
    ('@custom_op("kernels/nope.py:scale")', "kernel file 'kernels/nope.py' not found"),
    ('@custom_op("kernels/k.py:scale", args=lambda x, out: (x, out))', "takes 3 arguments"),
    ('@custom_op("kernels/k.py:scale", block=2048)', "exceeds the A100 limit"),
])
def test_launch_description_errors_name_the_problem(tmp_path, decorator, message):
    module = load(tmp_path, f"""
    {decorator}
    def op(x):
        return x * 2.0

    class Net(nn.Module):
        def forward(self, x):
            return op(x)

    def create_model():
        return Net()
    """)
    with pytest.raises(ModelGraphError, match=message) as error:
        capture(module, tmp_path, 2, 3)
    assert "model.py" in str(error.value)


def test_derive_needs_a_capturable_reference(tmp_path):
    module = load(tmp_path, """
    @custom_op("kernels/k.py:scale")
    def odd(x):
        return torch.cumsum(x, 0)

    class Net(nn.Module):
        def forward(self, x):
            return odd(x)

    def create_model():
        return Net()
    """)
    with pytest.raises(ModelGraphError, match="backward='derive' needs a reference built from operations"):
        capture(module, tmp_path, 2, 3)


def test_verification_failure_report_names_the_custom_op():
    from openassembler.modelfront.frontend import verification_failure
    report = {"checks": [
        {"name": "0/custom_op/scale", "passed": False, "elements": 8, "mismatches": 8, "max_abs": 0.1},
        {"name": "0/output/out", "passed": False, "elements": 8, "mismatches": 3, "max_abs": 0.2},
        {"name": "1/output/out", "passed": False, "elements": 8, "mismatches": 3, "max_abs": 0.2},
        {"name": "0/gradient/parameter:w", "passed": True, "elements": 8, "mismatches": 0, "max_abs": 0.0}]}
    error = verification_failure(report, {"rtol": 1e-4, "atol": 1e-5})
    text = str(error)
    assert "3 of 4 checks disagree" in text and "(2 distinct tensors)" in text
    assert text.index("custom_op/scale") < text.index("output/out")
    assert "custom_op kernel scale differs from its own PyTorch reference" in text
    assert error.details["failed_count"] == 3


def test_toml_registration_needs_no_model_edits(tmp_path):
    from openassembler.modelfront import registry
    (tmp_path / "kernels").mkdir()
    (tmp_path / "kernels" / "k.py").write_text(KERNELS)
    (tmp_path / "plain_model.py").write_text(textwrap.dedent("""
    import torch
    from torch import nn

    def bias_act(x, bias):
        return torch.tanh(x + bias)

    class Twice(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2.0
        @staticmethod
        def backward(ctx, grad):
            return grad * 2.0

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 6)
            self.bias = nn.Parameter(torch.zeros(6))
        def forward(self, x):
            return Twice.apply(bias_act(self.fc(x), self.bias))
    """))
    entries = registry.validate([
        {"replace": "plain_model.py:bias_act", "kernel": "kernels/k.py:bias_act",
         "args": ["x", "bias", "out", "x.shape[0]", "x.shape[1]"]},
        {"replace": "plain_model.py:Twice", "kernel": "kernels/k.py:scale"},
    ])
    ops = registry.apply(tmp_path, entries)
    assert [op.name for op in ops] == ["bias_act", "Twice"]
    module = registry._module_for(tmp_path, "plain_model.py")
    torch.manual_seed(0)
    plan = capture_model(module.Net(), (torch.randn(5, 4),), source_root=tmp_path)
    custom = [s for s in plan["steps"] if s["kernel"] == "custom"]
    assert [s["attrs"]["name"] for s in custom] == ["bias_act", "Twice"]
    assert custom[0]["attrs"]["args"][3:] == [{"int": 5, "type": "s32"}, {"int": 6, "type": "s32"}]
    assert "autograd_functions" not in plan


@pytest.mark.parametrize("entry,message", [
    ({"replace": "m.py:f"}, "kernel must be"),
    ({"replace": "m.py:f", "kernel": "k.py:k", "colour": 1}, "unknown keys"),
    ({"replace": "m.py:f", "kernel": "k.py:k", "backward": "nope"}, "backward must be"),
    ({"replace": "m.py:f", "kernel": "k.py:k", "args": "x"}, "args must be a list"),
])
def test_toml_registration_is_validated(entry, message):
    from openassembler.modelfront import registry
    with pytest.raises(ValueError, match=message):
        registry.validate([entry])


def test_undecorated_and_foreign_kernels_are_reported():
    from openassembler.project import python_kernel_warnings
    warnings = python_kernel_warnings(textwrap.dedent("""
    import triton
    from numba import cuda
    from openassembler.pyfront import kernel, device, tid_x, syncthreads

    def forgot(x):
        x[tid_x()] = 1.0
        syncthreads()

    @cuda.jit
    def numba_kernel(x):
        pass

    @triton.jit
    def triton_kernel(x):
        pass

    @device
    def helper(v):
        return v

    @kernel
    def fine(x):
        x[tid_x()] = 1.0
    """))
    assert len(warnings) == 3
    assert "forgot uses syncthreads(), tid_x() but has no @kernel decorator" in warnings[0]
    assert "numba_kernel is a Numba kernel" in warnings[1]
    assert "triton_kernel is a Triton kernel" in warnings[2]


def test_learning_rate_schedules():
    from openassembler.modelfront.worker import learning_rate
    base = {"learning_rate": 0.1, "steps": 10}
    assert [learning_rate(base, i) for i in range(3)] == [0.1, 0.1, 0.1]
    cosine = {**base, "lr_schedule": {"name": "cosine", "warmup_steps": 2, "min_lr": 0.01}}
    assert learning_rate(cosine, 0) == pytest.approx(0.05) and learning_rate(cosine, 2) == pytest.approx(0.1)
    assert learning_rate(cosine, 9) < learning_rate(cosine, 5) < 0.1
    step = {**base, "lr_schedule": {"name": "step", "step_size": 3, "gamma": 0.5}}
    assert [learning_rate(step, i) for i in (0, 3, 6)] == [0.1, 0.05, 0.025]
    linear = {**base, "lr_schedule": {"name": "linear", "total_steps": 4}}
    assert learning_rate(linear, 2) == pytest.approx(0.05)


def test_lr_schedule_configuration_is_validated(tmp_path):
    from openassembler.modelfront.frontend import ModelError, load_config
    (tmp_path / "m.py").write_text("import torch\ndef create_model():\n    return torch.nn.Linear(2, 2)\n")
    def config(extra):
        (tmp_path / "openassembler.toml").write_text(
            '[model]\nentrypoint = "m.py"\ninput_shapes = [[1, 2]]\nmode = "training"\n' + extra)
        return load_config(tmp_path)
    assert config('lr_schedule = { name = "cosine", warmup_steps = 1 }')["lr_schedule"]["name"] == "cosine"
    with pytest.raises(ModelError, match="lr_schedule"):
        config('lr_schedule = { name = "exponential" }')
