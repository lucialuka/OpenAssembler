"""Layers and tensor operations the native model route lowers by composition:
RMSNorm, GroupNorm, InstanceNorm, training-mode BatchNorm, Conv1d, grouped and
depthwise Conv2d, comparisons, where, masked_fill (including -inf), logical ops,
sin/cos and tensors created inside forward. The captured plan is run by the CPU
plan interpreter and compared with PyTorch, forward and backward."""
from __future__ import annotations

import copy
import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from openassembler.modelfront.graph import ModelGraphError, capture_model, extract_weights  # noqa: E402
from openassembler.modelfront.kernels import canonical, prepare  # noqa: E402
from openassembler.modelfront.optimization import optimize_plan  # noqa: E402
from openassembler.modelfront.reference import CPUReference  # noqa: E402


def check(model, *inputs, atol=2e-5):
    torch.manual_seed(0)
    plan = optimize_plan(capture_model(copy.deepcopy(model), inputs))
    prepare(plan)                                   # every step has a kernel contract
    reference = CPUReference(plan, extract_weights(model, plan))
    names = [spec["name"] for spec in plan["inputs"]]
    got = reference.forward(dict(zip(names, inputs)))[plan["outputs"][0]]
    want = model(*inputs)
    assert torch.allclose(got, want, atol=atol, rtol=1e-4), float((got - want).abs().max())
    seeds = {output: torch.ones_like(got) for output in plan["outputs"]}
    gradients = reference.backward(seeds)
    model.zero_grad()
    want.backward(torch.ones_like(want))
    by_target = {p["name"]: p["target"] for p in plan["parameters"]}
    for name, gradient in gradients["parameters"].items():
        expected = dict(model.named_parameters())[by_target[name]].grad
        assert torch.allclose(gradient, expected, atol=1e-4, rtol=1e-3), (by_target[name], float((gradient - expected).abs().max()))
    return plan


def test_norm_layers_and_convolutions():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1d = nn.Conv1d(3, 8, 3, padding="same")
            self.group = nn.GroupNorm(4, 8)
            self.depthwise = nn.Conv2d(8, 8, 3, padding=1, groups=8)
            self.grouped = nn.Conv2d(8, 4, 1, groups=2)
            self.batch = nn.BatchNorm2d(4)
            self.instance = nn.InstanceNorm2d(4, affine=True)
            self.rms = nn.RMSNorm(16, eps=1e-6)

        def forward(self, x):
            h = self.group(self.conv1d(x)).reshape(2, 8, 4, 4)
            h = self.instance(self.batch(self.grouped(self.depthwise(h))))
            return self.rms(h.reshape(2, 4, 16))

    plan = check(Net().train(), torch.randn(2, 3, 16))
    assert set(plan["state_updates"]) == {
        "parameter:batch.running_mean", "parameter:batch.running_var", "parameter:batch.num_batches_tracked"
    }
    assert [step["attrs"].get("groups") for step in plan["steps"] if step["kernel"] == "conv2d"] == [None, 8, 2]
    assert [step["attrs"]["groups"] for step in plan["backward"]["steps"]
            if step["kernel"] == "conv2d_dw" and "groups" in step["attrs"]] == [2, 8]
    assert sum(step["kernel"] == "layernorm" for step in plan["steps"]) == 2


@pytest.mark.parametrize("momentum", [0.0, 0.2, None])
def test_running_batch_norm_matches_pytorch_over_repeated_calls(momentum):
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm2d(4, momentum=momentum)
            self.norm.num_batches_tracked.fill_(3)
            self.norm.running_mean.fill_(0.3)
            self.norm.running_var.fill_(1.25)

        def forward(self, x):
            early = x * self.norm.running_mean.reshape(1, 4, 1, 1)
            y = self.norm(x)
            return self.norm(y + early)

    model = Network()
    initial = {name: value.clone() for name, value in model.named_buffers()}
    x = torch.linspace(-2, 3, 96).reshape(2, 4, 3, 4)
    plan = optimize_plan(capture_model(model, x), reuse_storage=True)
    _, steps, _ = prepare(plan)
    assert prepare(json.loads(canonical(plan)))[1] == steps
    assert sum(step["phase"] == "state" for step in steps) == 3
    for name, before in initial.items():
        assert torch.equal(dict(model.named_buffers())[name], before)
    reference = CPUReference(plan, extract_weights(model, plan))
    for shift in (0.0, -0.7, 1.5):
        sample = (x + shift).requires_grad_()
        output = model(sample)
        got = reference.forward([sample])[plan["outputs"][0]]
        torch.testing.assert_close(got, output, atol=1e-5, rtol=1e-4)
        seed = (sample.detach() + 0.1).contiguous()
        output.backward(seed)
        grads = reference.backward({plan["outputs"][0]: seed})
        torch.testing.assert_close(grads["inputs"][plan["inputs"][0]["name"]], sample.grad,
                                   atol=1e-5, rtol=1e-4)
        for name, expected in model.named_buffers():
            torch.testing.assert_close(reference.weights[f"parameter:{name}"], expected, atol=1e-6, rtol=1e-5)


def test_functional_batch_norm_uses_latest_running_state_for_eval():
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.zeros(2))
            self.register_buffer("var", torch.ones(2))
            self.without_stats = nn.BatchNorm1d(2, track_running_stats=False).eval()

        def forward(self, x):
            x = self.without_stats(x)
            first = torch.nn.functional.batch_norm(x + 1, self.mean, self.var, training=True, momentum=0.4)
            return torch.nn.functional.batch_norm(first, self.mean, self.var, training=False)

    check(Network(), torch.tensor([[1., 2.], [0., 7.], [3., -2.], [6., 4.]]))


def test_functional_forms():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(6))
            self.k = nn.Parameter(torch.randn(4, 2, 3) * 0.3)

        def forward(self, x):
            h = torch.nn.functional.conv1d(x, self.k, padding=1, groups=2)
            h = torch.nn.functional.group_norm(h, 2)
            return torch.nn.functional.rms_norm(h.reshape(2, 4, 6), (6,), self.w)

    check(Net(), torch.randn(2, 4, 6))


def test_masks_where_masked_fill_and_trigonometry():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x, keep):
            h = self.fc(x)
            h = torch.where(h > 0.1, h, 0.5 * h)
            h = h.masked_fill(~keep, float("-inf")).softmax(-1)
            positions = torch.arange(8, dtype=torch.float32)
            mixed = torch.logical_and(x < 1.0, keep) | (x > 2.0)
            return h * torch.cos(positions) + torch.sin(x) * mixed.float()

    keep = torch.rand(4, 8) > 0.3
    keep[:, 0] = True
    plan = check(Net(), torch.randn(4, 8), keep)
    assert list(plan["constants"]) == ["constant:_tensor_constant0"]


def test_large_constants_and_integer_constants_are_refused():
    class Net(nn.Module):
        def forward(self, x):
            return x + torch.arange(4)                # int64 constant

    with pytest.raises(ModelGraphError, match="must be FP32 or Boolean"):
        capture_model(Net(), (torch.randn(4),))
