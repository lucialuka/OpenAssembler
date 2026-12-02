"""GPU smoke test for operators added to the native model route.

Each model is captured on CPU, built into an OA bundle and run on the GPU:
forward outputs and three SGD training steps (loss and every updated
parameter) are compared with the CPU mathematical reference. Prints one JSON
line per model and exits nonzero on any mismatch.
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openassembler.modelfront import capture_model, extract_weights  # noqa: E402
from openassembler.modelfront.kernels import build_bundle  # noqa: E402
from openassembler.modelfront.reference import CPUReference  # noqa: E402
from openassembler.modelfront.runtime import Runtime, load_weights  # noqa: E402


class Activations(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 64)
        self.layers = nn.ModuleList([nn.GELU(), nn.Tanh(), nn.LeakyReLU(0.2), nn.Softplus(beta=1.5), nn.ReLU6(),
                                     nn.Hardswish(), nn.Hardsigmoid(), nn.Hardtanh(-0.5, 0.75)])
        self.out = nn.Linear(64, 8)

    def forward(self, x):
        y = self.linear(x)
        for layer in self.layers:
            y = y + 0.1 * layer(y)
        y = y + 0.1 * torch.exp(-y.abs()) + 0.1 * torch.log(y * y + 1.0) + 0.01 * y.pow(3)
        return self.out(torch.clamp(y, min=-3.0, max=3.0))


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.norm = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(3, 2, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.head = nn.Linear(16, 10)
        with torch.no_grad():
            self.norm.running_mean.uniform_(-0.2, 0.2)
            self.norm.running_var.uniform_(0.5, 2.0)

    def forward(self, x):
        y = self.pool(torch.relu(self.norm(self.conv(x))))
        y = nn.functional.avg_pool2d(nn.functional.gelu(self.conv2(y)), 2)
        return self.head(nn.functional.adaptive_avg_pool2d(y, 1).flatten(1))


class WideBlock(nn.Module):
    def __init__(self, width=1536):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, width)
        self.out = nn.Linear(width, 16)

    def forward(self, x):
        return self.out(torch.softmax(self.proj(self.norm(x)), dim=-1) * 50.0)


CASES = [("activations", Activations, (256, 64)), ("convnet_eval_bn", lambda: ConvNet().eval(), (8, 3, 32, 32)),
         ("wide_layernorm_softmax", WideBlock, (64, 1536))]


def relative(a, b):
    return float((a.double() - b.double()).abs().max() / max(1e-6, float(b.double().abs().max())))


def main():
    failures = 0
    for name, factory, shape in CASES:
        torch.manual_seed(0)
        model = factory()
        x = torch.randn(shape)
        record = {"case": name}
        try:
            plan = capture_model(model, (x,))
            with tempfile.TemporaryDirectory() as d:
                started = time.perf_counter()
                build_bundle(plan, extract_weights(model, plan), d, cache=False)
                record["build_s"] = round(time.perf_counter() - started, 1)
                runtime = Runtime(plan, load_weights(d, plan, torch), d)
                reference = CPUReference(plan, extract_weights(model, plan))
                inputs = {plan["inputs"][0]["name"]: x}
                gpu_inputs = {k: v.cuda() for k, v in inputs.items()}
                output = plan["outputs"][0]
                got = runtime.forward(gpu_inputs)[output].cpu()
                record["forward_rel"] = relative(got, reference.forward(inputs)[output])
                runtime.discard_tape()
                target = torch.randn(got.shape) * 0.25
                for _ in range(3):
                    runtime.train_step(gpu_inputs, target.cuda(), 0.01)
                    reference.train_step(inputs, target, 0.01)
                runtime.synchronize()
                record["weights_rel"] = max(relative(runtime.weights[n].cpu(), reference.weights[n])
                                            for n in reference.weights)
                record["kernels"] = len(runtime.kernels)
                runtime.close()
            record["ok"] = record["forward_rel"] < 1e-4 and record["weights_rel"] < 1e-4
        except Exception as exc:  # report every case, then fail
            record.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:2000])
        failures += not record["ok"]
        print(json.dumps(record), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
