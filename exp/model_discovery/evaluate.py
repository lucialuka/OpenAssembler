"""Evaluate model discovery on controlled PyTorch repositories with known contracts."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from unittest.mock import patch

from openassembler.modelfront import discovery_assistant, frontend
from openassembler.modelfront.graph import capture_model
from openassembler.modelfront.kernels import prepare
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.worker import _cpu_capture, _examples, _model


ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("entrypoint", "factory", "input_shapes", "input_dtypes", "input_ranges", "factory_args", "factory_kwargs")


@dataclass(frozen=True)
class Case:
    name: str
    sources: dict
    expected: dict | None
    input_shapes: list | None = None


def contract(factory, shapes, *, entrypoint="model.py", dtypes=None, ranges=None, args=None, kwargs=None):
    return dict(entrypoint=entrypoint, factory=factory, input_shapes=shapes,
                input_dtypes=dtypes or ["f32"] * len(shapes), input_ranges=ranges or [[0, 1]] * len(shapes),
                factory_args=args or [], factory_kwargs=kwargs or {})


def cases():
    tabular = ROOT / "testcases/01_tabular_residual_regressor"
    yield Case("tabular_control", {name: (tabular / name).read_text() for name in ("model.py", "train.py")},
               contract("create_model", [[32, 16]]))
    yield Case("late_batch", {
        "model.py": """import torch
class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(12, 4)

    def forward(self, values):
        return self.projection(values)
""" + "# Application metrics and plotting are described in a separate notebook.\n" * 97 +
        """
def recorded_inference():
    data = torch.ones((7, 12))
    return invoke(Projection, data)

def invoke(builder, batch):
    return builder()(batch)
""",
    }, contract("Projection", [[7, 12]]))
    yield Case("constructor_binding", {
        "model.py": """import torch

class Projection(torch.nn.Module):
    def __init__(self, features, /, *, outputs):
        super().__init__()
        self.projection = torch.nn.Linear(features, outputs)

    def forward(self, values):
        return self.projection(values)
""",
        "runner.py": """from model import Projection
import torch

def deployed_demo():
    parameters = (11,)
    predictor = Projection(*parameters, outputs=4)
    return predictor(torch.zeros((3, 11)))
""",
    }, contract("Projection", [[3, 11]], args=[11], kwargs={"outputs": 4}))
    yield Case("mixed_types", {
        "model.py": """import torch

class TokenFilter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(32, 8)

    def forward(self, ids, active):
        return self.table(ids).masked_fill(~active.unsqueeze(-1), 0.0)
""",
        "serve.py": """from model import TokenFilter
import torch

def recorded_inference():
    ids = torch.randint(0, 32, (2, 7), dtype=torch.int64)
    active = torch.ones((2, 7), dtype=torch.bool)
    return TokenFilter()(ids, active)
""",
    }, contract("TokenFilter", [[2, 7], [2, 7]], dtypes=["i64", "bool"], ranges=[[0, 32], [0, 1]]))
    yield Case("registry_factory", {
        "model.py": """import torch

SERVING_LAYERS = {"projection": torch.nn.Linear}

def build_model():
    return SERVING_LAYERS["projection"](5, 3)
""",
    }, contract("build_model", [[4, 5]]), input_shapes=[[4, 5]])
    yield Case("missing_shape", {
        "model.py": """import torch
class Identity(torch.nn.Module):
    def forward(self, values):
        return values.relu()
""",
    }, None)
    yield Case("ambiguous_deployment", {
        "model.py": """import torch
class Small(torch.nn.Module):
    def forward(self, values):
        return values.relu()
class Wide(torch.nn.Module):
    def forward(self, values):
        return values.square()

def profiles():
    return Small()(torch.ones(2, 7)), Wide()(torch.ones(3, 11))
""",
    }, None)


def evaluate(root, case, method, assistant):
    metrics = {}
    outcome = {}
    provider = discovery_assistant.assist

    def observed(*args, **kwargs):
        try:
            response = provider(*args, **kwargs, baseline=method == "single_pass")
        except discovery_assistant.AssistError as error:
            metrics.update(error.metrics)
            outcome["code"] = error.code
            raise
        metrics.update(response["assistance"])
        return response

    started = time.perf_counter()
    try:
        with patch.object(discovery_assistant, "assist", observed):
            config, _ = frontend._load_config(root, input_shapes=case.input_shapes,
                                              discovery_assistant=None if method == "static" else assistant)
    except frontend.ModelError as error:
        reason = outcome.get("code", "discovery_incomplete")
        status = "correct_abstention" if case.expected is None and reason in ("discovery_incomplete", "abstained") else reason
        return {"case": case.name, "method": method, "status": status, "error": str(error),
                "discovery_ms": (time.perf_counter() - started) * 1000, "assistance": metrics}

    discovered = (time.perf_counter() - started) * 1000
    actual = {field: config[field] for field in FIELDS}
    started = time.perf_counter()
    try:
        with _cpu_capture():
            model = _model(root, config)
            plan = optimize_plan(capture_model(model, _examples(config)))
            prepare(plan)
    except (RuntimeError, ValueError, ImportError, TypeError, IndexError) as error:
        return {"case": case.name, "method": method, "status": "capture_failure", "error": str(error),
                "actual": actual, "discovery_ms": discovered, "assistance": metrics}
    return {"case": case.name, "method": method,
            "status": "exact_and_captured" if actual == case.expected else "incorrect_contract",
            "actual": actual, "discovery_ms": discovered, "capture_ms": (time.perf_counter() - started) * 1000,
            "assistance": metrics}


def main():
    fixtures = {case.name: case for case in cases()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assistant", choices=discovery_assistant.ASSISTANTS, default="ollama")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--case", action="append", choices=fixtures, help="measure only the selected cases")
    args = parser.parse_args()
    methods = ("static",) if args.static_only else ("static", "single_pass", "harness")
    model_var = "OPENASSEMBLER_OLLAMA_MODEL" if args.assistant == "ollama" else "OPENASSEMBLER_NEMOTRON_MODEL"
    default = discovery_assistant.DEFAULT_OLLAMA_MODEL if args.assistant == "ollama" else discovery_assistant.DEFAULT_MODEL
    report = {"provider": args.assistant, "model": os.getenv(model_var, default),
              "machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
              "scope": "Controlled fixtures and the tabular example with its TOML omitted. CPU capture and native planning.",
              "results": []}
    with tempfile.TemporaryDirectory(prefix="oa-discovery-eval-") as directory:
        for name in args.case or fixtures:
            case = fixtures[name]
            root = Path(directory) / case.name
            root.mkdir()
            for path, source in case.sources.items():
                (root / path).write_text(source)
            for method in methods:
                row = evaluate(root, case, method, args.assistant)
                row["expected"] = case.expected
                if case.input_shapes:
                    row["shape_hint"] = case.input_shapes
                report["results"].append(row)
                print(f"{case.name:22} {method:12} {row['status']:24} {row['discovery_ms'] / 1000:.3f}s",
                      flush=True)
                report["outcomes"] = {name: Counter(x["status"] for x in report["results"] if x["method"] == name)
                                      for name in methods}
                args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
