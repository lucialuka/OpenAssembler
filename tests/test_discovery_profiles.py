"""Compiler-owned inference input bindings and bounded tie-breaking."""
import json
from pathlib import Path

import pytest

from openassembler.modelfront import discovery_harness as harness
from openassembler.modelfront.discovery import discover_model
from openassembler.modelfront.discovery_context import build_repo_context
from openassembler.modelfront.discovery_policy import LocalDiscoveryPolicy


MODULE = """import torch

class Projection(torch.nn.Module):
    def __init__(self, scale=1):
        super().__init__()
        self.scale = scale

    def forward(self, matrix, ids, step, optional=None):
        return {"a": matrix * self.scale, "b": matrix + step}
"""
TRANSFORM = """import torch
import torch.nn.functional as F

def pair(x):
    a, b = F.normalize(x, dim=-1).unbind(-1)
    u = torch.stack([a - b, a * b], dim=-1)
    return torch.stack([u, u], dim=-2)
"""
DRIVER = """import torch
from net import Projection
from formatting import pair

@torch.inference_mode()
def compute(module: Projection, length: int, repeats: int = 3):
    ids = torch.arange(length).unsqueeze(0)
    mat = pair(torch.randn(1, length, 2))
    opt = None
    steps = torch.linspace(0., 1., repeats)
    for i in range(repeats-1):
        step = steps[i:i+1]
        out = module(mat, ids, step, optional=opt)
        opt = out["a"]

def run():
    net = Projection(3).to(device).eval()
    for j, n in enumerate([7, 9]):
        result = compute(net, length=n)

raise RuntimeError("discovery executed the driver")
"""


def write_example(root, driver=DRIVER, transform=TRANSFORM):
    for name, text in (("net", MODULE), ("formatting", transform), ("driver", driver)):
        (root / f"{name}.py").write_text(text)
    return build_repo_context(root, None, None, max_files=0)


def test_local_profile_tracks_first_iteration_with_actual_constructor(tmp_path):
    context = write_example(tmp_path)
    signals = context["symbols"]["training_signals"]
    profiles = signals["inference_profiles"]
    assert len(profiles) == 1 and profiles[0]["factory_args"] == [3]
    signals["losses"] = [{"name": "cross_entropy"}]
    signals["has_backward_call"] = True
    rank = LocalDiscoveryPolicy().rank(context, None)
    assert not rank["abstained"]
    model = rank["candidates"][0]["model"]
    assert model["input_shapes"] == [[1, 7, 2, 2], [1, 7], [1]]
    assert model["input_dtypes"] == ["f32", "i64", "f32"]
    assert model["input_ranges"][1] == [0, 7]
    assert model["mode"] == "inference" and model["factory_args"] == [3]
    assert not {"output_key", "optimizer", "loss"}.intersection(model)
    hinted = LocalDiscoveryPolicy().rank(context, None, input_shapes=[[3], [4], [5]])
    assert hinted["candidates"][0]["model"]["input_shapes"] == [[3], [4], [5]]


@pytest.mark.parametrize("before,after", [
    ("Projection(3)", "Projection(runtime_value)"),
    ("    for j, n", "    net = unknown_model()\n    for j, n"),
    ("        result = compute", "        n = get_size()\n        result = compute"),
    ("[7, 9]", "values()"),
    ("[7, 9]", "[]"),
    ("[7, 9]", "[True]"),
    ("repeats-1", "0"),
    ("repeats-1", "runtime"),
    ("repeats-1", "0, 2, 0"),
    ("length=n", "length=get_size()"),
    ("length=n", "length=2**29"),
    ("optional=opt", "optional=mat"),
    ("opt = None", "opt = read_value()"),
    ("@torch.inference_mode()", "@unknown()"),
    ("module: Projection", "module: Other"),
    ("ids = torch.arange(length)", "ids = torch.arange(length, dtype=torch.int32)"),
    ("pair(torch.randn(1, length, 2))", "pair(torch.randn(1, length, 3))"),
    ("torch.randn(1, length, 2)", "torch.randn(1, length, 2, dtype=torch.float64)"),
    ("steps[i:i+1]", "steps[i:i+runtime]"),
    ("out = module", "if something: return 1\n        out = module"),
    ("out = module", "module = fake\n        out = module"),
])
def test_dynamic_malformed_or_incomplete_profile_stops(tmp_path, before, after):
    assert before in DRIVER
    context = write_example(tmp_path, DRIVER.replace(before, after))
    assert not context["symbols"]["training_signals"]["inference_profiles"]


def test_conflicting_profiles_offer_bindings_without_sending_code(tmp_path):
    pytest.importorskip("torch")
    driver = DRIVER.replace("        result = compute(net, length=n)",
                            "        result = compute(net, length=n)\n    compute(net, length=4)")
    context = write_example(tmp_path, driver)
    assert LocalDiscoveryPolicy().rank(context, None)["abstained"]
    requests = []

    def choose(messages, model):
        requests.append(messages)
        task = json.loads(messages[1]["content"])
        assert [c["shapes"][0] for c in task["choices"]] == [[1, 7, 2, 2], [1, 4, 2, 2]]
        assert "discovery executed" not in str(messages)
        return {"ranked_ids": [1]}

    result = harness.discover_with_harness(tmp_path, None, discover_model(tmp_path),
                                          provider="hybrid", call_fn=choose, use_cache=False)
    assert len(requests) == 1
    assert result["model"]["input_shapes"][0] == [1, 4, 2, 2]
    assert result["assistance"]["gates"]["fx_preflight"] == "ok"


def test_unchanged_full_inference_profile_validates_without_http():
    pytest.importorskip("torch")
    root = next((Path(__file__).resolve().parents[1] / "testcases").glob("08_*"))
    result = harness.discover_with_harness(
        root, None, discover_model(root), provider="hybrid",
        call_fn=lambda *args: pytest.fail("unique static profile reached provider"), use_cache=False)
    cfg = result["model"]
    assert cfg["factory"] == "SE3ProteinDiffusionNet"
    assert cfg["mode"] == "inference" and not cfg.get("output_key")
    assert cfg["input_shapes"] == [[1, 96, 3, 3], [1, 96, 3], [1, 96], [1], [1, 96]]
    assert cfg["input_dtypes"] == ["f32", "f32", "i64", "f32", "f32"]
    assert cfg["input_ranges"][2] == [0, 96]
    assert result["assistance"]["input_profile"]["file"] == "infer.py"
    assert result["assistance"]["provider_rounds"] == 0
    assert result["assistance"]["gates"]["fx_preflight"] == "ok"


def test_unchanged_alternate_method_profile_uses_inference_constructor():
    root = next((Path(__file__).resolve().parents[1] / "testcases").glob("09_*"))
    base = discover_model(root)
    assert base["scaffolding"]["forward_interface"]["alternate_methods"] == ["forward_flow"]
    context = build_repo_context(root, None, base, max_files=0)
    rank = LocalDiscoveryPolicy().rank(context, base)
    assert not rank["abstained"]
    contract = rank["candidates"][0]["model"]
    assert contract["forward_method"] == "forward_flow"
    assert contract["input_shapes"] == [[2, 512, 1536], [2, 150, 256], [2], [2]]
    assert contract["input_dtypes"] == ["f32", "f32", "f32", "i64"]
    assert contract["input_ranges"][-1] == [7, 257]
    assert contract["factory_args"][0]["model"]["n_layers"] == 12
    assert contract["mode"] == "inference"


def test_unchanged_synthetic_dataset_profile_passes_cpu_fx_without_http():
    pytest.importorskip("torch")
    root = next((Path(__file__).resolve().parents[1] / "testcases").glob("10_*"))
    deterministic = discover_model(root)
    assert deterministic["ready"] and deterministic["input_profile"]["dataset_profile"]
    result = harness.discover_with_harness(
        root, None, deterministic, provider="hybrid",
        call_fn=lambda *args: pytest.fail("a fixed dataset profile reached the provider"), use_cache=False)
    cfg = result["model"]
    for field in ("entrypoint", "factory", "forward_method", "factory_args", "input_shapes",
                  "input_dtypes", "input_ranges", "allow_inplace"):
        assert deterministic["model"][field] == cfg[field]
    assert cfg["factory"] == "HybridFNOMeshNet3D"
    assert cfg["forward_method"] == "step_once" and cfg["mode"] == "inference"
    assert cfg["input_shapes"] == [[1, 5, 32, 32, 32], [1, 1], [1, 256, 3], [1, 2, 2048]]
    assert cfg["input_dtypes"] == ["f32", "f32", "f32", "i64"]
    assert cfg["input_ranges"][-1] == [0, 256]
    assert cfg["allow_inplace"]
    assert result["assistance"]["input_profile"]["dataset_profile"]
    assert result["assistance"]["provider_rounds"] == 0
    assert result["assistance"]["gates"]["fx_preflight"] == "ok"


@pytest.mark.parametrize("extra", [
    "",
    "    sample['x'] = other_data()\n",
    "    alias = sample\n    alias['x'] = other_data()\n",
    "    sample.update(other_data())\n",
    "    change(sample)\n",
    "    if condition(): sample = other_data()\n",
])
def test_fixed_dataset_profile_requires_unchanged_metadata(tmp_path, extra):
    (tmp_path / "dataset.py").write_text(
        "import torch\nfrom torch.utils.data import Dataset\n"
        "class ExampleDataset(Dataset):\n"
        "    def __init__(self, width): self.width = width\n"
        "    def __getitem__(self, idx): return {'x': torch.zeros(self.width)}\n"
        "raise RuntimeError('dataset import should never run')\n"
    )
    (tmp_path / "net.py").write_text(
        "import torch\nclass Net(torch.nn.Module):\n"
        "    def update_step(self, x: torch.Tensor): return x * 2\n"
        "    def forward(self, x): return self.update_step(x)\n"
    )
    (tmp_path / "run.py").write_text(
        "import torch\nfrom net import Net\nfrom dataset import ExampleDataset\n"
        "@torch.inference_mode()\n"
        "def predict(model: Net, x: torch.Tensor): return model.update_step(x)\n"
        "def run():\n"
        "    model = Net()\n    ds = ExampleDataset(4)\n    sample = ds[0]\n" + extra +
        "    return predict(model=model, x=sample['x'].unsqueeze(0))\n"
    )
    context = build_repo_context(tmp_path, None, None, max_files=0)
    profiles = context["symbols"]["training_signals"]["inference_profiles"]
    if extra:
        assert profiles == []
    else:
        assert len(profiles) == 1
        assert profiles[0]["inputs"] == [{"shape": [1, 4], "dtype": "f32", "range": [0, 1]}]
        assert profiles[0]["forward_method"] == "update_step"


@pytest.mark.parametrize("change", ["", "    width = dynamic_value()\n",
                                    "    if dynamic_flag: width = 5\n"])
def test_static_profile_projects_only_proven_constructor_dimensions(tmp_path, change):
    (tmp_path / "net.py").write_text(
        "import torch\nclass Net(torch.nn.Module):\n"
        " def __init__(self, size):\n"
        "    width = size * 2\n" + change + "    self.width = width\n"
        " def forward_data(self, x): return x\n")
    (tmp_path / "driver.py").write_text(
        "import torch\nfrom net import Net\n"
        "@torch.inference_mode()\ndef demo(net: Net):\n"
        "    x = torch.randn(2, net.width)\n"
        "    def step(values):\n        return net.forward_data(values)\n"
        "    for i in range(2):\n        y = step(x)\n"
        "net = Net(7)\ndemo(net)\n")
    profiles = build_repo_context(tmp_path, None, None, max_files=0)["symbols"]["training_signals"]["inference_profiles"]
    if change:
        assert not profiles
    else:
        assert len(profiles) == 1
        assert profiles[0]["inputs"][0]["shape"] == [2, 14]
        assert profiles[0]["forward_method"] == "forward_data"
