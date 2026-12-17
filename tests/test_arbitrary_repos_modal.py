"""End-to-end NVIDIA A100 (sm80) verification on unmodified arbitrary ML repos."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from openassembler.cli import main

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "compiler_exp" / "repo_adaptation" / "corpus"

A100_BACKEND = os.environ.get("OPENASSEMBLER_TEST_A100_BACKEND")
if A100_BACKEND is None and os.environ.get("OPENASSEMBLER_RUN_MODAL") == "1":
    A100_BACKEND = "modal"

pytestmark = [
    pytest.mark.a100,
    pytest.mark.skipif(not A100_BACKEND, reason="set OPENASSEMBLER_TEST_A100_BACKEND to the A100 backend"),
]
if A100_BACKEND in (None, "modal"):
    pytestmark.append(pytest.mark.modal)

CORPUS_REPOS = [
    "nanogpt_tiny",
    "resnet_tiny",
    "mha_gqa_transformer",
    "hf_style_model",
    "custom_ext_repo",
]


def _assert_zero_toml_a100_roundtrip(repo_dir: Path, out_dir: Path) -> None:
    assert not (repo_dir / "openassembler.toml").exists()
    assert main(["compile", str(repo_dir), "--out-dir", str(out_dir), "--backend", A100_BACKEND, "--verify"]) == 0
    assert not (repo_dir / "openassembler.toml").exists()
    assert (out_dir / "inferred-openassembler.toml").is_file()

    build_report = json.loads((out_dir / "model-build-report.json").read_text())
    assert build_report["passed"] is True
    assert build_report["verified"] is True
    assert build_report.get("backend") == "openassembler"
    assert build_report.get("vendor_compute_launches", 0) == 0
    assert build_report.get("gpu_codegen_during_replay", 0) == 0
    for audit in build_report.get("profiler_native_audits", []):
        assert audit.get("passed") is True

    assert main(["run", str(repo_dir), "--out-dir", str(out_dir), "--backend", A100_BACKEND, "--verify-application"]) == 0
    run_report = json.loads((out_dir / "model-run.json").read_text())
    assert run_report["passed"] is True
    assert run_report["verified"] is True
    assert run_report.get("vendor_compute_launches", 0) == 0
    assert run_report.get("gpu_codegen_during_replay", 0) == 0


@pytest.mark.parametrize("repo_name", CORPUS_REPOS)
def test_corpus_repo_zero_toml_a100(tmp_path, repo_name):
    src = CORPUS_DIR / repo_name
    repo_copy = tmp_path / repo_name
    shutil.copytree(src, repo_copy)
    (repo_copy / "openassembler.toml").unlink(missing_ok=True)
    out = tmp_path / f"{repo_name}_out"
    _assert_zero_toml_a100_roundtrip(repo_copy, out)


def test_zero_toml_token_router_argmax_on_a100(tmp_path):
    repo = tmp_path / "token_router"
    repo.mkdir()
    (repo / "model.py").write_text(
        """import torch

class TokenRouter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = torch.nn.Embedding(8193, 16)

    def forward(self, logits, forbidden):
        ids = logits.masked_fill(forbidden, -float("inf")).argmax(-1)
        return {"ids": ids, "embeddings": self.embeddings(ids), "min_ids": logits.argmin(dim=0)}

example_inputs = (torch.randn(3, 8193), torch.zeros(3, 8193, dtype=torch.bool))
"""
    )
    out = tmp_path / "output"
    _assert_zero_toml_a100_roundtrip(repo, out)
    plan = json.loads((out / "plan.json").read_text())
    assert {step["kernel"] for step in plan["steps"]} >= {"argmax_partials", "arg_extreme_finish", "embedding", "argmin"}
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert len(report["checks"]) == report["iterations"] * 3


def test_zero_toml_grouped_decode_appends_cache_on_a100(tmp_path):
    repo = tmp_path / "cached_decode"
    repo.mkdir()
    (repo / "model.py").write_text(
        """import torch
from torch.nn.functional import scaled_dot_product_attention

class CachedDecoder(torch.nn.Module):
    def forward(self, query, past_key, past_value, new_key, new_value, mask):
        key = torch.cat((past_key, new_key), dim=-2)
        value = torch.cat((past_value, new_value), dim=-2)
        result = scaled_dot_product_attention(query, key, value, attn_mask=mask, enable_gqa=True)
        return result, key, value

example_inputs = (torch.randn(1, 8, 1, 64), torch.randn(1, 2, 256, 64),
                  torch.randn(1, 2, 256, 32), torch.randn(1, 2, 1, 64),
                  torch.randn(1, 2, 1, 32), torch.ones(1, 1, 1, 257, dtype=torch.bool))
"""
    )
    out = tmp_path / "output"
    _assert_zero_toml_a100_roundtrip(repo, out)
    plan = json.loads((out / "plan.json").read_text())
    ops = [step["kernel"] for step in plan["steps"]]
    assert plan["inference_only"] and "backward" not in plan
    assert "decode_attention_partials" in ops and "decode_attention_merge" in ops
    assert "masked_softmax" not in ops and "bmm" not in ops
    assert plan["buffers"][plan["outputs"][1]]["shape"] == [1, 2, 257, 64]


def test_zero_toml_einsum_training_and_replay_on_a100(tmp_path):
    repo = tmp_path / "coordinate_projection"
    repo.mkdir()
    (repo / "model.py").write_text(
        """import torch

class CoordinateProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transforms = torch.nn.Parameter(torch.randn(2, 5, 3, 3) * 0.2)
        self.channel_control = torch.nn.Parameter(torch.eye(3))

    def forward(self, points):
        mapped = torch.einsum("bnij,bnkj->bnki", self.transforms, points)
        scale = torch.einsum("ii->i", self.channel_control)
        return torch.einsum("...i,i->...i", mapped, scale)

def create_model():
    return CoordinateProjection()

example_inputs = (torch.randn(2, 5, 259, 3) * 0.25,)
"""
    )
    out = tmp_path / "compiled"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--discovery-assistant", "local", "--train", "--verify"]) == 0
    assert not (repo / "openassembler.toml").exists()
    assert (out / "inferred-openassembler.toml").is_file()
    plan = json.loads((out / "plan.json").read_text())
    assert {"bmm_tiny", "basic_slice", "broadcast_mul"} <= {step["kernel"] for step in plan["steps"]}
    assert {"bmm_dx", "bmm_dw", "basic_slice_backward"} <= {
        step["kernel"] for step in plan["backward"]["steps"]
    }
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert report["passed"] and report["verified"] and report["vendor_compute_launches"] == 0
        checks = [check["name"] for check in report["checks"]]
        assert any("/input_gradient/" in key for key in checks)
        assert any("/gradient/" in key and "channel_control" in key for key in checks)


def test_dataloader_clip_grad_norm_zero_toml_a100(tmp_path):
    repo = tmp_path / "dl_trainer"
    repo.mkdir()
    (repo / "model.py").write_text(
        """import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 16),
            nn.GELU(approximate="tanh"),
            nn.Linear(16, 4),
        )

    def forward(self, x):
        return self.net(x)
"""
    )
    (repo / "train.py").write_text(
        """import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from model import MLP

def train_step(model, x, y, optimizer, criterion):
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return loss

def main():
    ds = TensorDataset(torch.randn(16, 8), torch.randint(0, 4, (16,), dtype=torch.long))
    loader = DataLoader(ds, batch_size=4)
    model = MLP()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    for step, (x, y) in enumerate(loader):
        train_step(model, x, y, opt, crit)
        sched.step()
"""
    )
    _assert_zero_toml_a100_roundtrip(repo, tmp_path / "dl_out")


@pytest.mark.parametrize("training", [False, True])
def test_zero_toml_model_uses_example_batches_on_a100(tmp_path, training):
    import zipfile

    np = pytest.importorskip("numpy")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "model.py").write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.project = torch.nn.Linear(4, 3)\n"
        "    def forward(self, x, mask):\n"
        "        return self.project(x.masked_fill(mask, 0.))\n"
    )
    paths = []
    for i in (0, 1):
        x = np.arange(8, dtype=np.float32).reshape(2, 4) * 0.125 + i
        extra = {"target": np.array([1, 0] if i == 0 else [2, 1], dtype=np.int64)} if training else {}
        path = repo / f"batch{i}.npz"
        np.savez(path, input_0=x, input_1=x > 0.5, **extra)
        paths.extend(["--example-batch", str(path)])
    out = tmp_path / "output"
    command = [str(repo), "--out-dir", str(out), "--backend", A100_BACKEND]
    mode = ["--train", "--loss", "cross_entropy"] if training else ["--infer"]
    assert main(["cnr", *command, *mode, "--verify", *paths]) == 0
    assert not (repo / "openassembler.toml").exists()
    with zipfile.ZipFile(out / "model-source.zip") as source:
        assert source.namelist() == ["model.py"]
    for name in ("model-build-report", "model-run"):
        record = json.loads((out / f"{name}.json").read_text())
        assert record["passed"] and record["verified"]
        assert record["example_batch_count"] == 2
        assert record["example_targets"] is training
        assert record["input_source"] == "example_batches"
        assert record["vendor_compute_launches"] == 0
    assert main(["run", *command, "--verify-application", *paths]) == 0
    assert main(["run", *command, "--verify-application"]) == 0
    synthetic = json.loads((out / "model-run.json").read_text())
    assert synthetic["input_source"] == "synthetic"


def test_zero_toml_transposed_convolution_training_on_a100(tmp_path):
    repo = tmp_path / "upsample"
    repo.mkdir()
    (repo / "model.py").write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.up = torch.nn.ConvTranspose2d(4, 6, 3, stride=2, padding=1, groups=2)\n"
        "        self.kernel = torch.nn.Parameter(torch.randn(6, 2, 3) * .25)\n"
        "    def forward(self, x):\n"
        "        y = self.up(x, output_size=(2, 6, 10, 8)).flatten(2)\n"
        "        return torch.nn.functional.conv_transpose1d(y, self.kernel, padding=1,\n"
        "                                                    output_padding=2, groups=2, dilation=3)\n"
        "example_inputs = (torch.randn(2, 4, 5, 4),)\n"
    )
    out = tmp_path / "output"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND, "--train", "--verify"]) == 0
    assert not (repo / "openassembler.toml").exists()
    for name in ("model-build-report", "model-run"):
        record = json.loads((out / f"{name}.json").read_text())
        assert record["passed"] and record["verified"] and record["vendor_compute_launches"] == 0
        checks = [check["name"] for check in record["checks"]]
        assert any("/input_gradient/" in check for check in checks)
        assert any("/gradient/" in check and "up.weight" in check for check in checks)


def test_zero_toml_batch_norm_updates_running_state_on_a100(tmp_path):
    repo = tmp_path / "batch_norm"
    repo.mkdir()
    (repo / "model.py").write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.norm = torch.nn.BatchNorm2d(4, momentum=None)\n"
        "        self.fixed = torch.nn.BatchNorm2d(4, momentum=0.25)\n"
        "        self.register_buffer('mean', torch.zeros(4))\n"
        "        self.register_buffer('var', torch.ones(4))\n"
        "    def forward(self, x):\n"
        "        x = self.norm(x + 0.5)\n"
        "        x = self.norm(self.fixed(x) + x)\n"
        "        return torch.nn.functional.batch_norm(x - 0.25, self.mean, self.var,\n"
        "                                              training=True, momentum=0.4)\n"
        "example_inputs = (torch.randn(2, 4, 9, 7),)\n"
    )
    out = tmp_path / "output"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--train", "--verify"]) == 0
    assert not (repo / "openassembler.toml").exists()
    plan = json.loads((out / "plan.json").read_text())
    assert len(plan["state_updates"]) == 8
    for name in ("model-build-report", "model-run"):
        record = json.loads((out / f"{name}.json").read_text())
        assert record["passed"] and record["verified"] and record["vendor_compute_launches"] == 0
        checked = {entry["name"].split("/parameter/")[-1] for entry in record["checks"]
                   if "/parameter/" in entry["name"] and entry["passed"]}
        assert set(plan["state_updates"]) <= checked


def test_zero_toml_bf16_matrix_training_and_replay_on_a100(tmp_path):
    np = pytest.importorskip("numpy")
    repo = tmp_path / "bf16_attention"
    repo.mkdir()
    (repo / "model.py").write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.project = torch.nn.Linear(65, 71, bias=False)\n"
        "        with torch.no_grad():\n"
        "            w = torch.arange(71 * 65).reshape(71, 65) % 11 - 5\n"
        "            self.project.weight.copy_(w / 128)\n"
        "    def forward(self, x, rhs):\n"
        "        return self.project(x) @ rhs\n"
    )
    # Exercise the odd, padded shapes at the normal verification tolerance.
    # These binary-fraction batches keep the initial dot products exact.
    def values(shape, shift):
        return ((np.arange(np.prod(shape)).reshape(shape) + shift) % 13 - 6).astype(np.float32) / 64

    batches = []
    for i in range(3):
        path = repo / f"batch{i}.npz"
        np.savez(path, input_0=values((35, 67, 65), i), input_1=values((35, 71, 69), 2 * i),
                 target=values((35, 67, 69), 3 * i))
        batches.extend(["--example-batch", str(path)])
    out = tmp_path / "output"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--model-math", "bf16_rne_f32_accum", "--train", "--verify", *batches]) == 0
    assert not (repo / "openassembler.toml").exists()
    plan = json.loads((out / "plan.json").read_text())
    assert plan["contract"]["matrix_operand_dtype"] == "bf16"
    ledger = json.loads((out / "native-ledger.json").read_text())
    assert {stage["op"] for stage in ledger["tensor_kernels"].values()} >= {"linear", "bmm", "bmm_dx", "bmm_dw"}
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert report["passed"] and report["verified"] and report["vendor_compute_launches"] == 0
        checks = [check["name"] for check in report["checks"]]
        assert any("/gradient/inputs/" in check for check in checks)
        assert any("/gradient/parameters/" in check and "project.weight" in check for check in checks)


@pytest.mark.parametrize("middle_axis", [False, True], ids=["last_axis", "middle_axis"])
def test_zero_toml_gather_training_and_replay_on_a100(tmp_path, middle_axis):
    np = pytest.importorskip("numpy")
    repo = tmp_path / "selected_scores"
    repo.mkdir()
    features = (13, 33, 12) if middle_axis else (41, 12)
    selected = (13, 17, 35) if middle_axis else (41, 37)
    projected, axis = (35, 1) if middle_axis else (257, -1)
    index_bound = features[1] if middle_axis else projected
    index_stride = 4 if middle_axis else 41
    (repo / "model.py").write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        f"        self.project = torch.nn.Linear(12, {projected})\n"
        "    def forward(self, features, index):\n"
        f"        return self.project(features).gather({axis}, index)\n"
    )
    paths = []
    for shift in range(3):
        data = ((np.arange(np.prod(features)).reshape(features) % 15) - 7).astype(np.float32) / 64
        index = ((np.arange(np.prod(selected)).reshape(selected) % 7) * index_stride + shift).astype(np.int64)
        target = ((index % 13) - 6).astype(np.float32) / 32
        path = repo / f"batch{shift}.npz"
        np.savez(path, input_0=data, input_1=index, target=target)
        paths.extend(["--example-batch", str(path)])
    out = tmp_path / "compiled"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--train", "--verify", *paths]) == 0
    assert not (repo / "openassembler.toml").exists()
    plan = json.loads((out / "plan.json").read_text())
    assert plan["index_domains"] == [{"name": "index", "lower": 0, "upper": index_bound}]
    assert any(step["kernel"] == "gather" for step in plan["steps"])
    backward, = (step for step in plan["backward"]["steps"] if step["kernel"] == "gather_backward")
    if middle_axis:
        assert backward["attrs"]["shared_columns"] == 8
        assert backward["attrs"]["column_unroll"] == 4
    else:
        assert backward["attrs"]["shared_fiber"] is True
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert report["passed"] and report["verified"] and report["vendor_compute_launches"] == 0
        checks = [check["name"] for check in report["checks"]]
        assert any("/input_gradient/features" in check for check in checks)
        assert any("/gradient/parameter:project.weight" in check for check in checks)

    if A100_BACKEND == "local":
        import torch
        from openassembler.modelfront.runtime import Runtime

        # Change the indices without changing their address after a valid replay.
        # The cached launch graph must still check the new values and recover.
        feature_tensor = torch.from_numpy(data).cuda()
        ids = torch.from_numpy(index).cuda()
        invalid_cell = (0,) * ids.ndim
        output = plan["loss_output"]
        with Runtime.load(out) as runtime:
            valid = runtime.forward((feature_tensor, ids))[output].clone()
            runtime.synchronize()
            ids[invalid_cell] = 1 << 32
            invalid = runtime.forward((feature_tensor, ids))[output]
            with pytest.raises(ValueError, match="gather index"):
                runtime.synchronize()
            assert torch.isnan(invalid[invalid_cell])
            torch.testing.assert_close(invalid[1:], valid[1:], rtol=0, atol=0)
            ids[invalid_cell] = index[invalid_cell].item()
            recovered = runtime.forward((feature_tensor, ids))[output]
            runtime.synchronize()
            torch.testing.assert_close(recovered, valid, rtol=0, atol=0)


def test_zero_toml_tensor_indexing_trains_and_replays_on_a100(tmp_path):
    np = pytest.importorskip("numpy")
    repo = tmp_path / "index_select"
    repo.mkdir()
    model_source = (
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.project = torch.nn.Linear(5, 17)\n"
        "    def forward(self, features, positions):\n"
        "        selected = features[..., positions, :]\n"
        "        return self.project(selected.index_select(-1, torch.tensor([2, 4, 2, 1, 0])))\n"
        "example_inputs = (torch.randn(5, 257, 9), torch.randint(-257, 257, (73,)))\n"
    )
    (repo / "model.py").write_text(model_source)
    paths = []
    for step in range(3):
        rng = np.random.default_rng(step)
        data = rng.normal(0, 0.15, (5, 257, 9)).astype(np.float32)
        ids = (np.arange(73, dtype=np.int64) % 19 + step) * 11
        ids[::3] -= 257
        ids[0] = -257
        target = rng.normal(0, 0.1, (5, 73, 17)).astype(np.float32)
        path = repo / f"batch{step}.npz"
        np.savez(path, input_0=data, input_1=ids, target=target)
        paths.extend(["--example-batch", str(path)])
    out = tmp_path / "compiled"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--train", "--verify", *paths]) == 0
    assert not (repo / "openassembler.toml").exists()
    assert (repo / "model.py").read_text() == model_source
    plan = json.loads((out / "plan.json").read_text())
    assert plan["index_domains"] == [{"name": "positions", "lower": -257, "upper": 257}]
    assert [step["kernel"] for step in plan["steps"]].count("index_select") == 2
    assert {"index_select_mask", "index_select_backward"} <= {step["kernel"] for step in plan["backward"]["steps"]}
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert report["passed"] and report["verified"] and report["vendor_compute_launches"] == 0
        assert any("/input_gradient/features" in check["name"] for check in report["checks"])
        assert any("/gradient/parameter:project.weight" in check["name"] for check in report["checks"])

    assert main(["run", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND, "--verify-application"]) == 0

    if A100_BACKEND == "local":
        import torch
        from openassembler.modelfront.runtime import Runtime

        features, positions = torch.from_numpy(data).cuda(), torch.from_numpy(ids).cuda()
        result = plan["loss_output"]
        with Runtime.load(out) as runtime:
            valid = runtime.forward((features, positions))[result].clone()
            runtime.synchronize()
            runtime.forward((features, positions))  # Warm the same-address replay path.
            runtime.synchronize()
            positions[0] = 1 << 32
            invalid = runtime.forward((features, positions))[result]
            with pytest.raises(ValueError, match="index_select index"):
                runtime.synchronize()
            assert torch.isnan(invalid[:, 0]).all()
            torch.testing.assert_close(invalid[:, 1:], valid[:, 1:], rtol=0, atol=0)
            positions[0] = int(ids[0])
            recovered = runtime.forward((features, positions))[result]
            runtime.synchronize()
            torch.testing.assert_close(recovered, valid, rtol=0, atol=0)


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_zero_toml_selected_projection_on_a100(tmp_path, training):
    np = pytest.importorskip("numpy")
    width = 8193 if training else 1024
    tokens = 32 if training else 9
    repo = tmp_path / "shortlist"
    repo.mkdir()
    (repo / "model.py").write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        f"        self.project = torch.nn.Linear(128, {width})\n"
        "    def forward(self, features, index):\n"
        "        return self.project(features).gather(-1, index)\n"
    )
    examples = []
    for step in range(3):
        x = ((np.arange(4 * tokens * 128).reshape(4, tokens, 128) + step) % 17 - 8).astype(np.float32) / 64
        index = ((np.arange(4 * tokens * 7).reshape(4, tokens, 7) % 4) * (width // 5) + step).astype(np.int64)
        extra = {"target": ((index % 9) - 4).astype(np.float32) / 16} if training else {}
        path = repo / f"batch{step}.npz"
        np.savez(path, input_0=x, input_1=index, **extra)
        examples.extend(["--example-batch", str(path)])
    out = tmp_path / "compiled"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--train" if training else "--infer", "--verify", *examples]) == 0
    assert not (repo / "openassembler.toml").exists()
    plan = json.loads((out / "plan.json").read_text())
    fused, = (step for step in plan["steps"] if step["kernel"] == "linear_gather")
    assert fused["attrs"]["whole_depth"] is True
    assert all(step["kernel"] != "linear" for step in plan["steps"])
    assert not any(plan["buffers"][step["output"]]["shape"][-1] == width for step in plan["steps"])
    scatter, = (step for step in plan["backward"]["steps"] if step["kernel"] == "gather_backward")
    assert scatter["attrs"].get("wide_fiber", False) is training
    backward_ops = [step["kernel"] for step in plan["backward"]["steps"]]
    if training:
        assert backward_ops.count("nonfinite_tiles") == 2
        assert {"linear_dx_selected", "linear_dw_selected", "nonzero_rows"}.issubset(backward_ops)
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert report["passed"] and report["verified"] and report["vendor_compute_launches"] == 0
        if training:
            checks = [check["name"] for check in report["checks"]]
            assert any("/input_gradient/features" in check for check in checks)
            assert any("/gradient/parameter:project.weight" in check for check in checks)


@pytest.mark.parametrize("packed,training", [(False, True), (True, False), (True, True)],
                         ids=["fused-training", "packed-inference", "packed-training"])
def test_zero_toml_shared_shortlist_on_a100(tmp_path, packed, training):
    np = pytest.importorskip("numpy")
    width, depth, picks = (4096, 770, 129 if training else 128) if packed else (8193, 256, 13)
    repo = tmp_path / "shared_shortlist"
    repo.mkdir()
    (repo / "model.py").write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        f"        self.project = torch.nn.Linear({depth}, {width})\n"
        "    def forward(self, features, index):\n"
        "        return self.project(features)[..., index]\n"
    )
    examples = []
    for step in range(3):
        rng = np.random.default_rng(step)
        data = rng.normal(0, 0.1, (4, 32, depth)).astype(np.float32)
        ids = (np.arange(picks, dtype=np.int64) % 4) * (width // 5) + step
        ids[::2] -= width
        batch = repo / f"batch{step}.npz"
        target = {"target": rng.normal(0, 0.1, (4, 32, picks)).astype(np.float32)} if training else {}
        np.savez(batch, input_0=data, input_1=ids, **target)
        examples.extend(["--example-batch", str(batch)])
    out = tmp_path / "compiled"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--train" if training else "--infer", "--verify", *examples]) == 0
    assert not (repo / "openassembler.toml").exists()
    plan = json.loads((out / "plan.json").read_text())
    assert plan["index_domains"] == [{"name": "index", "lower": -width, "upper": width}]
    forward = [step["kernel"] for step in plan["steps"]]
    if packed:
        assert forward.count("index_select") == 2 and "linear" in forward
    else:
        assert "linear_gather" in forward and "linear" not in forward
    if training:
        backward = {s["kernel"] for s in plan["backward"]["steps"]}
        assert {"linear_dw_expand", "bias_grad_expand"} <= backward
        assert "index_select_backward" not in backward
        assert plan["shortlist_sgd"] == ["parameter:project.bias", "parameter:project.weight"]
        ledger = json.loads((out / "native-ledger.json").read_text())
        training_ops = {record["signature"]["op"] for record in ledger["kernels"].values()}
        assert {"sgd_from_shortlist_weight", "sgd_from_shortlist_bias", "sgd"} <= training_ops
        if packed:
            assert {"shortlist_matrix_seeds", "shortlist_matrix_weights", "linear_dx_checked"} <= backward
            assert plan["mse_partials_for"] == plan["outputs"][0]
            assert {"mse_partials", "mse_finish", "mse_grad"} <= training_ops
            assert "mse" not in training_ops
        else:
            assert "linear_dx_compact" in backward
    assert not any(plan["buffers"][step["output"]]["shape"][-1] == width for step in plan["steps"])
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert report["passed"] and report["verified"] and report["vendor_compute_launches"] == 0
        if training:
            launched = {ledger["kernels"][item["entry"]]["signature"]["op"] for item in report["launch_ledger"]}
            assert {"sgd_from_shortlist_weight", "sgd_from_shortlist_bias"} <= launched
            assert launched.isdisjoint({"linear_dw_expand", "bias_grad_expand", "sgd"})
            for gradient in ("/input_gradient/features", "/gradient/parameter:project.weight", "/gradient/parameter:project.bias"):
                assert any(gradient in check["name"] for check in report["checks"])
    if packed and training and A100_BACKEND == "local":
        import torch
        from openassembler.modelfront.runtime import Runtime

        # The split-step API allows editing even an unselected dense gradient
        # before applying SGD. It must keep using the ordinary optimizer.
        with Runtime.load(out) as runtime:
            features = torch.zeros((4, 32, depth), device="cuda")
            index = torch.zeros(picks, dtype=torch.int64, device="cuda")
            name = plan["outputs"][0]
            outputs = runtime.forward((features, index), require_tape=True)
            gradients = runtime.backward({name: torch.ones_like(outputs[name])})
            parameter = "parameter:project.weight"
            row_before = runtime.weights[parameter][-1].clone()
            gradients["parameters"][parameter][-1].fill_(1)
            runtime.update(0.125)
            runtime.synchronize()
            torch.testing.assert_close(runtime.weights[parameter][-1], row_before - 0.125, atol=0, rtol=0)


def test_zero_toml_additive_and_grouped_attention_training_on_a100(tmp_path):
    np = pytest.importorskip("numpy")
    repo = tmp_path / "attention"
    repo.mkdir()
    (repo / "model.py").write_text(
        "import torch\n"
        "from torch.nn.functional import scaled_dot_product_attention\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.out = torch.nn.Linear(32, 32)\n"
        "    def forward(self, query, key, value, mask):\n"
        "        causal = scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)\n"
        "        additive = scaled_dot_product_attention(query, key, value, attn_mask=mask, enable_gqa=True)\n"
        "        return self.out(causal + additive)\n"
    )
    examples = []
    for i in range(2):
        rng = np.random.default_rng(41 + i)
        shape = (2, 6, 35, 32)
        kv_shape = (2, 2, 67, 32)
        query, key, value, target = (rng.normal(0, 0.1, dims).astype(np.float32)
                                     for dims in (shape, kv_shape, kv_shape, shape))
        mask = rng.normal(0, 0.1, (1, 35, 67)).astype(np.float32)
        mask[:, i] = -np.inf
        path = repo / f"batch{i}.npz"
        np.savez(path, input_0=query, input_1=key, input_2=value, input_3=mask, target=target)
        examples.extend(["--example-batch", str(path)])
    out = tmp_path / "compiled"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--train", "--verify", *examples]) == 0
    assert not (repo / "openassembler.toml").exists()
    plan = json.loads((out / "plan.json").read_text())
    assert {"attention_scores", "attention_values", "broadcast_add"}.issubset(step["kernel"] for step in plan["steps"])
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert report["passed"] and report["verified"] and report["vendor_compute_launches"] == 0
        assert any("/input_gradient/mask" in check["name"] for check in report["checks"])


def test_zero_toml_tf32x3_projection_training_on_a100(tmp_path):
    np = pytest.importorskip("numpy")
    repo = tmp_path / "tf32x3_projection"
    repo.mkdir()
    (repo / "model.py").write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.project = torch.nn.Linear(513, 1025)\n"
        "    def forward(self, x):\n"
        "        return self.project(x)\n"
    )
    examples = []
    for i in range(2):
        rng = np.random.default_rng(7 + i)
        path = repo / f"batch{i}.npz"
        np.savez(path, input_0=rng.normal(0, .1, (512, 513)).astype(np.float32),
                 target=rng.normal(0, .1, (512, 1025)).astype(np.float32))
        examples.extend(["--example-batch", str(path)])
    out = tmp_path / "compiled"
    assert main(["cnr", str(repo), "--out-dir", str(out), "--backend", A100_BACKEND,
                 "--model-math", "tf32x3_f32_accum", "--train", "--verify", *examples]) == 0
    assert not (repo / "openassembler.toml").exists()
    ledger = json.loads((out / "native-ledger.json").read_text())
    assert {stage["op"] for stage in ledger["tensor_kernels"].values()} == {"pack_tf32_pair", "linear", "crop_bias"}
    for name in ("model-build-report", "model-run"):
        report = json.loads((out / f"{name}.json").read_text())
        assert report["passed"] and report["verified"] and report["vendor_compute_launches"] == 0
        assert any("/gradient/parameter:project.weight" in check["name"] for check in report["checks"])
