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
