"""Zero-TOML, partial-TOML, and CLI-override contracts for arbitrary ML repositories."""
from __future__ import annotations

import json
import math
import tomllib

import pytest

from openassembler.cli import main
from openassembler.modelfront import frontend as mf_frontend
from openassembler.modelfront.discovery import config_text, discover_model
from openassembler.modelfront.frontend import ModelError, load_config


def write(root, name: str, text: str):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


BASIC_NET = """import torch
import torch.nn as nn

class Net(nn.Module):
    def __init__(self, width=8, out_dim=4):
        super().__init__()
        self.fc = nn.Linear(width, out_dim)

    def forward(self, x):
        return self.fc(x)
"""


def test_zero_toml_dataloader_tensordataset_and_clip_grad_norm(tmp_path, capsys):
    write(tmp_path, "model.py", BASIC_NET)
    write(
        tmp_path,
        "train.py",
        """import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from model import Net

def train_step(model, x, y, optimizer, criterion):
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
    optimizer.step()
    return loss

def main():
    ds = TensorDataset(torch.randn(32, 8), torch.randint(0, 4, (32,), dtype=torch.long))
    loader = DataLoader(ds, batch_size=8, shuffle=True)
    model = Net(width=8, out_dim=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.05)
    for step, (x, y) in enumerate(loader):
        train_step(model, x, y, optimizer, criterion)
        scheduler.step()
""",
    )
    assert not (tmp_path / "openassembler.toml").exists()
    cfg = load_config(tmp_path)
    assert (cfg["entrypoint"], cfg["factory"]) == ("model.py", "Net")
    assert cfg["mode"] == "training"
    assert cfg["input_shapes"] == [[8, 8]]
    assert cfg["loss"] == "cross_entropy"
    assert cfg["ignore_index"] == -1
    assert cfg["label_smoothing"] == pytest.approx(0.05)
    assert cfg["optimizer_policy"]["name"] == "adamw"
    assert cfg["learning_rate"] == pytest.approx(2e-3)
    assert cfg["lr_schedule"]["name"] == "cosine"
    assert cfg["lr_schedule"]["total_steps"] == 20
    assert cfg["lr_schedule"]["min_lr"] == pytest.approx(1e-4)
    assert cfg["clip_grad_norm"] == pytest.approx(1.5)

    assert main(["compile", str(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "auto-discovered training model" in out
    assert not (tmp_path / "openassembler.toml").exists()
    assert not (tmp_path / "output").exists()


def test_zero_toml_custom_dataset_linear_lr_and_positional_clip_norm(tmp_path):
    write(tmp_path, "model.py", BASIC_NET)
    write(
        tmp_path,
        "train.py",
        """import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from model import Net

class PairDataset(Dataset):
    def __len__(self):
        return 16
    def __getitem__(self, idx):
        return torch.randn(8), torch.tensor(0, dtype=torch.long)

def main():
    loader = DataLoader(PairDataset(), batch_size=4)
    model = Net()
    opt = torch.optim.SGD(model.parameters(), 0.05, momentum=0.9)
    sched = torch.optim.lr_scheduler.LinearLR(opt, total_iters=12)
    loss_fn = nn.CrossEntropyLoss()
    for x, y in loader:
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
""",
    )
    cfg = load_config(tmp_path)
    assert cfg["mode"] == "training"
    assert cfg["input_shapes"] == [[4, 8]]
    assert cfg["optimizer_policy"]["name"] == "sgd"
    assert cfg["optimizer_policy"]["momentum"] == pytest.approx(0.9)
    assert cfg["learning_rate"] == pytest.approx(0.05)
    assert cfg["lr_schedule"]["name"] == "linear"
    assert cfg["lr_schedule"]["total_steps"] == 12
    assert cfg["clip_grad_norm"] == pytest.approx(2.0)


def test_zero_toml_dict_batches_dataclass_and_simplenamespace(tmp_path):
    write(
        tmp_path,
        "model.py",
        """from dataclasses import dataclass
import torch
import torch.nn as nn

@dataclass
class MiniCfg:
    vocab_size: int = 32
    dim: int = 16

class DictModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.proj = nn.Linear(cfg.dim, cfg.vocab_size)

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).float()
        return {"logits": self.proj(h)}
""",
    )
    write(
        tmp_path,
        "train.py",
        """import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from model import DictModel, MiniCfg

class TokenDS(Dataset):
    def __len__(self):
        return 12
    def __getitem__(self, idx):
        return {
            "input_ids": torch.randint(0, 32, (6,), dtype=torch.long),
            "attention_mask": torch.ones(6, dtype=torch.bool),
            "labels": torch.randint(0, 32, (6,), dtype=torch.long),
        }

def main():
    cfg = MiniCfg(vocab_size=32, dim=16)
    model = DictModel(cfg).to("cpu")
    loader = DataLoader(TokenDS(), batch_size=3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for batch in loader:
        opt.zero_grad()
        out = model(batch["input_ids"], attention_mask=batch["attention_mask"])
        logits = out["logits"]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), batch["labels"].view(-1), ignore_index=-100)
        loss.backward()
        opt.step()
""",
    )
    cfg = load_config(tmp_path)
    assert cfg["mode"] == "training"
    assert cfg["factory"] == "DictModel"
    assert cfg["factory_config"]["class"] == "MiniCfg"
    assert cfg["input_shapes"] == [[3, 6], [3, 6]]
    assert cfg["input_dtypes"] == ["i64", "bool"]
    assert cfg["input_ranges"] == [[0, 32], [0, 1]]
    assert cfg["output_key"] == "logits"
    assert cfg["loss"] == "cross_entropy"
    assert cfg["ignore_index"] == -100


def test_zero_toml_simplenamespace_dropout_inplace_and_autograd_fn(tmp_path):
    write(
        tmp_path,
        "model.py",
        """import torch
import torch.nn as nn

class ScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2.0
    @staticmethod
    def backward(ctx, g):
        return g * 2.0

class ErgonomicNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.dim, cfg.dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        h = self.act(self.fc(x))
        h = self.drop(h)
        return ScaleFn.apply(h)
""",
    )
    write(
        tmp_path,
        "train.py",
        """from types import SimpleNamespace
import torch
import torch.nn as nn
from model import ErgonomicNet

def main():
    cfg = SimpleNamespace(dim=8)
    model = ErgonomicNet(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for _ in range(2):
        x = torch.randn(4, 8)
        y = torch.randn(4, 8)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
""",
    )
    cfg = load_config(tmp_path)
    assert cfg["mode"] == "training"
    assert cfg["factory_config"]["class"] == "SimpleNamespace"
    assert cfg["factory_config"]["kwargs"] == {"dim": 8}
    assert cfg["dropout"] == "rng"
    assert cfg["allow_inplace"] is True
    assert cfg["autograd_functions"] == "differentiate"


def test_partial_toml_completion_preserves_explicit_keys_without_clobbering_complete_toml(tmp_path):
    write(tmp_path, "model.py", BASIC_NET)
    write(
        tmp_path,
        "kernels/k.py",
        """from openassembler.pyfront import Array, f32, i32, kernel, ctaid_x, ntid_x, tid_x
@kernel
def scale(x: Array(f32), out: Array(f32), n: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        out[i] = x[i] * 2.0
""",
    )
    write(
        tmp_path,
        "train.py",
        """import torch
import torch.nn as nn
from model import Net
def main():
    m = Net()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss()
    for _ in range(3):
        x = torch.randn(5, 8)
        y = torch.randint(0, 4, (5,), dtype=torch.long)
        opt.zero_grad()
        loss = crit(m(x), y)
        loss.backward()
        opt.step()
""",
    )

    # 1. Partial TOML with only [[model.custom_ops]]
    write(
        tmp_path,
        "openassembler.toml",
        '[[model.custom_ops]]\nreplace = "model.py:Net"\nkernel = "kernels/k.py:scale"\n',
    )
    cfg1 = load_config(tmp_path)
    assert cfg1["entrypoint"] == "model.py"
    assert cfg1["factory"] == "Net"
    assert cfg1["input_shapes"] == [[5, 8]]
    assert cfg1["mode"] == "training"
    assert cfg1["loss"] == "cross_entropy"
    assert len(cfg1["custom_ops"]) == 1

    # 2. Partial TOML with only [model]\nmode = "training"\nsteps = 9\nloss = "mse"\n
    write(
        tmp_path,
        "openassembler.toml",
        '[model]\nmode = "training"\nsteps = 9\nloss = "mse"\n',
    )
    cfg2 = load_config(tmp_path)
    assert cfg2["entrypoint"] == "model.py"
    assert cfg2["input_shapes"] == [[5, 8]]
    assert cfg2["mode"] == "training"
    assert cfg2["steps"] == 9
    assert cfg2["loss"] == "mse"  # explicit TOML key must not be overwritten by scaffolding

    # 3. Complete TOML with both entrypoint and input_shapes must NOT inject scaffolding
    write(
        tmp_path,
        "openassembler.toml",
        '[model]\nentrypoint = "model.py"\nfactory = "Net"\ninput_shapes = [[2, 8]]\n',
    )
    cfg3 = load_config(tmp_path)
    assert cfg3["mode"] == "inference"
    assert cfg3["loss"] == "mse"
    assert cfg3["optimizer_policy"] == {"name": "sgd"}


def test_cli_override_flags_and_native_or_single_file_rejection(tmp_path, monkeypatch, capsys):
    write(tmp_path, "model.py", BASIC_NET + "example_input = torch.randn(4, 8)\n")
    calls = []

    def fake_compile(root, out_dir, **opts):
        calls.append((root, out_dir, opts))
        return 0

    monkeypatch.setattr(mf_frontend, "compile_model_repository", fake_compile)

    assert main([
        "compile", str(tmp_path),
        "--train", "--loss", "cross_entropy", "--optimizer", "adamw",
        "--lr", "0.005", "--steps", "7", "--clip-grad-norm", "1.25",
        "--dropout", "rng", "--allow-inplace", "--prepare", "auto_cpu_fp32",
        "--autograd-functions", "differentiate", "--backend", "modal",
    ]) == 0
    assert len(calls) == 1
    overrides = calls[0][2]["overrides"]
    cfg = load_config(tmp_path, overrides=overrides)
    assert cfg["mode"] == "training"
    assert cfg["loss"] == "cross_entropy"
    assert cfg["optimizer_policy"]["name"] == "adamw"
    assert cfg["learning_rate"] == pytest.approx(0.005)
    assert cfg["steps"] == 7
    assert cfg["clip_grad_norm"] == pytest.approx(1.25)
    assert cfg["dropout"] == "rng"
    assert cfg["allow_inplace"] is True
    assert cfg["prepare"] == "auto_cpu_fp32"
    assert cfg["autograd_functions"] == "differentiate"

    # --infer overrides a TOML with mode="training" in cnr --dry-run
    monkeypatch.undo()
    write(tmp_path, "openassembler.toml", '[model]\nmode = "training"\n')
    assert main(["cnr", str(tmp_path), "--infer", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "inference" in out

    # Mutual exclusion: --train and --infer together
    assert main(["compile", str(tmp_path), "--train", "--infer", "--dry-run"]) != 0

    # Rejection with --frontend native
    assert main(["compile", str(tmp_path), "--frontend", "native", "--train", "--dry-run"]) == 1
    assert "error:" in capsys.readouterr().err

    # Rejection with single file
    ptx = tmp_path / "k.ptx"
    ptx.write_text(".visible .entry k() { ret; }\n")
    assert main(["compile", str(ptx), "--train", "--dry-run"]) == 1
    assert "error:" in capsys.readouterr().err
    assert main(["cnr", str(ptx), "--optimizer", "adam", "--dry-run"]) == 1
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize("bad_clip", ["0", "-1.0", "nan", "inf"])
def test_invalid_clip_grad_norm_rejects(tmp_path, bad_clip, capsys):
    write(tmp_path, "model.py", BASIC_NET + "example_input = torch.randn(4, 8)\n")
    assert main(["compile", str(tmp_path), "--train", "--clip-grad-norm", bad_clip, "--dry-run"]) == 1
    assert "clip_grad_norm" in capsys.readouterr().err


def test_clip_grad_norm_requires_training_and_direct_execution(tmp_path):
    write(tmp_path, "model.py", BASIC_NET + "example_input = torch.randn(4, 8)\n")
    with pytest.raises(ModelError, match="training"):
        load_config(tmp_path, overrides={"mode": "inference", "clip_grad_norm": 1.0})
    write(
        tmp_path,
        "openassembler.toml",
        '[model]\nentrypoint = "model.py"\nfactory = "Net"\ninput_shapes = [[4, 8]]\n'
        'mode = "training"\nexecution = "cuda_graph"\nclip_grad_norm = 1.0\n',
    )
    with pytest.raises(ModelError, match="direct"):
        load_config(tmp_path)


def test_strict_discovery_regression_contracts_preserved(tmp_path):
    # 1. float64 rejects
    write(tmp_path, "net.py", BASIC_NET + "example_input = torch.randn(2, 8, dtype=torch.float64)\n")
    with pytest.raises(ModelError):
        load_config(tmp_path)

    # 2. _TupleLiteral constructor args are not silently converted to lists
    tdir = tmp_path / "tuple_case"
    write(tdir, "net.py", BASIC_NET.replace("width=8, out_dim=4", "dims"))
    write(tdir, "eval.py", "from net import Net\nimport torch\nm = Net((8, 4))\ny = m(torch.randn(2, 8))\n")
    with pytest.raises(ModelError):
        load_config(tdir)

    # 3. Ambiguous shapes and ambiguous independent models reject
    amb = tmp_path / "amb_case"
    write(amb, "a.py", BASIC_NET + "example_inputs = [torch.randn(2, 8)]\n")
    write(amb, "b.py", BASIC_NET + "example_inputs = [torch.randn(3, 8)]\n")
    with pytest.raises(ModelError):
        load_config(amb)

    multi_shape = tmp_path / "multi_shape"
    write(multi_shape, "a.py", BASIC_NET)
    write(
        multi_shape,
        "eval.py",
        "from a import Net\nimport torch\nm = Net()\ny = m(torch.randn(2, 8))\nz = m(torch.randn(3, 8))\n",
    )
    with pytest.raises(ModelError):
        load_config(multi_shape)

    # 4. Composed submodule unit test does not hijack whole-application discovery
    comp = tmp_path / "comp_case"
    write(comp, "child.py", BASIC_NET.replace("Net", "Child"))
    write(
        comp,
        "app.py",
        "from child import Child\nimport torch\nclass App(torch.nn.Module):\n"
        "    def __init__(self):\n        super().__init__()\n        self.child = Child()\n"
        "    def forward(self, x): return self.child(x)\n",
    )
    write(comp, "test_child.py", "from child import Child\nimport torch\nm = Child()\ny = m(torch.randn(2, 8))\n")
    report = discover_model(comp)
    assert not report["ready"]
    assert not report["scaffolding"]["ready"]
    assert load_config(comp, input_shapes=[[3, 8]])["factory"] == "App"
