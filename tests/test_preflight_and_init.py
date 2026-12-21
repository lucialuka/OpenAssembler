"""Static scaffolding hints, preflight diagnostics, minimal init, spec --with-reference, and CLI parity."""
from __future__ import annotations

import json
import platform
import tomllib

import pytest

from openassembler.cli import main
from openassembler.modelfront import frontend as mf_frontend
from openassembler.modelfront.discovery import config_text, discover_model
from openassembler.modelfront.frontend import load_config


def write(root, name: str, text: str):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_discovery_scaffolding_hints_cnn_transformer_and_adam_trap(tmp_path):
    # 1. CNN shape_hints
    cnn = tmp_path / "cnn"
    write(
        cnn,
        "model.py",
        """import torch
import torch.nn as nn
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(8, 4)
    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=(2, 3)))
""",
    )
    write(
        cnn,
        "train.py",
        """import argparse
p = argparse.ArgumentParser()
p.add_argument("--batch-size", type=int, default=4)
p.add_argument("--img-size", type=int, default=16)
""",
    )
    cnn_rep = discover_model(cnn)
    assert cnn_rep["scaffolding"]["shape_hints"][0]["kind"] == "cnn"
    assert cnn_rep["scaffolding"]["shape_hints"][0]["inferred_shape"] == [4, 3, 16, 16]

    # 2. Transformer + MHA bias + AdamW -> ADAM_ZERO_GRAD_BIAS_TRAP + transformer shape_hints
    tfm = tmp_path / "tfm"
    write(
        tfm,
        "model.py",
        """from dataclasses import dataclass
import torch
import torch.nn as nn

@dataclass
class TfmConfig:
    vocab_size: int = 64
    block_size: int = 12
    dim: int = 16

class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.mha = nn.MultiheadAttention(cfg.dim, num_heads=2, bias=True, batch_first=True)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size)
    def forward(self, idx):
        h = self.emb(idx)
        h, _ = self.mha(h, h, h, need_weights=False)
        return self.head(h)
""",
    )
    write(
        tfm,
        "train.py",
        """import torch
import torch.nn as nn
from model import Transformer, TfmConfig
def main():
    cfg = TfmConfig()
    model = Transformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss(ignore_index=-1)
    for _ in range(2):
        idx = torch.randint(0, 64, (2, 12), dtype=torch.long)
        tgt = torch.randint(0, 64, (2, 12), dtype=torch.long)
        opt.zero_grad()
        loss = crit(model(idx).view(-1, 64), tgt.view(-1))
        loss.backward()
        opt.step()
""",
    )
    tfm_rep = discover_model(tfm)
    scaf = tfm_rep["scaffolding"]
    assert scaf["ready"] is True
    assert scaf["factory_config"]["class"] == "TfmConfig"
    assert scaf["input_dtypes"] == ["i64"]
    assert scaf["input_ranges"] == [[0, 64]]
    assert scaf["shape_hints"][0]["kind"] == "transformer"
    assert any("ADAM_ZERO_GRAD_BIAS_TRAP" in w for w in scaf["adam_zero_grad_bias_warnings"])


def test_inspect_preflight_json_reports_traps_extensions_blockers_and_partial_toml(tmp_path, capsys):
    repo = tmp_path / "repo"
    write(
        repo,
        "model.py",
        """import torch
import torch.nn as nn

class CustomFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x * 2.0
    @staticmethod
    def backward(ctx, g): return g * 2.0

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.mha = nn.MultiheadAttention(16, 2, bias=True, batch_first=True)
        self.drop = nn.Dropout(0.1)
    def forward(self, x):
        h, _ = self.mha(x, x, x, need_weights=False)
        return CustomFn.apply(self.drop(h))
example_input = torch.randn(2, 4, 16)
""",
    )
    write(
        repo,
        "ext.cu",
        """#include <torch/extension.h>
extern "C" __global__ void k(float* out) { out[0] = 1.0f; }
torch::Tensor host_fn(torch::Tensor x) { return x; }
""",
    )
    write(
        repo,
        "foreign.py",
        """import triton
import triton.language as tl
@triton.jit
def add_k(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pass
""",
    )
    # Partial TOML setting optimizer="adamw" triggers ADAM_ZERO_GRAD_BIAS_TRAP and completes readiness
    write(repo, "openassembler.toml", '[model]\nmode = "training"\noptimizer = "adamw"\n')

    assert main(["inspect", str(repo), "--preflight", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ready_for_capture_or_compilation"] is True
    pf = rep["preflight"]
    assert any("ADAM_ZERO_GRAD_BIAS_TRAP" in w for w in pf["adam_zero_grad_bias_warnings"])
    assert any(d["name"] == "CustomFn" for d in pf["autograd_functions"])
    assert len(pf["dropout_layers"]) == 1
    assert len(pf["cuda_extensions"]) == 1
    assert pf["foreign_kernels"][0]["name"] == "add_k"
    assert not pf["blockers"]

    # Partial TOML on an unresolvable repo must NOT falsely claim readiness
    incomplete = tmp_path / "incomplete"
    write(incomplete, "model.py", "import torch\nclass Net(torch.nn.Module):\n    def forward(self, x): return x\n")
    write(incomplete, "openassembler.toml", '[model]\nmode = "training"\n')
    assert main(["inspect", str(incomplete), "--json"]) == 1
    inc_rep = json.loads(capsys.readouterr().out)
    assert inc_rep["ready_for_capture_or_compilation"] is False

    # Blocker (while loop in forward) causes preflight exit code 1
    blocked = tmp_path / "blocked"
    write(
        blocked,
        "model.py",
        """import torch
class Bad(torch.nn.Module):
    def forward(self, x):
        while True:
            break
        return x
example_input = torch.randn(2, 4)
""",
    )
    assert main(["inspect", str(blocked), "--preflight", "--json"]) == 1
    blk_rep = json.loads(capsys.readouterr().out)
    assert blk_rep["preflight"]["blockers"]


def test_minimal_init_roundtrip_and_scaffold_kernels_no_overwrite(tmp_path, capsys):
    repo = tmp_path / "app"
    write(
        repo,
        "model.py",
        """import torch
import torch.nn as nn
class Net(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.fc = nn.Linear(width, 4)
    def forward(self, x):
        return self.fc(x)
example_input = torch.randn(3, 8)
""",
    )
    write(
        repo,
        "kernels_ext.py",
        """import triton
import triton.language as tl
@triton.jit
def my_scale(x_ptr, out_ptr, n_elements: tl.constexpr):
    pass
""",
    )

    # 1. Dry-run writes nothing
    assert main(["init", str(repo), "--dry-run"]) == 0
    capsys.readouterr()
    assert not (repo / "openassembler.toml").exists()

    # 2. Default minimal init omits default boilerplate, notes optionality, and roundtrips
    assert main(["init", str(repo), "--backend", "modal"]) == 0
    out = capsys.readouterr().out
    assert "optional" in out.lower()
    toml_raw = (repo / "openassembler.toml").read_text()
    parsed = tomllib.loads(toml_raw)["model"]
    assert parsed["build_backend"] == "modal"
    for omitted in ("seed", "rtol", "atol", "steps", "learning_rate", "math", "loss", "allow_inplace", "dropout"):
        assert omitted not in parsed
    cfg = load_config(repo)
    assert cfg["entrypoint"] == "model.py"
    assert cfg["input_shapes"] == [[3, 8]]
    assert cfg["build_backend"] == "modal"

    # 3. Existing openassembler.toml refuses overwrite without --force
    assert main(["init", str(repo)]) == 1
    assert "already exists" in capsys.readouterr().err

    # 4. --force + --scaffold-kernels creates oa_kernels/kernels_ext.py and respects no-overwrite
    assert main(["init", str(repo), "--force", "--scaffold-kernels", "--json"]) == 0
    res1 = json.loads(capsys.readouterr().out)
    stub = repo / "oa_kernels" / "kernels_ext.py"
    assert stub.is_file()
    assert "oa_kernels/kernels_ext.py" in res1["scaffolded_kernels"]
    stub.write_text("# user edited kernel\n")

    assert main(["init", str(repo), "--force", "--scaffold-kernels", "--json"]) == 0
    res2 = json.loads(capsys.readouterr().out)
    assert "oa_kernels/kernels_ext.py" in res2["skipped_kernels"]
    assert stub.read_text() == "# user edited kernel\n"

    # 5. Minimal vs full config_text roundtrip
    full_text = config_text(cfg, minimal=False)
    min_text = config_text(cfg, minimal=True)
    assert len(min_text.splitlines()) < len(full_text.splitlines())


def test_spec_with_reference_is_opt_in_and_preserves_existing(tmp_path, capsys):
    repo = tmp_path / "kern"
    write(
        repo,
        "k.py",
        """from openassembler.pyfront import Array, f32, i32, kernel, ctaid_x, ntid_x, tid_x
@kernel
def add_one(x: Array(f32), out: Array(f32), n: i32):
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        out[i] = x[i] + 1.0
""",
    )
    write(
        repo,
        "output/manifest.json",
        json.dumps({
            "root": str(repo),
            "entries": [{
                "source": "k.py",
                "kernels": [{
                    "name": "add_one",
                    "params": [["u64", "x"], ["u64", "out"], ["s32", "n"]],
                }],
            }],
        }),
    )

    # Opt-in: without --with-reference, no reference.py is created
    assert main(["spec", str(repo), "--set", "n=16"]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert "reference" not in plain
    assert not (repo / "launch" / "reference.py").exists()

    # With --with-reference, creates launch/reference.py and sets spec['reference']
    spec_out = repo / "launch" / "add_one.json"
    spec_out.parent.mkdir(parents=True, exist_ok=True)
    assert main(["spec", str(repo), "--set", "n=16", "--with-reference", "-o", str(spec_out)]) == 0
    capsys.readouterr()
    ref_file = repo / "launch" / "reference.py"
    assert ref_file.is_file()
    written_spec = json.loads(spec_out.read_text())
    assert written_spec["reference"] == "reference.py:check"

    # Existing reference.py is never overwritten
    ref_file.write_text("def check(b):\n    return {'out': [v + 1.0 for v in b['x']]}\n")
    assert main(["spec", str(repo), "--set", "n=16", "--with-reference", "-o", str(spec_out)]) == 0
    assert "keeping existing reference" in capsys.readouterr().err
    assert "v + 1.0" in ref_file.read_text()


def test_cnr_skip_verify_replay_and_auto_backend_parity(tmp_path, monkeypatch, capsys):
    from openassembler import runner

    repo = tmp_path / "model_repo"
    write(
        repo,
        "model.py",
        "import torch\nclass Net(torch.nn.Module):\n    def forward(self, x): return x\nexample_input = torch.randn(2, 4)\n",
    )
    out = tmp_path / "out"

    # --skip-verify-replay requires --verify
    assert main(["cnr", str(repo), "--out-dir", str(out), "--skip-verify-replay", "--dry-run"]) == 1
    assert "--skip-verify-replay requires --verify" in capsys.readouterr().err

    # --verify --skip-verify-replay skips run_model_repository
    calls = []
    monkeypatch.setattr(mf_frontend, "compile_model_repository", lambda *a, **kw: calls.append(("compile", kw)) or 0)
    monkeypatch.setattr(mf_frontend, "run_model_repository", lambda *a, **kw: calls.append(("run", kw)) or 0)
    assert main(["cnr", str(repo), "--out-dir", str(out), "--verify", "--skip-verify-replay"]) == 0
    assert [c[0] for c in calls] == ["compile"]
    assert calls[0][1]["verify"] is True

    # cmd_run & cmd_cnr --spec resolve build_backend='auto' identically to frontend._request
    expected_backend = "local" if platform.system() == "Linux" else "modal"
    out_model = tmp_path / "model_out"
    (out_model / "repository-native").mkdir(parents=True)
    (out_model / "model.json").write_text(json.dumps({
        "schema": 1,
        "backend": "openassembler",
        "source_root": str(repo),
        "config": {"build_backend": "auto", "build_host": None, "budget": 900, "gpu": "A100-40GB"},
    }))
    (out_model / "repository-native" / "manifest.json").write_text(json.dumps({"root": str(repo), "entries": []}))
    spec_path = tmp_path / "spec.json"
    spec_path.write_text("{}")

    seen_backends = []
    monkeypatch.setattr(runner, "run_command", lambda opts: seen_backends.append(opts.backend) or 0)
    assert main(["run", str(out_model), "--spec", str(spec_path)]) == 0
    assert main(["cnr", str(repo), "--out-dir", str(out_model), "--spec", str(spec_path)]) == 0
    assert seen_backends == [expected_backend, expected_backend]


def test_preflight_uses_compiler_factory_and_isolates_repository_imports(tmp_path, capsys):
    pytest.importorskip("torch")
    for width in (4, 7):
        repo = tmp_path / str(width)
        write(repo, "src/network/__init__.py", "")
        write(repo, "src/network/defaults.py", f"WIDTH = {width}\n")
        write(repo, "src/network/config.py", """from __future__ import annotations
from dataclasses import dataclass
from .defaults import WIDTH
@dataclass
class Config:
    width: int = WIDTH
""")
        write(repo, "src/network/model.py", """import torch
from .config import Config
class Net(torch.nn.Module):
    def __init__(self, *, settings):
        super().__init__()
        assert isinstance(settings, Config)
        self.layer = torch.nn.Linear(settings.width, 3)
    def forward(self, x):
        return self.layer(x)
""")
        write(repo, "openassembler.toml", f"""[model]
entrypoint = "src/network/model.py"
factory = "Net"
input_shapes = [[2, {width}]]
factory_config = {{ module = "network.config", class = "Config", as_kwarg = "settings" }}
""")
        assert main(["inspect", str(repo), "--preflight", "--json"]) == 0
        fx = json.loads(capsys.readouterr().out)["preflight"]["fx_preflight"]
        assert fx["status"] == "ok" and fx["ok"]


def test_preflight_reports_live_capture_error_to_engineer(tmp_path, capsys):
    pytest.importorskip("torch")
    write(tmp_path, "model.py", """import torch
class Net(torch.nn.Module):
    def forward(self, x):
        return torch.linalg.svdvals(x)
example_input = torch.randn(3, 3)
""")
    assert main(["inspect", str(tmp_path), "--preflight"]) == 1
    assert "svdvals" in capsys.readouterr().out.split("FX error:")[-1]


@pytest.mark.parametrize("case_name", ["02_cnn_image_classifier", "05_layers_and_masks"])
def test_init_and_inspect_preflight_with_local_discovery_assistant_on_testcases(
    tmp_path, monkeypatch, capsys, case_name
):
    from pathlib import Path
    import shutil

    pytest.importorskip("torch")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setenv("OPENASSEMBLER_DISCOVERY_CACHE", "0")

    src_case = Path(__file__).resolve().parent.parent / "testcases" / case_name
    dst = tmp_path / case_name
    shutil.copytree(src_case, dst)
    (dst / "openassembler.toml").unlink()

    # 1. Default static inspect stays static, reports not ready, and keeps --json stderr empty
    assert main(["inspect", str(dst), "--json"]) == 1
    static_cap = capsys.readouterr()
    assert static_cap.err == ""
    static_rep = json.loads(static_cap.out)
    assert static_rep["ready_for_capture_or_compilation"] is False

    # 2. inspect --preflight --discovery-assistant local --json resolves & passes live FX preflight with empty stderr
    assert main(["inspect", str(dst), "--preflight", "--discovery-assistant", "local", "--json"]) == 0
    json_cap = capsys.readouterr()
    assert json_cap.err == ""
    rep = json.loads(json_cap.out)
    assert rep["frontend"] == "model"
    assert rep["ready_for_capture_or_compilation"] is True
    assert rep["model_discovery"]["assistance"]["provider"] == "local_ml"
    assert rep["preflight"]["fx_preflight"]["status"] == "ok"
    assert rep["preflight"]["fx_preflight"]["ok"] is True

    # 3. Human-readable inspect --preflight --discovery-assistant local preserves tokens & shows provenance
    assert main(["inspect", str(dst), "--preflight", "--discovery-assistant", "local"]) == 0
    text_cap = capsys.readouterr()
    assert "model frontend" in text_cap.out
    assert "assisted contract:" in text_cap.out
    assert "discovery assistance:" in text_cap.out
    assert "preflight:" in text_cap.out
    assert "fx_preflight: ok" in text_cap.out
    assert "next:" in text_cap.out
    assert "▄" not in text_cap.out + text_cap.err

    # 4. init --discovery-assistant local writes an editable openassembler.toml that roundtrips via load_config
    assert main(["init", str(dst), "--discovery-assistant", "local"]) == 0
    init_cap = capsys.readouterr()
    assert "wrote" in init_cap.out
    assert "discovery assistance:" in init_cap.out
    assert "▄" not in init_cap.out + init_cap.err
    toml_path = dst / "openassembler.toml"
    assert toml_path.is_file()
    parsed = tomllib.loads(toml_path.read_text())["model"]
    assert parsed["entrypoint"] == "model.py"
    cfg = load_config(dst)
    assert cfg["entrypoint"] == "model.py"
    assert cfg["input_shapes"]
    if case_name == "05_layers_and_masks":
        assert cfg["input_dtypes"] == ["f32", "bool"]
    else:
        assert cfg["mode"] == "training"
        assert cfg["loss"] == "cross_entropy"


def test_inspect_preflight_and_init_custom_ops_testcase_04_without_nvcc(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    import shutil

    pytest.importorskip("torch")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setenv("OPENASSEMBLER_DISCOVERY_CACHE", "0")

    src_case = Path(__file__).resolve().parent.parent / "testcases" / "04_custom_kernels_in_model"
    dst = tmp_path / "04_custom_kernels_in_model"
    shutil.copytree(src_case, dst)
    (dst / "openassembler.toml").unlink()

    # 1. inspect --preflight --discovery-assistant local --json exits 0 with empty stderr
    assert main(["inspect", str(dst), "--preflight", "--discovery-assistant", "local", "--json"]) == 0
    json_cap = capsys.readouterr()
    assert json_cap.err == ""
    rep = json.loads(json_cap.out)
    assert rep["ready_for_capture_or_compilation"] is True
    assert rep["model_discovery"]["assistance"]["provider"] == "local_ml"
    fx = rep["preflight"]["fx_preflight"]
    assert fx["ok"] is True
    assert fx["status"] in ("ok", "ok_without_nvcc")

    # 2. Human-readable output exits 0 and surfaces custom_ops=swiglu on assisted contract line
    assert main(["inspect", str(dst), "--preflight", "--discovery-assistant", "local"]) == 0
    text_cap = capsys.readouterr()
    assert "assisted contract:" in text_cap.out
    assert "custom_ops=swiglu" in text_cap.out
    assert "fx_preflight: ok" in text_cap.out
    assert "▄" not in text_cap.out + text_cap.err

    # 3. init --discovery-assistant local writes openassembler.toml with [[model.custom_ops]]
    assert main(["init", str(dst), "--discovery-assistant", "local"]) == 0
    init_cap = capsys.readouterr()
    assert "▄" not in init_cap.out + init_cap.err
    parsed = tomllib.loads((dst / "openassembler.toml").read_text())["model"]
    assert parsed["custom_ops"]
    assert load_config(dst)["custom_ops"]


def test_preflight_expanded_blockers_extern_c_warning_and_host_notices(tmp_path, capsys):
    repo = tmp_path / "complex_preflight"
    write(
        repo,
        "models/net.py",
        """import torch
import torch.nn as nn
class FlowNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3d = nn.Conv3d(3, 4, 3, padding=1)
    def helper(self, x, idx):
        d = torch.cdist(x, x)
        x.index_add_(0, idx, d[:, :1])
        return torch.fft.rfftn(x, dim=(-2, -1))
    def forward_flow(self, x):
        return self.conv3d(x)
""",
    )
    write(
        repo,
        "kernels/op_ext.cu",
        """#include <torch/extension.h>
__global__ void ext_fwd_kernel(float* x) { x[0] = 1.0f; }
torch::Tensor launch(torch::Tensor x) { return x; }
""",
    )
    write(
        repo,
        "kernels/op_wrapper.py",
        """import torch
try:
    import op_ext_cuda as _ext
except ImportError:
    _ext = None
class OpExtFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return _ext.forward(x)
""",
    )
    write(
        repo,
        "losses/geom_loss.py",
        """import torch
def spectral_loss(x):
    return torch.fft.rfftn(x, dim=-1).abs().mean()
""",
    )
    write(
        repo,
        "train.py",
        """import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
def main(net):
    m = FSDP(net)
    _ = torch.sort(torch.randn(4))
    return m
""",
    )

    assert main(["inspect", str(repo), "--preflight", "--json"]) == 1
    cap = capsys.readouterr()
    assert cap.err == ""
    pf = json.loads(cap.out)["preflight"]
    blockers = "\n".join(pf["blockers"])
    host_notices = "\n".join(pf["host_notices"])
    warnings = "\n".join(pf["warnings"])
    info = "\n".join(pf["info"])

    for operation in ("torch.nn.Conv3d", "torch.fft.rfftn", "torch.cdist", "index_add_"):
        assert operation in warnings and operation not in blockers
    assert "defines forward_flow without a forward() method" in blockers
    assert "losses/geom_loss.py" in host_notices
    assert "train.py" in host_notices
    assert "losses/geom_loss.py" not in blockers
    assert "train.py" not in blockers
    assert 'lack extern "C" linkage' in warnings
    assert len(pf["cuda_extension_wrappers"]) == 1
    assert pf["cuda_extension_wrappers"][0]["extension_import"] == "op_ext_cuda"
    assert "FullyShardedDataParallel" in info
