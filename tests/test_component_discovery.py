"""An explicitly selected component has an independent, static input contract."""
import json
from pathlib import Path
import tomllib

import pytest

from openassembler.cli import main
from openassembler.modelfront.discovery import discover_model
from openassembler.modelfront.frontend import ModelError, _load_config, load_config


ENTRY = "network.py:Block"
SHAPES = [[3, 12]]


def write_model(root, extra="", call="train(yaml.safe_load(stream))"):
    (root / 'config.yaml').write_text('model:\n  dim: 12\n  depth: 2\n')
    (root / 'network.py').write_text('''import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, width, hidden=1):
        super().__init__()
        self.proj = nn.Linear(width, hidden)
    def forward(self, x):
        return self.proj(x)

class Parent(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim, depth = cfg["dim"], cfg["depth"]
        self.width = dim
        self.blocks = nn.ModuleList(
            [Block(self.width, hidden=dim // 2) for _ in range(depth)])
''' + extra + '''
    def forward(self, x):
        return {"logits": self.blocks[0](x)}

raise RuntimeError("discovery imported the repository")
''')
    (root / 'train.py').write_text('''import yaml
import torch
from network import Parent

def train(cfg):
    model = Parent(cfg["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = torch.nn.functional.cross_entropy(model(x)["logits"], y)
    loss.backward()

if __name__ == "__main__":
    with open("config.yaml") as stream:
        ''' + call + '\n')


@pytest.mark.parametrize("call", ["train(yaml.safe_load(stream))", "cfg = yaml.safe_load(stream)\n    train(cfg)"])
def test_child_uses_only_its_own_arguments_and_policy(tmp_path, call, monkeypatch):
    write_model(tmp_path, call=call)
    result = discover_model(tmp_path, entrypoint=ENTRY, input_shapes=SHAPES)
    assert result["model"] == {
        "entrypoint": "network.py", "factory": "Block", "factory_args": [12],
        "factory_kwargs": {"hidden": 6}, "mode": "inference", "math": "fp32",
        "input_shapes": SHAPES,
    }
    assert result["scaffolding"]["model_config"] == result["model"]
    from openassembler import diagnostics
    monkeypatch.setattr(diagnostics, "_optional_fx_preflight", lambda *a, **kw: pytest.fail("ran parent preflight"))
    assert main(["init", str(tmp_path), "--entrypoint", ENTRY, "--input-shapes", json.dumps(SHAPES)]) == 0
    saved = tomllib.loads((tmp_path / "openassembler.toml").read_text())["model"]
    assert saved.get("mode", "inference") == "inference"
    cfg = load_config(tmp_path)
    assert cfg["factory_args"] == [12] and cfg["factory_kwargs"] == {"hidden": 6}


@pytest.mark.parametrize("extra", [
    "        self.other = Block(16)",
    "        self.other = Block(unknown)",
    "        self.other = nn.ModuleList([Block(dim) for dim in range(3)])",
    "        if cfg['depth']:\n            self.other = Block(2)",
])
def test_conflict_or_unknown_is_never_guessed(tmp_path, extra, monkeypatch):
    write_model(tmp_path, extra=extra)
    from openassembler.modelfront import discovery_assistant
    monkeypatch.setattr(discovery_assistant, 'assist', lambda *a, **kw: pytest.fail("unexpected assistance"))
    with pytest.raises(ModelError, match="component constructor"):
        _load_config(tmp_path, entrypoint=ENTRY, input_shapes=SHAPES, discovery_assistant="hybrid")
    assert main(["init", str(tmp_path), "--entrypoint", ENTRY, "--input-shapes", json.dumps(SHAPES)]) == 1
    assert not (tmp_path / "openassembler.toml").exists()


def test_conflicting_helper_configs_and_explicit_parent_toml(tmp_path):
    write_model(tmp_path)
    path = tmp_path / 'openassembler.toml'
    path.write_text('[model]\nentrypoint="network.py"\nfactory="Parent"\nmode="training"\ninput_shapes=[[2,12]]\n')
    cfg = load_config(tmp_path, entrypoint=ENTRY, input_shapes=SHAPES)
    assert cfg['factory_args'] == [12] and cfg['mode'] == 'inference'
    (tmp_path / "second.yaml").write_text("model:\n  dim: 8\n  depth: 4\n")
    with (tmp_path / 'train.py').open('a') as f:
        f.write('    with open("second.yaml") as stream:\n        train(yaml.safe_load(stream))\n')
    with pytest.raises(ModelError, match="unresolved component constructor"):
        load_config(tmp_path, entrypoint=ENTRY, input_shapes=SHAPES)


def test_model_only_scope_is_opt_in(tmp_path, capsys):
    write_model(tmp_path)
    (tmp_path / 'unused.cu').write_text('__global__ void k() {}')
    args = [str(tmp_path), "--entrypoint", ENTRY, "--input-shapes", json.dumps(SHAPES), "--dry-run"]
    assert main(['compile', *args, '--model-only']) == 0
    assert 'model-only scope' in capsys.readouterr().out
    assert main(['compile', *args]) == 0
    assert 'model-only scope' not in capsys.readouterr().out
    assert main(['compile', *args, '--frontend', 'native', '--model-only']) == 1
    assert main(['cnr', *args, '--model-only', '--spec', 'jobs.json']) == 1
    assert '--model-only' in capsys.readouterr().err
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize("entrypoint", [None, "network.py:Parent"])
def test_provided_shapes_preserve_observed_parent_config(tmp_path, entrypoint):
    write_model(tmp_path)
    result = discover_model(tmp_path, entrypoint=entrypoint, input_shapes=SHAPES)
    assert result["ready"]
    assert result["model"]["factory"] == "Parent"
    assert result["model"]["factory_args"] == [{"dim": 12, "depth": 2}]
    assert result["model"]["input_shapes"] == SHAPES


def test_batch_shapes_cannot_flatten_a_record_argument(tmp_path):
    write_model(tmp_path)
    path = tmp_path / 'network.py'
    path.write_text(path.read_text().replace("def forward(self, x):", "def forward(self, x: list):"))
    result = discover_model(tmp_path, entrypoint="network.py:Parent", input_shapes=SHAPES)
    assert not result["ready"] and "uses list" in result["error"]


@pytest.mark.parametrize("case,factory,shapes,args,kwargs", [
    (6, "RMSNorm", [[1, 4, 2048]], [2048, 1e-6], {}),
    (7, "CameraFPNStream", [[1, 2, 3, 32, 32]], [128, 64], {}),
    (8, "TriangleMultiplicativeUpdate", [[1, 4, 4, 128], [1, 4, 4]], [128], {"hidden_dim": 64}),
    (9, "DualStreamMMDiTBlock", [[1, 4, 768], [1, 4, 768], [1, 768]], [768, 12, 4.0], {}),
    (10, "MeshMessagePassingLayer", [[1, 4, 96], [1, 4, 3], [1, 2, 4]], [96], {}),
])
def test_unchanged_component_constructors(case, factory, shapes, args, kwargs):
    root = next((Path(__file__).resolve().parents[1] / "testcases").glob(f"{case:02}_*"))
    file = next(c["entrypoint"] for c in discover_model(root)["candidates"] if c["factory"] == factory)
    report = discover_model(root, entrypoint=f"{file}:{factory}", input_shapes=shapes)
    assert report["ready"], report["error"]
    cfg = report["model"]
    assert cfg["mode"] == "inference" and cfg["factory_args"] == args
    assert cfg.get("factory_kwargs", {}) == kwargs
    assert not {"optimizer", "loss", "output_key", "lr_schedule"} & cfg.keys()


def test_infer_override_keeps_construction_without_training_defaults(tmp_path):
    write_model(tmp_path)
    training = load_config(tmp_path, input_shapes=SHAPES)
    assert training["mode"] == "training" and training["loss"] == "cross_entropy"
    assert training["optimizer_policy"]["name"] == "adamw"
    cfg = load_config(tmp_path, input_shapes=SHAPES, overrides={"mode": "inference"})
    assert cfg["factory_args"] == training["factory_args"]
    assert cfg["loss"] == "mse" and cfg["optimizer_policy"] == {"name": "sgd"}
    assert cfg.get("output_key") is None
    explicit = load_config(tmp_path, input_shapes=SHAPES,
                           overrides={"mode": "inference", "output_key": "logits"})
    assert explicit["output_key"] == "logits"
