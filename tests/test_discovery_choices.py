"""Contracts, ranks, and failures meet at the same compiler boundary."""
import json
from pathlib import Path

import pytest

from openassembler.cli import main
from openassembler.modelfront import discovery_assistant, discovery_choices, discovery_harness
from openassembler.modelfront.discovery import discover_model
from openassembler.modelfront.discovery_assistant import AssistError
from openassembler.modelfront.discovery_context import build_repo_context
from openassembler.modelfront.discovery_policy import LocalDiscoveryPolicy


@pytest.mark.parametrize("raw", [
    'null', '[]', '{}', '{"ranked_ids": [true]}', '{"ranked_ids":[0,0]}',
    '{"ranked_ids":[-1]}', '{"ranked_ids":[3]}', '{"ranked_ids":[1.0]}',
    '{"ranked_ids":[0],"ranked_ids":[1]}', '{"ranked_ids":[0],"other":1}',
    'prefix {"ranked_ids":[0]}', '{"ranked_ids":[0]} trailing',
    '```json\n{"ranked_ids": [0]}\n```', '{"ranked_ids":[0,1,2,3]}',
])
def test_strict_ranking(raw):
    with pytest.raises(ValueError):
        discovery_choices.parse_ranking(raw, {0, 1, 2, 4})


def _indirect(repo):
    (repo / "net.py").write_text(
        "import torch\n"
        "class Net(torch.nn.Module):\n"
        "    def forward(self, data, mask): return data.masked_fill(mask, 0)\n"
    )
    (repo / "main.py").write_text(
        "import torch\nfrom net import Net\n"
        "private_string = 'NEVER_SEND'\n"
        "def demo():\n"
        "    mask = torch.zeros((4, 6), dtype=torch.bool)\n"
        "    evaluate(Net, torch.randn(4, 5), mask)\n"
        "    evaluate(Net, torch.randn(4, 6), mask)\n"
    )
    (repo / "run.yaml").write_text("password: NEVER_SEND\n")
    return discover_model(repo)


def test_single_request_top_k_preserves_typed_inputs_and_checks_locally(tmp_path):
    pytest.importorskip("torch")
    base = _indirect(tmp_path)
    assert not base["ready"]
    requests = []

    def rank(messages, model):
        requests.append(messages)
        assert "NEVER_SEND" not in str(messages)
        assert len(messages[1]["content"].encode()) <= discovery_choices.MAX_TASK_BYTES
        return {"ranked_ids": [0, 1]}

    result = discovery_harness.discover_with_harness(tmp_path, None, base, provider="hybrid", call_fn=rank)
    assert len(requests) == 1
    assert result["model"]["input_shapes"] == [[4, 6], [4, 6]]
    assert result["model"]["input_dtypes"] == ["f32", "bool"]
    assert result["assistance"]["bindings_checked"] == 2
    assert result["assistance"]["gates"]["fx_preflight"] == "ok"


@pytest.mark.parametrize("registry_call, args, kwargs", [
    ('build_from_registry("production")', ["production"], {}),
    ('build_from_registry(name="baseline")', [], {"name": "baseline"}),
])
def test_observed_registry_binding_keeps_the_exact_branch_without_http(tmp_path, registry_call, args, kwargs):
    pytest.importorskip("torch")
    from compiler_exp.discovery_harness.corpus import get_case

    with get_case("multi_model_registry").materialized(tmp_path) as root:
        main = root / "main.py"
        main.write_text(main.read_text().replace('build_from_registry("production")', registry_call))
        base = discover_model(root)
        result = discovery_harness.discover_with_harness(
            root, None, base, provider="nemotron", call_fn=lambda *_: pytest.fail("unexpected hosted ranking"),
        )
    assert result["model"]["factory"] == "build_from_registry"
    assert result["model"].get("factory_args", []) == args
    assert result["model"].get("factory_kwargs", {}) == kwargs
    assert result["assistance"]["provider"] == "observed_call"
    assert result["assistance"]["provider_rounds"] == 0
    assert result["assistance"]["gates"]["fx_preflight"] == "ok"


def test_failed_observed_call_never_offers_a_different_unobserved_model(tmp_path, monkeypatch):
    source = tmp_path / "model.py"
    source.write_text(
        "import torch\n"
        "class Real(torch.nn.Module):\n"
        "    def forward(self, x): return x.sort()[0]\n"
        "class Other(torch.nn.Module):\n"
        "    def __init__(self): super().__init__(); self.fc = torch.nn.Linear(8, 2)\n"
        "    def forward(self, x): return self.fc(x)\n"
        "def entry():\n"
        "    model = Real()\n"
        "    model(torch.randn(4, 8))\n"
    )
    calls = []

    def unsupported(root, cfg):
        calls.append(cfg["factory"])
        return {"ok": False, "status": "failed", "errors": ["unsupported native model node sort"]}

    monkeypatch.setattr(discovery_harness, "run_local_fx_preflight", unsupported)
    base = discover_model(tmp_path)
    with pytest.raises(AssistError, match="unsupported native model node sort"):
        discovery_harness.discover_with_harness(
            tmp_path, None, base, provider="nemotron", call_fn=lambda *_: pytest.fail("unexpected hosted ranking"),
        )
    assert calls == ["Real"]


def test_no_unverified_cache_and_no_overrides(tmp_path, monkeypatch):
    base = _indirect(tmp_path)
    monkeypatch.setenv("OPENASSEMBLER_DISCOVERY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(discovery_assistant, "resolve_nvidia_api_key", lambda *_: pytest.fail("no network"))
    with pytest.raises(AssistError):
        discovery_harness.discover_with_harness(tmp_path, None, base, input_dtypes=["i64", "i64"])
    (tmp_path / "main.py").write_text("from net import Net\n")
    with pytest.raises(AssistError, match="missing_shape_evidence"):
        discovery_harness.discover_with_harness(tmp_path, None, {}, provider="hybrid")
    assert not (tmp_path / "cache").exists()


def test_no_raw_fx_feedback_or_repeating_failed_options(tmp_path, monkeypatch):
    base = _indirect(tmp_path)
    seen = []

    def reject(root, cfg):
        seen.append(cfg["input_shapes"])
        return {"ok": False, "status": "failed", "errors": ["NEVER_SEND"]}

    def first(messages, model):
        assert "NEVER_SEND" not in str(messages)
        task = json.loads(messages[1]["content"])
        return {"ranked_ids": [task["choices"][0]["id"]]}

    monkeypatch.setattr(discovery_harness, "run_local_fx_preflight", reject)
    with pytest.raises(AssistError, match="NEVER_SEND"):
        discovery_harness.discover_with_harness(tmp_path, None, base, call_fn=first)
    assert seen == [[[4, 5], [4, 6]], [[4, 6], [4, 6]]]


@pytest.mark.parametrize("mode", ["nemotron", "hybrid"])
@pytest.mark.parametrize("case,model,reason", [
    (6, "HybridMambaMoELM", "estimated model size"),
    (7, "BEVFusionNet", "points"),
])
def test_complex_repositories_stop_before_http_or_fx(case, model, reason, mode, monkeypatch):
    root = next((Path(__file__).resolve().parents[1] / "testcases").glob(f"{case:02d}_*"))
    base = discover_model(root)
    assert not base["ready"]
    assert base["scaffolding"]["factory"] == model
    monkeypatch.setattr(discovery_assistant, "resolve_nvidia_api_key", lambda *_: pytest.fail("no network"))
    monkeypatch.setattr(discovery_harness.subprocess, "run", lambda *a, **k: pytest.fail("no CPU worker"))
    with pytest.raises(AssistError, match=reason):
        discovery_harness.discover_with_harness(root, None, base, provider=mode, use_cache=False)


def test_distinguish_record_inputs_and_config_dict(tmp_path, monkeypatch, capsys):
    (tmp_path / "config.yaml").write_text("model:\n  width: 8\n")
    (tmp_path / "model.py").write_text(
        "import torch\nfrom dataclasses import dataclass\n"
        "@dataclass\nclass Sample:\n    first: torch.Tensor\n    second: torch.Tensor\n"
        "class Net(torch.nn.Module):\n"
        "    def __init__(self, cfg: dict): self.width = cfg['model']['width']\n"
        "    def forward(self, batch): return batch.first + batch.second\n"
        "class AuxiliaryLoss(torch.nn.Module):\n    def forward(self, x): return x.sum()\n"
    )
    monkeypatch.setattr(discovery_assistant, "resolve_nvidia_api_key", lambda *_: pytest.fail("no network"))
    assert main(["inspect", str(tmp_path), "--preflight", "--json", "--discovery-assistant", "hybrid"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert any("Sample (first, second)" in msg for msg in report["preflight"]["blockers"])
    assert report["model_discovery"]["assistance_error_code"] == "unsupported_interface"
    context = build_repo_context(tmp_path, None, {})
    cfg = LocalDiscoveryPolicy().rank(context, {})["candidates"][0]["model"]
    assert cfg["factory"] == "Net" and cfg["factory_args"] == [{"model": {"width": 8}}]
    assert "factory_config" not in cfg


@pytest.mark.parametrize("command", ["compile", "init"])
def test_dry_run_never_asks_for_nemotron_credentials(command, tmp_path, monkeypatch):
    _indirect(tmp_path)
    monkeypatch.setattr(discovery_assistant, "resolve_nvidia_api_key", lambda *_: pytest.fail("no network"))
    assert main([command, str(tmp_path), "--dry-run", "--discovery-assistant", "nemotron"]) == 1
    assert not (tmp_path / "openassembler.toml").exists()


def test_alternate_method_requires_public_symbol(tmp_path):
    (tmp_path / "net.py").write_text("class Net:\n    def forward_data(self, x): return x\n")
    draft = {"entrypoint": "net.py", "factory": "Net", "input_shapes": [[2, 3]]}
    for method in ("__init__", "other", "forward_missing", ["forward_data"]):
        ok, err, _ = discovery_harness.validate_gate1_static_security(
            dict(draft, forward_method=method), tmp_path, {"net.py"})
        assert not ok and "forward method" in err
    ok, _, cfg = discovery_harness.validate_gate1_static_security(
        dict(draft, forward_method="forward_data"), tmp_path, {"net.py"})
    assert ok and cfg["forward_method"] == "forward_data"
