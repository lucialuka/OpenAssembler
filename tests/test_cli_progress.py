"""Tests for the CLI compilation stage UI, worker stage protocol, and SSH streaming."""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import threading
import time

import pytest

from openassembler import build, transport
from openassembler.cli import build_parser
from openassembler.torchfront.archive import pack
from openassembler.ui import (
    PROGRESS_MODES,
    STAGE_MARKER,
    StageTracker,
    emit_worker_stage,
    parse_stage_line,
)
from openassembler.ui import progress as progress_mod
from openassembler.ui import repl


class _FakeTTY(io.StringIO):
    """In-memory text stream simulating an interactive TTY."""

    def isatty(self) -> bool:
        return True


def _clear_color_env(monkeypatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("OPENASSEMBLER_FORCE_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


# ---- stage protocol tests -----------------------------------------------------


def test_emit_and_parse_structured_stage_line():
    buf = io.StringIO()
    emit_worker_stage(
        "capture",
        "Capturing FX graph & deriving gradients",
        "done",
        detail="24 ops · 12 params · training",
        ms=412.75,
        stream=buf,
    )
    raw = buf.getvalue()
    assert raw.startswith(STAGE_MARKER)
    assert raw.endswith("\n")
    assert "▄" not in raw

    parsed = parse_stage_line(raw)
    assert parsed == {
        "id": "capture",
        "label": "Capturing FX graph & deriving gradients",
        "state": "done",
        "detail": "24 ops · 12 params · training",
        "ms": 412.75,
    }


def test_parse_stage_line_prefixed_legacy_and_invalid():
    # Modal-prefixed structured marker line
    prefixed = '[modal] @@OA_STAGE@@ {"id":"codegen","label":"Assembling SM80","state":"skip","detail":"cached"}\n'
    assert parse_stage_line(prefixed) == {
        "id": "codegen",
        "label": "Assembling SM80",
        "state": "skipped",
        "detail": "cached",
        "ms": None,
    }

    # Legacy [openassembler] lines
    legacy = parse_stage_line("[openassembler] Unpacking repository sources on the build worker\n")
    assert legacy is not None
    assert legacy["id"] == "unpack"
    assert legacy["state"] == "running"
    assert legacy["ms"] is None

    legacy_nemotron = parse_stage_line(
        "[openassembler] Connecting to NVIDIA Nemotron for model discovery (3 Python excerpts)\n"
    )
    assert legacy_nemotron is not None
    assert legacy_nemotron["id"] == "assist"
    assert "Nemotron" in (legacy_nemotron["detail"] or "")

    # Non-stage or malformed lines return None
    assert parse_stage_line("") is None
    assert parse_stage_line("plain output line\n") is None
    assert parse_stage_line("@@OA_STAGE@@ {not valid json}\n") is None
    assert parse_stage_line("@@OA_STAGE@@ [1, 2, 3]\n") is None
    assert parse_stage_line('@@OA_STAGE@@ {"label":"missing id"}\n') is None


# ---- StageTracker modes & invariants ------------------------------------------


def test_rich_tty_mode_renders_box_spinner_icons_and_footer(monkeypatch):
    _clear_color_env(monkeypatch)
    monkeypatch.setenv("OPENASSEMBLER_FORCE_COLOR", "1")
    tty = _FakeTTY()
    planned = [
        ("scan", "Scanning repository"),
        ("discover", "Discovering model contract"),
        ("codegen", "Assembling native SM80 kernels"),
        ("verify", "Verifying A100 vs CPU reference"),
    ]
    with StageTracker(
        title="Model Compile",
        target="examples/native_model",
        backend="modal · A100-40GB",
        mode="auto",
        stream=tty,
        planned_stages=planned,
        width=72,
    ) as tracker:
        assert tracker.mode == "rich"
        tracker.start("scan")
        tracker.done("scan", detail="8 files", ms=42.0)
        tracker.start("discover", detail="connecting to nemotron… (round 1/3)")
        time.sleep(0.18)  # allow spinner thread to tick at least once
        tracker.detail("discover", "identifying dtypes: [[4, 16]] i64 [0, 64]")
        tracker.done("discover", ms=210.0)
        tracker.warn("codegen", detail="cache miss · 9 kernels", ms=1400.0)
        tracker.skip("verify", detail="--verify not requested")
        tracker.finish(success=True, summary="Model compiled")

    out = tty.getvalue()
    assert "\033[" in out
    assert "\033[?25l" in out
    assert "\033[?25h" in out
    assert "╭─" in out and "╰" in out
    assert "OpenAssembler · Model Compile" in progress_mod._strip_ansi(out)
    assert "examples/native_model" in progress_mod._strip_ansi(out)
    assert "✓" in out
    assert "⚠" in out
    assert "─" in out
    assert "└─" in out
    assert "━" in out
    assert "Model compiled" in progress_mod._strip_ansi(out)
    assert "▄" not in out
    assert id(tty) not in progress_mod._HIDDEN_STREAMS
    assert tracker._spinner_thread is None


def test_plain_non_tty_no_color_and_dumb_term(monkeypatch):
    for scenario in ("non_tty", "no_color", "term_dumb", "explicit_plain"):
        _clear_color_env(monkeypatch)
        if scenario == "non_tty":
            stream = io.StringIO()
            mode = "auto"
        elif scenario == "no_color":
            monkeypatch.setenv("NO_COLOR", "1")
            stream = _FakeTTY()
            mode = "auto"
        elif scenario == "term_dumb":
            monkeypatch.setenv("TERM", "dumb")
            stream = _FakeTTY()
            mode = "auto"
        else:
            monkeypatch.setenv("OPENASSEMBLER_FORCE_COLOR", "1")
            stream = _FakeTTY()
            mode = "plain"

        with StageTracker(
            title="Compile",
            target="repo",
            backend="local",
            mode=mode,
            stream=stream,
        ) as tracker:
            assert tracker.mode == "plain"
            tracker.start("unpack", "Unpacking repository sources")
            tracker.detail("unpack", "5 file(s)")
            tracker.done("unpack", ms=120.0)
            tracker.skip("verify", detail="--verify not requested")
            tracker.fail("codegen", detail="unsupported op", ms=50.0)

        out = stream.getvalue()
        assert "\033" not in out
        assert "\r" not in out
        assert "▄" not in out
        assert "[✓] Unpacking repository sources (0.12s)" in out
        assert "└─ 5 file(s)" in out
        assert "[-] verify (skipped)" in out or "skipped" in out
        assert "[✗] codegen (0.05s)" in out
        assert "└─ unsupported op" in out


def test_quiet_mode_emits_nothing(monkeypatch):
    _clear_color_env(monkeypatch)
    monkeypatch.setenv("OPENASSEMBLER_FORCE_COLOR", "1")
    tty = _FakeTTY()
    with StageTracker(
        title="Compile",
        target="repo",
        backend="modal",
        mode="quiet",
        stream=tty,
        planned_stages=[("a", "Stage A")],
    ) as tracker:
        assert tracker.mode == "quiet"
        tracker.start("a", detail="working")
        tracker.done("a", ms=10.0)
        tracker("Scanning the repository...")
        tracker.finish(success=True)
    assert tty.getvalue() == ""


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="progress mode"):
        StageTracker(mode="fancy")
    assert PROGRESS_MODES == ("auto", "rich", "plain", "quiet")


@pytest.mark.parametrize("width", [20, 40, 60, 80, 120])
def test_rich_output_never_exceeds_terminal_width_or_emits_block_glyph(monkeypatch, width):
    _clear_color_env(monkeypatch)
    monkeypatch.setenv("OPENASSEMBLER_FORCE_COLOR", "1")
    monkeypatch.setattr(
        progress_mod.shutil,
        "get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((width, 24)),
    )
    tty = _FakeTTY()
    with StageTracker(
        title="Very Long Compilation Title For Narrow Terminals",
        target="some/deeply/nested/repository/path/with/model.py",
        backend="modal · A100-40GB-SXM4",
        mode="rich",
        stream=tty,
        planned_stages=[
            ("scan", "Scanning the entire repository for PyTorch modules"),
            ("discover", "Discovering entrypoint, input shapes, dtypes and custom ops"),
            ("codegen", "Assembling native SM80 A100 SASS kernels from PTX"),
            ("verify", "Verifying A100 execution against CPU reference"),
        ],
    ) as tracker:
        tracker.start("scan")
        tracker.done("scan", detail="42 files inspected across 7 packages", ms=85.0)
        tracker.start(
            "discover",
            detail="connecting to nvidia/nemotron-3.5-lightning-30b-a3b… (round 1/3)",
        )
        active_lines = tracker._build_rich_lines(width)
        for line in active_lines:
            assert "\n" not in line and "\r" not in line
            assert "▄" not in line
            assert progress_mod._display_width(line) <= width, (
                f"line overflowed width={width}: {progress_mod._strip_ansi(line)!r}"
            )
        tracker.done("discover", ms=310.0)
        tracker.fail("codegen", detail="register limit exceeded for fused attention kernel", ms=900.0)
        tracker.finish(success=False, summary="Compilation failed during native codegen")
        final_lines = tracker._build_rich_lines(width)
        for line in final_lines:
            assert "\n" not in line and "\r" not in line
            assert "▄" not in line
            assert progress_mod._display_width(line) <= width, (
                f"final line overflowed width={width}: {progress_mod._strip_ansi(line)!r}"
            )

    assert "▄" not in tty.getvalue()


@pytest.mark.parametrize("exc_cls", [RuntimeError, KeyboardInterrupt])
def test_cursor_always_restored_on_exception_and_interrupt(monkeypatch, exc_cls):
    _clear_color_env(monkeypatch)
    monkeypatch.setenv("OPENASSEMBLER_FORCE_COLOR", "1")
    tty = _FakeTTY()
    with pytest.raises(exc_cls):
        with StageTracker(title="Compile", mode="rich", stream=tty) as tracker:
            tracker.start("codegen", "Assembling native SM80 kernels")
            raise exc_cls("boom")

    out = tty.getvalue()
    assert "\033[?25l" in out
    assert out.endswith("\033[?25h")
    assert id(tty) not in progress_mod._HIDDEN_STREAMS
    assert tracker._spinner_thread is None
    plain = progress_mod._strip_ansi(out)
    assert ("Interrupted" if exc_cls is KeyboardInterrupt else "Failed") in plain


def test_backwards_compatible_callable_and_dynamic_stage_insertion(monkeypatch):
    _clear_color_env(monkeypatch)
    buf = io.StringIO()
    with StageTracker(
        mode="plain",
        stream=buf,
        planned_stages=[
            ("scan", "Scanning repository"),
            ("discover", "Discovering model contract"),
            ("validate", "Validating shapes & numerical policy"),
        ],
    ) as tracker:
        tracker("Scanning the repository to select a compiler frontend")
        tracker("Discovering the model entrypoint, input shapes and data types")
        tracker("Connecting to NVIDIA Nemotron for model discovery (2 Python excerpts)")
        tracker("Identifying input shapes and dtypes")
        tracker("Validating input shapes, data types and the numerical policy")

    # Dynamic stages ("assist", "inputs") should insert before pending "validate"
    ids = [s.id for s in tracker._stages]
    assert ids.index("scan") < ids.index("discover") < ids.index("assist") < ids.index("validate")
    out = buf.getvalue()
    assert "[✓] Scanning repository" in out
    assert "[✓] Assisted model discovery" in out
    assert "[✓] Validating shapes & numerical policy" in out
    assert "\033" not in out


def test_handle_worker_line_closes_worker_stage_on_first_structured_event():
    buf = io.StringIO()
    with StageTracker(mode="plain", stream=buf) as tracker:
        tracker.start("worker", "Starting modal build worker")
        assert tracker.handle_worker_line(
            '@@OA_STAGE@@ {"id":"unpack","label":"Unpacking sources","state":"running"}\n'
        )
        assert tracker._by_id["worker"].state == "done"
        assert tracker._by_id["unpack"].state == "running"
        assert tracker.handle_worker_line(
            '@@OA_STAGE@@ {"id":"unpack","label":"Unpacking sources","state":"done","detail":"4 file(s)","ms":25.0}\n'
        )
        assert tracker._by_id["unpack"].state == "done"
        assert not tracker.handle_worker_line("non-stage log line\n")


# ---- worker stage emission & preflight check_training -------------------------


def test_worker_compile_emits_structured_stages(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    from openassembler.modelfront import kernels as mf_kernels
    from openassembler.modelfront.frontend import load_config
    from openassembler.modelfront.worker import process

    (tmp_path / "model.py").write_text(
        "import torch\n"
        "def create_model():\n"
        "    return torch.nn.Linear(4, 2)\n"
    )
    (tmp_path / "openassembler.toml").write_text(
        '[model]\nentrypoint="model.py"\ninput_shapes=[[3, 4]]\nsass_listings=false\n'
    )
    config = load_config(tmp_path)

    def fake_build_bundle(plan, weights, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "plan.json").write_text(json.dumps(plan))
        (out_dir / "native-ledger.json").write_text(json.dumps({"kernels": {"k0": {}, "k1": {}}}))
        (out_dir / "model-cache-result.json").write_text(json.dumps({"hit": False, "source_builds": []}))
        return {"kernels": {"k0": {}, "k1": {}}}

    monkeypatch.setattr(mf_kernels, "build_bundle", fake_build_bundle)
    source_blob = pack({p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()})
    result = process({
        "action": "compile",
        "config": config,
        "source": base64.b64encode(source_blob).decode(),
        "source_digest": "stage-test",
        "progress": True,
        "verify": False,
    })
    assert "error" not in result, result.get("error")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "▄" not in captured.err

    events = [parse_stage_line(line) for line in captured.err.splitlines()]
    events = [ev for ev in events if ev is not None]
    by_id: dict[str, list[dict]] = {}
    for ev in events:
        by_id.setdefault(ev["id"], []).append(ev)

    expected_ids = [
        "unpack",
        "factory",
        "inputs",
        "capture",
        "plan",
        "codegen",
        "repo_kernels",
        "verify",
        "package",
    ]
    for sid in expected_ids:
        assert sid in by_id, f"missing worker stage {sid}"

    assert by_id["unpack"][-1]["state"] == "done"
    assert "file(s)" in (by_id["unpack"][-1]["detail"] or "")
    assert by_id["factory"][-1]["state"] == "done"
    assert "model.py:create_model" in (by_id["factory"][-1]["detail"] or "")
    assert "[[3, 4]] f32" in (by_id["inputs"][-1]["detail"] or "")
    assert by_id["capture"][-1]["state"] == "done"
    assert "ops" in (by_id["capture"][-1]["detail"] or "")
    assert by_id["codegen"][-1]["state"] == "done"
    assert "cache miss" in (by_id["codegen"][-1]["detail"] or "")
    assert "2 kernel(s)" in (by_id["codegen"][-1]["detail"] or "")
    assert by_id["repo_kernels"][-1]["state"] == "skipped"
    assert by_id["verify"][-1]["state"] == "skipped"
    assert by_id["package"][-1]["state"] == "done"

    # Feed all stderr lines through StageTracker and verify clean consumption
    ui_buf = io.StringIO()
    with StageTracker(mode="plain", stream=ui_buf) as tracker:
        for line in captured.err.splitlines():
            assert tracker.handle_worker_line(line)
    assert "[✓] Assembling native SM80 A100 kernels" in ui_buf.getvalue()


def test_worker_preflight_check_training_contract(tmp_path):
    pytest.importorskip("torch")
    from openassembler.modelfront.frontend import load_config
    from openassembler.modelfront.worker import process

    # 1. Custom torch.autograd.Function in training mode
    repo_ag = tmp_path / "autograd_repo"
    repo_ag.mkdir()
    (repo_ag / "model.py").write_text(
        "import torch\n"
        "class ScaleFn(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def forward(ctx, x):\n"
        "        return x * 2.0\n"
        "    @staticmethod\n"
        "    def backward(ctx, grad):\n"
        "        return grad * 2.0\n"
        "class Net(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.lin = torch.nn.Linear(4, 2)\n"
        "    def forward(self, x):\n"
        "        return ScaleFn.apply(self.lin(x))\n"
        "def create_model():\n"
        "    return Net()\n"
    )
    (repo_ag / "openassembler.toml").write_text(
        '[model]\nentrypoint="model.py"\ninput_shapes=[[2, 4]]\nmode="training"\n'
    )
    cfg_ag = load_config(repo_ag)

    # Without check_training: existing keys and behavior preserved
    plain_res = process({"action": "preflight", "source_root": str(repo_ag), "config": cfg_ag})
    assert set(plain_res.keys()) == {"ok", "errors", "warnings", "detected"}
    assert plain_res["ok"] is True

    # With check_training=True: training contract rejects unhandled autograd.Function
    strict_res = process({
        "action": "preflight",
        "source_root": str(repo_ag),
        "config": cfg_ag,
        "check_training": True,
    })
    assert strict_res["ok"] is False
    assert any("autograd.Function" in err for err in strict_res["errors"])

    # Setting autograd_functions="differentiate" makes check_training pass
    fixed_res = process({
        "action": "preflight",
        "source_root": str(repo_ag),
        "config": {**cfg_ag, "autograd_functions": "differentiate"},
        "check_training": True,
    })
    assert fixed_res["ok"] is True

    # 2. Multi-output dict model without output_key fails check_training
    repo_dict = tmp_path / "dict_repo"
    repo_dict.mkdir()
    (repo_dict / "model.py").write_text(
        "import torch\n"
        "class Net(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.a = torch.nn.Linear(4, 2)\n"
        "        self.b = torch.nn.Linear(4, 2)\n"
        "    def forward(self, x):\n"
        "        return {'logits': self.a(x), 'aux': self.b(x)}\n"
        "def create_model():\n"
        "    return Net()\n"
    )
    (repo_dict / "openassembler.toml").write_text(
        '[model]\nentrypoint="model.py"\ninput_shapes=[[2, 4]]\nmode="training"\n'
    )
    cfg_dict = load_config(repo_dict)
    dict_fail = process({
        "action": "preflight",
        "source_root": str(repo_dict),
        "config": cfg_dict,
        "check_training": True,
    })
    assert dict_fail["ok"] is False
    assert any("output_key" in err for err in dict_fail["errors"])

    dict_ok = process({
        "action": "preflight",
        "source_root": str(repo_dict),
        "config": {**cfg_dict, "output_key": "logits"},
        "check_training": True,
    })
    assert dict_ok["ok"] is True


# ---- transport.ssh_request on_line streaming ----------------------------------


def test_ssh_request_on_line_streaming_success_and_diagnostics(tmp_path, monkeypatch):
    req, res = tmp_path / "request.json", tmp_path / "result.json"
    req.write_text("{}")

    def fake_run(cmd, **kw):
        if cmd[0] == "scp" and str(res) == cmd[-1]:
            res.write_text('{"ok": true}')
        return subprocess.CompletedProcess(
            cmd,
            0,
            "/tmp/openassembler_request_stream01\n" if cmd[-1].startswith("mktemp") else "",
        )

    class FakePopen:
        def __init__(self, lines, returncode=0):
            self.stdout = io.StringIO("".join(lines))
            self._rc = returncode
            self.killed = False

        def wait(self, timeout=None):
            return self._rc

        def poll(self):
            return self._rc

        def kill(self):
            self.killed = True

    monkeypatch.setattr(transport.shutil, "which", lambda _: "/usr/bin/ssh")
    monkeypatch.setattr(subprocess, "run", fake_run)

    # Success path: every line delivered to on_line
    stream_lines = [
        '@@OA_STAGE@@ {"id":"unpack","label":"Unpacking","state":"running"}\n',
        '@@OA_STAGE@@ {"id":"unpack","label":"Unpacking","state":"done","ms":15.0}\n',
        "worker info line\n",
    ]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakePopen(stream_lines, 0))
    seen: list[str] = []
    transport.ssh_request(
        "user@a100",
        req,
        res,
        pack({}),
        "openassembler.modelfront.worker",
        60,
        live=True,
        on_line=seen.append,
    )
    assert seen == stream_lines
    assert json.loads(res.read_text()) == {"ok": True}

    # Failure path: stage lines excluded from diagnostic error, real error retained
    fail_lines = [
        '@@OA_STAGE@@ {"id":"capture","label":"Capturing","state":"running"}\n',
        "RuntimeError: specific GPU diagnostic message\n",
    ]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakePopen(fail_lines, 1))
    seen_fail: list[str] = []
    with pytest.raises(transport.TransportError) as exc_info:
        transport.ssh_request(
            "user@a100",
            req,
            res,
            pack({}),
            "openassembler.modelfront.worker",
            60,
            live=True,
            on_line=seen_fail.append,
        )
    assert seen_fail == fail_lines
    assert "specific GPU diagnostic message" in str(exc_info.value)
    assert STAGE_MARKER not in str(exc_info.value)


def test_ssh_request_streaming_timeout_kills_subprocess(tmp_path, monkeypatch):
    req, res = tmp_path / "request.json", tmp_path / "result.json"
    req.write_text("{}")

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd,
            0,
            "/tmp/openassembler_request_timeout1\n" if cmd[-1].startswith("mktemp") else "",
        )

    class HangingStream:
        def __init__(self, release: threading.Event):
            self._release = release

        def __iter__(self):
            return self

        def __next__(self):
            self._release.wait(timeout=2.0)
            raise StopIteration

        def close(self):
            self._release.set()

    killed_flag = {"killed": False}

    class HangingPopen:
        def __init__(self, *args, **kwargs):
            self._release = threading.Event()
            self.stdout = HangingStream(self._release)

        def kill(self):
            killed_flag["killed"] = True
            self._release.set()

        def poll(self):
            return -9 if killed_flag["killed"] else None

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(transport.shutil, "which", lambda _: "/usr/bin/ssh")
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", HangingPopen)

    with pytest.raises(transport.TransportError, match="timed out"):
        transport._run_streaming(["ssh", "a100", "sleep"], timeout=0.1, host="a100", on_line=lambda _: None)
    assert killed_flag["killed"] is True


# ---- REPL completions & build stage hook --------------------------------------


def test_repl_completions_for_progress_and_discovery_assistant():
    parser = build_parser()
    prog_all = repl.completion_candidates("compile --progress ", "", parser)
    assert set(prog_all) == {"auto ", "rich ", "plain ", "quiet "}
    assert repl.completion_candidates("compile --progress r", "r", parser) == ["rich "]

    assist_all = repl.completion_candidates("compile --discovery-assistant ", "", parser)
    assert set(assist_all) == {"local ", "nemotron ", "ollama ", "hybrid "}
    assert repl.completion_candidates("compile --discovery-assistant ne", "ne", parser) == ["nemotron "]
    assert repl.completion_candidates("compile --discovery-assistant hy", "hy", parser) == ["hybrid "]


def test_build_compile_paths_optional_stage_hook_preserves_default(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("not a kernel")
    events: list[tuple] = []
    res = build.compile_paths(
        bad,
        tmp_path / "out",
        build.Options(),
        stage_cb=lambda sid, label, state, detail=None, ms=None: events.append((sid, state)),
    )
    assert res.rc == 1
    assert ("discover", "running") in events
    assert ("discover", "failed") in events


def test_live_checklist_does_not_scroll_above_short_terminal(monkeypatch):
    _clear_color_env(monkeypatch)
    monkeypatch.setenv("OPENASSEMBLER_FORCE_COLOR", "1")
    monkeypatch.setattr(progress_mod.shutil, "get_terminal_size", lambda fallback: os.terminal_size((72, 8)))
    tty = _FakeTTY()
    with StageTracker(title="Compile", mode="rich", stream=tty,
                      planned_stages=[(str(i), f"stage {i}") for i in range(20)]) as tracker:
        for i in range(20):
            tracker.start(str(i), detail="compiling")
            assert tracker._rendered_lines < 8
            tracker.done(str(i))
        tracker.finish(success=True)
    # Only the final frame may scroll. It retains every stage for copying.
    final = progress_mod._strip_ansi(tty.getvalue().split("\033[J")[-1])
    assert "stage 0" in final and "stage 19" in final
