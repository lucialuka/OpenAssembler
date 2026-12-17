"""Live compilation stage progress UI and structured worker stage protocol.

Uses only the Python standard library. Defaults to ``sys.stderr`` so ``stdout``
remains clean for ``--json`` and machine-readable outputs. Never emits the
welcome block-art glyph (``▄``).
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from typing import Any

from openassembler.ui.colors import supports_color

STAGE_MARKER = "@@OA_STAGE@@ "
PROGRESS_MODES = ("auto", "rich", "plain", "quiet")
SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

_LEGACY_PREFIX = "[openassembler] "
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")

_CANONICAL_STATES = frozenset({"pending", "running", "done", "skipped", "warn", "failed"})
_STATE_ALIASES = {
    "pending": "pending",
    "queued": "pending",
    "running": "running",
    "active": "running",
    "start": "running",
    "done": "done",
    "ok": "done",
    "complete": "done",
    "completed": "done",
    "passed": "done",
    "skip": "skipped",
    "skipped": "skipped",
    "warn": "warn",
    "warning": "warn",
    "fail": "failed",
    "failed": "failed",
    "error": "failed",
}

# ANSI styling matching openassembler/ui/banner.py (cyan / white / slate).
_RESET = "\033[0m"
_BOLD_WHITE = "\033[1;97m"
_CYAN = "\033[36m"
_BRIGHT_CYAN = "\033[1;96m"
_GREEN = "\033[32m"
_BOLD_GREEN = "\033[1;32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_BOLD_RED = "\033[1;31m"
_DIM = "\033[90m"
_WHITE = "\033[37m"

_HIDE_CURSOR = "\033[?25l"
_SHOW_CURSOR = "\033[?25h"

# Process-wide registry of streams with a hidden cursor so atexit always restores
# terminal state even on abrupt termination.
_HIDDEN_LOCK = threading.Lock()
_HIDDEN_STREAMS: dict[int, Any] = {}


def _restore_all_cursors() -> None:
    with _HIDDEN_LOCK:
        streams = list(_HIDDEN_STREAMS.values())
        _HIDDEN_STREAMS.clear()
    for stream in streams:
        try:
            stream.write(_SHOW_CURSOR)
            stream.flush()
        except Exception:
            pass


atexit.register(_restore_all_cursors)


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _sanitize_inline(text: str) -> str:
    cleaned = _ANSI_RE.sub("", str(text))
    cleaned = _CTRL_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def _char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def _display_width(text: str) -> int:
    return sum(_char_width(ch) for ch in _strip_ansi(text))


def _truncate(text: str, max_cols: int) -> str:
    clean = _sanitize_inline(text)
    if max_cols <= 0:
        return ""
    if _display_width(clean) <= max_cols:
        return clean
    if max_cols == 1:
        return "…"
    out: list[str] = []
    width = 0
    limit = max_cols - 1
    for ch in clean:
        cw = _char_width(ch)
        if width + cw > limit:
            break
        out.append(ch)
        width += cw
    return "".join(out) + "…"


def _format_elapsed(seconds: float, *, live: bool = False) -> str:
    seconds = max(0.0, float(seconds))
    if seconds >= 60.0:
        mins = int(seconds // 60)
        rem = seconds - mins * 60
        return f"{mins}m {int(rem):02d}s" if live else f"{mins}m {rem:04.1f}s"
    return f"{seconds:.1f}s" if live else f"{seconds:.2f}s"


def _normalize_state(state: str | None) -> str:
    if not isinstance(state, str):
        return "running"
    return _STATE_ALIASES.get(state.strip().lower(), "running")


def _slug(text: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return "_".join(tokens[:4]) or "stage"


def _classify_stage_message(message: str) -> tuple[str, str, str | None]:
    """Map human stage messages to (stage_id, label, optional detail)."""
    clean = _sanitize_inline(message)
    low = clean.lower()

    if low.startswith("scanning "):
        return "scan", "Scanning repository", None
    if low.startswith("reading the model configuration") or low.startswith("reading configuration"):
        return "config", "Reading model configuration", None
    if low.startswith("using local discovery for the dry run"):
        return "discover", "Discovering model contract", "local dry-run"
    if low.startswith("discovering "):
        return "discover", "Discovering model contract", None
    if "nemotron" in low or low.startswith("connecting to "):
        return "assist", "Assisted model discovery", clean
    if low.startswith("running local ml") or low.startswith("scoring local") or low.startswith("assisted discovery"):
        return "assist", "Assisted model discovery", clean
    if low.startswith("identifying"):
        if any(tok in low for tok in ("input", "tensor", "shape", "dtype")):
            return "inputs", "Identifying & preparing typed inputs", clean
        return "identify", "Identifying model contract", clean
    if low.startswith("checking the proposed model contract") or "preflight" in low:
        return "preflight", "Verifying model contract locally", None
    if low.startswith("validating and publishing") or low.startswith("publishing "):
        return "publish", "Validating & publishing bundle", None
    if low.startswith("validating input shapes") or low.startswith("validating "):
        return "validate", "Validating shapes & numerical policy", None
    if low.startswith("collecting repository sources"):
        return "collect", "Collecting repository sources", None
    if low.startswith("starting the ") and "worker" in low:
        return "worker", clean, None
    if low.startswith("unpacking repository sources"):
        return "unpack", "Unpacking repository sources", None
    if low.startswith("constructing the model") or low.startswith("constructing model"):
        return "factory", "Constructing model on CPU", None
    if low.startswith("preparing tensors"):
        return "inputs", "Identifying & preparing typed inputs", None
    if low.startswith("capturing the model graph") or low.startswith("capturing fx graph"):
        return "capture", "Capturing FX graph & gradients", None
    if low.startswith("planning graph storage") or low.startswith("planning storage"):
        return "plan", "Planning storage & kernel schedule", None
    if low.startswith("building or reusing native") or low.startswith("assembling native"):
        return "codegen", "Assembling native SM80 kernels", None
    if low.startswith("compiling repository"):
        return "repo_kernels", "Compiling repository kernels", None
    if low.startswith("verifying a100") or low.startswith("verifying "):
        return "verify", "Verifying A100 vs CPU reference", None
    if low.startswith("packaging the model") or low.startswith("packaging "):
        return "package", "Packaging model bundle & report", None
    return _slug(clean), clean, None


def emit_worker_stage(
    stage_id: str,
    label: str,
    state: str = "running",
    *,
    detail: str | None = None,
    ms: float | None = None,
    stream=None,
) -> None:
    """Emit one compact structured worker stage line and flush immediately."""
    target = sys.stderr if stream is None else stream
    payload: dict[str, Any] = {
        "id": str(stage_id),
        "label": str(label),
        "state": str(state),
    }
    if detail is not None:
        payload["detail"] = str(detail)
    if ms is not None and type(ms) in (int, float) and math.isfinite(float(ms)):
        payload["ms"] = round(max(0.0, float(ms)), 3)
    line = f"{STAGE_MARKER}{json.dumps(payload, separators=(',', ':'))}\n"
    target.write(line)
    if hasattr(target, "flush"):
        target.flush()


def parse_stage_line(line: str) -> dict[str, Any] | None:
    """Parse ``@@OA_STAGE@@ {...}`` JSON or legacy ``[openassembler] <msg>``."""
    if not isinstance(line, str) or not line.strip():
        return None
    marker_idx = line.find(STAGE_MARKER)
    if marker_idx != -1:
        raw = line[marker_idx + len(STAGE_MARKER):].strip()
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        stage_id = data.get("id")
        if not isinstance(stage_id, str) or not stage_id.strip():
            return None
        label = data.get("label")
        label_str = label if isinstance(label, str) and label.strip() else stage_id
        state = _normalize_state(data.get("state"))
        raw_detail = data.get("detail")
        detail = str(raw_detail) if raw_detail is not None else None
        raw_ms = data.get("ms")
        ms: float | None = None
        if type(raw_ms) in (int, float) and math.isfinite(float(raw_ms)) and float(raw_ms) >= 0.0:
            ms = float(raw_ms)
        return {
            "id": stage_id.strip(),
            "label": label_str,
            "state": state,
            "detail": detail,
            "ms": ms,
        }

    cleaned = _strip_ansi(line).strip()
    if cleaned.startswith(_LEGACY_PREFIX):
        msg = cleaned[len(_LEGACY_PREFIX):].strip()
        if not msg:
            return None
        stage_id, label, detail = _classify_stage_message(msg)
        return {
            "id": stage_id,
            "label": label,
            "state": "running",
            "detail": detail,
            "ms": None,
        }
    return None


@dataclass
class _Stage:
    id: str
    label: str
    state: str = "pending"
    detail: str | None = None
    started_at: float | None = None
    elapsed_s: float | None = None


def _resolve_mode(mode: str, stream) -> str:
    if mode not in PROGRESS_MODES:
        raise ValueError(f"progress mode must be one of {', '.join(PROGRESS_MODES)}")
    if mode == "quiet":
        return "quiet"
    if mode == "plain":
        return "plain"
    if mode == "rich":
        if os.environ.get("NO_COLOR") is not None or os.environ.get("TERM") == "dumb":
            return "plain"
        return "rich"
    return "rich" if supports_color(stream) else "plain"


class StageTracker:
    """Animated checklist progress renderer for compilation stages.

    Supports three resolved rendering modes:
    - ``rich``: rounded header box, live Braille spinner, elapsed times,
      progress bar, and width-clamped ANSI redraws on ``sys.stderr``.
    - ``plain``: sequential plain-text checklist lines with zero ANSI codes
      and zero carriage returns (for pipes, CI, ``NO_COLOR``, ``TERM=dumb``).
    - ``quiet``: produces no output.
    """

    def __init__(
        self,
        *,
        title: str = "Compile",
        target: str = "",
        backend: str | None = None,
        mode: str = "auto",
        stream=None,
        planned_stages: list[tuple[str, str]] | None = None,
        width: int | None = None,
    ) -> None:
        self.title = str(title)
        self.target = str(target)
        self.backend = str(backend) if backend is not None else None
        self.requested_mode = mode
        self._stream = sys.stderr if stream is None else stream
        self.mode = _resolve_mode(mode, self._stream)
        self._explicit_width = width

        self._lock = threading.RLock()
        self._stages: list[_Stage] = []
        self._by_id: dict[str, _Stage] = {}
        self._started_at = time.monotonic()
        self._finished = False
        self._success = True
        self._summary: str | None = None

        self._rendered_lines = 0
        self._spinner_idx = 0
        self._stop_event = threading.Event()
        self._spinner_thread: threading.Thread | None = None
        self._cursor_hidden = False
        self._in_context = False
        self._plain_last_detail: dict[str, str] = {}

        for stage_id, label in planned_stages or ():
            self.register(stage_id, label)

    def __enter__(self) -> StageTracker:
        with self._lock:
            self._in_context = True
            self._started_at = time.monotonic()
            if self.mode == "rich":
                self._hide_cursor()
                if self._stages:
                    self._render_rich()
                self._start_spinner()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            self._stop_spinner()
            with self._lock:
                if not self._finished:
                    if exc_type is None:
                        any_failed = any(s.state == "failed" for s in self._stages)
                        self.finish(success=not any_failed)
                    elif issubclass(exc_type, KeyboardInterrupt):
                        self.finish(success=False, summary="Interrupted")
                    else:
                        self.finish(success=False, summary="Failed")
        finally:
            self._restore_cursor()
            self._in_context = False
        return False

    # ---- stage mutation API ---------------------------------------------------

    def register(self, stage_id: str, label: str) -> None:
        with self._lock:
            if stage_id in self._by_id:
                if self._by_id[stage_id].state == "pending":
                    self._by_id[stage_id].label = str(label)
                return
            stage = _Stage(id=str(stage_id), label=str(label), state="pending")
            self._stages.append(stage)
            self._by_id[stage.id] = stage

    def _get_or_insert(self, stage_id: str, label: str | None = None) -> _Stage:
        stage_id = str(stage_id)
        existing = self._by_id.get(stage_id)
        if existing is not None:
            if label:
                existing.label = str(label)
            return existing
        stage = _Stage(id=stage_id, label=str(label or stage_id), state="pending")
        insert_at = next((i for i, s in enumerate(self._stages) if s.state == "pending"), len(self._stages))
        self._stages.insert(insert_at, stage)
        self._by_id[stage_id] = stage
        return stage

    def start(self, stage_id: str, label: str | None = None, *, detail: str | None = None) -> None:
        with self._lock:
            if self._finished:
                return
            stage = self._get_or_insert(stage_id, label)
            already_running = stage.state == "running"
            stage.state = "running"
            if stage.started_at is None:
                stage.started_at = time.monotonic()
            stage.elapsed_s = None
            if detail is not None:
                stage.detail = str(detail)
            if self.mode == "rich":
                self._render_rich()
            elif self.mode == "plain":
                if not already_running:
                    self._write_plain(f"[…] {_sanitize_inline(stage.label)}")
                if detail is not None:
                    self._write_plain_detail(stage.id, detail)

    def detail(self, stage_id: str, text: str) -> None:
        with self._lock:
            if self._finished:
                return
            stage = self._get_or_insert(stage_id)
            if stage.state == "pending":
                stage.state = "running"
                stage.started_at = time.monotonic()
            stage.detail = str(text)
            if self.mode == "rich":
                self._render_rich()
            elif self.mode == "plain":
                self._write_plain_detail(stage.id, text)

    def done(self, stage_id: str, *, detail: str | None = None, ms: float | None = None) -> None:
        with self._lock:
            if self._finished:
                return
            stage = self._get_or_insert(stage_id)
            stage.state = "done"
            stage.elapsed_s = self._compute_elapsed(stage, ms)
            if detail is not None:
                stage.detail = str(detail)
            if self.mode == "rich":
                self._render_rich()
            elif self.mode == "plain":
                dur = f" ({_format_elapsed(stage.elapsed_s)})" if stage.elapsed_s is not None else ""
                self._write_plain(f"[✓] {_sanitize_inline(stage.label)}{dur}")
                if detail is not None:
                    self._write_plain_detail(stage.id, detail)

    def skip(self, stage_id: str, *, detail: str | None = None) -> None:
        with self._lock:
            if self._finished:
                return
            stage = self._get_or_insert(stage_id)
            stage.state = "skipped"
            stage.elapsed_s = None
            if detail is not None:
                stage.detail = str(detail)
            if self.mode == "rich":
                self._render_rich()
            elif self.mode == "plain":
                self._write_plain(f"[-] {_sanitize_inline(stage.label)} (skipped)")
                if detail is not None:
                    self._write_plain_detail(stage.id, detail)

    def warn(self, stage_id: str, *, detail: str | None = None, ms: float | None = None) -> None:
        with self._lock:
            if self._finished:
                return
            stage = self._get_or_insert(stage_id)
            stage.state = "warn"
            stage.elapsed_s = self._compute_elapsed(stage, ms) if (ms is not None or stage.started_at is not None) else None
            if detail is not None:
                stage.detail = str(detail)
            if self.mode == "rich":
                self._render_rich()
            elif self.mode == "plain":
                dur = f" ({_format_elapsed(stage.elapsed_s)})" if stage.elapsed_s is not None else ""
                self._write_plain(f"[!] {_sanitize_inline(stage.label)}{dur}")
                if detail is not None:
                    self._write_plain_detail(stage.id, detail)

    def fail(self, stage_id: str, *, detail: str | None = None, ms: float | None = None) -> None:
        with self._lock:
            if self._finished:
                return
            stage = self._get_or_insert(stage_id)
            stage.state = "failed"
            stage.elapsed_s = self._compute_elapsed(stage, ms) if (ms is not None or stage.started_at is not None) else None
            if detail is not None:
                stage.detail = str(detail)
            if self.mode == "rich":
                self._render_rich()
            elif self.mode == "plain":
                dur = f" ({_format_elapsed(stage.elapsed_s)})" if stage.elapsed_s is not None else ""
                self._write_plain(f"[✗] {_sanitize_inline(stage.label)}{dur}")
                if detail is not None:
                    self._write_plain_detail(stage.id, detail)

    def handle_worker_line(self, line: str) -> bool:
        """Consume a worker output line if it encodes a stage event."""
        parsed = parse_stage_line(line)
        if parsed is None:
            return False
        is_legacy = STAGE_MARKER not in line
        stage_id = parsed["id"]
        label = parsed["label"]
        state = parsed["state"]
        detail = parsed["detail"]
        ms = parsed["ms"]

        with self._lock:
            if self._finished:
                return True
            if state == "running":
                # Legacy lines have no explicit completion event; close the
                # previous running stage when advancing to a new stage.
                if is_legacy:
                    self._complete_other_running(except_id=stage_id)
                elif stage_id != "worker" and "worker" in self._by_id and self._by_id["worker"].state == "running":
                    # Once the build worker emits its first structured stage,
                    # worker startup has completed.
                    self.done("worker")
                self.start(stage_id, label, detail=detail)
            elif state == "done":
                self._get_or_insert(stage_id, label)
                self.done(stage_id, detail=detail, ms=ms)
            elif state == "skipped":
                self._get_or_insert(stage_id, label)
                self.skip(stage_id, detail=detail)
            elif state == "warn":
                self._get_or_insert(stage_id, label)
                self.warn(stage_id, detail=detail, ms=ms)
            elif state == "failed":
                self._get_or_insert(stage_id, label)
                self.fail(stage_id, detail=detail, ms=ms)
            elif state == "pending":
                self.register(stage_id, label)
                if self.mode == "rich":
                    self._render_rich()
        return True

    def __call__(self, message: str) -> None:
        """Backwards-compatible plain string callback interface."""
        if not isinstance(message, str) or not message.strip():
            return
        if self.handle_worker_line(message):
            return
        stage_id, label, detail = _classify_stage_message(message)
        with self._lock:
            if self._finished:
                return
            self._complete_other_running(except_id=stage_id)
            existing = self._by_id.get(stage_id)
            if existing is not None and existing.state == "running":
                if detail is not None:
                    self.detail(stage_id, detail)
                elif label != existing.label:
                    self.detail(stage_id, label)
            else:
                self.start(stage_id, label, detail=detail)

    def finish(self, success: bool = True, summary: str | None = None) -> None:
        self._stop_spinner()
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self._success = bool(success)
            self._summary = str(summary) if summary is not None else None
            now = time.monotonic()
            for stage in self._stages:
                if stage.state == "running":
                    stage.state = "done" if self._success else "failed"
                    stage.elapsed_s = max(0.0, now - stage.started_at) if stage.started_at is not None else 0.0
                    if self.mode == "plain":
                        mark = "✓" if self._success else "✗"
                        dur = f" ({_format_elapsed(stage.elapsed_s)})"
                        self._write_plain(f"[{mark}] {_sanitize_inline(stage.label)}{dur}")
            if self.mode == "rich":
                self._render_rich()
            elif self.mode == "plain" and (self._stages or self._summary):
                total = _format_elapsed(now - self._started_at)
                badge = "✓" if self._success else "✗"
                text = _sanitize_inline(self._summary or ("Complete" if self._success else "Failed"))
                self._write_plain(f"[{badge}] {text} ({total})")
        self._restore_cursor()

    # ---- internals ------------------------------------------------------------

    def _compute_elapsed(self, stage: _Stage, ms: float | None) -> float:
        if ms is not None and type(ms) in (int, float) and math.isfinite(float(ms)):
            return max(0.0, float(ms) / 1000.0)
        if stage.started_at is not None:
            return max(0.0, time.monotonic() - stage.started_at)
        return 0.0

    def _complete_other_running(self, *, except_id: str) -> None:
        for stage in self._stages:
            if stage.id != except_id and stage.state == "running":
                self.done(stage.id)

    def _start_spinner(self) -> None:
        if self._spinner_thread is not None or self._finished:
            return
        self._stop_event.clear()

        def _tick() -> None:
            while not self._stop_event.wait(0.08):
                with self._lock:
                    if self._finished:
                        return
                    self._spinner_idx = (self._spinner_idx + 1) % len(SPINNER_FRAMES)
                    if any(s.state == "running" for s in self._stages):
                        self._render_rich()

        thread = threading.Thread(target=_tick, name="oa-stage-spinner", daemon=True)
        self._spinner_thread = thread
        thread.start()

    def _stop_spinner(self) -> None:
        self._stop_event.set()
        thread = self._spinner_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._spinner_thread = None

    def _hide_cursor(self) -> None:
        if self._cursor_hidden or self.mode != "rich":
            return
        try:
            self._stream.write(_HIDE_CURSOR)
            if hasattr(self._stream, "flush"):
                self._stream.flush()
            self._cursor_hidden = True
            with _HIDDEN_LOCK:
                _HIDDEN_STREAMS[id(self._stream)] = self._stream
        except Exception:
            self._cursor_hidden = False

    def _restore_cursor(self) -> None:
        if not self._cursor_hidden:
            return
        self._cursor_hidden = False
        with _HIDDEN_LOCK:
            _HIDDEN_STREAMS.pop(id(self._stream), None)
        try:
            self._stream.write(_SHOW_CURSOR)
            if hasattr(self._stream, "flush"):
                self._stream.flush()
        except Exception:
            pass

    def _terminal_width(self) -> int:
        if self._explicit_width is not None:
            return max(20, int(self._explicit_width))
        return max(20, shutil.get_terminal_size((80, 24)).columns)

    def _write_plain(self, line: str) -> None:
        self._stream.write(line + "\n")
        if hasattr(self._stream, "flush"):
            self._stream.flush()

    def _write_plain_detail(self, stage_id: str, text: str) -> None:
        clean = _sanitize_inline(text)
        if not clean or self._plain_last_detail.get(stage_id) == clean:
            return
        self._plain_last_detail[stage_id] = clean
        self._write_plain(f"    └─ {clean}")

    def _build_rich_lines(self, cols: int) -> list[str]:
        cols = max(20, cols)
        box_w = min(cols, 78)
        now = time.monotonic()
        lines: list[str] = []

        # 1. Compact rounded header box matching openassembler/ui/banner.py
        raw_header = f"OpenAssembler · {self.title}" if self.title else "OpenAssembler"
        if _display_width(raw_header) > box_w - 6 and box_w < 28:
            raw_header = f"OA · {self.title}" if self.title else "OA"
        shown_header = _truncate(raw_header, max(1, box_w - 6))
        dash_fill = max(1, box_w - 5 - _display_width(shown_header))
        lines.append(
            f"{_CYAN}╭─ {_RESET}{_BOLD_WHITE}{shown_header}{_RESET}"
            f"{_CYAN} {'─' * dash_fill}╮{_RESET}"
        )

        meta_parts = [_sanitize_inline(p) for p in (self.target, self.backend) if p and _sanitize_inline(p)]
        if meta_parts:
            inner = box_w - 4
            sep = " · "
            combined = _truncate(sep.join(meta_parts), inner)
            pad = max(0, inner - _display_width(combined))
            if len(meta_parts) == 2 and sep in combined:
                left, _, right = combined.partition(sep)
                meta_styled = f"{_WHITE}{left}{_RESET}{_DIM}{sep}{_RESET}{_CYAN}{right}{_RESET}"
            else:
                meta_styled = f"{_WHITE}{combined}{_RESET}"
            lines.append(f"{_CYAN}│ {_RESET}{meta_styled}{' ' * pad}{_CYAN} │{_RESET}")

        lines.append(f"{_CYAN}╰{'─' * (box_w - 2)}╯{_RESET}")

        # 2. Animated stage checklist
        spinner = SPINNER_FRAMES[self._spinner_idx % len(SPINNER_FRAMES)]
        for stage in self._stages:
            if stage.state == "done":
                icon_styled = f"{_GREEN}✓{_RESET}"
                label_style = _WHITE
                tag = _format_elapsed(stage.elapsed_s or 0.0)
                tag_style = _DIM
            elif stage.state == "running":
                icon_styled = f"{_BRIGHT_CYAN}{spinner}{_RESET}"
                label_style = _BOLD_WHITE
                live_s = max(0.0, now - stage.started_at) if stage.started_at is not None else 0.0
                tag = _format_elapsed(live_s, live=True)
                tag_style = _CYAN
            elif stage.state == "skipped":
                icon_styled = f"{_DIM}─{_RESET}"
                label_style = _DIM
                tag = "skipped"
                tag_style = _DIM
            elif stage.state == "warn":
                icon_styled = f"{_YELLOW}⚠{_RESET}"
                label_style = _YELLOW
                tag = _format_elapsed(stage.elapsed_s) if stage.elapsed_s is not None else "warn"
                tag_style = _YELLOW
            elif stage.state == "failed":
                icon_styled = f"{_BOLD_RED}✗{_RESET}"
                label_style = _RED
                tag = _format_elapsed(stage.elapsed_s) if stage.elapsed_s is not None else "failed"
                tag_style = _RED
            else:  # pending
                icon_styled = f"{_DIM}○{_RESET}"
                label_style = _DIM
                tag = ""
                tag_style = _DIM

            tag_w = _display_width(tag)
            avail = box_w - 4 - (tag_w + 1 if tag_w else 0)
            if avail < 4:
                tag = ""
                tag_w = 0
                avail = max(1, box_w - 4)
            shown_label = _truncate(stage.label, avail)
            if tag_w:
                gap = max(1, box_w - 4 - _display_width(shown_label) - tag_w)
                lines.append(
                    f"  {icon_styled} {label_style}{shown_label}{_RESET}"
                    f"{' ' * gap}{tag_style}{tag}{_RESET}"
                )
            else:
                lines.append(f"  {icon_styled} {label_style}{shown_label}{_RESET}")

            if stage.detail:
                detail_avail = max(1, box_w - 7)
                shown_detail = _truncate(stage.detail, detail_avail)
                detail_color = _RED if stage.state == "failed" else (_YELLOW if stage.state == "warn" else _DIM)
                lines.append(f"    {_DIM}└─{_RESET} {detail_color}{shown_detail}{_RESET}")

        # 3. Progress bar (while active) or completion footer (when finished)
        total_elapsed = _format_elapsed(now - self._started_at, live=not self._finished)
        if self._finished:
            badge_icon = f"{_BOLD_GREEN}✓{_RESET}" if self._success else f"{_BOLD_RED}✗{_RESET}"
            badge_style = _BOLD_GREEN if self._success else _BOLD_RED
            summary_raw = self._summary or ("Complete" if self._success else "Failed")
            footer_text = _truncate(f"{summary_raw} · {total_elapsed}", max(1, box_w - 4))
            lines.append(f"  {badge_icon} {badge_style}{footer_text}{_RESET}")
        else:
            total = len(self._stages)
            completed = sum(1 for s in self._stages if s.state in ("done", "skipped", "warn"))
            frac = (completed / total) if total else 0.0
            pct = int(round(100 * frac))
            suffix = f"  {pct:3d}%  {total_elapsed}"
            bar_w = box_w - 2 - _display_width(suffix)
            if bar_w >= 6:
                filled = max(0, min(bar_w, int(round(bar_w * frac))))
                bar = f"{_BRIGHT_CYAN}{'━' * filled}{_RESET}{_DIM}{'─' * (bar_w - filled)}{_RESET}"
                lines.append(f"  {bar}{_DIM}{suffix}{_RESET}")
            else:
                compact = _truncate(f"{pct}% · {total_elapsed}", max(1, box_w - 2))
                lines.append(f"  {_CYAN}{compact}{_RESET}")

        return lines

    def _render_rich(self) -> None:
        if self.mode != "rich":
            return
        cols = self._terminal_width()
        lines = self._build_rich_lines(cols)
        # Cursor-up cannot recover rows that have scrolled out of a short
        # terminal. Keep live frames inside the viewport, then print the
        # complete checklist once when the build finishes.
        rows = max(1, shutil.get_terminal_size((80, 24)).lines - 1)
        if not self._finished and len(lines) > rows:
            header_rows = 3 if self.target or self.backend else 2
            active = [line for line in lines[header_rows:-1] if not _strip_ansi(line).lstrip().startswith("○")]
            lines = (lines[:header_rows] + active + lines[-1:])[-rows:]
        prefix = f"\033[{self._rendered_lines}A\r\033[J" if self._rendered_lines > 0 else ""
        payload = prefix + "\n".join(lines) + "\n"
        try:
            self._stream.write(payload)
            if hasattr(self._stream, "flush"):
                self._stream.flush()
            self._rendered_lines = len(lines)
        except OSError:
            pass
