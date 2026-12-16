"""openassembler.ui: the terminal banner, live progress UI, and interactive shell.
No AI, no network -- just a branded splash, compilation stage checklist, and a
REPL that dispatches to the same subcommands as the plain `openassembler <command>` CLI."""

from openassembler.ui.progress import (
    PROGRESS_MODES,
    STAGE_MARKER,
    StageTracker,
    emit_worker_stage,
    parse_stage_line,
)

__all__ = [
    "PROGRESS_MODES",
    "STAGE_MARKER",
    "StageTracker",
    "emit_worker_stage",
    "parse_stage_line",
]
