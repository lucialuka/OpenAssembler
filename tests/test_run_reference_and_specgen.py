"""run --spec reference checks and `openassembler spec` generation (no GPU)."""
from __future__ import annotations

import json
import struct

from openassembler import runner
from openassembler.specgen import generate


def _case(tmp_path, body, tolerance=None):
    (tmp_path / "ref.py").write_text(body)
    spec = {"buffers": {"x": {"dtype": "f32", "count": 4, "init": [1.0, 2.0, 3.0, 4.0]},
                        "y": {"dtype": "f32", "count": 4, "init": "zeros"},
                        "k": {"dtype": "i32", "count": 2, "init": [5, 6]}},
            "steps": [], "reference": "ref.py:check", "_path": str(tmp_path / "spec.json")}
    if tolerance:
        spec["tolerance"] = tolerance
    reference = runner._spec_reference(spec)
    case = runner.Case("k", "spec.json", 0, None, ["y", "k"], reference=reference)
    job = {"buffers": {"x": 16, "y": 16, "k": 8},
           "init": {"x": struct.pack("<4f", 1, 2, 3, 4), "k": struct.pack("<2i", 5, 6)}}
    return case, job


def _result(y, k):
    return {"out": {"y": [struct.pack("<4f", *y)], "k": [struct.pack("<2i", *k)]}}


def test_reference_check_passes_within_tolerance_and_reports_mismatches(tmp_path):
    case, job = _case(tmp_path, "def check(b):\n    return {'y': [2 * v for v in b['x']], 'k': [v + 1 for v in b['k']]}\n")
    assert runner._reference_check(case, job, _result([2, 4, 6, 8.00001], [6, 7])) == []
    problems = runner._reference_check(case, job, _result([2, 4, 7, 8], [6, 8]))
    assert problems[0].startswith("y: 1 of 4 values differ from the reference (first at [2]: got 7.0, want 6.0")
    assert problems[1].startswith("k: 1 of 2 values differ")


def test_reference_errors_are_reported_not_raised(tmp_path):
    case, job = _case(tmp_path, "def check(b):\n    raise RuntimeError('boom')\n")
    assert runner._reference_check(case, job, _result([0] * 4, [0, 0])) == ["reference check raised RuntimeError: boom"]


def test_spec_generation_reads_types_and_sizes(tmp_path):
    (tmp_path / "k.py").write_text(
        "from openassembler.pyfront import *\n@kernel\n"
        "def f(x: Array(f16), bias: Array(f32), out: Array(f32), rows: i32, cols: i32, alpha: f32):\n    pass\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"root": str(tmp_path), "entries": [
        {"source": "k.py", "kernels": [{"name": "f", "params": [["u64", "x"], ["u64", "bias"], ["u64", "out"],
                                                                 ["s32", "rows"], ["s32", "cols"], ["f32", "alpha"]]}]}]}))
    spec = generate(tmp_path, None, {"rows": 4, "cols": 8})
    assert spec["buffers"]["x"] == {"dtype": "f16", "count": 32, "init": "random"}
    assert spec["buffers"]["out"]["init"] == "zeros" and spec["compare"] == ["out"]
    assert spec["steps"][0]["args"][3:] == [{"i32": 4}, {"i32": 8}, {"f32": 1.0}]
    assert "alpha" in spec["_todo"]
