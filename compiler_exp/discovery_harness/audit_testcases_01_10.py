#!/usr/bin/env python3
"""Read-only empirical audit of OpenAssembler across ML repositories 01-10.

Copies testcases 01-05 into a temporary directory with openassembler.toml
omitted (to measure zero-adaptation discovery), and reads testcases 06-10
strictly read-only from /Users/lucasfang/Desktop/OpenAssembler/testcases/.
Never modifies any file inside any testcase repository.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from openassembler import cppfront, project
from openassembler.diagnostics import inspect_source, preflight_source
from openassembler.modelfront.discovery import discover_model
from openassembler.modelfront.discovery_context import build_repo_context
from openassembler.modelfront.discovery_assistant import AssistError
from openassembler.modelfront.discovery_harness import discover_with_harness


DESKTOP_TESTCASES = Path("/Users/lucasfang/Desktop/OpenAssembler/testcases")
OUT_JSON = Path(__file__).with_name("testcases-01-10-audit.json")


def _cu_audit(repo: Path) -> list[dict]:
    results = []
    for cu in sorted(repo.rglob("*.cu")):
        text = cu.read_text(errors="replace")
        rel = cu.relative_to(repo).as_posix()
        classified = project.classify(cu, rel)
        ext = project.pytorch_extension_details(text)
        isolated, masked = cppfront.isolate_host_blocks(text, rel)
        has_extern_c = 'extern "C"' in text
        has_printf = "printf(" in text
        has_templates = "template" in text and "<<" in text
        results.append({
            "file": rel,
            "classified_lang": classified.language,
            "pytorch_extension": ext["is_pytorch_extension"],
            "host_blocks_masked": len(masked),
            "has_extern_c": has_extern_c,
            "has_printf": has_printf,
            "has_cuda_templates": has_templates,
        })
    return results


def _audit_one(name: str, repo: Path) -> dict:
    t0 = time.perf_counter()
    files, _ = project.walk(repo, repo / "output")

    # 1. Static inspect + preflight
    insp = inspect_source(repo)
    pf = preflight_source(repo)
    pf_sub = pf.get("preflight", {})

    # 2. Deterministic discover_model
    det = discover_model(repo, files)

    # 3. Context extraction
    ctx = build_repo_context(repo, files, det)
    syms = ctx.get("symbols", {})

    # 4. Local assisted discovery + Gate 1-3 harness
    local_res = None
    local_err = None
    t_loc = time.perf_counter()
    try:
        local_res = discover_with_harness(repo, files, det, provider="local", use_cache=False)
    except AssistError as exc:
        local_err = {"message": str(exc), "code": exc.code, "metrics": exc.metrics}
    local_ms = round((time.perf_counter() - t_loc) * 1000, 2)

    cu_info = _cu_audit(repo)

    return {
        "name": name,
        "files_count": len(files),
        "inspect": {
            "frontend": insp.get("frontend"),
            "ready": insp.get("ready_for_capture_or_compilation"),
            "kernel_candidates": len(insp.get("kernel_candidates", [])),
            "warnings": insp.get("warnings", []),
            "next_step": insp.get("next_step"),
        },
        "preflight": {
            "blockers": pf_sub.get("blockers", []),
            "host_notices": pf_sub.get("host_notices", []),
            "warnings": pf_sub.get("warnings", []),
            "info": pf_sub.get("info", []),
            "autograd_functions": [a.get("name") for a in pf_sub.get("autograd_functions", [])],
            "cuda_extensions": [c.get("file") for c in pf_sub.get("cuda_extensions", [])],
            "cuda_extension_wrappers": pf_sub.get("cuda_extension_wrappers", []),
            "fx_status": (pf_sub.get("fx_preflight") or {}).get("status"),
            "fx_errors": (pf_sub.get("fx_preflight") or {}).get("errors") or (
                [pf_sub["fx_preflight"]["error"]] if (pf_sub.get("fx_preflight") or {}).get("error") else []
            ),
        },
        "deterministic": {
            "ready": det.get("ready"),
            "error": det.get("error"),
            "entrypoint": (det.get("model") or {}).get("entrypoint"),
            "factory": (det.get("model") or {}).get("factory"),
            "input_shapes": (det.get("model") or {}).get("input_shapes"),
            "candidates": det.get("candidates", []),
        },
        "context_summary": {
            "config_files": [c.get("file") for c in syms.get("config_files", [])],
            "config_raw_captured": [bool(c.get("raw")) for c in syms.get("config_files", [])],
            "config_hparams_keys": [sorted((c.get("hparams") or {}).keys())[:10] for c in syms.get("config_files", [])],
            "modules_count": len(syms.get("modules", [])),
            "top_modules": [f"{m['file']}:{m['name']}" for m in syms.get("modules", []) if m.get("is_top_level")],
            "primary_models": [f"{m['file']}:{m['name']}" for m in syms.get("modules", []) if m.get("is_primary_model")],
            "factories": [f"{f['file']}:{f['name']}" for f in syms.get("factories", [])],
            "model_instantiations": syms.get("training_signals", {}).get("model_instantiations", []),
            "custom_kernels_detected": len((syms.get("custom_kernels") or {}).get("kernels", [])),
            "custom_op_matches": len((syms.get("custom_kernels") or {}).get("matched_custom_ops", [])),
            "cuda_extension_wrappers": (syms.get("custom_kernels") or {}).get("cuda_extension_wrappers", []),
        },
        "local_harness": {
            "ready": bool(local_res and local_res.get("ready")),
            "ms": local_ms,
            "model": local_res.get("model") if local_res else None,
            "assistance": local_res.get("assistance") if local_res else None,
            "error": local_err,
        },
        "cuda_files": cu_info,
        "total_audit_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def main() -> int:
    if not DESKTOP_TESTCASES.is_dir():
        print(f"missing {DESKTOP_TESTCASES}", file=sys.stderr)
        return 1

    repos = sorted(p for p in DESKTOP_TESTCASES.iterdir() if p.is_dir() and p.name[:2].isdigit())
    results = []
    with tempfile.TemporaryDirectory(prefix="oa-audit-01-10-") as tmp:
        tmp_dir = Path(tmp)
        for src in repos:
            if int(src.name[:2]) <= 5 and (src / "openassembler.toml").is_file():
                dst = tmp_dir / src.name
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("output", "__pycache__", ".DS_Store"))
                (dst / "openassembler.toml").unlink()
                target = dst
            else:
                target = src
            row = _audit_one(src.name, target)
            results.append(row)
            loc = row["local_harness"]
            status = "PASS" if loc["ready"] else f"STUCK({(loc['error'] or {}).get('code', '?')})"
            print(f"{row['name']:30} det={'Y' if row['deterministic']['ready'] else 'N'} "
                  f"local={status:26} fx={row['preflight']['fx_status'] or '-':12} "
                  f"cu={len(row['cuda_files'])} pairs={len(row['context_summary']['cuda_extension_wrappers'])} "
                  f"blk={len(row['preflight']['blockers'])} host={len(row['preflight']['host_notices'])}")
            if not loc["ready"] and loc["error"]:
                print(f"   err: {loc['error']['message'][:140]}")
            if row["preflight"]["blockers"]:
                print(f"   blockers: {row['preflight']['blockers'][:3]}")

    OUT_JSON.write_text(json.dumps({"repos": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
