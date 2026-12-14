"""Verify all 4 new ML repository testcases via the OpenAssembler CLI pipeline.

Runs `inspect --preflight`, `compile --verify`, and `run --verify-application`
on each repo under `exp/full_ml_benchmark/ml_repos/` using a clean temp output
directory so the source repositories stay unmodified, and writes a structured
JSON + markdown summary under `exp/full_ml_benchmark/results/repos/`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
ML_REPOS_DIR = REPO_ROOT / "exp/full_ml_benchmark/ml_repos"
REPOS = [
    "llama_mini_lm",
    "mobilenet_depthwise",
    "vit_encoder",
    "custom_kernel_hybrid",
]


def _run_cli(args: list[str], timeout: int = 600) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "openassembler", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {
        "cmd": "openassembler " + " ".join(args),
        "returncode": proc.returncode,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="local")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "exp/full_ml_benchmark/results/repos")
    p.add_argument("--repos", nargs="*", default=REPOS)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    all_ok = True

    with tempfile.TemporaryDirectory(prefix="oa_ml_repo_verify_") as td:
        work = Path(td)
        for name in args.repos:
            repo_dir = ML_REPOS_DIR / name
            bundle_dir = work / name
            print(f"[verify_ml_repos] verifying {name} (backend={args.backend}) ...", flush=True)

            preflight = _run_cli(["inspect", str(repo_dir), "--preflight", "--json"])
            pf_json = json.loads(preflight["stdout"]) if preflight["returncode"] == 0 else {}
            pf_fx = pf_json.get("preflight", {}).get("fx_preflight", {})

            comp = _run_cli(["compile", str(repo_dir), "--out-dir", str(bundle_dir), "--backend", args.backend, "--verify"])
            build_report_path = bundle_dir / "model-build-report.json"
            build_report = json.loads(build_report_path.read_text()) if build_report_path.is_file() else {}

            run = _run_cli(["run", str(repo_dir), "--out-dir", str(bundle_dir), "--backend", args.backend, "--verify-application"])
            run_report_path = bundle_dir / "model-run.json"
            run_report = json.loads(run_report_path.read_text()) if run_report_path.is_file() else {}

            ok = (
                preflight["returncode"] == 0
                and pf_fx.get("ok") is True
                and comp["returncode"] == 0
                and build_report.get("passed") is True
                and build_report.get("vendor_compute_launches", 0) == 0
                and run["returncode"] == 0
                and run_report.get("passed") is True
                and run_report.get("vendor_compute_launches", 0) == 0
            )
            all_ok = all_ok and ok

            rec = {
                "repo": name,
                "passed": ok,
                "has_openassembler_toml": (repo_dir / "openassembler.toml").is_file(),
                "preflight": {
                    "returncode": preflight["returncode"],
                    "fx_ok": pf_fx.get("ok"),
                    "warnings": pf_json.get("preflight", {}).get("warnings", []),
                    "blockers": pf_json.get("preflight", {}).get("blockers", []),
                    "scaffolding_ready": pf_json.get("preflight", {}).get("scaffolding", {}).get("ready"),
                },
                "compile_verify": {
                    "returncode": comp["returncode"],
                    "wall_ms": comp["wall_ms"],
                    "passed": build_report.get("passed"),
                    "checks_total": len(build_report.get("checks", [])),
                    "checks_passed": sum(1 for c in build_report.get("checks", []) if c.get("passed")),
                    "vendor_compute_launches": build_report.get("vendor_compute_launches"),
                    "compile_stage_ms": build_report.get("compile_stage_ms"),
                    "stdout_tail": comp["stdout"][-800:],
                    "stderr_tail": comp["stderr"][-800:],
                },
                "run_verify": {
                    "returncode": run["returncode"],
                    "wall_ms": run["wall_ms"],
                    "passed": run_report.get("passed"),
                    "checks_total": len(run_report.get("checks", [])),
                    "checks_passed": sum(1 for c in run_report.get("checks", []) if c.get("passed")),
                    "vendor_compute_launches": run_report.get("vendor_compute_launches"),
                    "stdout_tail": run["stdout"][-800:],
                    "stderr_tail": run["stderr"][-800:],
                },
            }
            records.append(rec)
            print(f"  -> {name}: passed={ok} (compile_checks={rec['compile_verify']['checks_passed']}/{rec['compile_verify']['checks_total']}, run_checks={rec['run_verify']['checks_passed']}/{rec['run_verify']['checks_total']})", flush=True)

    summary_json = args.out_dir / "ml_repos_cli_verify.json"
    summary_json.write_text(json.dumps({"schema": 1, "all_passed": all_ok, "repos": records}, indent=2) + "\n")

    lines = [
        "# End-to-End ML Repository CLI Verification (`inspect --preflight`, `compile --verify`, `run --verify-application`)",
        "",
        "| Repo | Config | Preflight FX | Compile `--verify` | Run `--verify-application` | Vendor Launches | Overall |",
        "|---|---|---|---|---|---:|---|",
    ]
    for r in records:
        cfg_type = "minimal TOML (`[[model.custom_ops]]`)" if r["has_openassembler_toml"] else "zero-TOML"
        pf = "ok" if r["preflight"]["fx_ok"] else f"fail ({r['preflight']['returncode']})"
        cv = f"{r['compile_verify']['checks_passed']}/{r['compile_verify']['checks_total']}" if r["compile_verify"]["passed"] else f"FAIL ({r['compile_verify']['returncode']})"
        rv = f"{r['run_verify']['checks_passed']}/{r['run_verify']['checks_total']}" if r["run_verify"]["passed"] else f"FAIL ({r['run_verify']['returncode']})"
        vl = r["run_verify"]["vendor_compute_launches"]
        lines.append(f"| `{r['repo']}` | {cfg_type} | {pf} | {cv} | {rv} | {vl} | {'PASS' if r['passed'] else 'FAIL'} |")
    (args.out_dir / "ml_repos_cli_verify.md").write_text("\n".join(lines) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
