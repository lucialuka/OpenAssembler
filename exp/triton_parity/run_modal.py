"""Run the frozen whole-stack corpus (OA vs eager vs Inductor/Triton) on one Modal A100.

Usage (from the repository root, with an authenticated Modal client):
    python -m modal run exp/triton_parity/run_modal.py --label baseline \
        --cases residual_regression:small,residual_regression:standard

Each case runs ``exp/model_perf/whole_stack_source/gpu_worker.py`` unchanged in a
fresh subprocess. Results (minus profiler traces) are written to
``exp/triton_parity/runs/<label>-<utc>/``.
"""
from pathlib import Path
import io
import json
import zipfile

import modal

HERE = Path(__file__).resolve()
ALL_CASES = [f"{repo}:{scale}" for repo in ("residual_regression", "cnn_energy", "gated_forecaster",
                                            "causal_decoder", "geometric_attention", "ragged_recommender")
             for scale in ("small", "standard")]

app = modal.App("oa-triton-parity")
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
         .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("numpy"))


@app.function(image=image, gpu="A100-40GB", timeout=3600, retries=0, max_containers=1)
def execute(files: dict, cases: list, extra_env: dict):
    import os, subprocess, sys, tempfile, time
    with tempfile.TemporaryDirectory(prefix="oa-parity-") as d:
        root = Path(d)
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (root / "env/cuda.sh").chmod(0o755)
        worker = root / "exp/model_perf/whole_stack_source/gpu_worker.py"
        summary, archive = {}, io.BytesIO()
        if extra_env.get("OA_COVERAGE_SMOKE"):
            started = time.time()
            proc = subprocess.run([sys.executable, str(root / "exp/triton_parity/coverage_smoke.py")],
                                  capture_output=True, text=True, timeout=1800,
                                  env=dict(os.environ, PYTHONPATH=str(root)))
            summary["coverage_smoke"] = {"returncode": proc.returncode, "wall_s": time.time() - started,
                                         "log_tail": (proc.stdout + proc.stderr)[-6000:]}
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for case in cases:
                repo, scale = case.split(":")
                out = root / "results" / f"{repo}-{scale}"
                started = time.time()
                proc = subprocess.run([sys.executable, str(worker), "--repo", repo, "--scale", scale, "--out", str(out)],
                                      cwd=worker.parent, capture_output=True, text=True, timeout=1500,
                                      env=dict(os.environ, PYTHONPATH=f"{root}:{worker.parent}", **extra_env))
                summary[case] = {"returncode": proc.returncode, "wall_s": time.time() - started,
                                 "log_tail": (proc.stdout + proc.stderr)[-6000:]}
                (out / "worker.log").parent.mkdir(parents=True, exist_ok=True)
                (out / "worker.log").write_text(proc.stdout + proc.stderr)
                if extra_env.get("OA_PROFILE_HOST") and (out / "oa-warm_cache").is_dir():
                    profiled = subprocess.run([sys.executable, str(root / "exp/triton_parity/profile_host.py"), str(out)],
                                              capture_output=True, text=True, timeout=600,
                                              env=dict(os.environ, PYTHONPATH=f"{root}:{worker.parent}"))
                    (out / "host_profile.txt").write_text(profiled.stdout + profiled.stderr)
                for path in out.rglob("*"):
                    if path.is_file() and not path.name.endswith("trace.json") and path.suffix not in (".cubin", ".sass"):
                        z.write(path, path.relative_to(root / "results"))
        return {"summary": summary, "archive": archive.getvalue()}


@app.local_entrypoint()
def main(label: str = "run", cases: str = "all", env: str = "", root: str = ""):
    from datetime import datetime, timezone
    import subprocess, sys
    ROOT = Path(root).resolve() if root else HERE.parents[2]
    files = json.loads(subprocess.run([sys.executable, "-c", "import json,base64,sys;"
        "from openassembler.transport import runtime_files;"
        "print(json.dumps({k: base64.b64encode(v).decode() for k, v in runtime_files(native=True).items()}))"],
        cwd=ROOT, env={"PYTHONPATH": str(ROOT)}, capture_output=True, text=True, check=True).stdout)
    import base64
    files = {k: base64.b64decode(v) for k, v in files.items()}
    for script in ("profile_host.py", "coverage_smoke.py"):
        files[f"exp/triton_parity/{script}"] = (HERE.parent / script).read_bytes()
    for path in (ROOT / "exp/model_perf/whole_stack_source").rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and "generated" not in path.parts:
            files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    selected = ALL_CASES if cases == "all" else [] if cases == "none" else cases.split(",")
    extra_env = dict(item.split("=", 1) for item in env.split(",") if item)
    result = execute.remote(files, selected, extra_env)
    dest = HERE.parent / "runs" / f"{label}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    dest.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(result["archive"])) as z:
        z.extractall(dest)
    (dest / "summary.json").write_text(json.dumps(result["summary"], indent=2) + "\n")
    print(dest)
    for case, record in result["summary"].items():
        print(case, record["returncode"], f"{record['wall_s']:.0f}s")
