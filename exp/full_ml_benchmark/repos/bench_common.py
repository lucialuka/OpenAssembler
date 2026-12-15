"""Shared correctness-first cold-compile & steady-state A100 benchmark harness.

Used by both ``bench_processes.py`` (composite multi-op blocks) and
``bench_repos.py`` (whole ML repositories).

Design guarantees:
1. Cold compile times for OA (``cache=False``, fresh out-dir) and TorchInductor
   (fresh isolated ``TORCHINDUCTOR_CACHE_DIR`` and ``TRITON_CACHE_DIR``) are
   each measured in a fresh child process after CUDA context initialization.
2. Numerical correctness vs CPU PyTorch (or ``CPUReference`` for Philox
   dropout RNG) is verified FIRST before any timing is admitted.
3. Steady-state timings run paired randomized iterations in a single process
   with warmup, CUDA event timing (``gpu_us``), and synchronized host wall
   timing (``wall_us``).
4. ``torch.profiler`` audits confirm zero vendor compute launches in OA and
   capture kernel launch / register / shared-memory breakdowns.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for _p in (str(THIS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def set_math_policy() -> None:
    """Disable TF32 and set deterministic FP32 reference policy."""
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def scheduled_lr(base_lr: float, schedule: dict | None, step: int, default_steps: int = 3) -> float:
    """Compute step learning rate matching openassembler.modelfront.worker.learning_rate."""
    if not schedule:
        return float(base_lr)
    warmup = int(schedule.get("warmup_steps", 0))
    if step < warmup and warmup > 0:
        return float(base_lr) * (step + 1) / warmup
    name = schedule.get("name", "constant")
    total = max(1, int(schedule.get("total_steps", default_steps)) - warmup)
    progress = min(1.0, (step - warmup) / total)
    low = float(schedule.get("min_lr", 0.0))
    if name == "linear":
        return low + (float(base_lr) - low) * (1.0 - progress)
    if name == "cosine":
        return low + (float(base_lr) - low) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if name == "step":
        step_size = max(1, int(schedule.get("step_size", 1)))
        gamma = float(schedule.get("gamma", 0.1))
        return float(base_lr) * (gamma ** ((step - warmup) // step_size))
    return float(base_lr)


def build_torch_optimizer(model: torch.nn.Module, opt_policy: dict, lr: float):
    """Instantiate a PyTorch reference/comparator optimizer matching ``opt_policy``."""
    name = opt_policy.get("name", "sgd")
    foreach = opt_policy.get("_torch_foreach", False)
    if name == "sgd":
        kwargs = {
            k: opt_policy[k]
            for k in ("momentum", "dampening", "weight_decay", "nesterov", "maximize")
            if k in opt_policy
        }
        return torch.optim.SGD(model.parameters(), lr=lr, foreach=foreach, **kwargs)
    cls = torch.optim.Adam if name == "adam" else torch.optim.AdamW
    betas = (float(opt_policy.get("beta1", 0.9)), float(opt_policy.get("beta2", 0.999)))
    eps = float(opt_policy.get("epsilon", 1e-8))
    wd = float(opt_policy.get("weight_decay", 0.0 if name == "adam" else 0.01))
    extra = {k: opt_policy[k] for k in ("amsgrad", "maximize") if k in opt_policy}
    if name == "adamw" and not foreach:
        extra["fused"] = False
    return cls(model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=wd, foreach=foreach, **extra)


def compute_loss(loss_name: str, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if loss_name == "cross_entropy":
        return torch.nn.functional.cross_entropy(pred.reshape(-1, pred.shape[-1]), target.reshape(-1))
    return torch.nn.functional.mse_loss(pred, target)


def check_tensor(actual: torch.Tensor, expected: torch.Tensor, label: str, rtol: float = 2e-4, atol: float = 2e-5) -> dict:
    """Compare tensor against reference; return max abs/rel error and pass bit."""
    a = actual.detach().cpu()
    b = expected.detach().cpu()
    if a.shape != b.shape:
        return {"name": label, "passed": False, "shape_mismatch": [list(a.shape), list(b.shape)]}
    if a.dtype != b.dtype:
        return {"name": label, "passed": False, "dtype_mismatch": [str(a.dtype), str(b.dtype)]}
    if a.is_floating_point():
        a, b = a.double(), b.double()
        finite_ok = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        diff = (a - b).abs()
        good = torch.isclose(a, b, rtol=rtol, atol=atol)
        max_abs = float(diff.max().item()) if a.numel() else 0.0
        denom = b.abs().clamp_min(1e-8)
        max_rel = float((diff / denom).max().item()) if a.numel() else 0.0
        return {
            "name": label,
            "passed": bool(finite_ok and good.all()),
            "elements": int(a.numel()),
            "mismatches": int((~good).sum().item()),
            "max_abs": max_abs,
            "max_rel": max_rel,
        }
    good = a == b
    return {
        "name": label,
        "passed": bool(good.all()),
        "elements": int(a.numel()),
        "mismatches": int((~good).sum().item()),
        "max_abs": float((~good).any().item()),
        "max_rel": float((~good).any().item()),
    }


def summarize_samples(values: list[float]) -> dict:
    ordered = sorted(values)

    def quantile(q: float) -> float:
        pos = (len(ordered) - 1) * q
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    return {
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "p10": float(quantile(0.1)),
        "p90": float(quantile(0.9)),
        "iqr": float(quantile(0.75) - quantile(0.25)),
        "raw": [float(v) for v in values],
    }


def capture_and_prepare_oa(spec: dict, model: torch.nn.Module, inputs: tuple[torch.Tensor, ...], mode: str, seed: int) -> dict:
    """Capture PyTorch model to an optimized OA plan."""
    from openassembler.modelfront.graph import capture_model
    from openassembler.modelfront.optimization import optimize_plan
    from openassembler.modelfront.optimizer import optimizer_options

    dropout_mode = spec.get("dropout", "error") if mode == "training" else "eval"
    plan = capture_model(
        model,
        inputs,
        math_mode="fp32",
        source_root=spec.get("source_root"),
        allow_inplace=bool(spec.get("allow_inplace", False)),
        dropout=dropout_mode,
        seed=seed,
        output_key=spec.get("output_key"),
        output_index=spec.get("output_index"),
    )
    if mode == "training":
        loss_name = spec.get("loss", "mse")
        if loss_name != "mse":
            plan["loss"] = loss_name
        if spec.get("ignore_index") is not None:
            plan["ignore_index"] = int(spec["ignore_index"])
        if spec.get("label_smoothing", 0.0) > 0.0:
            plan["label_smoothing"] = float(spec["label_smoothing"])
        opt_clean = {k: v for k, v in (spec.get("optimizer") or {"name": "sgd"}).items() if not k.startswith("_")}
        pol = optimizer_options(opt_clean)
        if pol != {"name": "sgd"}:
            plan["optimizer"] = pol
        if spec.get("clip_grad_norm") is not None:
            plan["clip_grad_norm"] = float(spec["clip_grad_norm"])
    return optimize_plan(plan, storage_views=True, reuse_storage=False)


def _load_spec(module_name: str, case_id: str, scale: str) -> dict:
    mod = importlib.import_module(module_name)
    return mod.get_workload(case_id, scale)


def _gpu_inputs_from_cpu(inputs: tuple[torch.Tensor, ...], requires_grad: bool = False) -> tuple[torch.Tensor, ...]:
    out = []
    for x in inputs:
        g = x.detach().cuda()
        if requires_grad and g.dtype == torch.float32:
            g = g.requires_grad_(True)
        out.append(g)
    return tuple(out)


def _wrap_inductor_target(model: torch.nn.Module, spec: dict, mode: str):
    if mode == "training" and spec.get("inductor_compile_loss", False):
        loss_name = spec.get("loss", "mse")

        class ModelWithLoss(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, *args):
                inputs, target = args[:-1], args[-1]
                pred = self.inner(*inputs)
                return compute_loss(loss_name, pred, target)

        return ModelWithLoss(model)
    return model


def _run_inductor_step(compiled, model, gpu_inputs, gpu_target, spec, opt, mode, lr):
    if mode == "inference":
        with torch.no_grad():
            return compiled(*gpu_inputs)
    if opt is not None:
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
    for x in gpu_inputs:
        if x.requires_grad and x.grad is not None:
            x.grad = None
    if spec.get("inductor_compile_loss", False):
        loss = compiled(*gpu_inputs, gpu_target)
        pred = None
    else:
        pred = compiled(*gpu_inputs)
        loss = compute_loss(spec.get("loss", "mse"), pred, gpu_target)
    loss.backward()
    if spec.get("clip_grad_norm") is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(spec["clip_grad_norm"]))
    if opt is not None:
        opt.step()
    return loss if pred is None else pred


def _worker_oa_cold(args) -> dict:
    from openassembler.modelfront.graph import extract_weights
    from openassembler.modelfront.kernels import build_bundle, prepare
    from openassembler.modelfront.runtime import Runtime

    set_math_policy()
    torch.cuda.init()
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    spec = _load_spec(args.module, args.case, args.scale)
    seed = int(spec.get("seed", 281126))
    bundle_dir = Path(args.bundle_dir)
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    oa_factory = spec.get("oa_make_case") or spec["make_case"]
    cpu_model, cpu_inputs, cpu_target = oa_factory(seed)
    cpu_model = cpu_model.train(args.mode == "training")

    t0 = time.perf_counter()
    plan = capture_and_prepare_oa(spec, cpu_model, cpu_inputs, args.mode, seed)
    t1 = time.perf_counter()
    capture_plan_ms = (t1 - t0) * 1000.0

    weights = extract_weights(cpu_model, plan)
    t2 = time.perf_counter()
    ledger = build_bundle(plan, weights, bundle_dir, cache=False, sass_listings=False)
    t3 = time.perf_counter()
    bundle_build_ms = (t3 - t2) * 1000.0

    t4 = time.perf_counter()
    runtime = Runtime.load(bundle_dir)
    t5 = time.perf_counter()
    runtime_load_ms = (t5 - t4) * 1000.0

    gpu_inputs = _gpu_inputs_from_cpu(cpu_inputs, requires_grad=False)
    in_map = {s["name"]: x for s, x in zip(plan["inputs"], gpu_inputs)}
    gpu_target = cpu_target.cuda() if (args.mode == "training" and cpu_target is not None) else None
    lr = scheduled_lr(spec["lr"], spec.get("lr_schedule"), 0)

    torch.cuda.synchronize()
    t_first0 = time.perf_counter()
    if args.mode == "inference":
        runtime.forward(in_map)
    else:
        runtime.train_step(in_map, gpu_target, lr)
    torch.cuda.synchronize()
    first_call_ms = (time.perf_counter() - t_first0) * 1000.0

    for w in range(3):
        if args.mode == "inference":
            runtime.forward(in_map)
        else:
            runtime.train_step(in_map, gpu_target, lr)
    torch.cuda.synchronize()

    samples = []
    for _ in range(5):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        if args.mode == "inference":
            runtime.forward(in_map)
        else:
            runtime.train_step(in_map, gpu_target, lr)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - ts) * 1000.0)
    steady_ms = float(statistics.median(samples))
    _, steps, kernels = prepare(plan)
    resources = runtime.kernel_resources()
    runtime.close()

    compile_build_ms = capture_plan_ms + bundle_build_ms
    cold_compile_ms = compile_build_ms + runtime_load_ms + max(0.0, first_call_ms - steady_ms)
    return {
        "status": "built",
        "capture_and_plan_ms": capture_plan_ms,
        "bundle_build_ms": bundle_build_ms,
        "runtime_load_ms": runtime_load_ms,
        "first_call_ms": first_call_ms,
        "steady_probe_ms": steady_ms,
        "compile_build_only_ms": compile_build_ms,
        "cold_compile_ms": cold_compile_ms,
        "plan_forward_steps": len(plan.get("steps", [])),
        "plan_backward_steps": len(plan.get("backward", {}).get("steps", [])),
        "unique_oa_kernels": len(kernels),
        "ledger_kernel_count": len(ledger.get("kernels", {})),
        "custom_kernel_count": len(ledger.get("custom_kernels", {})),
        "max_regs": max((r["driver"].get("num_regs", 0) for r in resources.values()), default=0),
    }


def _worker_inductor_cold(args) -> dict:
    set_math_policy()
    torch.cuda.init()
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    spec = _load_spec(args.module, args.case, args.scale)
    seed = int(spec.get("seed", 281126))
    cpu_model, cpu_inputs, cpu_target = spec["make_case"](seed)
    gpu_model = copy.deepcopy(cpu_model).cuda().train(args.mode == "training")
    gpu_inputs = _gpu_inputs_from_cpu(cpu_inputs, requires_grad=(args.mode == "training"))
    gpu_target = cpu_target.cuda() if (args.mode == "training" and cpu_target is not None) else None
    opt = build_torch_optimizer(gpu_model, spec["optimizer"], spec["lr"]) if args.mode == "training" else None
    lr = scheduled_lr(spec["lr"], spec.get("lr_schedule"), 0)

    target_mod = _wrap_inductor_target(gpu_model, spec, args.mode)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    compiled = torch.compile(target_mod, backend="inductor", fullgraph=True, dynamic=False)
    t_api = (time.perf_counter() - t0) * 1000.0
    _run_inductor_step(compiled, gpu_model, gpu_inputs, gpu_target, spec, opt, args.mode, lr)
    torch.cuda.synchronize()
    first_call_total_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(3):
        _run_inductor_step(compiled, gpu_model, gpu_inputs, gpu_target, spec, opt, args.mode, lr)
    torch.cuda.synchronize()

    samples = []
    for _ in range(5):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        _run_inductor_step(compiled, gpu_model, gpu_inputs, gpu_target, spec, opt, args.mode, lr)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - ts) * 1000.0)
    steady_ms = float(statistics.median(samples))
    cold_compile_ms = max(0.0, first_call_total_ms - steady_ms)
    return {
        "status": "built",
        "compile_api_ms": t_api,
        "first_call_total_ms": first_call_total_ms,
        "steady_probe_ms": steady_ms,
        "cold_compile_ms": cold_compile_ms,
    }


def _profile_breakdown(fn, is_oa: bool, get_expected_ledger=None) -> dict:
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    expected_ledger = get_expected_ledger() if callable(get_expected_ledger) else get_expected_ledger
    with tempfile.TemporaryDirectory() as td:
        trace_path = Path(td) / "trace.json"
        prof.export_chrome_trace(str(trace_path))
        trace = json.loads(trace_path.read_text())
    events = [e for e in trace.get("traceEvents", []) if e.get("cat") == "kernel"]
    counts = collections.Counter(e["name"] for e in events)
    durs = collections.defaultdict(float)
    for e in events:
        durs[e["name"]] += float(e.get("dur", 0.0))
    top = [
        {"kernel": name, "calls": int(counts[name]), "total_us": float(durs[name]), "avg_us": float(durs[name] / counts[name])}
        for name, _ in sorted(durs.items(), key=lambda kv: kv[1], reverse=True)[:10]
    ]
    out = {
        "total_launches": len(events),
        "unique_kernels": len(counts),
        "total_kernel_dur_us": float(sum(durs.values())),
        "top_kernels": top,
    }
    if is_oa:
        from openassembler.modelfront.profiling import audit_trace
        audit = audit_trace(trace, expected_ledger or [])
        non_oa = [k for k in counts if not k.startswith("oa_")]
        out["audit_passed"] = bool(audit.get("passed")) and not non_oa
        out["vendor_compute_launches"] = len(non_oa)
        out["non_oa_kernels"] = non_oa
    else:
        triton_launches = sum(c for k, c in counts.items() if "triton" in k.lower())
        out["triton_launches"] = int(triton_launches)
        out["library_or_aten_launches"] = int(len(events) - triton_launches)
    return out


def _snapshot_cpu_step(model, inputs, target, loss_name, opt, clip_grad_norm):
    opt.zero_grad(set_to_none=True)
    for x in inputs:
        if x.grad is not None:
            x.grad = None
    pred = model(*inputs)
    loss = compute_loss(loss_name, pred, target)
    loss.backward()
    if clip_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad_norm))
    snap = {"prediction": pred.detach().cpu().clone(), "loss": loss.detach().cpu().clone()}
    for i, x in enumerate(inputs):
        if x.requires_grad and x.grad is not None:
            snap[f"input_grad.{i}"] = x.grad.detach().cpu().clone()
    for name, p in model.named_parameters():
        if p.grad is not None:
            snap[f"grad.{name}"] = p.grad.detach().cpu().clone()
    opt.step()
    for name, p in model.named_parameters():
        snap[f"param.{name}"] = p.detach().cpu().clone()
        for k, v in opt.state.get(p, {}).items():
            snap[f"opt.{name}.{k}"] = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else torch.tensor(v)
    for name, buffer in model.named_buffers():
        snap[f"buffer.{name}"] = buffer.detach().cpu().clone()
    return snap


def _verify_torch_candidate_training(name, make_gpu_fn, cpu_batches, cpu_snaps, spec, rtol, atol, has_stochastic_dropout):
    """Run 3 correctness steps on GPU for eager/inductor before timing."""
    model, run_fn, opt, gpu_batches = make_gpu_fn()
    checks = []
    if not has_stochastic_dropout:
        for step, ((cpu_in, cpu_tgt), snap) in enumerate(zip(cpu_batches, cpu_snaps)):
            lr = scheduled_lr(spec["lr"], spec.get("lr_schedule"), step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            gpu_in = _gpu_inputs_from_cpu(cpu_in, requires_grad=True)
            gpu_tgt = cpu_tgt.cuda()
            if spec.get("inductor_compile_loss", False):
                loss = run_fn(*gpu_in, gpu_tgt)
                pred = None
            else:
                pred = run_fn(*gpu_in)
                loss = compute_loss(spec.get("loss", "mse"), pred, gpu_tgt)
            loss.backward()
            if spec.get("clip_grad_norm") is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(spec["clip_grad_norm"]))
            if pred is not None:
                checks.append(check_tensor(pred, snap["prediction"], f"step{step}.prediction", rtol, atol))
            checks.append(check_tensor(loss, snap["loss"], f"step{step}.loss", rtol, atol))
            for i, x in enumerate(gpu_in):
                if f"input_grad.{i}" in snap and x.grad is not None:
                    checks.append(check_tensor(x.grad, snap[f"input_grad.{i}"], f"step{step}.input_grad.{i}", rtol, atol))
            for pname, p in model.named_parameters():
                if f"grad.{pname}" in snap and p.grad is not None:
                    checks.append(check_tensor(p.grad, snap[f"grad.{pname}"], f"step{step}.grad.{pname}", rtol, atol))
            opt.step()
            torch.cuda.synchronize()
            for pname, p in model.named_parameters():
                checks.append(check_tensor(p, snap[f"param.{pname}"], f"step{step}.param.{pname}", rtol, atol))
            for bname, buffer in model.named_buffers():
                checks.append(check_tensor(buffer, snap[f"buffer.{bname}"], f"step{step}.buffer.{bname}", rtol, atol))
    else:
        # For stochastic dropout training (e.g. vit_encoder), PyTorch GPU RNG differs from CPU RNG.
        # Verify exact eval output parity AND finite non-zero gradients/updates across 3 training steps.
        eval_ref = copy.deepcopy(cpu_batches[0][0])
        with torch.no_grad():
            model.eval()
            ev_out = model(*_gpu_inputs_from_cpu(eval_ref, requires_grad=False))
            cpu_base, _, _ = spec["make_case"](int(spec.get("seed", 281126)))
            cpu_base.eval()
            checks.append(check_tensor(ev_out, cpu_base(*eval_ref), "eval_parity.prediction", rtol, atol))
            model.train()
        for step, (cpu_in, cpu_tgt) in enumerate(cpu_batches):
            lr = scheduled_lr(spec["lr"], spec.get("lr_schedule"), step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            gpu_in = _gpu_inputs_from_cpu(cpu_in, requires_grad=True)
            gpu_tgt = cpu_tgt.cuda()
            pred = run_fn(*gpu_in)
            loss = compute_loss(spec.get("loss", "mse"), pred, gpu_tgt)
            loss.backward()
            if spec.get("clip_grad_norm") is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(spec["clip_grad_norm"]))
            opt.step()
            torch.cuda.synchronize()
            ok_finite = bool(torch.isfinite(loss).item()) and all(torch.isfinite(p).all().item() for p in model.parameters())
            checks.append({"name": f"step{step}.finite_stochastic_dropout", "passed": ok_finite, "elements": 1, "mismatches": 0 if ok_finite else 1, "max_abs": 0.0, "max_rel": 0.0})
    return checks, model, run_fn, opt, gpu_batches[-1]


def _worker_paired_eval(args) -> dict:
    from openassembler.modelfront.graph import extract_weights
    from openassembler.modelfront.reference import CPUReference
    from openassembler.modelfront.runtime import Runtime

    set_math_policy()
    torch.cuda.init()
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    spec = _load_spec(args.module, args.case, args.scale)
    seed = int(spec.get("seed", 281126))
    rtol = float(spec.get("rtol", 2e-4))
    atol = float(spec.get("atol", 2e-5))
    mode = args.mode
    reps = int(args.reps)
    samples = int(args.samples)
    warmups = int(args.warmups)

    cpu_model, cpu_inputs, cpu_target = spec["make_case"](seed)
    cpu_model = cpu_model.train(mode == "training")

    result = {
        "case": args.case,
        "scale": args.scale,
        "mode": mode,
        "candidates": {},
    }

    # Build CPU batches for correctness gate (1 step for inference, 3 steps for training)
    n_check_steps = 1 if mode == "inference" else 3
    cpu_batches = []
    for step in range(n_check_steps):
        _, inp_s, tgt_s = spec["make_case"](seed + step * 103)
        inp_s = tuple(x.requires_grad_(mode == "training" and x.dtype == torch.float32) for x in inp_s)
        cpu_batches.append((inp_s, tgt_s))

    cpu_snaps = []
    if mode == "inference":
        with torch.no_grad():
            expected_infer = cpu_model(*cpu_batches[0][0]).detach()
    else:
        ref_model = copy.deepcopy(cpu_model).train()
        ref_opt = build_torch_optimizer(ref_model, spec["optimizer"], spec["lr"])
        for step, (inp_s, tgt_s) in enumerate(cpu_batches):
            lr = scheduled_lr(spec["lr"], spec.get("lr_schedule"), step)
            for g in ref_opt.param_groups:
                g["lr"] = lr
            cpu_snaps.append(_snapshot_cpu_step(ref_model, inp_s, tgt_s, spec.get("loss", "mse"), ref_opt, spec.get("clip_grad_norm")))

    has_stochastic_dropout = (mode == "training" and spec.get("dropout", "error") == "rng")

    # Prepare candidates & run correctness checks FIRST
    timed_fns = {}
    breakdowns = {}
    live_refs = []

    # 1. Eager & Inductor
    for cname in ("eager", "inductor"):
        crec = {"status": "pending"}
        result["candidates"][cname] = crec
        try:
            def _make_torch_cand(is_ind=(cname == "inductor")):
                m = copy.deepcopy(cpu_model).cuda().train(mode == "training")
                target_mod = _wrap_inductor_target(m, spec, mode)
                run_fn = torch.compile(target_mod, backend="inductor", fullgraph=True, dynamic=False) if is_ind else target_mod
                opt = build_torch_optimizer(m, spec["optimizer"], spec["lr"]) if mode == "training" else None
                gpu_b = [(_gpu_inputs_from_cpu(ci, requires_grad=(mode == "training")), ct.cuda() if ct is not None else None) for ci, ct in cpu_batches]
                return m, run_fn, opt, gpu_b

            if mode == "inference":
                m, run_fn, _, gpu_b = _make_torch_cand()
                gpu_in = gpu_b[0][0]
                with torch.no_grad():
                    got = run_fn(*gpu_in)
                    torch.cuda.synchronize()
                chk = check_tensor(got, expected_infer, "infer.prediction", rtol, atol)
                crec["checks"] = [chk]
                if not chk["passed"]:
                    raise AssertionError(f"{cname} inference correctness failed: {chk}")
                crec["status"] = "passed"
                crec["max_abs"] = chk["max_abs"]
                crec["max_rel"] = chk["max_rel"]
                live_refs.append((m, run_fn, gpu_in))

                def _fn_infer(rf=run_fn, gi=gpu_in):
                    with torch.no_grad():
                        return rf(*gi)

                timed_fns[cname] = _fn_infer
            else:
                checks, m, run_fn, opt, (last_in, last_tgt) = _verify_torch_candidate_training(
                    cname, _make_torch_cand, cpu_batches, cpu_snaps, spec, rtol, atol, has_stochastic_dropout
                )
                crec["checks"] = checks
                if not all(c["passed"] for c in checks):
                    bad = [c for c in checks if not c["passed"]][:5]
                    raise AssertionError(f"{cname} training correctness failed: {bad}")
                crec["status"] = "passed"
                crec["max_abs"] = max((c.get("max_abs", 0.0) for c in checks), default=0.0)
                crec["max_rel"] = max((c.get("max_rel", 0.0) for c in checks), default=0.0)
                crec["correctness_scope"] = "eval_parity + finite_stochastic_dropout_train" if has_stochastic_dropout else "exact_cpu_pytorch_3step_parity"
                live_refs.append((m, run_fn, opt, last_in, last_tgt))
                steady_lr = float(spec["lr"])

                def _fn_train(rf=run_fn, gm=m, gi=last_in, gt=last_tgt, go=opt, slr=steady_lr):
                    return _run_inductor_step(rf, gm, gi, gt, spec, go, "training", slr)

                timed_fns[cname] = _fn_train
            torch.cuda.synchronize()
        except Exception as exc:
            crec.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())

    # 2. OpenAssembler
    oa_rec = {"status": "pending"}
    result["candidates"]["oa"] = oa_rec
    runtime = None
    try:
        bundle_dir = Path(args.bundle_dir)
        runtime = Runtime.load(bundle_dir)
        plan = runtime.plan
        oa_checks = []
        if mode == "inference":
            gpu_in = _gpu_inputs_from_cpu(cpu_batches[0][0], requires_grad=False)
            in_map = {s["name"]: x for s, x in zip(plan["inputs"], gpu_in)}
            runtime.poison_workspace() if runtime._module is not None else None
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                got_dict = runtime.forward(in_map)
                torch.cuda.synchronize()
            out_name = plan.get("loss_output") or plan["outputs"][0]
            chk = check_tensor(got_dict[out_name], expected_infer, "infer.prediction", rtol, atol)
            oa_checks.append(chk)
            oa_checks.append({"name": "canaries", **runtime.check_canaries()})
            with tempfile.TemporaryDirectory() as td:
                tp = Path(td) / "oa_trace.json"
                prof.export_chrome_trace(str(tp))
                from openassembler.modelfront.profiling import audit_trace
                audit = audit_trace(json.loads(tp.read_text()), runtime.launch_ledger)
            oa_checks.append({"name": "native_audit", "passed": bool(audit.get("passed"))})
            oa_rec["checks"] = oa_checks
            if not all(c["passed"] for c in oa_checks):
                bad = [c for c in oa_checks if not c["passed"]][:5]
                raise AssertionError(f"OA inference correctness failed: {bad}")
            oa_rec["status"] = "passed"
            oa_rec["max_abs"] = chk["max_abs"]
            oa_rec["max_rel"] = chk["max_rel"]
            oa_rec["vendor_compute_launches"] = 0
            timed_fns["oa"] = lambda rt=runtime, im=in_map: rt.forward(im)
        else:
            num_ref = None
            if has_stochastic_dropout:
                oa_factory = spec.get("oa_make_case") or spec["make_case"]
                oa_cpu_m, _, _ = oa_factory(seed)
                oa_cpu_m = oa_cpu_m.train(True)
                num_ref = CPUReference(plan, extract_weights(oa_cpu_m, plan))
            last_map, last_tgt = None, None
            for step, (cpu_in, cpu_tgt) in enumerate(cpu_batches):
                if step:
                    runtime.poison_workspace()
                gpu_in = _gpu_inputs_from_cpu(cpu_in, requires_grad=False)
                in_map = {s["name"]: x for s, x in zip(plan["inputs"], gpu_in)}
                gpu_tgt = cpu_tgt.cuda()
                lr = scheduled_lr(spec["lr"], spec.get("lr_schedule"), step)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                    got = runtime.train_step(in_map, gpu_tgt, lr)
                    torch.cuda.synchronize()
                with tempfile.TemporaryDirectory() as td:
                    tp = Path(td) / "oa_trace.json"
                    prof.export_chrome_trace(str(tp))
                    from openassembler.modelfront.profiling import audit_trace
                    audit = audit_trace(json.loads(tp.read_text()), runtime.launch_ledger)
                oa_checks.append({"name": f"step{step}.native_audit", "passed": bool(audit.get("passed"))})
                oa_checks.append({"name": f"step{step}.canaries", **runtime.check_canaries()})

                if num_ref is not None:
                    ref_in = {s["name"]: x.detach() for s, x in zip(plan["inputs"], cpu_in)}
                    ref_step = num_ref.train_step(ref_in, cpu_tgt, lr)
                    out_name = plan.get("loss_output") or plan["outputs"][0]
                    oa_checks.append(check_tensor(got["outputs"][out_name], ref_step["outputs"][out_name], f"step{step}.prediction", rtol, atol))
                    oa_checks.append(check_tensor(got["loss"], ref_step["loss"], f"step{step}.loss", rtol, atol))
                    for pspec in plan["parameters"]:
                        pname = pspec["name"]
                        if pname in ref_step["gradients"]["parameters"]:
                            oa_checks.append(check_tensor(got["gradients"]["parameters"][pname], ref_step["gradients"]["parameters"][pname], f"step{step}.grad.{pspec['target']}", rtol, atol))
                        if pname in num_ref.weights:
                            oa_checks.append(check_tensor(runtime.weights[pname], num_ref.weights[pname], f"step{step}.param.{pspec['target']}", rtol, atol))
                else:
                    snap = cpu_snaps[step]
                    oa_checks.append(check_tensor(got["prediction"], snap["prediction"], f"step{step}.prediction", rtol, atol))
                    oa_checks.append(check_tensor(got["loss"], snap["loss"], f"step{step}.loss", rtol, atol))
                    for i, pspec in enumerate(plan["inputs"]):
                        if f"input_grad.{i}" in snap and pspec["name"] in got["gradients"]["inputs"]:
                            oa_checks.append(check_tensor(got["gradients"]["inputs"][pspec["name"]], snap[f"input_grad.{i}"], f"step{step}.input_grad.{i}", rtol, atol))
                    state = runtime.optimizer_state_dict()
                    for pspec in plan["parameters"]:
                        pname, tname = pspec["name"], pspec["target"]
                        if f"grad.{tname}" in snap and pname in got["gradients"]["parameters"]:
                            oa_checks.append(check_tensor(got["gradients"]["parameters"][pname], snap[f"grad.{tname}"], f"step{step}.grad.{tname}", rtol, atol))
                        if f"param.{tname}" in snap:
                            oa_checks.append(check_tensor(runtime.weights[pname], snap[f"param.{tname}"], f"step{step}.param.{tname}", rtol, atol))
                        elif pname in plan.get("state_updates", {}):
                            oa_checks.append(check_tensor(runtime.weights[pname], snap[f"buffer.{tname}"],
                                                          f"step{step}.buffer.{tname}", rtol, atol))
                        for sk, sval in state["moments"].get(pname, {}).items():
                            refk = {"m": "exp_avg", "v": "exp_avg_sq", "max_v": "max_exp_avg_sq", "momentum": "momentum_buffer"}[sk]
                            if f"opt.{tname}.{refk}" in snap:
                                oa_checks.append(check_tensor(sval, snap[f"opt.{tname}.{refk}"], f"step{step}.opt.{tname}.{sk}", rtol, atol))
                last_map, last_tgt = in_map, gpu_tgt
            oa_rec["checks"] = oa_checks
            if not all(c["passed"] for c in oa_checks):
                bad = [c for c in oa_checks if not c["passed"]][:5]
                raise AssertionError(f"OA training correctness failed: {bad}")
            oa_rec["status"] = "passed"
            oa_rec["max_abs"] = max((c.get("max_abs", 0.0) for c in oa_checks if "max_abs" in c), default=0.0)
            oa_rec["max_rel"] = max((c.get("max_rel", 0.0) for c in oa_checks if "max_rel" in c), default=0.0)
            oa_rec["vendor_compute_launches"] = 0
            oa_rec["correctness_scope"] = "exact_CPUReference_Philox_3step" if num_ref is not None else "exact_cpu_pytorch_3step_parity"
            steady_lr = float(spec["lr"])
            timed_fns["oa"] = lambda rt=runtime, im=last_map, gt=last_tgt, slr=steady_lr: rt.train_step(im, gt, slr)
        torch.cuda.synchronize()
    except Exception as exc:
        oa_rec.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())

    # Step B: Paired Randomized Timing
    if timed_fns:
        rng = random.Random(seed)
        gpu_samples = {}
        wall_samples = {}
        orders = []
        for name in list(timed_fns):
            fn = timed_fns[name]
            try:
                torch.cuda.synchronize()
                for _ in range(warmups):
                    fn()
                    torch.cuda.synchronize()
                gpu_samples[name] = []
                wall_samples[name] = []
            except Exception as exc:
                result["candidates"][name].update(
                    status="failed",
                    error=f"warmup {type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
                timed_fns.pop(name, None)
        for _ in range(samples):
            if not timed_fns:
                break
            order = list(timed_fns)
            rng.shuffle(order)
            orders.append(order)
            for name in list(order):
                fn = timed_fns.get(name)
                if fn is None:
                    continue
                try:
                    torch.cuda.synchronize()
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    t0 = time.perf_counter()
                    ev0.record()
                    for _ in range(reps):
                        fn()
                    ev1.record()
                    ev1.synchronize()
                    t1 = time.perf_counter()
                    gpu_samples[name].append(ev0.elapsed_time(ev1) * 1000.0 / reps)
                    wall_samples[name].append((t1 - t0) * 1e6 / reps)
                except Exception as exc:
                    result["candidates"][name].update(
                        status="failed",
                        error=f"timing {type(exc).__name__}: {exc}",
                        traceback=traceback.format_exc(),
                    )
                    timed_fns.pop(name, None)

        for name in list(timed_fns):
            if len(gpu_samples.get(name, [])) == samples:
                result["candidates"][name]["timing"] = {
                    "gpu_us": summarize_samples(gpu_samples[name]),
                    "wall_us": summarize_samples(wall_samples[name]),
                    "repetitions": reps,
                    "samples": samples,
                }
            # Step C: Profile breakdown
            try:
                bd = _profile_breakdown(timed_fns[name], is_oa=(name == "oa"), get_expected_ledger=(lambda rt=runtime: rt.launch_ledger) if (name == "oa" and runtime is not None) else None)
                if name == "oa" and runtime is not None:
                    res_map = runtime.kernel_resources()
                    bd["oa_kernel_resources_summary"] = {
                        "total_kernels_loaded": len(res_map),
                        "max_regs": max((r["driver"].get("num_regs", 0) for r in res_map.values()), default=0),
                        "total_cubin_text_bytes": sum(r.get("kernel_text_bytes", 0) for r in res_map.values()),
                    }
                    if not bd.get("audit_passed", False):
                        raise AssertionError(f"OA runtime launched non-OA kernels: {bd.get('non_oa_kernels')}")
                breakdowns[name] = bd
            except Exception as exc:
                breakdowns[name] = {"error": f"{type(exc).__name__}: {exc}"}

        result["kernel_breakdowns"] = breakdowns
        result["sample_orders"] = orders

    # Strip full per-tensor check arrays if huge, keeping summary + any failures
    for cname, crec in result["candidates"].items():
        chks = crec.pop("checks", [])
        crec["checks_total"] = len(chks)
        crec["checks_passed"] = sum(1 for c in chks if c.get("passed"))
        failed = [c for c in chks if not c.get("passed")]
        if failed:
            crec["failed_checks"] = failed[:10]

    if runtime is not None:
        runtime.close()
    return result


def run_benchmark_case(module_name: str, case_id: str, scale: str, mode: str, *, reps: int, samples: int, warmups: int, timeout_s: int = 600) -> dict:
    """Orchestrate isolated cold compiles + paired correctness/timing evaluation."""
    with tempfile.TemporaryDirectory(prefix=f"oa_bench_{case_id}_{scale}_{mode}_") as td:
        root = Path(td)
        oa_bundle = root / "oa_bundle"
        ind_cache = root / "ind_cache"
        triton_cache = root / "triton_cache"
        ind_cache.mkdir()
        triton_cache.mkdir()

        def _invoke(action: str, extra_args: list[str], extra_env: dict[str, str] | None = None) -> dict:
            out_json = root / f"{action}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--action", action,
                "--module", module_name,
                "--case", case_id,
                "--scale", scale,
                "--mode", mode,
                "--out", str(out_json),
                *extra_args,
            ]
            env = {**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
            if extra_env:
                env.update(extra_env)
            try:
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                return {
                    "case": case_id,
                    "scale": scale,
                    "mode": mode,
                    "status": "failed",
                    "error": f"TimeoutExpired after {timeout_s}s",
                    "stdout": (exc.stdout or "")[-1500:] if isinstance(exc.stdout, str) else "",
                    "stderr": (exc.stderr or "")[-1500:] if isinstance(exc.stderr, str) else "",
                }
            if out_json.is_file():
                try:
                    return json.loads(out_json.read_text())
                except Exception as exc:
                    return {
                        "case": case_id,
                        "scale": scale,
                        "mode": mode,
                        "status": "failed",
                        "error": f"Malformed worker JSON: {type(exc).__name__}: {exc}",
                    }
            return {
                "case": case_id,
                "scale": scale,
                "mode": mode,
                "status": "failed",
                "error": f"Worker exited with code {proc.returncode}",
                "stdout": proc.stdout[-1500:],
                "stderr": proc.stderr[-1500:],
            }

        oa_cold = _invoke("oa_cold", ["--bundle-dir", str(oa_bundle)])
        ind_cold = _invoke(
            "inductor_cold",
            [],
            extra_env={"TORCHINDUCTOR_CACHE_DIR": str(ind_cache), "TRITON_CACHE_DIR": str(triton_cache)},
        )
        paired = _invoke(
            "paired_eval",
            ["--bundle-dir", str(oa_bundle), "--reps", str(reps), "--samples", str(samples), "--warmups", str(warmups)],
            extra_env={"TORCHINDUCTOR_CACHE_DIR": str(ind_cache), "TRITON_CACHE_DIR": str(triton_cache)},
        )

        # Combine cold compile + steady-state + N=1,10,100,1000 amortization
        paired.setdefault("case", case_id)
        paired.setdefault("scale", scale)
        paired.setdefault("mode", mode)
        cands = paired.setdefault("candidates", {})
        cands.setdefault("eager", {"status": "failed"})
        cands.setdefault("inductor", {"status": "failed"})
        cands.setdefault("oa", {"status": "failed"})
        if paired.get("status") == "failed" and paired.get("error"):
            for cname, crec in cands.items():
                if crec.get("status") != "passed" and not crec.get("error"):
                    crec["error"] = f"paired_eval crashed: {paired['error']}"

        cands["eager"]["cold_compile_ms"] = 0.0
        if ind_cold.get("status") == "built":
            cands["inductor"]["cold_compile"] = ind_cold
            cands["inductor"]["cold_compile_ms"] = ind_cold["cold_compile_ms"]
        else:
            cands["inductor"]["cold_compile"] = ind_cold
            cands["inductor"]["cold_compile_ms"] = None

        if oa_cold.get("status") == "built":
            cands["oa"]["cold_compile"] = oa_cold
            cands["oa"]["cold_compile_ms"] = oa_cold["cold_compile_ms"]
        else:
            cands["oa"]["cold_compile"] = oa_cold
            cands["oa"]["cold_compile_ms"] = None
            if cands["oa"].get("status") != "passed":
                cands["oa"]["error"] = oa_cold.get("error", cands["oa"].get("error"))

        for cname, crec in cands.items():
            cc = crec.get("cold_compile_ms")
            t = crec.get("timing", {})
            gpu_med = t.get("gpu_us", {}).get("median")
            wall_med = t.get("wall_us", {}).get("median")
            if crec.get("status") == "passed" and cc is not None and gpu_med is not None:
                crec["amortized_gpu_ms"] = {str(n): float(cc + n * gpu_med / 1000.0) for n in (1, 10, 100, 1000)}
                crec["amortized_wall_ms"] = {str(n): float(cc + n * wall_med / 1000.0) for n in (1, 10, 100, 1000)}

        ratios = {}
        oa_t = cands["oa"].get("timing", {})
        if cands["oa"].get("status") == "passed" and oa_t:
            oa_gpu = oa_t["gpu_us"]["median"]
            oa_wall = oa_t["wall_us"]["median"]
            for other in ("eager", "inductor"):
                ot = cands[other].get("timing", {})
                if cands[other].get("status") == "passed" and ot:
                    ratios[f"{other}_over_oa_gpu"] = float(ot["gpu_us"]["median"] / oa_gpu)
                    ratios[f"{other}_over_oa_wall"] = float(ot["wall_us"]["median"] / oa_wall)
                    for n in (1, 10, 100, 1000):
                        oa_tot = cands["oa"]["amortized_gpu_ms"][str(n)]
                        oth_tot = cands[other]["amortized_gpu_ms"][str(n)]
                        ratios[f"{other}_over_oa_total_N{n}"] = float(oth_tot / oa_tot)
        paired["speed_ratios"] = ratios
        return paired


def gpu_environment() -> dict:
    import triton
    import openassembler
    props = torch.cuda.get_device_properties(0)
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "triton": triton.__version__,
        "openassembler": openassembler.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": props.name,
        "compute_capability": [props.major, props.minor],
        "gpu_memory_gb": round(props.total_memory / (1024**3), 2),
        "tf32_enabled": False,
    }


def _fmt_num(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def render_markdown_report(title: str, results: list[dict], env: dict) -> str:
    """Render structured markdown tables from benchmark result records."""
    lines = [
        f"# {title}",
        "",
        f"- **GPU**: `{env.get('gpu', 'unknown')}` ({env.get('gpu_memory_gb', '?')} GB, SM {env.get('compute_capability')})",
        f"- **Stack**: PyTorch `{env.get('torch')}`, Triton `{env.get('triton')}`, OpenAssembler `{env.get('openassembler')}`, CUDA `{env.get('cuda_runtime')}`, TF32 disabled",
        f"- **Methodology**: Fresh process + fresh caches (`cache=False` for OA, isolated `TORCHINDUCTOR_CACHE_DIR` & `TRITON_CACHE_DIR` for Inductor) for cold compile; CPU correctness verified FIRST (`rtol=2e-4, atol=2e-5`); paired randomized CUDA-event & wall timings.",
        "",
        "## Steady-State Execution & Cold Compile Summary",
        "",
        "| Case | Scale | Mode | OA Status | Cold Compile (ms) OA / Ind | Steady GPU (us/step) OA / Ind / Eager | Speedup vs Ind / Eager | Max Abs Err (OA) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        c = r.get("candidates", {})
        oa, ind, eag = c.get("oa", {}), c.get("inductor", {}), c.get("eager", {})
        cc_oa = _fmt_num(oa.get("cold_compile_ms"), 0)
        cc_ind = _fmt_num(ind.get("cold_compile_ms"), 0)
        g_oa = _fmt_num(oa.get("timing", {}).get("gpu_us", {}).get("median"))
        g_ind = _fmt_num(ind.get("timing", {}).get("gpu_us", {}).get("median"))
        g_eag = _fmt_num(eag.get("timing", {}).get("gpu_us", {}).get("median"))
        sr = r.get("speed_ratios", {})
        s_ind = _fmt_num(sr.get("inductor_over_oa_gpu"), 2) + "x" if "inductor_over_oa_gpu" in sr else "-"
        s_eag = _fmt_num(sr.get("eager_over_oa_gpu"), 2) + "x" if "eager_over_oa_gpu" in sr else "-"
        err = f"{oa.get('max_abs', 0.0):.2e}" if oa.get("status") == "passed" else "-"
        lines.append(
            f"| `{r.get('case', '?')}` | `{r.get('scale', '?')}` | {r.get('mode', '?')} | {oa.get('status', 'failed')} | {cc_oa} / {cc_ind} | {g_oa} / {g_ind} / {g_eag} | {s_ind} / {s_eag} | {err} |"
        )

    lines += [
        "",
        "## Total Time Amortization (`compile + N * step` in ms, GPU timing)",
        "",
        "| Case | Scale | Mode | N=1 (OA / Ind / Eager) | N=10 (OA / Ind / Eager) | N=100 (OA / Ind / Eager) | N=1000 (OA / Ind / Eager) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        c = r.get("candidates", {})
        oa, ind, eag = c.get("oa", {}), c.get("inductor", {}), c.get("eager", {})
        cols = []
        for n in ("1", "10", "100", "1000"):
            v_oa = _fmt_num(oa.get("amortized_gpu_ms", {}).get(n), 1)
            v_ind = _fmt_num(ind.get("amortized_gpu_ms", {}).get(n), 1)
            v_eag = _fmt_num(eag.get("amortized_gpu_ms", {}).get(n), 1)
            cols.append(f"{v_oa} / {v_ind} / {v_eag}")
        lines.append(f"| `{r.get('case', '?')}` | `{r.get('scale', '?')}` | {r.get('mode', '?')} | {' | '.join(cols)} |")

    lines += [
        "",
        "## Kernel Launch & Compile Phase Breakdowns",
        "",
        "| Case | Scale | Mode | OA Capture+Plan / Build / Load (ms) | Launches (OA / Ind / Eager) | OA Max Regs | OA Top Kernel | Ind Top Kernel |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    failures = []
    for r in results:
        c = r.get("candidates", {})
        oa_cc = c.get("oa", {}).get("cold_compile") or {}
        cap = _fmt_num(oa_cc.get("capture_and_plan_ms"), 0)
        bld = _fmt_num(oa_cc.get("bundle_build_ms"), 0)
        lod = _fmt_num(oa_cc.get("runtime_load_ms"), 0)
        bd = r.get("kernel_breakdowns", {})
        l_oa = bd.get("oa", {}).get("total_launches", "-")
        l_ind = bd.get("inductor", {}).get("total_launches", "-")
        l_eag = bd.get("eager", {}).get("total_launches", "-")
        regs = oa_cc.get("max_regs", "-")
        top_oa = (bd.get("oa", {}).get("top_kernels") or [{}])[0]
        top_ind = (bd.get("inductor", {}).get("top_kernels") or [{}])[0]
        t_oa_s = f"`{top_oa['kernel'][:24]}` ({top_oa['total_us']:.0f}us)" if top_oa else "-"
        t_ind_s = f"`{top_ind['kernel'][:24]}` ({top_ind['total_us']:.0f}us)" if top_ind else "-"
        lines.append(
            f"| `{r.get('case', '?')}` | `{r.get('scale', '?')}` | {r.get('mode', '?')} | {cap} / {bld} / {lod} | {l_oa} / {l_ind} / {l_eag} | {regs} | {t_oa_s} | {t_ind_s} |"
        )
        for cname in ("oa", "inductor", "eager"):
            crec = c.get(cname, {})
            if crec.get("status") != "passed":
                err_msg = crec.get("error") or r.get("error") or "unknown failure"
                failures.append(f"- `{r.get('case', '?')}` (`{r.get('scale', '?')}`, `{r.get('mode', '?')}`) [{cname}]: {err_msg.splitlines()[0][:240]}")
    if failures:
        lines += ["", "## Failures & Diagnostics", "", *failures]
    return "\n".join(lines) + "\n"


def load_resume_map(out_json: Path, *, resume: bool = False, retry_failed: bool = False) -> dict[tuple[str, str, str], dict]:
    """Load prior completed benchmark records for ``--resume`` runs."""
    if not resume or not out_json.is_file():
        return {}
    data = json.loads(out_json.read_text())
    kept: dict[tuple[str, str, str], dict] = {}
    for rec in data.get("results", []):
        case_id = rec.get("case")
        scale = rec.get("scale")
        mode = rec.get("mode")
        if not (case_id and scale and mode):
            continue
        if rec.get("status") == "failed":
            continue
        if retry_failed:
            cands = rec.get("candidates", {})
            if rec.get("error") or any(cands.get(k, {}).get("status") != "passed" for k in ("oa", "inductor", "eager")):
                continue
        kept[(case_id, scale, mode)] = rec
    return kept


def save_suite_outputs(
    out_json: Path,
    out_md: Path,
    suite: str,
    title: str,
    env: dict,
    results: list[dict],
) -> None:
    """Persist structured JSON and rendered Markdown benchmark summaries."""
    payload = {"schema": 1, "suite": suite, "environment": env, "results": results}
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    out_md.write_text(render_markdown_report(title, results, env))


def _worker_main():
    p = argparse.ArgumentParser()
    p.add_argument("--action", required=True, choices=["oa_cold", "inductor_cold", "paired_eval"])
    p.add_argument("--module", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--scale", required=True)
    p.add_argument("--mode", required=True, choices=["inference", "training"])
    p.add_argument("--out", required=True)
    p.add_argument("--bundle-dir", default="")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--warmups", type=int, default=4)
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if args.action == "oa_cold":
            payload = _worker_oa_cold(args)
        elif args.action == "inductor_cold":
            payload = _worker_inductor_cold(args)
        else:
            payload = _worker_paired_eval(args)
    except BaseException as exc:
        payload = {
            "case": args.case,
            "scale": args.scale,
            "mode": args.mode,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "candidates": {},
        }
    out_path.write_text(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    _worker_main()
