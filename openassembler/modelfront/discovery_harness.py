"""Compiler-grounded assisted model discovery harness (Local ML, Nemotron, Hybrid).

Pure stdlib implementation (zero third-party runtime dependencies; ``torch`` is
only ever invoked inside an isolated subprocess during Gate 3 CPU FX preflight).
Enforces a 3-gate verification pipeline (Static/Security -> Config Schema ->
Isolated CPU FX Preflight) with deterministic micro-repair and bounded CEGIS.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request

from . import discovery_choices as tasks
from .discovery import _json_value
from .discovery_context import build_repo_context
from .discovery_policy import LocalDiscoveryPolicy
from .optimizer import optimizer_options
from .precision import MODEL_MATH_MODES
from .registry import validate as validate_custom_ops

HARNESS_VERSION = "3.5"
ASSIST_MODES = ("local", "nemotron", "ollama", "hybrid")

ALLOWED_CONTRACT_FIELDS = frozenset({
    # Core
    "entrypoint", "factory", "forward_method", "input_shapes", "input_dtypes", "input_ranges", "math", "mode",
    # Construction
    "factory_args", "factory_kwargs", "factory_config",
    # Training / inference
    "loss", "ignore_index", "label_smoothing", "optimizer", "learning_rate",
    "momentum", "weight_decay", "beta1", "beta2", "epsilon",
    "dampening", "nesterov", "maximize", "amsgrad", "lr_schedule", "clip_grad_norm",
    # Graph / capture
    "output_key", "output_index", "dropout", "allow_inplace", "autograd_functions", "prepare",
    # Custom ops
    "custom_ops",
})

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_CUDA_GLOBAL_SYM_RE = re.compile(r"__global__\s+void\s+([A-Za-z_]\w*)\s*\(")
_PTX_ENTRY_SYM_RE = re.compile(r"\.(?:visible\s+)?\.entry\s+([A-Za-z_]\w*)")


def extract_json_payload(text: str):
    """Extract a JSON object or ``null`` from LLM output, stripping ``<think>`` and fences."""
    if not isinstance(text, str):
        raise ValueError("response content must be a string")
    cleaned = _THINK_RE.sub("", text).strip()
    # Handle unclosed <think> block preceding a fenced or bare JSON payload
    if "<think>" in cleaned.lower():
        idx_close = cleaned.lower().rfind("</think>")
        if idx_close != -1:
            cleaned = cleaned[idx_close + len("</think>"):].strip()
    m_fence = _FENCE_RE.search(cleaned)
    if m_fence:
        cleaned = m_fence.group(1).strip()
    if cleaned == "null":
        return None
    try:
        return json.loads(cleaned)
    except ValueError:
        pass
    # Fallback: extract the outermost balanced JSON object
    start = cleaned.find("{")
    if start == -1:
        if re.search(r"\bnull\b", cleaned):
            return None
        raise ValueError("no JSON object found in model response")
    depth = 0
    in_str = False
    esc = False
    for pos in range(start, len(cleaned)):
        ch = cleaned[pos]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start:pos + 1])
    raise ValueError("unterminated JSON object in model response")


def _safe_contained_file(root: Path, rel: str) -> Path | None:
    if not isinstance(rel, str) or not rel:
        return None
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        return None
    resolved_root = root.resolve()
    cur = resolved_root
    for part in p.parts:
        cur = cur / part
        if cur.is_symlink():
            return None
    target = (resolved_root / p).resolve()
    if not target.is_file() or not target.is_relative_to(resolved_root):
        return None
    return target


def _ast_has_symbol(path: Path, symbol: str) -> bool:
    try:
        if path.stat().st_size > 2 * 1024 * 1024:
            return False
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return False
    parts = symbol.split(".")
    cur_body = tree.body
    for idx, part in enumerate(parts):
        found = None
        for node in cur_body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == part:
                found = node
                break
        if found is None:
            return False
        if idx < len(parts) - 1:
            if not isinstance(found, ast.ClassDef):
                return False
            cur_body = found.body
    return True


def _kernel_has_symbol(path: Path, symbol: str) -> bool:
    suf = path.suffix.lower()
    if suf == ".py":
        return _ast_has_symbol(path, symbol)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if suf in (".cu", ".cuh"):
        return any(m.group(1) == symbol for m in _CUDA_GLOBAL_SYM_RE.finditer(text))
    if suf == ".ptx":
        return any(m.group(1) == symbol for m in _PTX_ENTRY_SYM_RE.finditer(text))
    return False


def validate_gate1_static_security(
    proposal,
    root: Path,
    inspected_py: set[str],
    *,
    entrypoint_hint: str | None = None,
    input_shapes_hint: list[list[int]] | None = None,
    input_dtypes_hint: list[str] | None = None,
    observed_methods: frozenset[tuple[str, str, str]] = frozenset(),
) -> tuple[bool, str | None, dict | None]:
    """Gate 1: Strict allowlist, path containment, AST symbol existence, and hint consistency."""
    if proposal is None:
        return False, "the source excerpts did not establish a unique model contract", None
    if not isinstance(proposal, dict):
        return False, "the proposed model contract must be a JSON object", None
    unknown = sorted(set(proposal) - ALLOWED_CONTRACT_FIELDS)
    if unknown or not _json_value(proposal):
        detail = f" ({', '.join(unknown)})" if unknown else ""
        return False, f"the proposed model contract contains unsupported fields or values{detail}", None

    cfg = dict(proposal)
    hint_file, _, hint_fac = (entrypoint_hint or "").rpartition(":") if (entrypoint_hint and ":" in entrypoint_hint) else (entrypoint_hint or "", "", "")

    name = cfg.get("entrypoint")
    symbol = cfg.get("factory")
    if (
        not isinstance(name, str)
        or name not in inspected_py
        or not isinstance(symbol, str)
        or not symbol.isidentifier()
        or (hint_file and hint_file != name)
        or (hint_fac and hint_fac != symbol)
    ):
        return False, "the proposed entrypoint is outside the inspected Python files or conflicts with the requested entrypoint", None

    entry_path = _safe_contained_file(root, name)
    if entry_path is None or entry_path.stat().st_size > 2 * 1024 * 1024:
        return False, "the proposed model source exceeds the repository discovery bounds", None
    try:
        tree = ast.parse(entry_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return False, "could not parse the proposed Python entrypoint", None
    if not any(isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == symbol for node in tree.body):
        return False, "the proposed factory is missing from the selected Python file", None

    if "forward_method" in cfg:
        method = cfg["forward_method"]
        if (not isinstance(method, str) or method.startswith("_") or not method.isidentifier()
                or not (method.startswith("forward_") or (name, symbol, method) in observed_methods)
                or not _ast_has_symbol(entry_path, f"{symbol}.{method}")):
            return False, "the selected forward method must be a discovered public tensor method", None

    if input_shapes_hint is not None:
        if cfg.get("input_shapes", input_shapes_hint) != input_shapes_hint:
            return False, "the proposed input shapes conflict with the supplied shapes", None
        cfg["input_shapes"] = input_shapes_hint
    if "input_shapes" not in cfg:
        return False, "the response did not identify input shapes", None
    if input_dtypes_hint is not None:
        if cfg.get("input_dtypes", input_dtypes_hint) != input_dtypes_hint:
            return False, "the proposed data types conflict with the supplied example batch", None
        cfg["input_dtypes"] = list(input_dtypes_hint)

    # Validate factory_config class existence inside repo
    fc = cfg.get("factory_config")
    if fc is not None:
        if not isinstance(fc, dict) or not isinstance(fc.get("class"), str) or not fc["class"].isidentifier():
            return False, "factory_config must specify a valid class name", None
        fc_mod = fc.get("module")
        if fc_mod is not None:
            if not isinstance(fc_mod, str) or not fc_mod or ".." in fc_mod or "/" in fc_mod or "\\" in fc_mod:
                return False, "factory_config.module must be a valid module name inside the repository", None
            rel_candidates = [
                fc_mod.replace(".", "/") + ".py",
                fc_mod.replace(".", "/") + "/__init__.py",
                "src/" + fc_mod.replace(".", "/") + ".py",
            ]
            fc_path = next((_safe_contained_file(root, rc) for rc in rel_candidates if _safe_contained_file(root, rc)), None)
            if fc_path is None or not _ast_has_symbol(fc_path, fc["class"]):
                return False, f"factory_config class {fc['class']!r} not found in module {fc_mod!r}", None
        elif not _ast_has_symbol(entry_path, fc["class"]):
            return False, f"factory_config class {fc['class']!r} not found in {name}", None

    # Validate custom_ops files & symbols strictly within root
    cops = cfg.get("custom_ops")
    if cops is not None:
        if not isinstance(cops, list) or any(not isinstance(e, dict) for e in cops):
            return False, "custom_ops must be a list of tables", None
        for idx, op in enumerate(cops):
            for key, is_kernel in (("replace", False), ("kernel", True)):
                val = op.get(key)
                if not isinstance(val, str) or ":" not in val:
                    return False, f"custom_ops[{idx}].{key} must be 'file:symbol'", None
                rel_p, _, sym = val.rpartition(":")
                target = _safe_contained_file(root, rel_p)
                if target is None:
                    return False, f"custom_ops[{idx}].{key} path {rel_p!r} escapes or is missing from repository", None
                ok_sym = _kernel_has_symbol(target, sym) if is_kernel else _ast_has_symbol(target, sym)
                if not ok_sym:
                    return False, f"custom_ops[{idx}].{key} symbol {sym!r} not found in {rel_p}", None

    return True, None, cfg


def validate_gate2_config(cfg: dict) -> tuple[bool, str | None]:
    """Gate 2: Full OpenAssembler [model] schema, bounds, optimizer, and mutual-exclusion checks."""
    shapes = cfg.get("input_shapes")
    if (
        not isinstance(shapes, list)
        or not shapes
        or any(not isinstance(s, list) or not s or any(type(d) is not int or d <= 0 for d in s) for s in shapes)
    ):
        return False, "model.input_shapes must be a nonempty array of positive integer shapes"
    if any(math.prod(s) > 2**28 for s in shapes):
        return False, "model input exceeds the bounded native model element limit (2^28)"

    dtypes = cfg.get("input_dtypes", ["f32"] * len(shapes))
    if not isinstance(dtypes, list) or len(dtypes) != len(shapes) or any(t not in ("f32", "i64", "bool", "c64") for t in dtypes):
        return False, "model.input_dtypes must declare f32, i64, bool or c64 for each input"
    if "c64" in dtypes and (cfg.get("mode", "inference") != "inference" or cfg.get("math", "fp32") != "fp32"):
        return False, "c64 model inputs require FP32 inference"
    if any(t == "c64" and math.prod(s) > 2**27 for s, t in zip(shapes, dtypes)):
        return False, "c64 input exceeds the bounded model storage limit"

    ranges = cfg.get("input_ranges", [[0, 1] for _ in shapes])
    if not isinstance(ranges, list) or len(ranges) != len(shapes):
        return False, "model.input_ranges must match input count"
    for dt, bounds in zip(dtypes, ranges):
        if dt == "i64":
            if (
                not isinstance(bounds, list)
                or len(bounds) != 2
                or any(type(x) is not int for x in bounds)
                or not -(2**31) <= bounds[0] < bounds[1] <= 2**31
            ):
                return False, "i64 input_ranges require integer [lower, upper) bounds within [-2^31, 2^31]"

    if cfg.get("math", "fp32") not in MODEL_MATH_MODES:
        return False, f"model.math must be one of {', '.join(MODEL_MATH_MODES)}"
    mode = cfg.get("mode", "inference")
    if mode not in ("inference", "training"):
        return False, "model.mode must be 'inference' or 'training'"
    if cfg.get("loss", "mse") not in ("mse", "cross_entropy"):
        return False, "model.loss must be 'mse' or 'cross_entropy'"

    if "ignore_index" in cfg and cfg["ignore_index"] is not None and type(cfg["ignore_index"]) is not int:
        return False, "model.ignore_index must be an integer"
    ls = cfg.get("label_smoothing", 0.0)
    if type(ls) not in (int, float) or not (0.0 <= float(ls) < 1.0):
        return False, "model.label_smoothing must be in [0.0, 1.0)"

    if "learning_rate" in cfg and cfg["learning_rate"] is not None:
        lr = cfg["learning_rate"]
        if type(lr) not in (int, float) or not math.isfinite(float(lr)) or float(lr) <= 0.0:
            return False, "model.learning_rate must be a finite positive number"

    try:
        optimizer_options({
            "name": cfg.get("optimizer", "sgd"),
            **{k: cfg[k] for k in ("beta1", "beta2", "epsilon", "weight_decay", "momentum", "dampening", "nesterov", "maximize", "amsgrad") if k in cfg},
        })
    except ValueError as exc:
        return False, str(exc)

    if "clip_grad_norm" in cfg and cfg["clip_grad_norm"] is not None:
        clip = cfg["clip_grad_norm"]
        if type(clip) not in (int, float) or not math.isfinite(float(clip)) or float(clip) <= 0.0:
            return False, "model.clip_grad_norm must be a finite positive number"
        if mode != "training":
            return False, "model.clip_grad_norm requires training mode"

    if "lr_schedule" in cfg and cfg["lr_schedule"] is not None:
        sched = cfg["lr_schedule"]
        allowed_s = {"name", "warmup_steps", "total_steps", "min_lr", "gamma", "step_size"}
        if (
            not isinstance(sched, dict)
            or set(sched) - allowed_s
            or sched.get("name", "constant") not in ("constant", "linear", "cosine", "step")
            or any(type(sched.get(k, 1)) is not int or sched.get(k, 1) < 0 for k in ("warmup_steps", "total_steps", "step_size"))
            or any(type(sched.get(k, 0.0)) not in (int, float) or sched.get(k, 0.0) < 0 for k in ("min_lr", "gamma"))
        ):
            return False, "model.lr_schedule must be {name, warmup_steps, total_steps, min_lr, gamma, step_size}"

    if "output_key" in cfg and cfg["output_key"] is not None and "output_index" in cfg and cfg["output_index"] is not None:
        return False, "specify at most one of model.output_key or model.output_index"
    if "output_key" in cfg and cfg["output_key"] is not None:
        if not isinstance(cfg["output_key"], str) or not cfg["output_key"]:
            return False, "model.output_key must be a nonempty string"
    if "output_index" in cfg and cfg["output_index"] is not None:
        if type(cfg["output_index"]) is not int or cfg["output_index"] < 0:
            return False, "model.output_index must be a nonnegative integer"

    if cfg.get("dropout", "error") not in ("error", "eval", "rng"):
        return False, "model.dropout must be 'error', 'eval', or 'rng'"
    if type(cfg.get("allow_inplace", False)) is not bool:
        return False, "model.allow_inplace must be true or false"
    if cfg.get("autograd_functions", "error") not in ("error", "differentiate"):
        return False, "model.autograd_functions must be 'error' or 'differentiate'"
    if cfg.get("prepare", "strict") not in ("strict", "auto_cpu_fp32"):
        return False, "model.prepare must be 'strict' or 'auto_cpu_fp32'"

    fargs = cfg.get("factory_args", [])
    fkwargs = cfg.get("factory_kwargs", {})
    if not isinstance(fargs, list) or not isinstance(fkwargs, dict) or any(not k.isidentifier() for k in fkwargs):
        return False, "model.factory_args/factory_kwargs must be valid constructor arguments"

    if "factory_config" in cfg and cfg["factory_config"] is not None:
        fc = cfg["factory_config"]
        if not isinstance(fc, dict) or set(fc) - {"module", "class", "kwargs", "as_kwarg"}:
            return False, "model.factory_config must specify {class, kwargs, optional module, optional as_kwarg}"
        if "as_kwarg" in fc and (not isinstance(fc["as_kwarg"], str) or not fc["as_kwarg"].isidentifier()):
            return False, "model.factory_config.as_kwarg must be a Python identifier"
        fck = fc.get("kwargs", {})
        if not isinstance(fck, dict) or any(not k.isidentifier() for k in fck):
            return False, "model.factory_config.kwargs must have valid identifier keys"

    if "custom_ops" in cfg and cfg["custom_ops"] is not None:
        try:
            validate_custom_ops(cfg["custom_ops"])
        except ValueError as exc:
            return False, str(exc)

    return True, None


def _build_worker_config(cfg: dict) -> dict:
    shapes = cfg["input_shapes"]
    dtypes = cfg.get("input_dtypes", ["f32"] * len(shapes))
    ranges = cfg.get("input_ranges", [[0, 1] for _ in shapes])
    policy = optimizer_options({
        "name": cfg.get("optimizer", "sgd"),
        **{k: cfg[k] for k in ("beta1", "beta2", "epsilon", "weight_decay", "momentum", "dampening", "nesterov", "maximize", "amsgrad") if k in cfg},
    })
    out = {
        "entrypoint": cfg["entrypoint"],
        "factory": cfg["factory"],
        "input_shapes": shapes,
        "input_dtypes": dtypes,
        "input_ranges": ranges,
        "math": cfg.get("math", "fp32"),
        "mode": cfg.get("mode", "inference"),
        "loss": cfg.get("loss", "mse"),
        "optimizer_policy": policy,
        "factory_args": cfg.get("factory_args", []),
        "factory_kwargs": cfg.get("factory_kwargs", {}),
        "seed": 7,
        "steps": 3,
        "learning_rate": cfg.get("learning_rate", 0.01),
        "dropout": cfg.get("dropout", "error"),
        "allow_inplace": cfg.get("allow_inplace", False),
        "prepare": cfg.get("prepare", "strict"),
        "autograd_functions": cfg.get("autograd_functions", "error"),
        "label_smoothing": cfg.get("label_smoothing", 0.0),
    }
    for opt_k in ("factory_config", "forward_method", "ignore_index", "output_key", "output_index", "clip_grad_norm", "lr_schedule", "custom_ops"):
        if cfg.get(opt_k) is not None:
            out[opt_k] = cfg[opt_k]
    return out


_PREFLIGHT_SUBPROC_CODE = r"""
import json, re, sys
from pathlib import Path

req = json.loads(sys.stdin.read())
try:
    import torch  # noqa: F401
except ImportError:
    print(json.dumps({"status": "skipped_no_torch", "ok": False, "errors": ["CPU FX preflight requires PyTorch"], "warnings": [], "detected": {}}))
    sys.exit(0)

from openassembler.modelfront import worker

source = Path(req["source_root"]).resolve()
cfg = req["config"]
res = worker.process({
    "action": "preflight",
    "config": cfg,
    "source_root": str(source),
    "check_training": bool(cfg.get("mode") == "training"),
})
if res.get("ok"):
    print(json.dumps({
        "status": "ok",
        "ok": True,
        "errors": [],
        "warnings": res.get("warnings", []),
        "detected": res.get("detected", {}),
    }))
    sys.exit(0)

errs = list(res.get("errors") or [])
if res.get("error"):
    errs.append(str(res["error"]))
err_blob = " | ".join(str(e) for e in errs).lower()
cops = cfg.get("custom_ops") or []
has_cu_op = any(
    isinstance(op, dict) and str(op.get("kernel", "")).rpartition(":")[0].endswith((".cu", ".cuh"))
    for op in cops
)
nvcc_missing = has_cu_op and ("nvcc" in err_blob) and any(
    tok in err_blob for tok in ("not found", "no such file", "command not found", "failed", "unavailable", "missing", "cannot find")
)
if nvcc_missing:
    # Verify static .cu __global__ symbol + CPU eager forward without custom_ops
    try:
        for op in cops:
            krel, _, ksym = op["kernel"].rpartition(":")
            kp = (source / krel).resolve()
            if not kp.is_file() or not kp.is_relative_to(source):
                raise ValueError(f"missing kernel file {krel}")
            if krel.endswith((".cu", ".cuh")):
                txt = kp.read_text(encoding="utf-8", errors="replace")
                if not re.search(rf"__global__\s+void\s+{re.escape(ksym)}\s*\(", txt):
                    raise ValueError(f"CUDA __global__ symbol {ksym} not found in {krel}")
        cfg_no_cu = {k: v for k, v in cfg.items() if k != "custom_ops"}
        with worker._cpu_capture():
            model = worker._model(source, cfg_no_cu)
            ex = worker._examples(cfg_no_cu)
            with torch.no_grad():
                out = model(*ex)
            if cfg.get("output_key") is not None:
                if not isinstance(out, dict) or cfg["output_key"] not in out:
                    raise ValueError(f"output_key {cfg['output_key']!r} missing from model output")
            elif cfg.get("output_index") is not None:
                if not isinstance(out, (tuple, list)) or cfg["output_index"] >= len(out):
                    raise ValueError(f"output_index {cfg['output_index']} out of range for model output")
        print(json.dumps({
            "status": "ok_without_nvcc",
            "ok": True,
            "nvcc_unavailable": True,
            "errors": [],
            "warnings": ["local nvcc unavailable; verified CPU eager forward and static .cu __global__ symbols"],
            "detected": res.get("detected", {}),
        }))
        sys.exit(0)
    except Exception as exc:
        print(json.dumps({
            "status": "failed",
            "ok": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "warnings": [],
            "detected": res.get("detected", {}),
        }))
        sys.exit(0)

print(json.dumps({
    "status": "failed",
    "ok": False,
    "errors": errs or ["FX preflight failed"],
    "warnings": res.get("warnings", []),
    "detected": res.get("detected", {}),
}))
"""


DEFAULT_PREFLIGHT_MAX_PARAMS = 150_000_000


def _collect_cfg_dicts(obj, out: list[dict]) -> None:
    if isinstance(obj, dict):
        out.append(obj)
        if isinstance(obj.get("model"), dict):
            out.append(obj["model"])
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_cfg_dicts(item, out)


def estimate_model_params(cfg: dict) -> tuple[int, str | None]:
    """Conservatively estimate parameter count from YAML/dict constructor arguments."""
    dicts: list[dict] = []
    _collect_cfg_dicts(cfg.get("factory_args"), dicts)
    _collect_cfg_dicts(cfg.get("factory_kwargs"), dicts)
    if isinstance(cfg.get("factory_config"), dict):
        _collect_cfg_dicts(cfg["factory_config"].get("kwargs"), dicts)
    if not dicts:
        return 0, None

    def _int_val(*keys: str) -> int:
        for d in dicts:
            for k in keys:
                v = d.get(k)
                if type(v) is int and v > 0:
                    return v
        return 0

    def _float_val(*keys: str) -> float:
        for d in dicts:
            for k in keys:
                v = d.get(k)
                if type(v) in (int, float) and math.isfinite(float(v)) and float(v) > 0:
                    return float(v)
        return 0.0

    vocab = _int_val("vocab_size", "vocab", "n_vocab")
    d_model = _int_val("d_model", "hidden_dim", "hidden_size", "embed_dim", "n_embd", "node_dim")
    n_layers = _int_val("n_layers", "num_layers", "num_hidden_layers", "n_blocks")
    if d_model and not n_layers:
        n_layers = 1
    num_experts = _int_val("num_experts") or 1
    moe_every = _int_val("moe_every_n_layers") or 1
    ffn_dim = _int_val("expert_hidden_dim", "ffn_dim", "intermediate_size")
    if not ffn_dim and d_model:
        mlp_ratio = _float_val("mlp_ratio")
        ffn_dim = int(d_model * (mlp_ratio or 4.0))

    embed_params = vocab * d_model if (vocab and d_model) else 0
    attn_params = n_layers * 4 * d_model * d_model if (d_model and n_layers) else 0
    if num_experts > 1 and d_model and n_layers:
        moe_layers = max(1, n_layers // moe_every) if n_layers >= moe_every else 1
        dense_layers = max(0, n_layers - moe_layers)
        ffn_params = (moe_layers * num_experts + dense_layers) * 3 * d_model * ffn_dim
    elif d_model and n_layers:
        ffn_params = n_layers * 2 * d_model * ffn_dim
    else:
        ffn_params = 0

    total = embed_params + attn_params + ffn_params
    if total <= 0:
        return 0, None
    label = f"~{total / 1e9:.2f}B params" if total >= 1_000_000_000 else f"~{total / 1e6:.1f}M params"
    return total, label


def _memory_guard(cfg: dict) -> dict | None:
    est_params, param_label = estimate_model_params(cfg)
    raw_limit = os.environ.get("OPENASSEMBLER_PREFLIGHT_MAX_PARAMS")
    try:
        max_params = int(raw_limit) if raw_limit is not None else DEFAULT_PREFLIGHT_MAX_PARAMS
    except ValueError:
        max_params = DEFAULT_PREFLIGHT_MAX_PARAMS
    if max_params > 0 and est_params > max_params:
        fp32_mb = round(est_params * 4 / (1024 * 1024), 1)
        fp32_gb = est_params * 4 / (1024**3)
        return {
            "status": "memory_budget_exceeded",
            "ok": False,
            "estimated_params": est_params,
            "estimated_fp32_mb": fp32_mb,
            "errors": [
                f"local CPU preflight skipped: estimated model size ({param_label}, ~{fp32_gb:.2f} GB FP32) "
                f"exceeds OPENASSEMBLER_PREFLIGHT_MAX_PARAMS={max_params}; use a scaled config or set "
                "OPENASSEMBLER_PREFLIGHT_MAX_PARAMS=0 on a high-RAM host"
            ],
            "warnings": [],
            "detected": {},
        }

    return None


def preflight_environment() -> dict[str, str]:
    """Pass interpreter and toolchain settings into the CPU preflight process."""
    allowed = (
        "PATH", "PYTHONPATH", "HOME", "USERPROFILE", "SYSTEMROOT", "WINDIR",
        "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE",
        "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
        "CUDA_HOME", "CUDA_PATH", "OPENASSEMBLER_CUDA_HOME",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    )
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_local_fx_preflight(root: Path, cfg: dict, *, timeout: float = 30.0) -> dict:
    """Gate 3: Run CPU FX preflight inside a fresh isolated Python subprocess."""
    if blocked := _memory_guard(cfg):
        return blocked
    worker_cfg = _build_worker_config(cfg)
    payload = json.dumps({"source_root": str(Path(root).resolve()), "config": worker_cfg})
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PREFLIGHT_SUBPROC_CODE],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=preflight_environment(),
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "ok": False, "errors": [f"local CPU FX preflight timed out after {timeout:.0f}s"], "warnings": [], "detected": {}}
    except OSError as exc:
        return {"status": "failed", "ok": False, "errors": [f"could not launch preflight subprocess: {exc}"], "warnings": [], "detected": {}}

    stdout = (proc.stdout or "").strip()
    if stdout:
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except ValueError:
                    pass
    stderr_tail = (proc.stderr or "").strip().splitlines()[-3:]
    return {
        "status": "failed",
        "ok": False,
        "errors": [" | ".join(stderr_tail) or f"preflight subprocess exited with status {proc.returncode}"],
        "warnings": [],
        "detected": {},
    }


_PREFERRED_OUT_KEYS = ("logits", "output", "out", "pred", "preds", "prediction", "y_hat")


def _find_context_module(proposal: dict, context: dict | None) -> dict | None:
    if not isinstance(context, dict):
        return None
    syms = context.get("symbols", {})
    fac_name = proposal.get("factory")
    ep = proposal.get("entrypoint")
    mods = syms.get("modules", [])
    facs = syms.get("factories", [])
    mod_by_name = {m["name"]: m for m in mods}
    for f in facs:
        if f.get("name") == fac_name and f.get("file") == ep:
            ret = f.get("returns_module")
            if ret and ret in mod_by_name:
                return mod_by_name[ret]
    for m in mods:
        if m.get("name") == fac_name and m.get("file") == ep:
            return m
    if len(mods) == 1:
        return mods[0]
    return None


def _context_vocab_size(mod: dict | None, context: dict | None) -> int:
    if mod:
        for layer in mod.get("input_layers", []):
            if layer.get("kind") == "embedding" and type(layer.get("vocab_size")) is int and layer["vocab_size"] > 1:
                return layer["vocab_size"]
    if isinstance(context, dict):
        syms = context.get("symbols", {})
        for consts in syms.get("constants", {}).values():
            for k, v in consts.items():
                if k.lower() in ("vocab", "vocab_size", "n_vocab") and type(v) is int and v > 1:
                    return v
        for cfg in syms.get("config_files", []):
            v = (cfg.get("hparams") or {}).get("vocab_size")
            if type(v) is int and v > 1:
                return v
    return 64


def micro_repair(proposal: dict, fx_result: dict, context: dict | None) -> tuple[dict, list[str]]:
    """Deterministically repair compiler-diagnosed flags/outputs/dtypes from Gate 3 results."""
    repaired = dict(proposal)
    repairs: list[str] = []
    errors = [str(e) for e in (fx_result.get("errors") or [])]
    err_text = " | ".join(errors)
    err_low = err_text.lower()
    detected = fx_result.get("detected") if isinstance(fx_result.get("detected"), dict) else {}
    mod = _find_context_module(repaired, context)
    mode = repaired.get("mode", "inference")

    # 1. allow_inplace
    if not repaired.get("allow_inplace") and (
        detected.get("has_inplace")
        or "allow_inplace" in err_low
        or "in-place" in err_low
        or "inplace" in err_low
    ):
        repaired["allow_inplace"] = True
        repairs.append("allow_inplace=true")

    # 2. dropout
    if repaired.get("dropout", "error") == "error" and (
        detected.get("has_dropout") or "dropout" in err_low
    ):
        repaired["dropout"] = "rng" if mode == "training" else "eval"
        repairs.append(f"dropout={repaired['dropout']}")

    # 3. autograd_functions
    if repaired.get("autograd_functions", "error") == "error" and (
        detected.get("autograd_functions")
        or "autograd.function" in err_low
        or "autograd_functions" in err_low
    ):
        repaired["autograd_functions"] = "differentiate"
        repairs.append("autograd_functions=differentiate")

    # 4. prepare (float64 / non-fp32 / device prep)
    if repaired.get("prepare", "strict") == "strict" and any(
        tok in err_low for tok in ("float64", "torch.double", "auto_cpu_fp32", "must be cpu float32", "expected scalar type float but found double", "expected mat1 and mat2 to have the same dtype")
    ):
        repaired["prepare"] = "auto_cpu_fp32"
        repairs.append("prepare=auto_cpu_fp32")

    # 5. output_key / output_index (mutually exclusive)
    if repaired.get("output_key") is None and repaired.get("output_index") is None:
        out_struct = detected.get("output_structure")
        needs_out_sel = any(tok in err_low for tok in ("output_key", "output_index", "returns a dict", "returns a tuple", "single model output", "mapping", "multiple outputs"))
        dict_keys: list[str] = []
        if isinstance(out_struct, dict) and isinstance(out_struct.get("dict_keys"), list):
            dict_keys = [str(k) for k in out_struct["dict_keys"]]
        elif isinstance(out_struct, dict) and "keys" in out_struct and isinstance(out_struct["keys"], list):
            dict_keys = [str(k) for k in out_struct["keys"]]
        elif mod and mod.get("returns_dict_keys"):
            dict_keys = list(mod["returns_dict_keys"])

        if needs_out_sel and dict_keys:
            chosen_k = next((k for k in _PREFERRED_OUT_KEYS if k in dict_keys), dict_keys[0])
            repaired["output_key"] = chosen_k
            repaired.pop("output_index", None)
            repairs.append(f"output_key={chosen_k}")
        elif needs_out_sel and (
            (isinstance(out_struct, dict) and (out_struct.get("tuple_len") or out_struct.get("type") in ("tuple", "list")))
            or (mod and mod.get("returns_tuple_len"))
            or "output_index" in err_low
            or "tuple" in err_low
        ):
            repaired["output_index"] = 0
            repaired.pop("output_key", None)
            repairs.append("output_index=0")

    # 6. i64 / bool dtype repair & i64 range clamping
    shapes = repaired.get("input_shapes") or []
    if shapes:
        dtypes = list(repaired.get("input_dtypes") or (["f32"] * len(shapes)))
        ranges = [list(r) for r in (repaired.get("input_ranges") or ([[0, 1] for _ in shapes]))]
        fwd_args = list(mod.get("forward_args", [])) if mod else []
        changed_dtype = False

        # Embedding / indices expecting Long/Int (i64)
        if any(tok in err_low for tok in ("scalar types: long, int", "expected tensor for argument #1 'indices'", "expected long", "indices must be")):
            target_idx = None
            if mod and mod.get("int_args"):
                for i, a in enumerate(fwd_args[: len(dtypes)]):
                    if a in mod["int_args"] and dtypes[i] != "i64":
                        target_idx = i
                        break
            if target_idx is None:
                target_idx = next((i for i, d in enumerate(dtypes) if d != "i64"), None)
            if target_idx is not None:
                vocab = _context_vocab_size(mod, context)
                dtypes[target_idx] = "i64"
                ranges[target_idx] = [0, vocab]
                changed_dtype = True
                repairs.append(f"input_dtypes[{target_idx}]=i64[0,{vocab}]")

        # Bool mask expected (~x / masked_fill / bitwise_not)
        if any(tok in err_low for tok in ("bitwise_not", "masked_fill", "expected mask", "bool tensor", "dtype bool")):
            target_idx = None
            if mod and mod.get("mask_args"):
                for i, a in enumerate(fwd_args[: len(dtypes)]):
                    if a in mod["mask_args"] and dtypes[i] != "bool":
                        target_idx = i
                        break
            if target_idx is None and len(dtypes) >= 2:
                target_idx = next((i for i in range(len(dtypes) - 1, -1, -1) if dtypes[i] != "bool"), None)
            elif target_idx is None and dtypes and dtypes[0] != "bool":
                target_idx = 0
            if target_idx is not None:
                dtypes[target_idx] = "bool"
                ranges[target_idx] = [0, 2]
                changed_dtype = True
                repairs.append(f"input_dtypes[{target_idx}]=bool")

        # Index out of range -> clamp i64 range upper bound to vocab_size
        if "index out of range" in err_low:
            vocab = _context_vocab_size(mod, context)
            for i, d in enumerate(dtypes):
                if d == "i64" and (ranges[i][0] < 0 or ranges[i][1] > vocab):
                    ranges[i] = [0, vocab]
                    changed_dtype = True
                    repairs.append(f"input_ranges[{i}]=[0,{vocab}]")

        if changed_dtype:
            repaired["input_dtypes"] = dtypes
            if any(d == "i64" for d in dtypes):
                repaired["input_ranges"] = ranges

    # 7. Drop clip_grad_norm in inference mode
    if mode != "training" and "clip_grad_norm" in repaired:
        repaired.pop("clip_grad_norm", None)
        repairs.append("drop_clip_grad_norm_for_inference")

    return repaired, repairs


def _cache_dir() -> Path | None:
    if os.environ.get("OPENASSEMBLER_DISCOVERY_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    override = os.environ.get("OPENASSEMBLER_DISCOVERY_CACHE_DIR")
    return Path(override).expanduser() if override else (Path.home() / ".cache" / "openassembler" / "discovery")


def _cache_key(source_digest: str, provider: str, model_id: str, entrypoint: str | None, input_shapes, input_dtypes) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({
        "harness_version": HARNESS_VERSION,
        "source_digest": source_digest,
        "provider": provider,
        "model": model_id,
        "entrypoint": entrypoint,
        "input_shapes": input_shapes,
        "input_dtypes": input_dtypes,
        "max_params": os.environ.get("OPENASSEMBLER_PREFLIGHT_MAX_PARAMS"),
    }, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _cache_load(key: str) -> dict | None:
    cdir = _cache_dir()
    if cdir is None:
        return None
    path = cdir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("model"), dict):
            return data
    except (OSError, ValueError):
        pass
    return None


def _cache_save(key: str, payload: dict) -> None:
    cdir = _cache_dir()
    if cdir is None:
        return
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / f"{key}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass


def _is_rich_tracker(progress) -> bool:
    return progress is not None and hasattr(progress, "start") and hasattr(progress, "detail")


def _stage_start(progress, stage_id: str, label: str, *, detail: str | None = None, plain_msg: str | None = None) -> None:
    if progress is None:
        return
    if _is_rich_tracker(progress):
        progress.start(stage_id, label, detail=detail)
    elif plain_msg:
        progress(plain_msg)


def _stage_detail(progress, stage_id: str, detail: str) -> None:
    if _is_rich_tracker(progress):
        progress.detail(stage_id, detail)


def _stage_done(progress, stage_id: str, *, detail: str | None = None, ms: float | None = None) -> None:
    if _is_rich_tracker(progress):
        progress.done(stage_id, detail=detail, ms=ms)


def _stage_fail(progress, stage_id: str, *, detail: str | None = None, ms: float | None = None) -> None:
    if _is_rich_tracker(progress):
        progress.fail(stage_id, detail=detail, ms=ms)


def _verify_through_gates(
    proposal,
    root: Path,
    inspected_py: set[str],
    context: dict,
    *,
    entrypoint_hint: str | None,
    input_shapes_hint: list[list[int]] | None,
    input_dtypes_hint: list[str] | None = None,
    use_local_preflight: bool,
) -> tuple[bool, dict | None, str | None, dict, list[str], dict | None]:
    gates: dict[str, str] = {"static_security": "pending", "config_schema": "pending", "fx_preflight": "skipped"}
    repairs: list[str] = []
    profiles = (context or {}).get("symbols", {}).get("training_signals", {}).get("inference_profiles", ())
    observed_methods = frozenset((p["target_file"], p["target"], p["forward_method"]) for p in profiles)

    ok1, err1, cfg = validate_gate1_static_security(
        proposal, root, inspected_py,
        entrypoint_hint=entrypoint_hint, input_shapes_hint=input_shapes_hint,
        input_dtypes_hint=input_dtypes_hint, observed_methods=observed_methods,
    )
    if not ok1 or cfg is None:
        gates["static_security"] = "failed"
        return False, None, err1, gates, repairs, None
    gates["static_security"] = "ok"

    ok2, err2 = validate_gate2_config(cfg)
    if not ok2:
        gates["config_schema"] = "failed"
        return False, cfg, err2, gates, repairs, None
    gates["config_schema"] = "ok"

    if not use_local_preflight:
        return True, cfg, None, gates, repairs, None

    fx = run_local_fx_preflight(root, cfg)
    if fx.get("ok"):
        gates["fx_preflight"] = str(fx.get("status", "ok"))
        return True, cfg, None, gates, repairs, fx
    if fx.get("status") == "memory_budget_exceeded":
        gates["fx_preflight"] = "memory_budget_exceeded"
        err_msg = "; ".join(str(e) for e in (fx.get("errors") or ["local CPU preflight memory budget exceeded"]))
        return False, cfg, err_msg, gates, repairs, fx

    # Attempt deterministic micro-repair (up to 4 sequential compiler-guided fixes)
    for _ in range(4):
        repaired_cfg, applied = micro_repair(cfg, fx, context)
        if not applied:
            break
        repairs.extend(applied)
        ok1r, err1r, cfg_r = validate_gate1_static_security(
            repaired_cfg, root, inspected_py,
            entrypoint_hint=entrypoint_hint, input_shapes_hint=input_shapes_hint,
            input_dtypes_hint=input_dtypes_hint, observed_methods=observed_methods,
        )
        ok2r, err2r = validate_gate2_config(cfg_r) if (ok1r and cfg_r is not None) else (False, err1r)
        if not (ok1r and ok2r and cfg_r is not None):
            break
        cfg = cfg_r
        fx = run_local_fx_preflight(root, cfg)
        if fx.get("ok"):
            gates["fx_preflight"] = str(fx.get("status", "ok"))
            return True, cfg, None, gates, repairs, fx

    gates["fx_preflight"] = str(fx.get("status", "failed"))
    err_msg = "; ".join(str(e) for e in (fx.get("errors") or ["local FX preflight failed"]))
    return False, cfg, err_msg, gates, repairs, fx


def _call_nemotron_messages(key, model, messages, ids, *, call_fn=None):
    from . import discovery_assistant as da

    def parse(content):
        try:
            return tasks.parse_ranking(content, ids)
        except (ValueError, RecursionError):
            raise da.AssistError("invalid Nemotron ranking JSON", code="invalid_json", repairable=True) from None

    if call_fn is not None:
        raw = call_fn(messages, model)
        return parse(raw if isinstance(raw, str) else json.dumps(raw))

    endpoint = os.environ.get("OPENASSEMBLER_NEMOTRON_ENDPOINT", da.ENDPOINT)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 96,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": tasks.response_format(ids),
        "temperature": 0,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    for attempt in range(2):
        req = Request(endpoint, body, method="POST", headers=headers)
        try:
            with da.urlopen(req, timeout=20) as response:
                envelope = json.loads(response.read(256 * 1024))
            choice = envelope["choices"][0]
            content = choice["message"]["content"] if isinstance(choice, dict) and choice.get("finish_reason", "stop") == "stop" else None
        except HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(0.25 * (attempt + 1))
                continue
            raise da.AssistError(f"NVIDIA API returned HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError):
            raise da.AssistError("could not reach the NVIDIA API within the request timeout") from None
        except (KeyError, IndexError, ValueError, TypeError, RecursionError):
            raise da.AssistError("NVIDIA API did not return a valid response envelope") from None
        else:
            return parse(content)


def discover_with_harness(
    root: Path,
    files: list[Path] | None,
    report: dict | None,
    *,
    provider: str = "nemotron",
    entrypoint: str | None = None,
    input_shapes: list[list[int]] | None = None,
    input_dtypes: list[str] | None = None,
    explicit_constructor: bool = False,
    progress=None,
    max_rounds: int = 3,
    use_local_preflight: bool = True,
    use_cache: bool = True,
    call_fn=None,
) -> dict:
    """Resolve an incomplete model contract using Local ML, Nemotron, Ollama, or Hybrid CEGIS."""
    from urllib.request import urlopen as stdlib_urlopen
    from . import discovery_assistant as da

    if provider not in ASSIST_MODES:
        raise da.AssistError(f"unsupported discovery assistant provider {provider!r} (expected one of {', '.join(ASSIST_MODES)})")
    if provider == "ollama":
        return da._assist_ollama_or_baseline(
            root, files, report, entrypoint=entrypoint, input_shapes=input_shapes,
            input_dtypes=input_dtypes, assistant="ollama", explicit_constructor=explicit_constructor,
            progress=progress, baseline=False,
        )

    root = Path(root).resolve()
    base_report = dict(report) if isinstance(report, dict) else {}
    env_rounds = os.environ.get("OPENASSEMBLER_DISCOVERY_ROUNDS")
    if env_rounds:
        try:
            max_rounds = max(1, min(6, int(env_rounds)))
        except ValueError:
            pass
    eff_rounds = max(1, min(6, int(max_rounds)))

    t0 = time.perf_counter()
    stage_ms: dict[str, float] = {}

    interface = (base_report.get("scaffolding") or {}).get("forward_interface") or {}
    unresolved_interface = (interface.get("issues")
                            and (not entrypoint or entrypoint == f"{interface['entrypoint']}:{interface['factory']}"))
    if unresolved_interface and not interface.get("alternate_methods"):
        raise da.AssistError(" / ".join(interface["issues"]), code="unsupported_interface")

    # Extract AST repository context
    t_ctx = time.perf_counter()
    _stage_start(progress, "discover_context", "Extracting repository AST context")
    context = build_repo_context(root, files, base_report, entrypoint=entrypoint, input_shapes=input_shapes,
                                 max_files=0)
    inspected_py = set(context["repo_map"]["python"])
    stage_ms["context_ms"] = round((time.perf_counter() - t_ctx) * 1000, 2)
    _stage_done(progress, "discover_context", detail=f"{len(inspected_py)} Python file(s)", ms=stage_ms["context_ms"])

    if unresolved_interface and not any(
        (row["target_file"], row["target"]) == (interface["entrypoint"], interface["factory"])
        and row["forward_method"] in interface["alternate_methods"]
        for row in context["symbols"]["training_signals"]["inference_profiles"]
    ):
        raise da.AssistError(" / ".join(interface["issues"]), code="unsupported_interface")

    if not inspected_py:
        raise da.AssistError("there are no Python sources for model discovery")

    nemotron_model = os.environ.get("OPENASSEMBLER_NEMOTRON_MODEL", da.DEFAULT_MODEL)
    is_mocked_http = (call_fn is not None) or (da.urlopen is not stdlib_urlopen)
    cache_enabled = bool(use_cache and use_local_preflight and not is_mocked_http)
    ckey = _cache_key(context["source_digest"], provider, nemotron_model if provider != "local" else "local_policy", entrypoint, input_shapes, input_dtypes)

    if cache_enabled:
        cached = _cache_load(ckey)
        if cached is not None:
            ok_c, cfg_c, _, gates_c, _, _ = _verify_through_gates(
                cached["model"], root, inspected_py, context,
                entrypoint_hint=entrypoint, input_shapes_hint=input_shapes,
                input_dtypes_hint=input_dtypes, use_local_preflight=False,
            )
            if ok_c and cfg_c is not None and not _memory_guard(cfg_c):
                assist_meta = dict(cached.get("assistance", {}))
                assist_meta["cache_hit"] = True
                assist_meta["provider_rounds"] = 0
                assist_meta["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return {**base_report, "ready": True, "error": None, "model": cfg_c, "assistance": assist_meta}

    attempted = set()

    def accepted(cfg, assist_info, fx):
        if cache_enabled:
            _cache_save(ckey, {"model": cfg, "assistance": assist_info})
        if fx is not None:
            assist_info["preflight"] = fx
        return {**base_report, "ready": True, "error": None, "model": cfg, "assistance": assist_info}

    def _run_local_phase() -> tuple[dict | None, str | None, dict]:
        t_loc = time.perf_counter()
        _stage_start(progress, "discover_local", "Ranking candidates with local ML policy",
                     plain_msg="Running local ML model discovery policy" if provider == "local" else None)
        policy = LocalDiscoveryPolicy()
        ranked = policy.rank(context, base_report, entrypoint=entrypoint, input_shapes=input_shapes)
        stage_ms["local_policy_ms"] = round((time.perf_counter() - t_loc) * 1000, 2)

        if ranked["abstained"]:
            reason = ranked.get("reason") or "abstained"
            if provider == "hybrid" and hasattr(progress, "warn"):
                progress.warn("discover_local", detail=f"abstained ({reason})", ms=stage_ms["local_policy_ms"])
            else:
                _stage_fail(progress, "discover_local", detail=f"abstained ({reason})", ms=stage_ms["local_policy_ms"])
            return None, f"local discovery policy abstained ({reason})", ranked

        _stage_done(progress, "discover_local", detail=f"conf={ranked['top_confidence']:.2f}", ms=stage_ms["local_policy_ms"])
        last_err = "local candidate failed verification"
        last_gates: dict[str, str] = {}
        last_fx: dict | None = None
        tried = 0
        t_ver = time.perf_counter()
        _stage_start(progress, "discover_verify", "Verifying model contract (Gates 1-3)",
                     plain_msg="Checking the proposed model contract locally" if provider == "local" else None)

        for cand in ranked["candidates"][:eff_rounds]:
            if tried > 0 and cand.get("confidence", 0.0) < policy.abstention_threshold:
                break
            attempted.add(tasks.fingerprint(cand["model"]))
            tried += 1
            ok, cfg, err, gates, reps, fx = _verify_through_gates(
                cand["model"], root, inspected_py, context,
                entrypoint_hint=entrypoint, input_shapes_hint=input_shapes,
                input_dtypes_hint=input_dtypes, use_local_preflight=use_local_preflight,
            )
            last_gates = gates
            last_fx = fx
            if ok and cfg is not None:
                stage_ms["verify_ms"] = round((time.perf_counter() - t_ver) * 1000, 2)
                _stage_done(progress, "discover_verify", detail=gates.get("fx_preflight", "ok"), ms=stage_ms["verify_ms"])
                assist_info = {
                    "provider": "local_ml",
                    "mode": provider,
                    "model": f"local_policy_v{policy.version}",
                    "harness_version": HARNESS_VERSION,
                    "rounds": tried,
                    "repairs": reps,
                    "gates": gates,
                    "nvcc_unavailable": bool(fx and fx.get("nvcc_unavailable")),
                    "confidence": cand["confidence"],
                    "margin": ranked["margin"],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "stage_ms": dict(stage_ms),
                    "cache_hit": False,
                    "source_files": sorted(inspected_py),
                    "provider_rounds": 0,
                    "custom_ops_matched": len(cfg.get("custom_ops") or []),
                }
                if cand.get("input_profile"):
                    assist_info["input_profile"] = cand["input_profile"]
                return accepted(cfg, assist_info, fx), None, ranked
            last_err = err or last_err
            if gates["fx_preflight"] in ("memory_budget_exceeded", "skipped_no_torch", "timeout"):
                break

        stage_ms["verify_ms"] = round((time.perf_counter() - t_ver) * 1000, 2)
        _stage_fail(progress, "discover_verify", detail=last_err[:80], ms=stage_ms["verify_ms"])
        return None, last_err, {**ranked, "last_gates": last_gates, "last_fx": last_fx}

    local_err: str | None = None
    local_ranked: dict | None = None
    if provider in ("local", "hybrid"):
        local_result, local_err, local_ranked = _run_local_phase()
        if local_result is not None:
            return local_result
        if (provider == "local" or (local_ranked.get("last_gates") or {}).get("fx_preflight")
                in ("memory_budget_exceeded", "skipped_no_torch", "timeout")):
            last_fx = (local_ranked or {}).get("last_fx") or {}
            last_gates = (local_ranked or {}).get("last_gates") or {}
            err_code = (
                "memory_budget_exceeded"
                if last_gates.get("fx_preflight") == "memory_budget_exceeded"
                else ("abstained" if (local_ranked and local_ranked.get("abstained")) else "validation")
            )
            err_obj = da.AssistError(local_err or "local model discovery failed", code=err_code)
            err_obj.metrics = {
                "provider": "local_ml",
                "mode": provider,
                "elapsed_ms": (time.perf_counter() - t0) * 1000,
                **({"estimated_params": last_fx["estimated_params"], "estimated_fp32_mb": last_fx["estimated_fp32_mb"]} if "estimated_params" in last_fx else {}),
            }
            raise err_obj

    # Nemotron only selects bindings. Generate, filter and bound the menu
    # before looking up credentials or starting any network or CPU work.
    ranked = local_ranked or LocalDiscoveryPolicy().rank(
        context, base_report, entrypoint=entrypoint, input_shapes=input_shapes,
    )
    if (ranked.get("reason") == "ambiguous_competing_models" and not entrypoint
            and not context["symbols"]["training_signals"]["indirect_calls"]):
        raise da.AssistError("ambiguous competing models. Specify --entrypoint FILE:FACTORY", code="abstained")
    options = {}
    last_error = local_err or f"no viable model input bindings ({ranked.get('reason') or 'insufficient evidence'})"
    for cfg, facts in tasks.choices(ranked, context, input_shapes, attempted):
        ok, cfg, err, _, _, _ = _verify_through_gates(
            cfg, root, inspected_py, context, entrypoint_hint=entrypoint,
            input_shapes_hint=input_shapes, input_dtypes_hint=input_dtypes, use_local_preflight=False,
        )
        if not ok:
            last_error = err
            continue
        if guard := _memory_guard(cfg):
            last_error = guard["errors"][0]
            continue
        idx = len(options)
        options[idx] = (cfg, facts)
        # Leave room for compiler feedback. JSON escaping is ASCII by default.
        if len(tasks.messages_for(options, [])[1]["content"]) > tasks.MAX_TASK_BYTES - 512:
            del options[idx]
            break
        if len(options) == tasks.MAX_CHOICES:
            break
    if not options:
        raise da.AssistError(last_error, code="abstained")

    if use_local_preflight and len(options) == 1 and options[0][1]["source"] == "observed_call":
        t_ver = time.perf_counter()
        _stage_start(progress, "discover_verify", "Checking the observed model binding")
        ok, cfg, err, gates, repairs, fx = _verify_through_gates(
            options[0][0], root, inspected_py, context,
            entrypoint_hint=entrypoint, input_shapes_hint=input_shapes,
            input_dtypes_hint=input_dtypes, use_local_preflight=True,
        )
        stage_ms["verify_ms"] = round((time.perf_counter() - t_ver) * 1000, 2)
        if not ok:
            _stage_fail(progress, "discover_verify", detail=(err or "verification failed")[:80], ms=stage_ms["verify_ms"])
            raise da.AssistError(err or "the observed model binding failed verification", code="validation")
        _stage_done(progress, "discover_verify", detail=gates["fx_preflight"], ms=stage_ms["verify_ms"])
        return accepted(cfg, {
            "provider": "observed_call", "mode": provider, "provider_rounds": 0, "rounds": 1,
            "bindings_checked": 1, "harness_version": HARNESS_VERSION, "gates": gates, "repairs": repairs,
            "nvcc_unavailable": bool(fx and fx.get("nvcc_unavailable")), "cache_hit": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2), "stage_ms": dict(stage_ms),
            "source_files": sorted(inspected_py), "custom_ops_matched": len(cfg.get("custom_ops") or []),
        }, fx)

    key = da.resolve_nvidia_api_key(root) if call_fn is None else None
    if not key and call_fn is None:
        raise da.AssistError(f"set NVIDIA_API_KEY (or add it to .env) to use --discovery-assistant {provider}")

    _stage_start(progress, "discover_nemotron", "Ranking model input bindings with NVIDIA Nemotron",
                 detail=f"{len(options)} binding(s)",
                 plain_msg=f"Connecting to NVIDIA Nemotron for model discovery ({len(options)} bindings)")
    t_nem = time.perf_counter()
    feedback = []
    verified = 0
    for rnd in range(1, eff_rounds + 1):
        _stage_detail(progress, "discover_nemotron", f"round {rnd}/{eff_rounds}")
        messages = tasks.messages_for(options, feedback)
        try:
            ids = _call_nemotron_messages(key or "", nemotron_model, messages, options, call_fn=call_fn)
        except da.AssistError as exc:
            if exc.code != "invalid_json":
                _stage_fail(progress, "discover_nemotron", detail=str(exc))
                raise
            # Never echo generated prose, source, exceptions or raw FX logs.
            last_error = str(exc)
            feedback = [{"reason": "invalid_ranking_format"}]
            continue
        if not ids:
            last_error = "the evidence did not establish a unique model contract"
            break
        if not verified and progress is not None and not _is_rich_tracker(progress):
            progress("Checking the proposed model contract locally")
        for idx in ids:
            proposal, _ = options.pop(idx)
            verified += 1
            ok, cfg, err, gates, repairs, fx = _verify_through_gates(
                proposal, root, inspected_py, context,
                entrypoint_hint=entrypoint, input_shapes_hint=input_shapes,
                input_dtypes_hint=input_dtypes, use_local_preflight=use_local_preflight,
            )
            if ok:
                stage_ms["nemotron_ms"] = round((time.perf_counter() - t_nem) * 1000, 2)
                _stage_done(progress, "discover_nemotron", detail=f"{verified} binding(s) checked",
                            ms=stage_ms["nemotron_ms"])
                assist_info = {
                    "provider": "hybrid" if provider == "hybrid" else "nvidia",
                    "mode": provider, "escalated": provider == "hybrid", "model": nemotron_model,
                    "harness_version": HARNESS_VERSION, "rounds": rnd,
                    "provider_rounds": rnd, "bindings_checked": verified, "selected_id": idx,
                    "repairs": repairs, "gates": gates,
                    "nvcc_unavailable": bool(fx and fx.get("nvcc_unavailable")),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "stage_ms": dict(stage_ms), "cache_hit": False,
                    "source_files": sorted(inspected_py),
                    "custom_ops_matched": len(cfg.get("custom_ops") or []),
                }
                return accepted(cfg, assist_info, fx)

            last_error = err or last_error
            feedback.append({"id": idx, "reason": tasks.failure_reason(err)})
            if verified >= tasks.TOP_K or gates["fx_preflight"] in ("memory_budget_exceeded", "skipped_no_torch", "timeout"):
                options.clear()
                break
        if not options:
            break

    stage_ms["nemotron_ms"] = round((time.perf_counter() - t_nem) * 1000, 2)
    _stage_fail(progress, "discover_nemotron", detail=last_error[:80], ms=stage_ms["nemotron_ms"])
    raise da.AssistError(last_error, code="validation")
