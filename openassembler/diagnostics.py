"""Static source coverage and local build failure reports."""

from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import platform
import tomllib

from . import __version__, project
from .repository import inspect


def inspect_source(
    source: Path,
    out_dir: Path | None = None,
    *,
    preflight: bool = False,
    discovery_assistant: str | None = None,
) -> dict:
    if discovery_assistant is not None:
        from openassembler.modelfront.discovery_harness import ASSIST_MODES
        if discovery_assistant not in ASSIST_MODES:
            raise ValueError(f"discovery assistant must be one of {', '.join(ASSIST_MODES)}")
    if preflight:
        return preflight_source(source, out_dir, discovery_assistant=discovery_assistant)
    source = Path(source).resolve()
    if source.is_dir():
        plan = inspect(source, out_dir)
        classes = [
            project.classify(p, p.relative_to(source).as_posix()) for p in plan.files
        ]
        selected = {c.path:c for c in plan.native}
        classes = [selected.get(c.path,c) for c in classes]
        configured = plan.application_frontend == "openassembler"
        discovery = plan.model_discovery
        systems = list(plan.build_systems)
        complete_toml = False
        toml_model = None
        if configured and plan.application_config is not None:
            try:
                toml_model = tomllib.loads(plan.application_config.read_text()).get("model")
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
                toml_model = None
            complete_toml = (
                isinstance(toml_model, dict)
                and bool(toml_model.get("entrypoint"))
                and bool(toml_model.get("input_shapes"))
            )
            if not complete_toml and not discovery:
                from openassembler.modelfront.discovery import discover_model
                ep = toml_model.get("entrypoint") if isinstance(toml_model, dict) else None
                if isinstance(ep, str) and isinstance(toml_model.get("factory"), str) and ":" not in ep:
                    ep = f"{ep}:{toml_model['factory']}"
                shapes = toml_model.get("input_shapes") if isinstance(toml_model, dict) else None
                try:
                    discovery = discover_model(source, list(plan.files), entrypoint=ep, input_shapes=shapes)
                except ValueError as exc:
                    discovery = {"ready": False, "error": str(exc)}
        if (
            discovery_assistant is not None
            and not complete_toml
            and not (discovery or {}).get("ready")
            and any(p.suffix == ".py" for p in plan.files)
        ):
            from openassembler.modelfront.discovery_assistant import AssistError
            from openassembler.modelfront.discovery_harness import discover_with_harness
            ep = toml_model.get("entrypoint") if isinstance(toml_model, dict) else None
            if isinstance(ep, str) and isinstance(toml_model.get("factory"), str) and ":" not in ep:
                ep = f"{ep}:{toml_model['factory']}"
            shapes = toml_model.get("input_shapes") if isinstance(toml_model, dict) else None
            try:
                discovery = discover_with_harness(
                    source,
                    list(plan.files),
                    discovery or {},
                    provider=discovery_assistant,
                    entrypoint=ep,
                    input_shapes=shapes,
                )
            except AssistError as exc:
                discovery = {**(discovery or {}), "ready": False, "assistance_error": str(exc)}
    elif source.is_file():
        classes = [project.classify(source, source.name)]
        configured, complete_toml, systems = False, False, []
        discovery = {}
    else:
        raise project.ProjectError(f"source does not exist: {source}")
    candidates = [
        {"path": c.rel, "language": c.language, "python_kernels": c.py_kernels}
        for c in classes
        if c.language
    ]
    skipped = [
        {"path": c.rel, "reason": c.skip_reason} for c in classes if not c.language
    ]
    ready = (
        complete_toml
        or bool(discovery.get('ready'))
        or (bool(candidates) and not configured and not discovery.get('candidates'))
    )
    return {
        "schema": 1,
        "openassembler": __version__,
        "source": str(source),
        "frontend": "model" if configured or discovery.get('candidates') or discovery.get('ready') else "native",
        "model_discovery": discovery,
        "build_systems": systems,
        "kernel_candidates": candidates,
        "other_files": skipped,
        "warnings": [f"{c.rel}: {w}" for c in classes for w in getattr(c, "warnings", [])],
        "counts": dict(Counter(c.language or "other" for c in classes)),
        "ready_for_capture_or_compilation": ready,
        "contract": "Static discovery only; compilation and numerical verification determine support. "
        "Host programs and arbitrary build systems are not automatically lowered. "
        "GPU execution uses OA-generated cubins; vendor fallback is disabled.",
        "next_step": (
            "compile --verify"
            if ready
            else discovery.get('error') or "Add a model with example inputs, Python @kernel, CUDA __global__, or PTX .entry."
        ),
    }


def save_failure(args, error: str, rc: int = 1, details: dict | None = None) -> Path | None:
    """Collect coverage and errors without copying source files or environment values."""
    if args.cmd not in ("compile", "cnr") or getattr(args, "dry_run", False):
        return None
    if getattr(args, "frontend", None) in ("triton", "inductor"):
        return None  # Disabled execution routes reject before creating a build root.
    from .workflow import output_dir

    source = Path(args.src)
    out = output_dir(source, args.out_dir)
    errors = getattr(args, "_build_errors", [])
    try:
        coverage = inspect_source(source, out)
    except (OSError, ValueError, project.ProjectError) as exc:
        coverage = {"source": str(source), "inspection_error": str(exc)}
    report = {
        "schema": 1,
        "status": "failed",
        "returncode": rc,
        "command": args.cmd,
        "error": error[-16000:],
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "coverage": coverage,
        "failed_sources": getattr(args, "_failed_sources", []),
        "build_errors": errors,
        **({"verification": details} if details else {}),
        "next_step": "Review the error and coverage, then attach this report and a minimal reproducer "
        "to an OpenAssembler bug report. No issue has been submitted.",
    }
    path = out / "compile-error.json"
    project.write_atomic(path, json.dumps(report, indent=2) + "\n")
    return path


_UNSUPPORTED_PYTORCH_OPS = {
    "torch.cumsum", "torch.cumprod", "torch.unique", "torch.nonzero",
    "torch.sort", "torch.topk", "torch.argsort", "torch.einsum",
    "torch.nn.functional.grid_sample", "torch.nn.functional.interpolate",
    "torch.nn.LSTM", "torch.nn.GRU", "torch.nn.RNN", "torch.nn.Transformer",
}
_SAFE_IF_ATTRS = {"training", "downsample", "bias", "weight"}


def _is_none_check(test: ast.AST) -> bool:
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Is, ast.IsNot)):
        return any(isinstance(c, ast.Constant) and c.value is None for c in [test.left, *test.comparators])
    if isinstance(test, ast.Attribute) and test.attr in _SAFE_IF_ATTRS:
        return True
    if isinstance(test, ast.Name) and test.id in ("training", "is_causal"):
        return True
    return False


def _static_ast_preflight(source: Path, files: list[Path], toml_model: dict | None, scaffolding: dict) -> dict:
    autograd_functions: list[dict] = []
    dropout_layers: list[dict] = []
    inplace_ops: list[dict] = []
    foreign_kernels: list[dict] = []
    unsupported_idioms: list[dict] = []
    handled_features: set[str] = set()
    cuda_extensions: list[dict] = []

    for path in files:
        rel = path.relative_to(source).as_posix() if source.is_dir() else path.name
        lang = project.language_of(path)
        if lang == "cuda":
            text = path.read_text(errors="replace")
            info = project.pytorch_extension_details(text)
            if info["is_pytorch_extension"]:
                cuda_extensions.append({
                    "file": rel,
                    "includes": info["includes"],
                    "host_constructs": info["host_constructs"],
                    "isolation": "automatic",
                })
            continue
        if lang != "python":
            continue
        text = path.read_text(errors="replace")
        try:
            tree = ast.parse(text, filename=rel)
        except (SyntaxError, ValueError):
            continue

        # Collect imports for canonical name resolution
        imports: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for item in node.names:
                    imports[item.asname or item.name.split(".")[0]] = item.name if item.asname else item.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module:
                for item in node.names:
                    imports[item.asname or item.name] = f"{node.module}.{item.name}"

        def dotted(expr: ast.AST) -> str:
            if isinstance(expr, ast.Name):
                return expr.id
            if isinstance(expr, ast.Attribute):
                prefix = dotted(expr.value)
                return f"{prefix}.{expr.attr}" if prefix else ""
            if isinstance(expr, ast.Call):
                return dotted(expr.func)
            return ""

        def canonical(expr: ast.AST) -> str:
            raw = dotted(expr)
            head, _, tail = raw.partition(".")
            return imports.get(head, head) + ("." + tail if tail else "")

        # Scan top-level classes & functions
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = [dotted(d) for d in node.decorator_list]
                foreign = next((d for d in decs if d in ("cuda.jit", "numba.cuda.jit", "triton.jit", "jit")
                                or d.endswith((".cuda.jit", "triton.jit"))), None)
                if foreign:
                    kind = "triton" if "triton" in foreign or foreign == "jit" else "numba"
                    params = [arg.arg for arg in node.args.args]
                    constexprs = [
                        arg.arg for arg in node.args.args
                        if arg.annotation is not None and "constexpr" in ast.unparse(arg.annotation)
                    ]
                    foreign_kernels.append({
                        "kind": kind,
                        "name": node.name,
                        "file": rel,
                        "line": node.lineno,
                        "params": params,
                        "constexprs": constexprs,
                    })
            if isinstance(node, ast.ClassDef):
                if any(canonical(b) == "torch.autograd.Function" or dotted(b).endswith("Function") for b in node.bases):
                    has_custom_op = any("custom_op" in dotted(d) for d in node.decorator_list)
                    if not has_custom_op:
                        autograd_functions.append({"name": node.name, "file": rel, "line": node.lineno})
                # Check forward() for data-dependent control flow / while loops
                fwd = next((m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "forward"), None)
                if fwd is not None:
                    for sub in ast.walk(fwd):
                        if isinstance(sub, ast.While):
                            unsupported_idioms.append({
                                "kind": "while_loop",
                                "detail": "while loop inside forward() is not statically traceable by FX",
                                "file": rel,
                                "line": sub.lineno,
                            })
                        elif isinstance(sub, ast.If) and not _is_none_check(sub.test):
                            test_src = ast.unparse(sub.test)
                            if any(tok in test_src for tok in (".is_cuda", ".item(", ".any(", ".all(", ".sum(", ".mean(")):
                                unsupported_idioms.append({
                                    "kind": "data_dependent_control_flow",
                                    "detail": f"control flow `if {test_src}` depends on runtime tensor/device state",
                                    "file": rel,
                                    "line": sub.lineno,
                                })

        for sub in ast.walk(tree):
            if not isinstance(sub, ast.Call):
                continue
            cname = canonical(sub.func)
            if cname in _UNSUPPORTED_PYTORCH_OPS:
                unsupported_idioms.append({
                    "kind": "unsupported_op",
                    "detail": f"{cname} is not supported by OpenAssembler native model capture",
                    "file": rel,
                    "line": sub.lineno,
                })
            if cname in ("torch.nn.Dropout", "torch.nn.functional.dropout"):
                p_node = sub.args[0] if (cname == "torch.nn.Dropout" and sub.args) else (
                    sub.args[1] if len(sub.args) > 1 else next((kw.value for kw in sub.keywords if kw.arg == "p"), None))
                p_val = p_node.value if isinstance(p_node, ast.Constant) and type(p_node.value) in (int, float) else None
                if p_val is None or p_val > 0:
                    dropout_layers.append({"op": cname, "p": p_val, "file": rel, "line": sub.lineno})
            if cname in ("torch.nn.ReLU", "torch.nn.SiLU", "torch.nn.LeakyReLU", "torch.nn.Hardtanh",
                         "torch.nn.functional.relu", "torch.nn.functional.silu",
                         "torch.nn.functional.leaky_relu", "torch.nn.functional.hardtanh"):
                if any(kw.arg == "inplace" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in sub.keywords):
                    inplace_ops.append({"op": cname, "file": rel, "line": sub.lineno})
            if cname == "torch.nn.MultiheadAttention":
                handled_features.add("nn.MultiheadAttention")
            elif cname == "torch.nn.functional.scaled_dot_product_attention":
                if any(kw.arg == "enable_gqa" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in sub.keywords):
                    handled_features.add("sdpa_enable_gqa")
            elif cname == "torch.nn.functional.pad":
                handled_features.add("F.pad")
            elif cname in ("torch.tril", "torch.triu"):
                handled_features.add(cname)
            elif cname == "torch.stack":
                handled_features.add("torch.stack")
            elif cname == "torch.arange":
                handled_features.add("torch.arange")
            elif cname == "torch.nn.RMSNorm":
                handled_features.add("nn.RMSNorm")

    warnings: list[str] = []
    blockers: list[str] = []
    info: list[str] = []

    cfg = toml_model or {}
    adam_warnings = list(scaffolding.get("adam_zero_grad_bias_warnings", []))
    if not adam_warnings and cfg.get("optimizer") in ("adam", "adamw"):
        # Also check MHA / QKV / Norm biases directly when optimizer comes from openassembler.toml.
        for path in files:
            if path.suffix != ".py":
                continue
            try:
                t = ast.parse(path.read_text(errors="replace"))
            except (SyntaxError, ValueError):
                continue
            rel_p = path.relative_to(source).as_posix() if source.is_dir() else path.name
            for sub in ast.walk(t):
                if isinstance(sub, ast.Call):
                    fn_s = ast.unparse(sub.func)
                    if fn_s.endswith("MultiheadAttention"):
                        bias_kw = next((kw.value for kw in sub.keywords if kw.arg == "bias"), None)
                        if bias_kw is None or (isinstance(bias_kw, ast.Constant) and bias_kw.value is True):
                            adam_warnings.append(
                                f"ADAM_ZERO_GRAD_BIAS_TRAP: optimizer is {cfg['optimizer'].upper()} and model uses "
                                f"nn.MultiheadAttention(bias=True) at {rel_p}:{sub.lineno}; key bias receives ~0 true gradient "
                                "which Adam amplifies via 1/(sqrt(v)+eps). Consider bias=False or widening atol."
                            )

    for w in adam_warnings:
        warnings.append(w)

    if autograd_functions:
        names = ", ".join(a["name"] for a in autograd_functions)
        if cfg.get("autograd_functions") != "differentiate" and not cfg.get("custom_ops"):
            warnings.append(
                f"autograd.Function detected ({names}): training requires "
                'autograd_functions = "differentiate" or [[model.custom_ops]] in openassembler.toml'
            )
    if dropout_layers and cfg.get("dropout") not in ("eval", "rng"):
        warnings.append(
            f"Dropout(p>0) detected ({len(dropout_layers)} site(s)): set "
            'dropout = "rng" (or "eval") in [model] openassembler.toml'
        )
    if inplace_ops and not cfg.get("allow_inplace"):
        warnings.append(
            f"inplace=True activation(s) detected ({len(inplace_ops)} site(s)): set "
            "allow_inplace = true in [model] openassembler.toml"
        )
    for ext in cuda_extensions:
        info.append(
            f"{ext['file']}: contains PyTorch C++ extension headers/host blocks "
            f"({', '.join(ext['includes'] or ext['host_constructs'])}); handled automatically by OA cppfront isolation"
        )
    for fk in foreign_kernels:
        warnings.append(
            f"{fk['file']}:{fk['line']}: {fk['name']} is a {fk['kind'].title()} kernel; "
            "run `openassembler init --scaffold-kernels` or translate to @kernel"
        )
    for u in unsupported_idioms:
        blockers.append(f"{u['file']}:{u['line']}: {u['detail']}")

    return {
        "autograd_functions": autograd_functions,
        "dropout_layers": dropout_layers,
        "inplace_ops": inplace_ops,
        "foreign_kernels": foreign_kernels,
        "cuda_extensions": cuda_extensions,
        "unsupported_idioms": unsupported_idioms,
        "handled_features": sorted(handled_features),
        "adam_zero_grad_bias_warnings": adam_warnings,
        "warnings": warnings,
        "blockers": blockers,
        "info": info,
    }


def _optional_fx_preflight(source, out_dir, ready, *, discovered_report: dict | None = None):
    """Use the compile worker in a fresh process for the CPU-only model check."""
    from importlib.util import find_spec
    import shutil
    from .modelfront.frontend import _load_config, _request, load_config

    if not ready:
        return {"status": "skipped", "reason": "no complete model contract for live FX trace"}
    if find_spec("torch") is None:
        return {"status": "skipped", "reason": "torch not installed in active Python environment"}
    try:
        if discovered_report is not None:
            config, _ = _load_config(source, out_dir=out_dir, discovered_report=discovered_report)
        else:
            config = load_config(source, out_dir=out_dir)
        assistance = (discovered_report or {}).get("assistance") or {}
        gate3_ok_without_nvcc = (
            (assistance.get("gates") or {}).get("fx_preflight") == "ok_without_nvcc"
            or bool(assistance.get("nvcc_unavailable"))
        )
        nvcc_reason = "nvcc not available locally; verified CPU eager forward and static .cu __global__ symbols"
        if gate3_ok_without_nvcc and shutil.which("nvcc") is None:
            return {
                "status": "ok_without_nvcc",
                "ok": True,
                "nvcc_unavailable": True,
                "reason": nvcc_reason,
                "errors": [],
                "warnings": [nvcc_reason],
            }
        result = _request({"action": "preflight", "source_root": str(source), "config": config},
                          {**config, "build_backend": "local", "build_host": None})
        if not result.get("ok") and gate3_ok_without_nvcc:
            errs = list(result.get("errors") or [])
            if result.get("error"):
                errs.append(str(result["error"]))
            err_blob = " | ".join(str(e) for e in errs).lower()
            if "nvcc" in err_blob:
                return {
                    "status": "ok_without_nvcc",
                    "ok": True,
                    "nvcc_unavailable": True,
                    "reason": nvcc_reason,
                    "errors": [],
                    "warnings": [nvcc_reason],
                    "detected": result.get("detected", {}),
                }
        return {"status": "ok" if result["ok"] else "error", **result}
    except (ValueError, OSError) as exc:
        return {"status": "error", "error": str(exc)}


def preflight_source(
    source: Path,
    out_dir: Path | None = None,
    *,
    discovery_assistant: str | None = None,
) -> dict:
    """Inspect a file or repository with full static AST (+ optional CPU FX) preflight."""
    source = Path(source).resolve()
    report = inspect_source(source, out_dir, discovery_assistant=discovery_assistant)
    assisted_report: dict | None = None
    if source.is_dir():
        files, _ = project.walk(source, (out_dir or source / "output").resolve())
        toml_path = source / "openassembler.toml"
        toml_model = None
        if toml_path.is_file():
            try:
                toml_model = tomllib.loads(toml_path.read_text()).get("model")
            except (OSError, ValueError):
                toml_model = None
        discovery = report.get("model_discovery") or {}
        if not discovery:
            from openassembler.modelfront.discovery import discover_model
            discovery = discover_model(source, files)
        if discovery_assistant and discovery.get("ready") and isinstance(discovery.get("model"), dict):
            assisted_report = discovery
        scaffolding = discovery.get("scaffolding") or {}
    else:
        files = [source]
        toml_model = None
        scaffolding = {}

    effective_model = (
        {**(assisted_report["model"] if assisted_report else {}), **(toml_model or {})} or None
        if assisted_report is not None
        else toml_model
    )
    preflight = _static_ast_preflight(source, files, effective_model, scaffolding)
    if source.is_dir():
        ready = report["frontend"] == "model" and report["ready_for_capture_or_compilation"]
        preflight["fx_preflight"] = _optional_fx_preflight(
            source, out_dir, ready, discovered_report=assisted_report
        )
    else:
        preflight["fx_preflight"] = {"status": "skipped", "reason": "single-file preflight"}
    preflight["scaffolding"] = scaffolding
    # Merge non-duplicate preflight warnings into top-level warnings while preserving existing ones.
    merged_warnings = list(report.get("warnings", []))
    for w in preflight["warnings"]:
        if w not in merged_warnings:
            merged_warnings.append(w)
    report["warnings"] = merged_warnings
    report["preflight"] = preflight
    if not report["ready_for_capture_or_compilation"] and scaffolding.get("ready"):
        report["next_step"] = "openassembler init"
    return report
