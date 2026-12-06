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


def inspect_source(source: Path, out_dir: Path | None = None, *, preflight: bool = False) -> dict:
    if preflight:
        return preflight_source(source, out_dir)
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
        "frontend": "model" if configured or discovery.get('candidates') else "native",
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


def _optional_fx_preflight(source: Path, toml_model: dict | None, scaffolding: dict) -> dict:
    """Run live CPU-meta FX preflight when torch and modelfront.graph.preflight_model_graph exist."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return {"status": "skipped", "reason": "torch not installed in active Python environment"}
    try:
        from openassembler.modelfront import graph as graph_mod
    except Exception as exc:
        return {"status": "skipped", "reason": f"modelfront.graph unavailable: {exc}"}
    preflight_fn = getattr(graph_mod, "preflight_model_graph", None)
    if not callable(preflight_fn):
        return {"status": "skipped", "reason": "preflight_model_graph not available"}
    cfg = dict(toml_model or {})
    if not cfg.get("entrypoint") and scaffolding.get("entrypoint"):
        cfg["entrypoint"] = scaffolding["entrypoint"]
    if not cfg.get("factory") and scaffolding.get("factory"):
        cfg["factory"] = scaffolding["factory"]
    if not cfg.get("input_shapes") and scaffolding.get("input_shapes"):
        cfg["input_shapes"] = scaffolding["input_shapes"]
    if not (cfg.get("entrypoint") and cfg.get("factory") and cfg.get("input_shapes")):
        return {"status": "skipped", "reason": "no complete entrypoint/factory/input_shapes for live FX trace"}
    try:
        import importlib
        import inspect as py_inspect
        import types
        from openassembler.modelfront import worker
        cfg.setdefault("seed", 7)
        cfg.setdefault("mode", scaffolding.get("mode", "inference"))
        cfg.setdefault("factory_args", scaffolding.get("factory_args", []))
        cfg.setdefault("factory_kwargs", scaffolding.get("factory_kwargs", {}))
        if not cfg.get("factory_config") and scaffolding.get("factory_config"):
            cfg["factory_config"] = scaffolding["factory_config"]
        sig = py_inspect.signature(preflight_fn)
        params = list(sig.parameters)
        if params and params[0] in ("root", "source", "repo", "path"):
            res = preflight_fn(source, cfg)
            return {"status": "ok", **(res if isinstance(res, dict) else {"result": res})}
        if cfg.get("factory_config") and not cfg.get("factory_args") and not cfg.get("factory_kwargs"):
            import hashlib
            import importlib.util
            fc = cfg["factory_config"]
            fc_cls = fc.get("class")
            fc_kw = dict(fc.get("kwargs") or {})
            fc_mod = fc.get("module")
            if fc_cls == "SimpleNamespace" or fc_mod == "types":
                obj = types.SimpleNamespace(**fc_kw)
            else:
                ep = source / cfg["entrypoint"]
                mod_name = fc_mod or ep.stem
                rel_candidates = [
                    source / f"{mod_name.replace('.', '/')}.py",
                    source / "src" / f"{mod_name.replace('.', '/')}.py",
                    ep.parent / f"{mod_name.rsplit('.', 1)[-1]}.py",
                ]
                mod_file = next((p for p in rel_candidates if p.is_file()), None)
                if mod_file is not None:
                    unique_name = "_oa_preflight_cfg_" + hashlib.sha256(str(mod_file.resolve()).encode()).hexdigest()[:12]
                    spec = importlib.util.spec_from_file_location(unique_name, mod_file)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                else:
                    mod = importlib.import_module(mod_name)
                cls = getattr(mod, fc_cls)
                obj = cls(**fc_kw)
            cfg["factory_args"] = [obj]
            cfg["factory_config"] = None
        model = worker._model(source, cfg)
        dtypes = cfg.get("input_dtypes") or scaffolding.get("input_dtypes") or ["f32"] * len(cfg["input_shapes"])
        ranges = cfg.get("input_ranges") or scaffolding.get("input_ranges") or [[0, 1]] * len(cfg["input_shapes"])
        example_inputs = []
        for shp, dt, rng in zip(cfg["input_shapes"], dtypes, ranges):
            if dt == "i64":
                example_inputs.append(torch.randint(int(rng[0]), int(rng[1]), shp, dtype=torch.long))
            elif dt == "bool":
                example_inputs.append(torch.ones(shp, dtype=torch.bool))
            else:
                example_inputs.append(torch.randn(shp, dtype=torch.float32))
        call_kw = {}
        has_varkw = any(p.kind == py_inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if "config" in sig.parameters or has_varkw:
            call_kw["config"] = cfg
        else:
            if "allow_inplace" in sig.parameters:
                val = cfg.get("allow_inplace")
                call_kw["allow_inplace"] = bool(val if val is not None else scaffolding.get("allow_inplace", False))
            if "dropout" in sig.parameters:
                call_kw["dropout"] = cfg.get("dropout") or scaffolding.get("dropout") or "error"
            if "autograd_functions" in sig.parameters:
                call_kw["autograd_functions"] = cfg.get("autograd_functions") or scaffolding.get("autograd_functions") or "error"
            if "math_mode" in sig.parameters:
                call_kw["math_mode"] = cfg.get("math") or "fp32"
            if "optimizer_name" in sig.parameters:
                call_kw["optimizer_name"] = cfg.get("optimizer") or scaffolding.get("optimizer") or "sgd"
        res = preflight_fn(model, tuple(example_inputs), **call_kw)
        return {"status": "ok", **(res if isinstance(res, dict) else {"result": res})}
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def preflight_source(source: Path, out_dir: Path | None = None) -> dict:
    """Inspect a file or repository with full static AST (+ optional CPU FX) preflight."""
    source = Path(source).resolve()
    report = inspect_source(source, out_dir)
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
        scaffolding = discovery.get("scaffolding") or {}
    else:
        files = [source]
        toml_model = None
        scaffolding = {}

    preflight = _static_ast_preflight(source, files, toml_model, scaffolding)
    if source.is_dir():
        preflight["fx_preflight"] = _optional_fx_preflight(source, toml_model, scaffolding)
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
