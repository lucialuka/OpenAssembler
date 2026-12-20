"""OpenAssembler: a Python / CUDA C / C++ (and PTX) to NVIDIA SASS compiler with its own backend.

    openassembler SRC [--backend modal|user@host] [--verify]  # compile a source or repo
    openassembler inspect [SRC] [--json]                # static coverage
    openassembler compile [SRC] [-o NAME] [--verify]     # -> output/cubin + optional SASS
    openassembler compile my_repo/                    # -> my_repo/output/{cubin,sass}
    openassembler run my_repo/ [--backend local|modal|user@host] [--dry-run]
    openassembler cnr [SRC] [compile + run options]     # compile, then run what compiled
    openassembler gemm --m M --n N --k K --dtype f16  # specialized A100 tensor GEMM
    openassembler status                              # headline results (docs/STATUS.md)
    openassembler update                              # pull the latest version (Homebrew or Git checkout)
    openassembler corpus | check | bench | fastmm | gpu run   # research tooling (tools/*.py)
    openassembler                                     # no arguments: interactive shell

Frontends turn each source into PTX (.py: openassembler.pyfront; .cu/.cpp: nvcc --ptx);
our backend generates the SASS and splices it into a ptxas-built ELF container (README.md
"How it works"). Run `openassembler <command> --help` for every flag.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from openassembler import __version__

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"

OPT_LEVELS = ("safe", "mined", "sched", "opt")


def _run_tool(script: str, argv: list[str]) -> int:
    """Exec tools/<script> with the same interpreter, PYTHONPATH=ROOT."""
    import os

    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, str(TOOLS / script), *argv], cwd=ROOT, env=env).returncode


def _compile_opts(a: argparse.Namespace):
    from openassembler.build import Options

    return Options(arch=a.arch, opt_level=a.opt_level, kernel=a.kernel, verify=a.verify, trials=a.trials,
                   fallback=a.fallback, no_sass=a.no_sass, include_dirs=[Path(d) for d in a.include],
                   nvcc_flags=list(a.nvcc_flag), dump_ptx=a.dump_ptx,
                   compile_commands=Path(a.compile_commands) if a.compile_commands else None,
                   device_libraries=[Path(p)for p in getattr(a,'device_library',[])],
                   python_source_root=Path(a.python_source_root)if getattr(a,'python_source_root',None)else None)


def _model_overrides(a: argparse.Namespace) -> dict:
    if getattr(a, 'train', False) and getattr(a, 'infer', False):
        raise ValueError('--train and --infer cannot be combined')
    ov = {}
    if getattr(a, 'train', False):
        ov['mode'] = 'training'
    elif getattr(a, 'infer', False):
        ov['mode'] = 'inference'
    for attr, key in (
        ('forward_method', 'forward_method'),
        ('loss', 'loss'),
        ('optimizer', 'optimizer'),
        ('lr', 'learning_rate'),
        ('steps', 'steps'),
        ('clip_grad_norm', 'clip_grad_norm'),
        ('dropout', 'dropout'),
        ('prepare', 'prepare'),
        ('autograd_functions', 'autograd_functions'),
        ('model_math', 'math'),
    ):
        val = getattr(a, attr, None)
        if val is not None:
            ov[key] = val
    if getattr(a, 'allow_inplace', False):
        ov['allow_inplace'] = True
    return ov


def _frontend_choice(src: Path, out_dir: Path | None, requested: str, *,
                     entrypoint=None, input_shapes=None, model_overrides: bool = False,
                     tracker=None):
    from openassembler.repository import select_frontend
    if requested != 'native' and src.is_dir() and tracker is None:
        from openassembler.modelfront.frontend import compile_stage
        compile_stage('Scanning the repository to select a compiler frontend')
    return select_frontend(src, out_dir or (Path(src).resolve() / "output"), requested,
                           entrypoint=entrypoint, input_shapes=input_shapes,
                           model_overrides=model_overrides)


@contextmanager
def _select_frontend_session(a: argparse.Namespace, overrides: dict):
    """Run repository frontend selection under a unified StageTracker when appropriate."""
    from openassembler.ui.progress import StageTracker

    src_path = Path(a.src)
    out_override = Path(a.out_dir).resolve() if a.out_dir else None
    model_only = getattr(a, 'model_only', False)
    if model_only and getattr(a, 'spec', None):
        raise ValueError('--model-only excludes the standalone kernels required by --spec')
    has_model_overrides = bool(
        model_only or overrides or getattr(a, 'model_config', None)
        or getattr(a, 'example_batch', ()) or getattr(a, 'discovery_assistant', None)
    )
    use_tracker = src_path.is_dir() and a.frontend not in ('native', 'triton', 'inductor')
    if not use_tracker:
        frontend, root, plan = _frontend_choice(
            src_path, out_override, a.frontend,
            entrypoint=a.entrypoint, input_shapes=a.input_shapes,
            model_overrides=has_model_overrides,
        )
        yield frontend, root, plan, None
        return

    progress_mode = getattr(a, 'progress', 'auto')
    backend_tag = (a.build_host or a.host) or (a.build_backend or a.backend)
    if backend_tag == 'auto':
        backend_tag = None
    with StageTracker(
        title='Compile (dry-run)' if a.dry_run else 'Compile',
        target=src_path.name or str(src_path),
        backend=backend_tag,
        mode=progress_mode,
        planned_stages=[('scan', 'Scanning repository')],
    ) as tracker:
        t_scan = time.perf_counter()
        tracker.start('scan', 'Scanning repository')
        try:
            frontend, root, plan = _frontend_choice(
                src_path, out_override, a.frontend,
                entrypoint=a.entrypoint, input_shapes=a.input_shapes,
                model_overrides=has_model_overrides,
                tracker=tracker,
            )
        except BaseException as exc:
            tracker.fail('scan', detail=str(exc)[:120], ms=(time.perf_counter() - t_scan) * 1000)
            raise
        scan_detail = f'{frontend} frontend · {len(plan.files)} file(s)' if plan is not None else f'{frontend} frontend'
        tracker.done('scan', detail=scan_detail, ms=(time.perf_counter() - t_scan) * 1000)
        yield frontend, root, plan, tracker


def _model_compile_opts(a: argparse.Namespace, *, tracker=None) -> dict:
    from openassembler.modelfront.frontend import ModelError
    if a.arch != 'sm_80' or a.fallback:
        raise ModelError('native models require sm_80 and OA code generation without vendor fallback')
    if a.kernel or a.include or a.nvcc_flag or a.dump_ptx or a.out or a.opt_level != 'opt' or a.trials != 6 or a.compile_commands or getattr(a,'device_library',[]) or getattr(a,'python_source_root',None):
        raise ModelError('kernel selection, naming, frontend flags and nondefault '
                         '--opt-level/--trials apply to standalone native kernels')
    if a.job_timeout is not None:
        raise ModelError('native model workers use --budget as their hard stage watchdog; omit --job-timeout')
    opts = {'verify': a.verify, 'dry_run': a.dry_run, 'no_sass': a.no_sass,
            'entrypoint': a.entrypoint, 'input_shapes': a.input_shapes,
            'example_batches': getattr(a, 'example_batch', ()),
            'discovery_assistant': getattr(a, 'discovery_assistant', None),
            'progress_mode': getattr(a, 'progress', 'auto'),
            'overrides': _model_overrides(a),
            'backend': a.build_backend or a.backend, 'host': a.build_host or a.host,
            'gpu': a.build_gpu or a.gpu,
            'budget': a.build_budget if a.build_budget is not None else a.budget}
    if getattr(a, 'model_only', False):
        opts['model_only'] = True
    if getattr(a, 'model_config', None) is not None:
        opts['model_config'] = a.model_config
    if tracker is not None:
        opts['tracker'] = tracker
    return opts


def _make_native_stage_cb(progress_mode: str):
    if progress_mode == 'quiet':
        return None

    def _cb(stage_id: str, label: str, state: str = 'running', *, detail: str | None = None, ms: float | None = None) -> None:
        if state == 'running':
            line = f'[…] {label}'
        elif state == 'done':
            dur = f' ({ms / 1000.0:.2f}s)' if ms is not None else ''
            line = f'[✓] {label}{dur}'
        elif state == 'skipped':
            line = f'[-] {label} (skipped)'
        elif state == 'warn':
            line = f'[!] {label}'
        else:
            line = f'[✗] {label}'
        print(line, file=sys.stderr, flush=True)
        if detail:
            print(f'    └─ {detail}', file=sys.stderr, flush=True)

    return _cb


def _native_build(a: argparse.Namespace):
    import inspect as _inspect
    from openassembler.build import compile_paths
    from openassembler.remote_build import compile_native
    from openassembler.transport import backend
    from openassembler.workflow import output_dir
    out = output_dir(Path(a.src), a.out_dir)
    kind, host = backend(a.build_backend or a.backend, a.build_host or a.host)
    kind = 'local' if kind == 'auto' else kind
    if kind == 'local' and (a.build_budget is not None or (a.cmd == 'compile' and a.budget is not None)):
        from openassembler.project import ProjectError
        raise ProjectError('local native compilation has no build watchdog; omit --budget/--build-budget '
                           'or select a remote build backend. For cnr, --budget still bounds GPU execution')
    if a.fallback:
        from openassembler.project import ProjectError
        raise ProjectError("vendor GPU fallback is disabled; unsupported kernels must be implemented in OA")
    options = _compile_opts(a)
    if kind != 'local' or a.dry_run:
        rc, only = compile_native(Path(a.src), out, options, a.out, backend=kind, host=host,
                                  budget=a.build_budget if a.build_budget is not None else (
                                      a.budget if a.budget is not None else 900), dry_run=a.dry_run)
        if rc and not a.dry_run and (out / 'build-errors.json').is_file():
            import json
            a._build_errors = json.loads((out / 'build-errors.json').read_text())
        return rc, out, only
    stage_cb = _make_native_stage_cb(getattr(a, 'progress', 'auto'))
    call_kwargs = {}
    if stage_cb is not None:
        try:
            sig = _inspect.signature(compile_paths)
            if 'stage_cb' in sig.parameters or any(
                p.kind == _inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                call_kwargs['stage_cb'] = stage_cb
        except (TypeError, ValueError):
            pass
    result = compile_paths(Path(a.src), out, options, a.out, **call_kwargs)
    a._failed_sources = [str(p) for p in result.failed_sources]
    a._build_errors = result.errors
    return result.rc, result.out_dir, {(str(so.src.resolve()), k.name) for so in result.built for k in so.kept}


def _parse_shapes_option(text: str):
    import json
    try:
        shapes = json.loads(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected JSON shapes such as '[[17, 8]]'") from None
    if shapes is None:
        raise argparse.ArgumentTypeError("expected JSON shapes such as '[[17, 8]]', not null")
    return shapes


def cmd_inspect(a: argparse.Namespace) -> int:
    """Inspect compilation coverage without importing user code or contacting a GPU."""
    import json
    from openassembler.diagnostics import inspect_source, preflight_source
    use_preflight = bool(getattr(a, "preflight", False))
    assist_mode = getattr(a, "discovery_assistant", None)
    report = (
        preflight_source(Path(a.src), discovery_assistant=assist_mode)
        if use_preflight
        else inspect_source(Path(a.src), discovery_assistant=assist_mode)
    )
    if a.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{report['source']}: {report['frontend']} frontend")
        for candidate in report['kernel_candidates']:
            print(f"  {candidate['language']}: {candidate['path']}")
        print(f"{len(report['kernel_candidates'])} kernel source(s), {len(report['other_files'])} other file(s)")
        for warning in report.get('warnings', []):
            print(f"warning: {warning}")
        print(report['contract'])
        if discovery := report.get('model_discovery'):
            for candidate in discovery.get('candidates', []):
                print(f"  model: {candidate['entrypoint']}:{candidate['factory']}")
            if discovery.get('model'):
                print(f"  inferred input shapes: {discovery['model']['input_shapes']}")
            if assistance := discovery.get('assistance'):
                m = discovery.get('model') or {}
                if m.get('entrypoint') and m.get('factory'):
                    dtypes = m.get('input_dtypes') or ['f32'] * len(m.get('input_shapes') or [])
                    contract_line = (f"  assisted contract: {m['entrypoint']}:{m['factory']} "
                                     f"mode={m.get('mode', 'inference')} dtypes={dtypes}")
                    cops = m.get('custom_ops') or []
                    if cops:
                        cop_names = [
                            str(op.get('name') or str(op.get('replace', '')).rsplit(':', 1)[-1])
                            for op in cops if isinstance(op, dict)
                        ]
                        cop_names = [n for n in cop_names if n]
                        if cop_names:
                            contract_line += f" custom_ops={','.join(cop_names)}"
                    print(contract_line)
                prov_parts = [
                    f"provider={assistance.get('provider')}",
                    f"mode={assistance.get('mode')}",
                    f"rounds={assistance.get('rounds', 1)}",
                ]
                if assistance.get('confidence') is not None:
                    prov_parts.append(f"confidence={assistance['confidence']:.2f}")
                fx_gate = (assistance.get('gates') or {}).get('fx_preflight')
                if fx_gate:
                    prov_parts.append(f"fx_gate={fx_gate}")
                if assistance.get('repairs'):
                    prov_parts.append(f"repairs={','.join(assistance['repairs'])}")
                if assistance.get('cache_hit'):
                    prov_parts.append("(cached)")
                print(f"  discovery assistance: {' '.join(prov_parts)}")
            elif discovery.get('assistance_error'):
                print(f"  discovery assistance failed: {discovery['assistance_error']}")
            if discovery.get('scope'):
                print(discovery['scope'])
        if preflight := report.get('preflight'):
            print("preflight:")
            scaf = preflight.get('scaffolding') or {}
            if scaf.get('entrypoint') and scaf.get('factory'):
                details = f" mode={scaf.get('mode')} loss={scaf.get('loss')}" if scaf.get("ready") else ""
                print(f"  scaffold candidate: {scaf['entrypoint']}:{scaf['factory']}{details}")
                if interface := scaf.get("forward_interface"):
                    names = [arg["name"] for arg in interface["required"]]
                    if names:
                        print(f"  required forward inputs: {', '.join(names)}")
            if scaf.get('input_shapes'):
                print(f"  scaffold inputs: shapes={scaf['input_shapes']} dtypes={scaf.get('input_dtypes')} ranges={scaf.get('input_ranges')}")
            for item in preflight.get('info', []):
                print(f"  info: {item}")
            for af in preflight.get('autograd_functions', []):
                print(f"  autograd.Function: {af['name']} ({af['file']}:{af['line']})")
            if preflight.get('dropout_layers'):
                print(f"  dropout sites: {len(preflight['dropout_layers'])}")
            if preflight.get('inplace_ops'):
                print(f"  inplace=True sites: {len(preflight['inplace_ops'])}")
            for fk in preflight.get('foreign_kernels', []):
                print(f"  {fk['kind']} kernel: {fk['name']} ({fk['file']}:{fk['line']})")
            for blocker in preflight.get('blockers', []):
                print(f"  blocker: {blocker}")
            fx_res = preflight.get('fx_preflight') or {}
            print(f"  fx_preflight: {fx_res.get('status', 'skipped')}" + (f" ({fx_res['reason']})" if fx_res.get('reason') else ""))
            for error in fx_res.get('errors', []) or ([fx_res['error']] if 'error' in fx_res else []):
                print(f"  FX error: {error}")
        print('next: ' + report['next_step'])
    if use_preflight:
        pf = report.get('preflight', {})
        if (pf.get('blockers') or (pf.get('fx_preflight') or {}).get('status') == 'error'
                or (report.get('model_discovery') or {}).get('assistance_error')):
            return 1
        return 0 if report['ready_for_capture_or_compilation'] else 1
    return 0 if report['ready_for_capture_or_compilation'] else 1


def cmd_init(a: argparse.Namespace) -> int:
    """Scaffold an editable openassembler.toml (and optional @kernel stubs) from static discovery."""
    import json
    from openassembler import project
    from openassembler.diagnostics import preflight_source
    from openassembler.modelfront.discovery import config_text, discover_model

    src = Path(a.src).resolve()
    if not src.is_dir():
        print(f"error: init requires a repository directory, got {src}", file=sys.stderr)
        return 1
    dest = Path(a.output).resolve() if a.output else (src / "openassembler.toml")
    if dest.exists() and not a.force and not a.dry_run:
        print(f"error: {dest} already exists; pass --force to overwrite", file=sys.stderr)
        return 1

    files, _ = project.walk(src, src / "output")
    assist_mode = getattr(a, "discovery_assistant", None)
    if a.dry_run and assist_mode in ("hybrid", "nemotron", "ollama"):
        assist_mode = "local" if assist_mode == "hybrid" else None
    has_cli_hints = bool(a.entrypoint or a.input_shapes is not None)
    if has_cli_hints:
        # An unqualified preflight can instantiate an unrelated parent model.
        # Gather static warnings for the actual selection in a single pass.
        from openassembler.diagnostics import _static_ast_preflight
        disc = discover_model(src, files, entrypoint=a.entrypoint, input_shapes=a.input_shapes)
        scaf = dict(disc.get("scaffolding") or {})
        preflight = _static_ast_preflight(src, files, disc.get("model"), scaf)
    else:
        pf_report = preflight_source(src, discovery_assistant=assist_mode)
        preflight = pf_report.get("preflight", {})
        disc = pf_report.get("model_discovery") or discover_model(src, files)
        scaf = dict(preflight.get("scaffolding") or disc.get("scaffolding") or {})
    if scaf.get("constructor_error") or (scaf.get("forward_interface") or {}).get("issues"):
        print(f"error: {disc['error']}", file=sys.stderr)
        return 1

    # When --discovery-assistant is requested and static discovery could not infer
    # a complete contract, run the verified discovery harness.
    static_has_contract = (
        bool((disc.get("model") or {}).get("entrypoint") or scaf.get("entrypoint") or a.entrypoint)
        and bool((disc.get("model") or {}).get("factory") or scaf.get("factory") or a.entrypoint)
        and bool((disc.get("model") or {}).get("input_shapes") or scaf.get("input_shapes") or a.input_shapes is not None)
    )
    if assist_mode and not disc.get("ready") and not static_has_contract and not disc.get("assistance_error"):
        from openassembler.modelfront.discovery_assistant import AssistError
        from openassembler.modelfront.discovery_harness import discover_with_harness
        try:
            disc = discover_with_harness(
                src, files, disc, provider=assist_mode,
                entrypoint=a.entrypoint, input_shapes=a.input_shapes,
            )
        except AssistError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    base = dict(disc.get("model") or {})
    if a.entrypoint:
        ep, sep, fac = a.entrypoint.rpartition(":")
        if not sep or not fac.isidentifier() or not (src / ep).is_file():
            print("error: --entrypoint must be FILE:FACTORY inside the repository", file=sys.stderr)
            return 1
        if (ep, fac) != (scaf.get("entrypoint"), scaf.get("factory")):
            scaf["factory_args"], scaf["factory_kwargs"], scaf["factory_config"] = [], {}, None
        base["entrypoint"], base["factory"] = ep, fac
    else:
        base.setdefault("entrypoint", scaf.get("entrypoint"))
        base.setdefault("factory", scaf.get("factory"))

    if a.input_shapes is not None:
        base["input_shapes"] = a.input_shapes
        if len(a.input_shapes) == len(scaf.get("input_dtypes") or []):
            base["input_dtypes"] = scaf["input_dtypes"]
            if scaf.get("input_ranges"):
                base["input_ranges"] = scaf["input_ranges"]
    elif not base.get("input_shapes") and scaf.get("input_shapes"):
        base["input_shapes"] = scaf["input_shapes"]
        if scaf.get("input_dtypes"):
            base["input_dtypes"] = scaf["input_dtypes"]
        if scaf.get("input_ranges"):
            base["input_ranges"] = scaf["input_ranges"]

    if not base.get("entrypoint") or not base.get("factory") or not base.get("input_shapes"):
        msg = (
            disc.get("assistance_error")
            or disc.get("error")
            or "could not infer entrypoint, factory, and input_shapes; pass --entrypoint FILE:FACTORY and --input-shapes '[[...]]'"
        )
        print(f"error: {msg}", file=sys.stderr)
        return 1

    assisted = bool(disc.get("assistance"))

    def _pick(key: str, default=None):
        if assisted:
            val = base.get(key)
            return val if val is not None else scaf.get(key, default)
        val = scaf.get(key)
        return val if val is not None else base.get(key, default)

    cfg: dict = {
        "entrypoint": base["entrypoint"],
        "factory": base["factory"],
        "input_shapes": base["input_shapes"],
        "math": base.get("math", "fp32"),
        "mode": _pick("mode", "inference"),
        "loss": _pick("loss", "mse"),
    }
    if getattr(a, "backend", None):
        cfg["build_backend"] = a.backend
    if base.get("input_dtypes"):
        cfg["input_dtypes"] = base["input_dtypes"]
    if base.get("input_ranges"):
        cfg["input_ranges"] = base["input_ranges"]
    for key in ("ignore_index", "label_smoothing", "output_key", "output_index",
                "dropout", "prepare", "autograd_functions", "clip_grad_norm", "optimizer",
                "learning_rate", "momentum", "weight_decay", "beta1", "beta2", "epsilon",
                "dampening", "nesterov", "maximize", "amsgrad", "lr_schedule", "custom_ops"):
        val = _pick(key)
        if val is not None:
            cfg[key] = val
    if _pick("allow_inplace"):
        cfg["allow_inplace"] = True
    if base.get("factory_config") or scaf.get("factory_config"):
        cfg["factory_config"] = base.get("factory_config") or scaf.get("factory_config")
    elif base.get("factory_args") or scaf.get("factory_args"):
        cfg["factory_args"] = base.get("factory_args") or scaf.get("factory_args")
    if base.get("factory_kwargs") or scaf.get("factory_kwargs"):
        cfg["factory_kwargs"] = base.get("factory_kwargs") or scaf.get("factory_kwargs")

    toml_text = config_text(cfg, minimal=True)

    scaffolded_kernels: list[str] = []
    skipped_kernels: list[str] = []
    if a.scaffold_kernels:
        from openassembler.specgen import _foreign_kernel_templates, render_kernel_scaffold
        for entry in _foreign_kernel_templates(src, files):
            stub_path = src / "oa_kernels" / f"{Path(entry['source']).stem}.py"
            if stub_path.exists():
                skipped_kernels.append(stub_path.relative_to(src).as_posix())
                continue
            if not a.dry_run:
                project.write_atomic(stub_path, render_kernel_scaffold(entry))
            scaffolded_kernels.append(stub_path.relative_to(src).as_posix())

    if not a.dry_run:
        project.write_atomic(dest, toml_text)

    if a.json:
        payload = {
            "config_path": str(dest),
            "written": not a.dry_run,
            "config": cfg,
            "toml": toml_text,
            "warnings": preflight.get("warnings", []),
            "info": preflight.get("info", []),
            "scaffolded_kernels": scaffolded_kernels,
            "skipped_kernels": skipped_kernels,
        }
        if disc.get("assistance"):
            payload["assistance"] = disc["assistance"]
        print(json.dumps(payload, indent=2))
    else:
        action = "dry run: would write" if a.dry_run else "wrote"
        print(f"{action} {dest} ({cfg['entrypoint']}:{cfg['factory']}, mode={cfg['mode']}, shapes={cfg['input_shapes']})")
        if assistance := disc.get("assistance"):
            print(f"discovery assistance: provider={assistance.get('provider')} "
                  f"mode={assistance.get('mode')} rounds={assistance.get('rounds', 1)}")
        print("note: openassembler.toml is optional when auto-discovery succeeds; edit only keys you want to override.")
        if a.dry_run:
            print(toml_text, end="")
        for item in preflight.get("info", []):
            print(f"info: {item}")
        for warning in preflight.get("warnings", []):
            print(f"warning: {warning}")
        for kpath in scaffolded_kernels:
            print(f"{'would scaffold' if a.dry_run else 'scaffolded'} @kernel template: {kpath}")
        for kpath in skipped_kernels:
            print(f"note: kept existing {kpath} (no-overwrite)")
    return 0


def cmd_compile(a: argparse.Namespace) -> int:
    """Source file or directory -> output/ (cubin/, sass/, manifest.json, .build/),
    using our backend (openassembler.backend.ra) instead of ptxas's code generator.
    Accepts .ptx (as-is), .py (openassembler.pyfront's numeric subset), or
    .cu/.cuh/.cpp/.cc/.cxx (via nvcc --ptx, openassembler.cppfront) -- all end up as
    PTX handed to the same backend. ptxas builds the ELF container our code is
    spliced into (README.md "How it works"); see openassembler/build.py."""
    from openassembler import project
    from openassembler.transport import TransportError
    from openassembler.workflow import output_dir
    overrides = _model_overrides(a)
    with _select_frontend_session(a, overrides) as (frontend, root, plan, tracker):
        if frontend == "model":
            from openassembler.modelfront.frontend import compile_model_repository
            return compile_model_repository(root, output_dir(root, a.out_dir), scanned_plan=plan, **_model_compile_opts(a, tracker=tracker))
        if plan is not None and not plan.has_native and not a.compile_commands:
            from openassembler.repository import native_error
            if tracker is not None:
                tracker.finish(success=False, summary='Nothing to compile')
            a._failure = str(native_error(plan))
            print(f"error: {a._failure}", file=sys.stderr)
            return 1
        if tracker is not None:
            tracker.finish(success=True, summary='Native kernel repository')
    try:
        return _native_build(a)[0]
    except (project.ProjectError, TransportError, OSError, ValueError) as exc:
        a._failure = str(exc)
        print(f'error: {exc}', file=sys.stderr)
        return 1


def cmd_gemm(a: argparse.Namespace) -> int:
    """Generate and compile a validated full-tile SM80 tensor GEMM."""
    from openassembler.gemm import compile_gemm
    from openassembler.kernels.gemm import GemmPlan
    from openassembler.project import ProjectError
    try:
        knobs = {name: getattr(a, name) for name in ("schedule", "fragment_schedule", "cta_order",
                 "pointer_mode", "pointer_advance", "tile", "address_init")
                 if getattr(a, name) is not None}
        manual_requested = bool(knobs) or a.epilogue != "none"
        # Explicit implementation knobs remain reproducible manual requests.
        # Automatic policy selection is the normal path when no knob is set.
        tile = "128x128" if a.m % 128 == a.n % 128 == 0 else "64x64"
        plan = GemmPlan(m=a.m, n=a.n, k=a.k, dtype=a.dtype, arch=a.arch,
                        epilogue=a.epilogue, **{"tile": tile, **knobs})
        if (a.autotune or a.tuning_record) and (manual_requested or a.dispatch == "manual"):
            raise ValueError("GPU tuning/record selection cannot be combined with manual policy knobs")
        if a.autotune and a.emit_only:
            raise ValueError("--autotune requires automatic dispatch, no manual policy knobs, and a real build")
        if a.autotune or a.tuning_record:
            from openassembler.gemm_tune import tune_or_load
            record = a.tuning_record or str(Path(a.out_dir) / "gemm-tuning.json")
            plan, decision = tune_or_load(plan, backend=a.autotune, record=record,
                                          rounds=a.tune_rounds, samples=a.tune_samples)
        elif a.dispatch == "auto" and not manual_requested:
            from openassembler.gemm_dispatch import select_plan
            plan, decision = select_plan(plan)
        else:
            decision = {"schema": 1, "mode": "manual", "policy": "explicit",
                        "reason": "explicit implementation options"}
        return compile_gemm(plan, Path(a.out_dir), a.out, no_sass=a.no_sass,
                            emit_only=a.emit_only, dispatch=decision)
    except (ValueError, TypeError, OSError, ProjectError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_rowwise(a: argparse.Namespace) -> int:
    """Generate and compile a checked cooperative FP32 row reduction."""
    from openassembler.rowwise import compile_rowwise
    from openassembler.kernels.reductions import ReductionPlan
    from openassembler.project import ProjectError
    try:
        plan = ReductionPlan(rows=a.rows, width=a.width, op=a.op, epsilon=a.epsilon, arch=a.arch,
                             warps_per_cta=(a.warps_per_cta if a.warps_per_cta is not None else 4))
        manual = a.warps_per_cta is not None or a.dispatch == "manual"
        if not manual and a.dispatch == "auto":
            from openassembler.rowwise_dispatch import select_plan
            plan, decision = select_plan(plan)
        else:
            decision = {"schema": 1, "mode": "manual", "policy": f"w{plan.warps_per_cta}",
                        "reason": "explicit rowwise warp geometry"}
        return compile_rowwise(plan, Path(a.out_dir), a.out, no_sass=a.no_sass,
                               emit_only=a.emit_only, dispatch=decision)
    except (ValueError, TypeError, OSError, ProjectError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _run_opts(a: argparse.Namespace, out_dir: str, only=None):
    from openassembler.runner import RunOptions
    from openassembler.transport import backend as resolve_backend

    kind, host = resolve_backend(a.backend, a.host)
    backend = host if kind == 'ssh' else ('local' if kind == 'auto' else kind)
    return RunOptions(out_dir=Path(out_dir), backend=backend, kernel=getattr(a, "run_kernel", None),
                      source=getattr(a, "source", None), spec=Path(a.spec) if a.spec else None, n=a.n,
                      reps=a.reps, gpu=a.gpu or "A100-40GB", budget=a.budget if a.budget is not None else 300,
                      job_timeout=a.job_timeout if a.job_timeout is not None else 60, dry_run=a.dry_run,
                      save_jobs=Path(a.save_jobs) if a.save_jobs else None,
                      from_results=Path(a.from_results) if getattr(a, "from_results", None) else None,
                      only=only)


def cmd_spec(a: argparse.Namespace) -> int:
    import json
    from openassembler import project
    from openassembler.specgen import SpecError, generate, generate_reference
    source = Path(a.src).resolve()
    candidates = [source / 'output' / 'repository-native', source / 'output', source]
    directory = next((c for c in candidates if (c / 'manifest.json').is_file()), None)
    if directory is None:
        print(f'error: no compiled kernels under {source}; run `openassembler compile {a.src}` first', file=sys.stderr)
        return 1
    sizes = {}
    for item in a.set:
        name, sep, value = item.partition('=')
        try:
            number = float(value)
        except ValueError:
            number = None
        if not sep or not name.isidentifier() or number is None:
            print(f'error: --set expects NAME=NUMBER, got {item!r}', file=sys.stderr)
            return 1
        sizes[name] = int(number) if number.is_integer() and '.' not in value else number
    try:
        spec = generate(directory, a.kernel, sizes)
    except SpecError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    if getattr(a, 'with_reference', False):
        if a.output:
            ref_path = Path(a.output).resolve().parent / 'reference.py'
            ref_rel = 'reference.py:check'
        else:
            base_dir = (source.parent if (source.is_dir() and source.name == 'output' and (source / 'manifest.json').is_file())
                        else (source if source.is_dir() else source.parent))
            ref_path = base_dir / 'launch' / 'reference.py'
            ref_rel = 'launch/reference.py:check'
        if ref_path.exists():
            print(f'note: {ref_path} already exists; keeping existing reference', file=sys.stderr)
        else:
            project.write_atomic(ref_path, generate_reference(spec))
            print(f'wrote {ref_path}', file=sys.stderr)
        spec['reference'] = ref_rel
    text = json.dumps(spec, indent=2) + '\n'
    if a.output:
        Path(a.output).write_text(text)
        print(f'wrote {a.output}' + (f"; to do: {spec['_todo']}" if '_todo' in spec else ''))
    else:
        print(text, end='')
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    """Execute saved OA cubins or a guarded native model launch plan."""
    from openassembler.runner import run_command
    from openassembler import project
    from openassembler.transport import TransportError
    from openassembler.workflow import resolve_run

    from openassembler.modelfront.frontend import resolve_model_output, run_model_repository
    model_output = resolve_model_output(Path(a.outdir) if a.outdir else Path.cwd(), a.out_dir)
    example_batches = getattr(a, 'example_batch', ())
    if example_batches and (model_output is None or a.spec or a.kernel or a.source):
        raise ValueError('--example-batch requires a saved native model and applies to model inputs')
    if model_output is not None and (a.spec or a.kernel or a.source) and \
            (model_output / 'repository-native' / 'manifest.json').is_file():
        import json as _json
        metadata = _json.loads((model_output / 'model.json').read_text())
        if metadata.get('model_only'):
            raise ValueError('this model-only build excludes standalone repository kernels')
        # The model build also compiled the repository's kernels; run those.
        a.run_kernel = a.kernel
        if a.backend in (None, 'auto'):
            import platform as _platform
            configured = metadata.get('config', {})
            cfg_backend = configured.get('build_backend', 'auto')
            if cfg_backend == 'ssh':
                a.backend = configured['build_host']
            elif cfg_backend in ('modal', 'local'):
                a.backend = cfg_backend
            else:
                a.backend = 'local' if _platform.system() == 'Linux' else 'modal'

        try:
            return run_command(_run_opts(a, str(model_output / 'repository-native')))
        except (TransportError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if model_output is not None:
        if a.kernel or a.source or a.spec or a.from_results or a.save_jobs or a.application or a.app_arg or a.n != 1 << 20 or a.reps != 20 or a.job_timeout is not None:
            raise ValueError('standalone kernel/application selectors and --job-timeout do not apply to native model replay')
        return run_model_repository(model_output, backend=a.backend, host=a.host, gpu=a.gpu,
                                    budget=a.budget, verify=a.verify_application, dry_run=a.dry_run,
                                    example_batches=example_batches)
    try:
        target = resolve_run(a.outdir, a.out_dir, a.application)
    except (project.ProjectError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    a.application = target.application
    kernel_selection = a.kernel or a.source or a.spec or a.from_results or a.save_jobs
    if a.application and kernel_selection:
        print('error: --application cannot be combined with kernel selection, --spec, '
              '--from-results or --save-jobs', file=sys.stderr)
        return 1
    if a.application and (a.n != 1 << 20 or a.reps != 20):
        print('error: -n and --reps apply to standalone kernels; application arguments are saved in its bundle', file=sys.stderr)
        return 1
    if not a.application and (a.app_arg or a.verify_application):
        print('error: --app-arg is disabled; --verify-application requires a saved OA [model] bundle', file=sys.stderr)
        return 1
    if a.application:
        print('error: legacy Inductor/Triton application replay is disabled; recompile with an OA [model] factory', file=sys.stderr)
        return 1
    try:
        a.run_kernel = a.kernel
        return run_command(_run_opts(a, str(target.out_dir), target.only))
    except (TransportError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_cnr(a: argparse.Namespace) -> int:
    """compile SRC into --out-dir, then run every kernel that compiled (`run`). Kernels
    that failed to compile are reported and not run; nonzero exit if anything failed."""
    from openassembler.runner import RunError, run_command, validate_options
    from openassembler import project
    from openassembler.transport import TransportError
    from openassembler.workflow import output_dir

    if getattr(a, "skip_verify_replay", False) and not a.verify:
        raise ValueError("--skip-verify-replay requires --verify")
    overrides = _model_overrides(a)
    with _select_frontend_session(a, overrides) as (frontend, root, plan, tracker):
        if frontend == "model":
            from openassembler.modelfront.frontend import compile_model_repository, run_model_repository
            if a.save_jobs or (not a.spec and (a.n != 1 << 20 or a.reps != 20)):
                if tracker is not None:
                    tracker.finish(success=False, summary='Invalid options')
                raise ValueError('--save-jobs, -n and --reps apply to standalone kernels, not native models')
            out = output_dir(root, a.out_dir)
            rc = compile_model_repository(root, out, scanned_plan=plan, **_model_compile_opts(a, tracker=tracker))
            if rc:
                return rc
        elif plan is not None and not plan.has_native and not a.compile_commands:
            from openassembler.repository import native_error
            if tracker is not None:
                tracker.finish(success=False, summary='Nothing to compile')
            a._failure = str(native_error(plan))
            print(f"error: {a._failure}", file=sys.stderr)
            return 1
        elif tracker is not None:
            tracker.finish(success=True, summary='Native kernel repository')
    if frontend == "model":
        if a.dry_run:
            print(f'run: would execute the saved OA native model on {a.backend}'
                  + (f' and then the kernels in {a.spec}' if a.spec else '') + '; nothing was run')
            return 0
        if getattr(a, "skip_verify_replay", False) and a.verify and not a.spec:
            print('skip-verify-replay: model already verified during compile; skipping redundant run replay')
            return 0
        rc = run_model_repository(out, backend=a.backend, host=a.host, gpu=a.gpu,
                                  budget=a.budget, verify=a.verify, dry_run=False,
                                  example_batches=getattr(a, 'example_batch', ()))
        if rc or not a.spec:
            return rc
        if not (out / 'repository-native' / 'manifest.json').is_file():
            print('error: --spec needs kernels, and this repository has none besides the model', file=sys.stderr)
            return 1
        a.run_kernel = None
        if a.backend in (None, 'auto'):           # follow [model] build_backend, as the model run did
            import json
            import platform as _platform
            configured = json.loads((out / 'model.json').read_text())['config']
            cfg_backend = configured.get('build_backend', 'auto')
            if cfg_backend == 'ssh':
                a.backend = configured['build_host']
            elif cfg_backend in ('modal', 'local'):
                a.backend = cfg_backend
            else:
                a.backend = 'local' if _platform.system() == 'Linux' else 'modal'
        return run_command(_run_opts(a, str(out / 'repository-native')))
    try:
        # Validate execution flags before incurring remote build work.
        validate_options(_run_opts(a, str(output_dir(Path(a.src), a.out_dir))), check_spec=True)
        compile_rc, out, only = _native_build(a)
        if a.dry_run:
            print(f'run: would execute the newly compiled kernels on {a.host or a.backend}; nothing was run')
            return compile_rc
        if not only:
            print('error: nothing compiled, so nothing to run', file=sys.stderr)
            return 1
        print(f'\nrunning {len(only)} newly compiled kernel(s) ({a.host or a.backend})')
        a.run_kernel = None
        a.source = None
        rc = run_command(_run_opts(a, str(out), only))
        return 1 if 1 in (rc, compile_rc) else max(rc, compile_rc)
    except (project.ProjectError, RunError, TransportError, OSError, ValueError) as exc:
        a._failure = str(exc)
        print(f'error: {exc}', file=sys.stderr)
        return 1


def cmd_verify(a: argparse.Namespace) -> int:
    """Run an already-built cubin's SASS through the emulator and compare
    against the PTX reference interpreter on random inputs (same check
    compile_check.py and bench_build.py use before trusting a build). Only
    for kernels matching the probe corpus's fixed (out, in, k, kf) ABI --
    for your own kernel's own signature, use `compile --verify`, which picks
    this or the generic checker (openassembler.verify) automatically."""
    import random

    from openassembler import oracle
    from openassembler.emu.probe import run_probe

    try:
        sass = oracle.disasm_text(a.cubin)
    except (oracle.OracleError, subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"error: {getattr(e, 'stderr', '') or e}", file=sys.stderr)
        return 1
    ptx = Path(a.ptx).read_text()
    rng = random.Random(0)

    sys.path.insert(0, str(TOOLS))
    import diff_emu  # noqa: E402

    trials = getattr(a, "trials", 6) or 6
    for _ in range(trials):
        inputs = [tuple(diff_emu.rand32(rng) for _ in range(4)) for _ in range(32)]
        k, kf = diff_emu.rand32(rng), diff_emu.rand32(rng)
        got = run_probe(sass, inputs, k, kf)
        if run_probe(sass, inputs, k, kf, poison=0xDEADBEEF) != got:
            print("FAIL: output depends on uninitialized register contents", file=sys.stderr)
            return 1
        exp = diff_emu.run_ptx(ptx, a.kernel, inputs, k, kf)
        for lane, (g, (e, undef, approx)) in enumerate(zip(got, exp)):
            if not undef and not diff_emu.same("verify", g, e, approx):
                print(f"FAIL: lane {lane}: ours {g} vs PTX interpreter {e}", file=sys.stderr)
                return 1
    print(f"OK: {trials} random trials, bit-exact against the PTX reference interpreter")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    """Compile the full probe corpus, validate with nvdisasm, check semantics
    against the PTX interpreter. Needs the probe corpus (tools/build_corpus.py)
    and ptxas. Wraps tools/compile_check.py."""
    if not any((ROOT / "corpus" / "sm_80" / "ptx").glob("*.ptx")):
        print("error: the probe corpus isn't built yet (corpus/ is build output, not in git).\n"
              "  Build it once:  openassembler corpus   (needs the CUDA toolkit, ~20 s)", file=sys.stderr)
        return 1
    argv = []
    if a.only:
        argv += ["--only", a.only]
    argv += ["--trials", str(a.trials), "--compiler", a.compiler]
    return _run_tool("compile_check.py", argv)


def cmd_corpus(a: argparse.Namespace) -> int:
    """Build the probe corpus (541 PTX probes -> ptxas -> cubin + SASS) under
    corpus/<arch>/. Needed once before `check`, `gpu run`, or the offline
    A100-replay tests; needs the CUDA toolkit. Wraps tools/build_corpus.py."""
    from openassembler import oracle

    if not oracle.available("ptxas"):
        print(f"error: {oracle.NEEDS_TOOLKIT}", file=sys.stderr)
        return 1
    return _run_tool("build_corpus.py", [a.arch])


def _need_toolkit() -> int | None:
    from openassembler import oracle

    if not oracle.available("ptxas"):
        print(f"error: {oracle.NEEDS_TOOLKIT}", file=sys.stderr)
        return 1
    return None


def cmd_bench(a: argparse.Namespace) -> int:
    """Build the microbenchmark cubins at every optimization level
    (safe/mined/sched/opt), each checked in the emulator first. Wraps
    tools/bench_build.py. Pair with `openassembler gpu run` to time them."""
    if (rc := _need_toolkit()) is not None:
        return rc
    return _run_tool("bench_build.py", ["--arch", a.arch])


def cmd_fastmm(a: argparse.Namespace) -> int:
    """Fast matrix multiplication: build Strassen/AlphaTensor-scheme GEMM
    kernels with our compiler (tools/fastmm_build.py), or run a plan on a GPU
    (tools/fastmm_run.py, Modal only -- for SSH/local use `gpu run` on the
    cubins fastmm build produces)."""
    if a.fastmm_cmd == "build":
        if (rc := _need_toolkit()) is not None:
            return rc
        argv = ["--arch", a.arch, "--variant", a.variant]
        if a.only:
            argv += ["--only", a.only]
        return _run_tool("fastmm_build.py", argv)
    if a.fastmm_cmd == "run":
        argv = ["--n", str(a.n), "--schemes", a.schemes, "--gpu", a.gpu,
                "--reps", str(a.reps), "--rounds", str(a.rounds), "--budget", str(a.budget)]
        if a.dry_run:
            argv.append("--dry-run")
        return subprocess.run(["modal", "run", str(TOOLS / "fastmm_run.py"), *argv], cwd=ROOT).returncode
    return 1


def cmd_gpu(a: argparse.Namespace) -> int:
    """Run probe or built cubins on a real GPU and compare against the
    emulator / PTX spec. Default backend is any machine you can SSH into with
    an NVIDIA driver (no CUDA toolkit needed there) -- this is the
    reproduction path anyone without a cloud GPU account can use. `--backend
    modal` is what produced the numbers recorded in corpus/ for this repo."""
    if a.backend == "modal":
        argv = ["--gpu", a.gpu, "--which", a.which, "--trials", str(a.trials), "--budget", str(a.budget)]
        if a.only:
            argv += ["--only", a.only]
        if a.dry_run:
            argv.append("--dry-run")
        cmd = ["modal", "run", str(TOOLS / "gpu_modal.py"), *argv]
        print("$", " ".join(shlex.quote(c) for c in cmd))
        return subprocess.run(cmd, cwd=ROOT).returncode
    # ssh or local: same script, tools/gpu_run.py
    if a.dry_run:
        # no GPU, no network: just say what would be sent (gpu_run.py itself has no --dry-run)
        sys.path[:0] = [str(ROOT), str(TOOLS)]
        import gpu_common as G

        try:
            jobs = G.build_jobs("sm_80", a.which, a.only, a.trials, 1)
        except SystemExit as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"dry run: {len(jobs)} {a.which} probes x {a.trials} trials would run on "
              f"{'this machine' if a.backend == 'local' else a.backend}; nothing was sent")
        return 0
    if a.backend == "local":
        import platform

        if platform.system() != "Linux":
            print("error: --backend local runs the probes on THIS machine's NVIDIA GPU, which needs "
                  f"Linux with an NVIDIA driver (this is {platform.system()}). Use --backend user@host "
                  "to run on a Linux GPU box over SSH, or --backend modal for a cloud GPU.", file=sys.stderr)
            return 1
    argv = ["--which", a.which, "--trials", str(a.trials), "--budget", str(a.budget)]
    if a.only:
        argv += ["--only", a.only]
    if a.backend == "local":
        argv.append("--local")
    else:
        argv += ["--ssh", a.backend]
    return _run_tool("gpu_run.py", argv)


def cmd_status(a: argparse.Namespace) -> int:
    """Print the headline, reproducible numbers from docs/STATUS.md."""
    status = ROOT / "docs" / "STATUS.md"
    text = status.read_text()
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines[:-1])
                  if line.startswith("|") and lines[i + 1].startswith("|---")), None)
    if start is None:
        print("\n".join(lines[:min(40, len(lines))]))
    else:
        end = start
        while end < len(lines) and lines[end].startswith("|"):
            end += 1
        print("\n".join(lines[start:end]))
    print(f"\nFull detail, evidence files, and reproduction commands: {status.relative_to(ROOT)}")
    return 0


COMPILE_HELP = """Compile a source file or a whole source tree to SASS and CUDA binaries.

  openassembler compile examples/div_by_const.ptx -o out --verify
      -> output/cubin/out.cubin  output/sass/out.sass  (+ output/manifest.json, output/.build/)
  openassembler compile my_repo/ --backend modal
      -> my_repo/output/cubin/ and my_repo/output/sass/
  openassembler compile my_repo/ --backend me@gpubox --out-dir build_oa
      -> build_oa/cubin/<path>.cubin and build_oa/sass/<path>.sass for every kernel source

In a directory: .ptx with .entry, .cu/.cuh/.cpp/.cc/.cxx with __global__ (compiled as
CUDA by nvcc --ptx), and .py with an openassembler.pyfront @kernel are compiled; all
other files (host code, shell scripts, docs, ...) are skipped and counted. In a git
repo, .gitignore is respected. All kernels of one source file go into one cubin.

A directory with [model] in openassembler.toml captures its CPU model factory
and emits OA forward/backward/loss/update artifacts for its exact shape contract.
Without configuration, unambiguous model classes/factories and source example
shapes are inferred for FP32 forward inference. --entrypoint FILE:FACTORY and
--input-shapes '[[17,8]]' resolve missing/ambiguous information in one command.
Successful inferred builds save inferred-openassembler.toml in the output root;
the user's source tree is not rewritten. Host training scripts are not compiled.
--frontend model (or torch) selects models explicitly; --frontend native selects
static kernels. Triton/Inductor and --fallback ptxas are disabled.
CUDA C/C++ uses nvcc only to emit PTX. All workload executable GPU instructions
are emitted by OA. --backend local|modal|user@host selects the transport.
run only loads a saved native build; it never recompiles.

"""

RUN_HELP = """Execute saved OA-native cubins and model launch plans.

  openassembler run my_repo/ --backend modal
  openassembler run my_repo/ --backend user@a100 --verify-application
  openassembler run output/gemm --backend local
  openassembler run --spec pipeline.json
  openassembler run --backend modal --dry-run

The model route loads plan.json and its exact native ledger, weight bytes and
OA cubins. --verify-application checks independent CPU references, gradients,
state, guards and profiler ownership. No replay GPU compilation is allowed.

Standalone kernels use a convenience elementwise harness (block256) or your
--spec JSON buffers/launches. Buffer types: f32/i32/u32/f16/bf16. Generated
GEMM and rowwise plans carry their actual sizes and launches. Execution smoke
checks are not general numerical proofs; no ptxas reference is launched.
Legacy --application/--app-arg vendor bundles are disabled. --out-dir chooses
a saved custom build location; run never compiles.
"""

CNR_HELP = """Compile SRC (file or directory, same options as `compile`) into --out-dir, then
run every kernel that compiled (same options as `run`). Kernels that failed to compile
are reported and not run. Exit code is nonzero if anything failed.

  openassembler cnr my_repo/ --backend modal --verify
  openassembler cnr my_repo/ --backend me@gpubox --verify
  openassembler cnr examples/vector_add.cu --backend modal --dry-run

--backend selects both compilation and execution. --build-backend can override
only the build location. --dry-run plans both stages without builds or GPU jobs.
"""


def _add_example_batch_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--example-batch', action='append', type=Path, default=[], metavar='FILE.npz',
                        help='use this NumPy batch for native model inputs and optional targets (repeatable)')


def _add_compile_args(pc: argparse.ArgumentParser) -> None:
    import json
    from openassembler.modelfront.discovery_assistant import ASSISTANTS
    from openassembler.modelfront.precision import MODEL_MATH_MODES
    def shapes_option(text):
        try:
            shapes = json.loads(text)
        except ValueError:
            raise argparse.ArgumentTypeError("expected JSON shapes such as '[[17, 8]]'") from None
        if shapes is None:
            raise argparse.ArgumentTypeError("expected JSON shapes such as '[[17, 8]]', not null")
        return shapes
    pc.add_argument('--model-only', action='store_true',
                    help='compile only the selected model graph, skipping standalone repository kernels')
    pc.add_argument('--entrypoint', metavar='FILE:FACTORY', default=None,
                    help='select a Python model factory or class without writing a configuration file')
    pc.add_argument('--model-config', metavar='FILE.toml', type=Path,
                    help='reuse a saved [model] contract without editing the source repository')
    pc.add_argument('--forward-method', metavar='NAME', default=None,
                    help='capture a public model method instead of forward')
    pc.add_argument('--input-shapes', type=shapes_option, metavar='JSON', default=None,
                    help='exact FP32 model shapes, e.g. \'[[17,8]]\'; overrides configuration/discovery')
    pc.add_argument('--discovery-assistant', choices=ASSISTANTS, default=None,
                    help='use assisted model discovery (local ML policy, NVIDIA Nemotron, local Ollama, or hybrid) when static discovery is incomplete')
    pc.add_argument('--progress', choices=('auto', 'rich', 'plain', 'quiet'), default='auto',
                    help='compilation stage progress display mode (auto, rich, plain, or quiet)')
    _add_example_batch_arg(pc)
    pc.add_argument('--train', action='store_true',
                    help='override model mode to training without editing openassembler.toml')
    pc.add_argument('--infer', action='store_true',
                    help='override model mode to inference without editing openassembler.toml')
    pc.add_argument('--model-math', choices=MODEL_MATH_MODES, default=None,
                    help='select the native model matrix precision with FP32 accumulation and storage')
    pc.add_argument('--loss', choices=('mse', 'cross_entropy'), default=None,
                    help='override model training loss (mse or cross_entropy)')
    pc.add_argument('--optimizer', choices=('sgd', 'adam', 'adamw'), default=None,
                    help='override model training optimizer (sgd, adam, or adamw)')
    pc.add_argument('--lr', type=float, default=None, metavar='FLOAT',
                    help='override learning rate for native model training')
    pc.add_argument('--steps', type=int, default=None, metavar='INT',
                    help='override number of native model iterations/steps')
    pc.add_argument('--clip-grad-norm', type=float, default=None, metavar='FLOAT',
                    help='override global L2 gradient norm clipping threshold for native model training')
    pc.add_argument('--dropout', choices=('error', 'eval', 'rng'), default=None,
                    help='override Dropout handling for native model capture (error, eval, or rng)')
    pc.add_argument('--allow-inplace', action='store_true',
                    help='override allow_inplace=true for native model capture')
    pc.add_argument('--prepare', choices=('strict', 'auto_cpu_fp32'), default=None,
                    help='override model preparation policy (strict or auto_cpu_fp32)')
    pc.add_argument('--autograd-functions', choices=('error', 'differentiate'), default=None,
                    help='override custom torch.autograd.Function policy (error or differentiate)')
    pc.add_argument("-o", "--out", default=None, metavar="NAME",
                    help="output name for a single file: output/cubin/NAME.cubin + output/sass/NAME.sass "
                         "(default: the source file's stem)")
    pc.add_argument("--out-dir", default=None, metavar="DIR",
                    help="output folder (default: REPO/output for directories; ./output for files)")
    pc.add_argument("--kernel", default=None, help="compile only this kernel")
    pc.add_argument("--arch", default="sm_80")
    pc.add_argument("--opt-level", choices=OPT_LEVELS, default="opt")
    pc.add_argument("--verify", action="store_true",
                    help="check standalone kernels with the emulator; native models compare CPU references on CUDA")
    pc.add_argument("--trials", type=int, default=6)
    pc.add_argument("--fallback", choices=["ptxas"], default=None,
                    help="retired compatibility flag: vendor GPU fallback is rejected")
    pc.add_argument("-I", "--include", action="append", default=[], metavar="DIR",
                    help="extra #include directory for nvcc (repeatable; the file's dir and the repo root "
                         "are always included)")
    pc.add_argument("--nvcc-flag", action="append", default=[], metavar="FLAG",
                    help="extra nvcc flag, e.g. --nvcc-flag=-DTILE=32 (repeatable)")
    pc.add_argument('--compile-commands', metavar='FILE', default=None,
                    help='NVCC compilation database (default: compile_commands.json in the source root)')
    pc.add_argument('--python-source-root',metavar='DIR',
                    help='root for static local Python device-helper imports (default: enclosing package)')
    pc.add_argument('--device-library',action='append',default=[],metavar='SOURCE',
                    help='link scalar device functions from PTX or CUDA source (repeatable)')
    pc.add_argument("--dump-ptx", action="store_true", help="print the PTX each source compiled to")
    pc.add_argument("--no-sass", action="store_true", help="write only the cubins; skip the nvdisasm listing")
    pc.add_argument("--frontend", choices=("auto", "native", "model", "torch", "triton", "inductor"), default="auto",
                    help="auto discovers native kernels or a configured [model]; model/torch compile native OA model graphs; vendor backends reject")
    pc.add_argument("--build-backend", default=None, metavar="auto|local|modal|user@host",
                    help="override only compilation's backend (otherwise --backend or application config)")
    pc.add_argument("--build-host", default=None, metavar="USER@HOST",
                    help="SSH target for --build-backend ssh; --host is shared by build and run")
    pc.add_argument("--build-gpu", default=None, help="override only the native model build GPU")
    pc.add_argument("--build-budget", type=float, default=None, metavar="SECONDS",
                    help="override only the compilation budget")
    pc.add_argument("--dry-run", action="store_true",
                    help="plan compilation and execution without writing outputs or submitting jobs")
    _add_backend_args(pc)


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default="auto", metavar="auto|local|modal|user@host",
                        help="build/run here, on Modal, or on an existing Linux SSH host; auto uses application config or local")
    parser.add_argument("--host", default=None, metavar="USER@HOST",
                        help="SSH destination for --backend ssh (SSH config aliases are supported)")
    parser.add_argument("--gpu", default=None,
                        help="Modal GPU for native model capture/execution (default: config or A100-40GB)")
    parser.add_argument("--budget", type=float, default=None,
                        help="remote build / GPU-stage limit, seconds (native build 900, kernel run 300; app config otherwise)")
    parser.add_argument("--job-timeout", type=float, default=None,
                        help="worker watchdog in seconds (kernel run 60; application config otherwise)")


def _add_run_args(pr: argparse.ArgumentParser, *, include_dry_run: bool = True,
                  include_backend: bool = True) -> None:
    if include_backend:
        _add_backend_args(pr)
    pr.add_argument("--spec", default=None, metavar="SPEC.json", help="buffers/launches to use (see above)")
    pr.add_argument("-n", "--n", type=int, default=1 << 20, help="auto-harness elements per buffer (default 1048576)")
    pr.add_argument("--reps", type=int, default=20, help="timed repetitions (median reported)")
    if include_dry_run:
        pr.add_argument("--dry-run", action="store_true", help="print what would run (and the cost); touch no GPU")
    pr.add_argument("--save-jobs", default=None, metavar="FILE", help="also write the GPU jobs pickle here")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openassembler", description=__doc__.split("\n\n")[0],
                                 epilog=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"openassembler {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compile", aliases=["compiler"], help="compile a file or a whole repo to SASS + cubin (into output/)",
                        description=COMPILE_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    pc.add_argument("src", metavar="SRC", nargs="?", default=".", help="source file or repository (default: current directory)")
    _add_compile_args(pc)
    pc.set_defaults(func=cmd_compile, cmd="compile")

    pi = sub.add_parser("inspect", help="show source coverage without running code or using a GPU")
    pi.add_argument("src", metavar="SRC", nargs="?", default=".")
    pi.add_argument("--preflight", action="store_true", help="run static AST (+ optional CPU FX) preflight checks")
    pi.add_argument("--discovery-assistant", choices=("local", "nemotron", "ollama", "hybrid"), default=None,
                    help="use assisted model discovery (local, nemotron, ollama, or hybrid) when static discovery is incomplete")
    pi.add_argument("--json", action="store_true", help="print the complete machine-readable inventory")
    pi.set_defaults(func=cmd_inspect)

    pinit = sub.add_parser("init", help="scaffold an editable openassembler.toml from static discovery and preflight")
    pinit.add_argument("src", metavar="SRC", nargs="?", default=".", help="repository directory (default: current directory)")
    pinit.add_argument("-o", "--out", "--output", dest="output", default=None, metavar="FILE", help="output TOML path (default: SRC/openassembler.toml)")
    pinit.add_argument("--entrypoint", metavar="FILE:FACTORY", default=None, help="override model entrypoint and factory")
    pinit.add_argument("--input-shapes", type=_parse_shapes_option, metavar="JSON", default=None,
                       help="override input shapes JSON, e.g. '[[4, 16]]'")
    pinit.add_argument("--discovery-assistant", choices=("local", "nemotron", "ollama", "hybrid"), default=None,
                       help="use assisted model discovery (local, nemotron, ollama, or hybrid) when static discovery cannot infer a model contract")
    pinit.add_argument("--backend", default=None, metavar="auto|local|modal|user@host",
                       help="optional default build_backend to record in openassembler.toml")
    pinit.add_argument("--force", action="store_true", help="overwrite an existing openassembler.toml")
    pinit.add_argument("--scaffold-kernels", action="store_true",
                       help="opt-in: generate @kernel stub templates for detected Triton/Numba kernels (never overwrites)")
    pinit.add_argument("--json", action="store_true", help="print the scaffolded config and preflight warnings as JSON")
    pinit.add_argument("--dry-run", action="store_true", help="print what would be written without creating files")
    pinit.set_defaults(func=cmd_init)

    psp = sub.add_parser("spec", help="write a starting launch spec for a compiled kernel",
                         description="Read a compiled kernel's signature and print a launch spec "
                                     "(buffers, one launch, compared outputs) to edit and pass to run --spec.")
    psp.add_argument("src", metavar="SRC", nargs="?", default=".", help="repository or build output directory")
    psp.add_argument("--kernel", help="kernel name (needed when several were compiled)")
    psp.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                     help="scalar argument values, e.g. n=4096 or rows=32 cols=128; their product sizes the buffers")
    psp.add_argument("-o", "--output", help="write the spec here instead of printing it")
    psp.add_argument("--with-reference", action="store_true",
                     help="opt-in: emit an editable reference.py template alongside the launch spec")
    psp.set_defaults(func=cmd_spec)

    pm = sub.add_parser("gemm", help="compile a specialized A100 FP16/BF16 tensor GEMM",
                        description="Compile C=A@B.T with FP16/BF16 inputs and FP32 accumulation/output. "
                                    "A[M,K] and B[N,K] must be contiguous in K. M/N must be multiples "
                                    "of 64 (128 for the larger tile), K a multiple of 128. Exact measured "
                                    "shape policies are selected automatically; manual knobs override dispatch.")
    for dim in ("m", "n", "k"):
        pm.add_argument(f"--{dim}", type=int, required=True)
    pm.add_argument("--dtype", choices=("f16", "bf16"), default="f16")
    pm.add_argument("--arch", default="sm_80")
    pm.add_argument("--dispatch", choices=("auto", "manual"), default="auto",
                    help="exact measured native shape selection (default), or baseline/manual policy")
    pm.add_argument("--tile", choices=("128x128", "64x64"), default=None,
                    help="explicit CTA tile; selects manual dispatch")
    pm.add_argument("--copy-address-init", choices=("original", "reuse"), default=None,
                    dest="address_init", help="manual 64x64 copy-address setup: separate per-chunk bases or checked 64-bit derived offsets")
    pm.add_argument("--schedule", choices=("stagepair", "combined"), default=None,
                    help="manual alternating-stage specialization or combined reference")
    pm.add_argument("--fragment-schedule", choices=("source", "load_next"), default=None,
                    help="manual source-order or bounded FP16/BF16 load-next schedule")
    pm.add_argument("--cta-order", choices=("m_fast", "morton8", "grouped_n8"), default=None,
                    help="A100 logical CTA traversal; morton8 requires complete 8x8 groups; grouped_n8 is an opt-in N-grouped launch")
    pm.add_argument("--epilogue", choices=("none", "bias_residual", "bias_residual_relu"), default="none",
                    help="fuse FP32 bias and residual, optionally ReLU, into the output epilogue")
    pm.add_argument("--pointer-mode", choices=("legacy", "direct"), default=None,
                    help="direct reuses aligned pointer homes for staged copies; measured wins on MLP "
                         "shapes, regression on tall GEMM; stagepair/m_fast/unfused only")
    pm.add_argument("--pointer-advance", choices=("late", "early", "auto"), default=None,
                    help="late (default), the validated early-placement candidate, or shape-specific auto")
    pm.add_argument("--autotune", choices=("local", "modal"),
                    help="compile and validate admitted native policies, then time them on an A100 GPU")
    pm.add_argument("--tuning-record", metavar="JSON",
                    help="write a GPU tuning record with --autotune, or reuse an explicitly supplied current record")
    pm.add_argument("--tune-rounds", type=int, default=3, help="paired GPU tuning rounds (minimum 3)")
    pm.add_argument("--tune-samples", type=int, default=12, help="samples per policy per round (minimum 8)")
    pm.add_argument("--out-dir", default="output")
    pm.add_argument("-o", "--out", default="gemm", metavar="NAME")
    pm.add_argument("--no-sass", action="store_true")
    pm.add_argument("--emit-only", action="store_true", help="write generated PTX without invoking the toolkit")
    pm.set_defaults(func=cmd_gemm)

    pw = sub.add_parser("rowwise", help="compile cooperative A100 FP32 softmax or LayerNorm",
                        description="Compile contiguous FP32 rows using one full warp per row, "
                                    "four rows per CTA. Width 1..1024, with row/column tails. "
                                    "LayerNorm uses population variance and has no affine parameters.")
    pw.add_argument("--op", choices=("softmax", "layernorm"), required=True)
    pw.add_argument("--rows", type=int, required=True)
    pw.add_argument("--width", type=int, required=True)
    pw.add_argument("--epsilon", type=float, default=1e-5, help="positive FP32 LayerNorm epsilon")
    pw.add_argument("--arch", default="sm_80")
    pw.add_argument("--dispatch", choices=("auto", "manual"), default="auto",
                    help="exact shape/operation measured A100 geometry (default), or the four-warp reference")
    pw.add_argument("--warps-per-cta", type=int, choices=(1, 2, 4, 8), default=None,
                    help="explicit manual whole-warp geometry; overrides auto dispatch")
    pw.add_argument("--out-dir", default="output")
    pw.add_argument("-o", "--out", default=None, metavar="NAME")
    pw.add_argument("--no-sass", action="store_true")
    pw.add_argument("--emit-only", action="store_true")
    pw.set_defaults(func=cmd_rowwise)

    pr = sub.add_parser("run", help="run a repository's saved build, or an explicit artifact directory",
                        description=RUN_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    pr.add_argument("outdir", metavar="PATH", nargs="?", default=None,
                    help="source repository/file or built output directory (default: current repo/output)")
    pr.add_argument("--out-dir", default=None, metavar="DIR", help="custom build root for the source PATH")
    pr.add_argument("--kernel", default=None, help="run only this kernel")
    pr.add_argument("--source", default=None, metavar="FILE",
                    help="only kernels compiled from FILE (needed when --kernel is in several sources)")
    pr.add_argument("--from-results", default=None, metavar="RES.pkl",
                    help="re-report a results pickle from an earlier run instead of running anything")
    pr.add_argument("--application", default=None, help="retired compatibility flag: legacy vendor application bundles are disabled")
    pr.add_argument("--app-arg", action="append", default=[], help="application arguments; must match the bundle")
    pr.add_argument("--verify-application", action="store_true", help="verify eager and compiled application state")
    _add_example_batch_arg(pr)
    _add_run_args(pr)
    pr.set_defaults(func=cmd_run)

    pn = sub.add_parser("cnr", help="compile and run: compile SRC, then run what compiled",
                        description=CNR_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    pn.add_argument("src", metavar="SRC", nargs="?", default=".", help="source file or repository (default: current directory)")
    _add_compile_args(pn)
    _add_run_args(pn, include_dry_run=False, include_backend=False)
    pn.add_argument("--skip-verify-replay", action="store_true",
                    help="when --verify is set for a native model, skip the redundant second-pass run replay")
    pn.set_defaults(func=cmd_cnr)

    pv = sub.add_parser("verify", help="check a compiled cubin's SASS against the PTX reference interpreter")
    pv.add_argument("cubin")
    pv.add_argument("ptx")
    pv.add_argument("--kernel", required=True)
    pv.add_argument("--trials", type=int, default=6)
    pv.set_defaults(func=cmd_verify)

    pk = sub.add_parser("check", help="compile + validate the full probe corpus (tools/compile_check.py)")
    pk.add_argument("--only", default="")
    pk.add_argument("--trials", type=int, default=6)
    pk.add_argument("--compiler", choices=["ra", "naive"], default="ra")
    pk.set_defaults(func=cmd_check)

    pco = sub.add_parser("corpus", help="build the probe corpus that check / gpu run / some tests need")
    pco.add_argument("--arch", default="sm_80")
    pco.set_defaults(func=cmd_corpus)

    pb = sub.add_parser("bench", help="build the optimization-level benchmark cubins (tools/bench_build.py)")
    pb.add_argument("--arch", default="sm_80")
    pb.set_defaults(func=cmd_bench)

    pf = sub.add_parser("fastmm", help="Strassen/AlphaTensor fast matrix multiplication")
    fsub = pf.add_subparsers(dest="fastmm_cmd", required=True)
    fb = fsub.add_parser("build", help="build the GEMM/lincomb kernels for every scheme")
    fb.add_argument("--arch", default="sm_80")
    fb.add_argument("--variant", choices=OPT_LEVELS, default="opt")
    fb.add_argument("--only", default="")
    fr = fsub.add_parser("run", help="run a fast-matmul plan on a Modal GPU")
    fr.add_argument("--n", type=int, default=4096)
    fr.add_argument("--schemes", default="strassen_2x2x2,at_2x2x2,naive_2x2x2")
    fr.add_argument("--gpu", default="A100-40GB")
    fr.add_argument("--reps", type=int, default=5)
    fr.add_argument("--rounds", type=int, default=2)
    fr.add_argument("--budget", type=float, default=400)
    fr.add_argument("--dry-run", action="store_true")
    pf.set_defaults(func=cmd_fastmm)

    pg = sub.add_parser("gpu", help="run cubins on a real GPU (SSH/local/Modal) and compare")
    gsub = pg.add_subparsers(dest="gpu_cmd", required=True)
    gr = gsub.add_parser("run", help="build jobs, run them on a GPU, compare against the emulator/PTX spec")
    gr.add_argument("--backend", default="local", metavar="local|modal|user@host",
                     help="'local' (this machine's GPU), 'modal' (cloud, needs `modal setup`), "
                          "or an SSH target user@host (any Linux box with an NVIDIA driver)")
    gr.add_argument("--which", default="ptxas", choices=["ptxas", "ours"])
    gr.add_argument("--only", default="")
    gr.add_argument("--trials", type=int, default=4)
    gr.add_argument("--budget", type=float, default=300)
    gr.add_argument("--gpu", default="A100-40GB", help="Modal GPU type (--backend modal only)")
    gr.add_argument("--dry-run", action="store_true", help="print the job count/cost estimate, run nothing")
    gr.set_defaults(func=cmd_gpu, backend_cmd="run")

    ps = sub.add_parser("status", help="print the headline results from docs/STATUS.md")
    ps.set_defaults(func=cmd_status)

    pup = sub.add_parser("update", help="update this installation to the latest published version")
    pup.add_argument("--check", action="store_true", help="only report whether an update is available")
    pup.add_argument("--dry-run", action="store_true", help="print the commands that would change the installation")
    pup.set_defaults(func=lambda a: __import__("openassembler.update", fromlist=["cmd_update"]).cmd_update(a))

    pbench = sub.add_parser("benchmark", help="run or describe the full CLI integration matrix")
    pbench.add_argument("--backend", default="modal", help="GPU backend: modal, local, or user@host")
    pbench.add_argument("--build-backend", choices=("modal", "local", "ssh"), default="modal")
    pbench.add_argument("--build-host", default=None, metavar="USER@HOST")
    pbench.add_argument("--out-dir", default="output/cli-benchmark")
    pbench.add_argument("--budget", type=float, default=300)
    pbench.add_argument("--execute", action="store_true")
    pbench.add_argument("--skip-optional", action="store_true")
    pbench.set_defaults(func=lambda a: _run_tool("cli_benchmark.py", [
        "--backend", a.backend, "--build-backend", a.build_backend,
        "--out-dir", a.out_dir, "--budget", str(a.budget),
        *( ["--build-host", a.build_host] if a.build_host else []),
        *( ["--execute"] if a.execute else []), *( ["--skip-optional"] if a.skip_optional else [])]))

    return p


def dispatch(args: argparse.Namespace) -> int:
    """Run a parsed command. Ctrl-C anywhere: remove half-written outputs (temp files
    of writes in flight; finished files are renamed into place atomically), print one
    line, exit 130 -- the shell convention for SIGINT."""
    from openassembler.project import cleanup_pending, ProjectError

    try:
        rc = args.func(args)
        if rc:
            _save_failure(args, getattr(args, '_failure', 'Compilation or execution failed; see worker output and build manifest.'), rc)
        return rc
    except KeyboardInterrupt:
        cleanup_pending()
        print("\ninterrupted: no half-written files were left behind", file=sys.stderr)
        return 130
    except BrokenPipeError:          # `openassembler ... | head`
        return 0
    except (ValueError, OSError, ProjectError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        _save_failure(args, str(exc), details=getattr(exc, 'details', None))
        return 1
    except Exception as exc:
        import traceback
        print(f'internal compiler error ({type(exc).__name__}): {exc}', file=sys.stderr)
        _save_failure(args, traceback.format_exc())
        return 1


def _save_failure(args, error, rc=1, details=None):
    from openassembler.diagnostics import save_failure
    try:
        path = save_failure(args, error, rc, details=details)
        if path is not None:
            print(f'build diagnostic: {path}', file=sys.stderr)
    except Exception as exc:
        # Reporting must preserve the original build failure and exit status.
        print(f'could not save build diagnostic: {exc}', file=sys.stderr)


def source_arguments(raw, parser):
    """Use source-path shorthand consistently in the CLI and interactive shell."""
    commands = next(action.choices for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    if raw and raw[0] not in commands and not raw[0].startswith('-') and Path(raw[0]).exists():
        return ['compile', *raw]
    return raw


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if not raw:
        from openassembler.ui.repl import run as run_repl
        return run_repl()

    parser = build_parser()
    # A literal source path is the common one-shot build operation. Explicit
    # commands retain their meaning even if a same-named file exists.
    args = parser.parse_args(source_arguments(raw, parser))
    if args.cmd == "gpu" and args.gpu_cmd != "run":
        parser.error("gpu: only 'run' is implemented")
    return dispatch(args)


if __name__ == "__main__":
    raise SystemExit(main())
