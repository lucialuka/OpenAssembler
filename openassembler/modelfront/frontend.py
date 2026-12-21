"""Repository entrypoints and transport for the OA native model compiler.

Capture and reference evaluation run on the CPU. GPU computation is performed
only by the cubins admitted by modelfront.runtime, on every transport.
"""
from __future__ import annotations

import base64
from contextlib import ExitStack, contextmanager
import contextvars
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import tomllib

from openassembler import project
from openassembler.transport import backend as resolve_backend, runtime_files, ssh_request
from openassembler.torchfront.archive import pack, unpack
from openassembler.ui.progress import PROGRESS_MODES, StageTracker
from .discovery_harness import ASSIST_MODES
from .example_batches import ExampleBatch, load_batches, read_archives
from .artifact_archive import pack_artifacts, restore_reused_weights, snapshot_weights, unpack_artifacts
from .precision import BF16_MATH, FP16_MATH, MODEL_MATH_MODES


class ModelError(ValueError):
    pass


_ACTIVE_TRACKER: contextvars.ContextVar = contextvars.ContextVar('_oa_active_stage_tracker', default=None)


def _get_active_tracker():
    return _ACTIVE_TRACKER.get()


@contextmanager
def _use_tracker(tracker):
    token = _ACTIVE_TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        _ACTIVE_TRACKER.reset(token)


def _is_stage_tracker(progress) -> bool:
    return (progress is not None and hasattr(progress, 'start')
            and hasattr(progress, 'done') and hasattr(progress, 'detail'))


def _running_stage_id(tracker) -> str | None:
    lock = getattr(tracker, '_lock', None)
    stages = getattr(tracker, '_stages', ())
    if lock is not None:
        with lock:
            for st in reversed(stages):
                if st.state == 'running':
                    return st.id
    else:
        for st in reversed(stages):
            if st.state == 'running':
                return st.id
    return None


def _format_contract_detail(values: dict) -> str:
    dtypes = values.get('input_dtypes') or []
    dtype_label = ', '.join(dtypes) if len(set(dtypes)) > 1 else (dtypes[0] if dtypes else 'f32')
    parts = [
        f"{values['entrypoint']}:{values['factory']}",
        f"{values['input_shapes']} {dtype_label}",
        values['mode'],
    ]
    if values['mode'] == 'training':
        parts.append(values.get('loss', 'mse'))
        opt = values.get('optimizer_policy') or {}
        if isinstance(opt, dict) and opt.get('name'):
            parts.append(opt['name'])
    cops = values.get('custom_ops') or []
    if cops:
        names = [
            str(op.get('name') or str(op.get('replace', '')).rsplit(':', 1)[-1])
            for op in cops if isinstance(op, dict)
        ]
        names = [n for n in names if n]
        if names:
            parts.append(f"custom_ops={','.join(names)}")
    return ' · '.join(parts)


def compile_stage(message):
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker(message)
        return
    print(f'[openassembler] {message}', file=sys.stderr, flush=True)


def _print_report(report, path):
    """Keep normal CLI output small; retain complete verification/profiling JSON."""
    device = report.get('device', {})
    device = device.get('name', 'GPU') if isinstance(device, dict) else device
    status = 'passed' if report.get('passed') else 'failed'
    checks = report.get('checks', [])
    print(f"native model {status}: {device}, {report.get('iterations', 0)} iteration(s), "
          f"{len(checks)} check(s), execution={report.get('execution', 'direct')}")
    for note in report.get('notes', []):
        print(f"note: {note}")
    print(f"OA compute only; report: {path}")


def load_config(root: Path, *, entrypoint: str | None = None, input_shapes: list | None = None,
                out_dir: Path | None = None, overrides: dict | None = None,
                example_batch: ExampleBatch | None = None, model_config: Path | None = None) -> dict:
    config, _ = _load_config(root, entrypoint=entrypoint, input_shapes=input_shapes, out_dir=out_dir,
                             overrides=overrides, example_batch=example_batch, model_config=model_config)
    return config


def _load_config(root, *, entrypoint=None, input_shapes=None, out_dir=None, overrides=None,
                 example_batch=None, progress=None, discovery_assistant=None,
                 use_cache: bool = True, discovered_report: dict | None = None, scanned_plan=None,
                 model_config: Path | None = None):
    if discovery_assistant is not None and discovery_assistant not in ASSIST_MODES:
        raise ModelError(f"discovery assistant must be one of {', '.join(ASSIST_MODES)}")
    path = Path(root) / 'openassembler.toml' if model_config is None else Path(model_config).expanduser().resolve()
    if model_config is not None and not path.is_file():
        raise ModelError(f'--model-config requires an existing TOML file: {path}')
    report = None
    is_tracker = _is_stage_tracker(progress)
    batch_fields = list(example_batch.fields) if example_batch is not None else []
    batch_args = list(example_batch.arguments) if example_batch is not None else []
    input_fields = batch_fields
    method_hint = (overrides or {}).get('forward_method')
    method = method_hint or 'forward'

    def discover(entry, shapes, *, dtypes=None, explicit_constructor=False):
        if method == 'forward' and not input_fields and discovered_report is not None and discovered_report.get('ready'):
            if is_tracker:
                m = discovered_report.get('model') or {}
                det = f"{m.get('entrypoint')}:{m.get('factory')}" if m.get('entrypoint') else 'ready'
                progress.done('discover', detail=det)
            return discovered_report
        from .discovery import discover_model
        t_disc = time.perf_counter()
        if is_tracker:
            progress.start('discover', 'Discovering model contract')
        elif progress:
            progress('Discovering the model entrypoint, input shapes and data types')
        if scanned_plan is not None:
            files = list(scanned_plan.files)
        else:
            files, _ = project.walk(Path(root).resolve(), (out_dir or Path(root) / 'output').resolve())
        try:
            if (method == 'forward' and scanned_plan is not None and scanned_plan.model_discovery
                    and entry is None and shapes is None):
                result = scanned_plan.model_discovery
            else:
                result = discover_model(root, files, entrypoint=entry, input_shapes=shapes,
                                        **({"input_fields": input_fields} if input_fields else {}),
                                        **({"forward_method": method} if method != 'forward' else {}))
        except ValueError as exc:
            if is_tracker:
                progress.fail('discover', detail=str(exc)[:120], ms=(time.perf_counter() - t_disc) * 1000)
            raise ModelError(str(exc)) from None
        problem = (result.get('scaffolding') or {}).get('constructor_error')
        if problem and not explicit_constructor:
            if is_tracker:
                progress.fail('discover', detail=problem[:120], ms=(time.perf_counter() - t_disc) * 1000)
            raise ModelError(problem)
        if result['ready']:
            if is_tracker:
                m = result.get('model') or {}
                det = f"{m.get('entrypoint')}:{m.get('factory')}" if m.get('entrypoint') else 'ready'
                progress.done('discover', detail=det, ms=(time.perf_counter() - t_disc) * 1000)
                if 'assist' in getattr(progress, '_by_id', {}):
                    progress.skip('assist', detail='deterministic discovery succeeded')
            return result
        if discovery_assistant in ASSIST_MODES:
            from .discovery_assistant import AssistError, assist
            if is_tracker:
                progress.done('discover', detail='needs assisted discovery', ms=(time.perf_counter() - t_disc) * 1000)
                t_asst = time.perf_counter()
                progress.start('assist', f'Assisted model discovery ({discovery_assistant})',
                               detail=f'provider={discovery_assistant}')
            try:
                result = assist(
                    Path(root).resolve(), files, result, entrypoint=entry,
                    input_shapes=shapes,
                    input_dtypes=example_batch.dtypes if example_batch is not None else dtypes,
                    assistant=discovery_assistant,
                    explicit_constructor=explicit_constructor,
                    progress=progress,
                    use_cache=use_cache,
                )
            except AssistError as exc:
                if is_tracker:
                    progress.fail('assist', detail=str(exc)[:120], ms=(time.perf_counter() - t_asst) * 1000)
                reason = result.get('error') or 'Model discovery was incomplete'
                label = {'local': 'Local ML', 'nemotron': 'Nemotron', 'ollama': 'Ollama', 'hybrid': 'Hybrid'}.get(
                    discovery_assistant, discovery_assistant)
                if str(exc) in reason:
                    raise ModelError(reason) from None
                raise ModelError(f'{reason}. {label} discovery: {exc}') from None
            if method_hint is not None and result.get('model', {}).get('forward_method', 'forward') != method_hint:
                raise ModelError(f'assisted discovery found evidence for a different method. '
                                 f'Supply exact inputs to compile {method_hint!r}.')
            if is_tracker:
                asst = result.get('assistance') or {}
                parts = [str(asst.get('provider', discovery_assistant))]
                if asst.get('rounds'):
                    parts.append(f"{asst['rounds']} round(s)")
                elif asst.get('attempts'):
                    parts.append(f"{len(asst['attempts'])} attempt(s)")
                if asst.get('cache_hit'):
                    parts.append('cached')
                elif asst.get('repairs'):
                    parts.append(f"{len(asst['repairs'])} repair(s)")
                progress.done('assist', detail=' · '.join(parts), ms=(time.perf_counter() - t_asst) * 1000)
            return result
        if is_tracker:
            progress.fail('discover', detail=(result.get('error') or 'incomplete')[:120],
                          ms=(time.perf_counter() - t_disc) * 1000)
        return result

    ov = {k: v for k, v in (overrides or {}).items() if v is not None}
    eff_ep = entrypoint if entrypoint is not None else ov.get('entrypoint')
    eff_shapes = input_shapes if input_shapes is not None else ov.get('input_shapes')
    if example_batch is not None:
        if eff_shapes is not None and eff_shapes != example_batch.shapes:
            raise ModelError('--input-shapes disagrees with the example batch')
        eff_shapes = example_batch.shapes
    inferred_keys: set[str] = set()
    check_pinned_fields = False
    if path.exists():
        try:
            config = tomllib.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ModelError(f'{path}: {exc}') from None
        raw_model = config.get('model')
        if not isinstance(raw_model, dict):
            raise ModelError('native model compilation requires [model] with entrypoint, factory and '
                             'input_shapes in openassembler.toml. The legacy Inductor application '
                             'frontend is disabled; no vendor GPU fallback is permitted.')
        explicit_model = dict(raw_model)
        if eff_ep and ':' in eff_ep and explicit_model.get('entrypoint') and eff_shapes is not None:
            old = explicit_model['entrypoint'], explicit_model.get('factory', 'create_model')
            if tuple(eff_ep.rsplit(':', 1)) != old:
                # Explicitly switching to a different module and a new batch
                # invalidates all model-specific settings from the parent.
                explicit_model = {k: explicit_model[k] for k in ('build_backend', 'host', 'gpu', 'budget')
                                  if k in explicit_model}
        method_hint = ov.get('forward_method', explicit_model.get('forward_method'))
        method = method_hint or 'forward'
        if 'input_fields' in explicit_model:
            input_fields = explicit_model['input_fields']
            if example_batch is not None and input_fields != batch_fields:
                raise ModelError('example batch input fields disagree with model.input_fields')
        input_args = explicit_model.get('input_args', batch_args)
        if example_batch is not None and input_args != batch_args:
            raise ModelError('example batch trailing arguments disagree with model.input_args')
        has_specialized_record = input_args or 'record_constants' in explicit_model
        complete_toml = bool(explicit_model.get('entrypoint')) and bool(
            explicit_model.get('input_shapes') or (has_specialized_record and example_batch is not None))
        if 'record_constants' in explicit_model and not complete_toml:
            raise ModelError('model.record_constants requires a pinned entrypoint and input_shapes')
        check_pinned_fields = bool(input_fields and complete_toml)
        if check_pinned_fields:
            explicit_model['input_fields'] = input_fields
            if input_args:
                explicit_model['input_args'] = input_args
        if not complete_toml:
            if input_args:
                raise ModelError('named trailing arguments require a pinned entrypoint and input_shapes')
            disc_ep = eff_ep
            if disc_ep is None and isinstance(explicit_model.get('entrypoint'), str):
                ep_s = explicit_model['entrypoint']
                fac_s = explicit_model.get('factory')
                disc_ep = f'{ep_s}:{fac_s}' if (isinstance(fac_s, str) and ':' not in ep_s) else ep_s
            disc_shapes = eff_shapes if eff_shapes is not None else explicit_model.get('input_shapes')
            report = discover(disc_ep, disc_shapes, dtypes=explicit_model.get('input_dtypes'), explicit_constructor=any(
                key in explicit_model for key in ('factory_args', 'factory_args_json', 'factory_kwargs',
                                                 'factory_kwargs_json', 'factory_config')))
            if report['ready'] and isinstance(report.get('model'), dict):
                discovered = dict(report['model'])
                if 'optimizer' in explicit_model and explicit_model['optimizer'] != discovered.get('optimizer'):
                    for ok in ('beta1', 'beta2', 'epsilon', 'momentum', 'dampening', 'nesterov', 'amsgrad'):
                        discovered.pop(ok, None)
                model = {**discovered, **explicit_model}
                inferred_keys = set(model) - set(explicit_model)
            elif not explicit_model.get('entrypoint') and report.get('error'):
                raise ModelError(report['error'])
            else:
                model = explicit_model
        else:
            model = explicit_model
            if is_tracker:
                progress.skip('discover', detail=path.name)
                if 'assist' in getattr(progress, '_by_id', {}):
                    progress.skip('assist', detail=path.name)
    else:
        if batch_args:
            raise ModelError('named trailing arguments require a pinned entrypoint and input_shapes')
        report = discover(eff_ep, eff_shapes)
        if not report['ready']:
            if (report.get('scaffolding') or {}).get('forward_interface'):
                raise ModelError(report['error'])
            choices = ', '.join(f'{x["entrypoint"]}:{x["factory"]}' for x in report['candidates'][:12])
            raise ModelError((report['error'] or 'no Python model entrypoint found')
                             + (f'. Candidates: {choices}' if choices else ''))
        model = dict(report['model'])
        inferred_keys = set(model)
    if 'optimizer' in ov and ov['optimizer'] != model.get('optimizer'):
        for ok in ('beta1', 'beta2', 'epsilon', 'momentum', 'dampening', 'nesterov', 'amsgrad'):
            if ok not in ov:
                model.pop(ok, None)
    if ov.get('mode', model.get('mode')) == 'inference':
        # A neighboring train script can supply a constructor without imposing
        # its objective on the selected forward. Retain explicit TOML and CLI values.
        training_keys = {'loss', 'ignore_index', 'label_smoothing', 'optimizer', 'optimizer_fusion',
                         'learning_rate', 'clip_grad_norm', 'lr_schedule', 'beta1', 'beta2', 'epsilon',
                         'weight_decay', 'momentum', 'dampening', 'nesterov', 'maximize', 'amsgrad'}
        if model.get('mode') == 'training':
            training_keys.update(('output_key', 'output_index'))
        for key in inferred_keys & training_keys:
            model.pop(key, None)
    for k, v in ov.items():
        if k not in ('entrypoint', 'input_shapes'):
            model[k] = v
    if eff_ep:
        entry, sep, factory = eff_ep.rpartition(':')
        if not sep:
            raise ModelError('--entrypoint must be FILE:FACTORY')
        if (entry, factory) != (model.get('entrypoint'), model.get('factory', 'create_model')):
            model['factory_args'], model['factory_kwargs'] = [], {}
            model.pop('factory_args_json', None)
            model.pop('factory_kwargs_json', None)
            model.pop('factory_config', None)
        model.update(entrypoint=entry, factory=factory)
    if eff_shapes is not None:
        model['input_shapes'] = eff_shapes
    if example_batch is not None:
        if model.get('input_dtypes') != example_batch.dtypes:
            model.pop('input_ranges', None)
        model['input_dtypes'] = example_batch.dtypes
    t_val = time.perf_counter()
    if is_tracker:
        progress.start('validate', 'Validating shapes & numerical policy')
    try:
        values = _validate_model_contract(root, model, example_batch=example_batch,
                                          progress=None if is_tracker else progress)
        if check_pinned_fields or values.get('record_constants') or values.get('input_args'):
            from .discovery import validate_record_fields
            files = list(scanned_plan.files) if scanned_plan is not None else None
            supplied = values.get('record_constants', {})
            integers = sorted(key for key, value in supplied.items() if type(value) is int)
            fields = sorted([*values['input_fields'], *(key for key in supplied if key not in integers)])
            try:
                validate_record_fields(root, values['entrypoint'], values['factory'], fields, files,
                                       forward_method=values.get('forward_method', 'forward'),
                                       input_args=values.get('input_args', ()), integer_fields=integers)
            except ValueError as exc:
                raise ModelError(str(exc)) from None
    except ModelError as exc:
        if is_tracker:
            progress.fail('validate', detail=str(exc)[:120], ms=(time.perf_counter() - t_val) * 1000)
        raise
    if is_tracker:
        progress.done('validate', detail=_format_contract_detail(values), ms=(time.perf_counter() - t_val) * 1000)
    return values, report


def _validate_model_contract(root, model: dict, *, example_batch=None, progress=None) -> dict:
    entry = model.get('entrypoint')
    if (not isinstance(entry, str) or not entry.endswith('.py') or Path(entry).is_absolute()
            or '..' in Path(entry).parts or not (Path(root) / entry).is_file()
            or not (Path(root) / entry).resolve().is_relative_to(Path(root).resolve())):
        raise ModelError('model.entrypoint must name a Python file inside the repository')
    factory = model.get('factory', 'create_model')
    if not isinstance(factory, str) or not factory.isidentifier():
        raise ModelError('model.factory must be a Python function or class name')
    from .discovery import _json_value
    try:
        args = json.loads(model['factory_args_json']) if 'factory_args_json' in model else model.get('factory_args', [])
        kwargs = json.loads(model['factory_kwargs_json']) if 'factory_kwargs_json' in model else model.get('factory_kwargs', {})
    except (ValueError, TypeError):
        raise ModelError('model constructor arguments must contain valid JSON') from None
    if (not isinstance(args, list) or not isinstance(kwargs, dict) or not _json_value(args)
            or not _json_value(kwargs) or any(not k.isidentifier() for k in kwargs)):
        raise ModelError('model.factory_args/factory_kwargs must be finite JSON constructor arguments')
    shapes = model.get('input_shapes')
    if (not isinstance(shapes, list) or not shapes or any(not isinstance(shape, list) or not shape
            or any(type(d) is not int or d <= 0 for d in shape) for shape in shapes)):
        raise ModelError('model.input_shapes must be a nonempty array of positive integer shapes')
    if any(math.prod(shape) > 2**28 for shape in shapes):
        raise ModelError('model input exceeds the bounded native model element limit')
    if progress:
        progress('Validating input shapes, data types and the numerical policy')
    dtypes=model.get('input_dtypes',['f32']*len(shapes))
    if not isinstance(dtypes,list) or len(dtypes)!=len(shapes) or any(t not in ('f32','i64','bool','c64') for t in dtypes):
        raise ModelError('model.input_dtypes must declare f32, i64, bool or c64 for each input')
    ranges=model.get('input_ranges',[[0,1] for _ in shapes])
    if not isinstance(ranges,list) or len(ranges)!=len(shapes):raise ModelError('input_ranges must match input count')
    for dtype,bounds in zip(dtypes,ranges):
        if dtype == 'i64' and (not isinstance(bounds, list) or len(bounds) != 2
                              or any(type(x) is not int for x in bounds) or not -(2**31) <= bounds[0] < bounds[1] <= 2**31):
            raise ModelError('i64 example ranges require integer [lower, upper) bounds within [-2^31, 2^31]')
    math_mode = model.get('math', 'fp32')
    if math_mode not in MODEL_MATH_MODES:
        raise ModelError(f"model.math must be one of {', '.join(MODEL_MATH_MODES)}")
    mode = model.get('mode', 'inference')
    if mode not in ('inference', 'training'):
        raise ModelError('model.mode must be inference or training')
    if 'c64' in dtypes and (mode != 'inference' or math_mode != 'fp32'):
        raise ModelError('c64 model inputs require FP32 inference')
    for shape, dtype in zip(shapes, dtypes):
        if dtype == 'c64' and math.prod(shape) > 2**27:
            raise ModelError('c64 input exceeds the bounded model storage limit')
    if model.get('loss','mse') not in ('mse','cross_entropy'):raise ModelError('loss must be mse or cross_entropy')
    if any(k in model for k in ('capturable','differentiable','foreach','fused','decoupled_weight_decay')):
        raise ModelError('unsupported optimizer option; use explicit SGD, Adam or AdamW policy')
    from .optimizer import optimizer_options
    try:
        policy=optimizer_options({'name':model.get('optimizer','sgd'),**{k:model[k] for k in ('beta1','beta2','epsilon','weight_decay','momentum','dampening','nesterov','maximize','amsgrad') if k in model}})
    except ValueError as exc:raise ModelError(str(exc)) from None
    kind, host = resolve_backend(model.get('build_backend', 'auto'), model.get('host'))
    values = dict(entrypoint=entry, factory=factory, input_shapes=shapes, input_dtypes=dtypes, input_ranges=ranges, loss=model.get('loss','mse'), optimizer_policy=policy,
                  factory_args=args, factory_kwargs=kwargs,
                  math=math_mode, mode=mode, seed=model.get('seed', 7), steps=model.get('steps', 3),
                  learning_rate=model.get('learning_rate', 0.01), rtol=model.get('rtol', 1e-4),
                  atol=model.get('atol', 1e-5), build_backend=kind, build_host=host,
                  gpu=model.get('gpu', 'A100-40GB'), budget=model.get('budget', 900))
    if 'forward_method' in model:
        method = model['forward_method']
        if not isinstance(method, str) or not method.isidentifier() or method.startswith('_'):
            raise ModelError('model.forward_method must name a public method')
        if method != 'forward':
            values['forward_method'] = method
    def valid_names(names):
        return (isinstance(names, list) and len(names) <= 64
                and all(isinstance(f, str) and f.isascii() and f.isidentifier() and f[0].isalpha()
                        and len(f) <= 64 for f in names) and names == sorted(set(names)))

    arguments = model.get('input_args', [])
    if not valid_names(arguments) or (arguments and not model.get('input_fields')):
        raise ModelError('model.input_args must be sorted unique names for trailing tensors after a record')
    if arguments:
        values['input_args'] = arguments
    if 'input_fields' in model:
        fields = model['input_fields']
        if not valid_names(fields) or len(fields) + len(arguments) != len(shapes):
            raise ModelError('model.input_fields must be sorted unique names for the runtime record fields')
        values['input_fields'] = fields
    if example_batch is not None and list(example_batch.fields) != values.get('input_fields', []):
        raise ModelError('example batch input fields disagree with the model')
    if example_batch is not None and list(example_batch.arguments) != values.get('input_args', []):
        raise ModelError('example batch trailing arguments disagree with the model')
    if 'input_sequences' in model:
        groups = model['input_sequences']
        if (not isinstance(groups, dict) or not groups or model.get('input_fields')
                or not valid_names(sorted(groups))
                or any(type(length) is not int or not 1 <= length <= 64 for length in groups.values())
                or sum(groups.values()) > len(shapes)):
            raise ModelError('model.input_sequences must map positional parameter names to fixed positive list lengths')
        values['input_sequences'] = dict(sorted(groups.items()))
    if 'record_constants' in model:
        from .record_inputs import validate_record_constants
        try:
            values['record_constants'] = validate_record_constants(model['record_constants'], values.get('input_fields'))
        except ValueError as exc:
            raise ModelError(str(exc)) from None
    if example_batch is not None and example_batch.target is not None and mode != 'training':
        raise ModelError('example batch targets require training mode')
    if type(model.get('storage_views', True)) is not bool:
        raise ModelError('model.storage_views must be true or false')
    values['storage_views'] = model.get('storage_views', True)
    if type(model.get('reuse_storage', False)) is not bool:
        raise ModelError('model.reuse_storage must be true or false')
    values['reuse_storage'] = model.get('reuse_storage', False)
    packing = model.get('tensor_packing','separate')
    if packing not in ('separate','dual') or packing=='dual' and math_mode!=FP16_MATH:
        raise ModelError('model.tensor_packing must be separate or dual; dual requires f16_rne_f32_accum')
    values['tensor_packing'] = packing
    execution = model.get('execution', 'direct')
    if execution not in ('direct', 'cuda_graph') or (execution == 'cuda_graph' and mode != 'training'):
        raise ModelError('model.execution must be direct or cuda_graph; cuda_graph requires training mode')
    if execution=='cuda_graph' and policy!={'name':'sgd'}:
        raise ModelError('nondefault optimizers require direct execution')
    if type(model.get('optimizer_fusion',False)) is not bool:raise ModelError('optimizer_fusion must be true or false')
    values['optimizer_fusion']=model.get('optimizer_fusion',False)
    if values['optimizer_fusion'] and policy.get('amsgrad',False):raise ModelError('AMSGrad requires split optimizer updates')
    values['execution'] = execution
    if 'clip_grad_norm' in model and model['clip_grad_norm'] is not None:
        clip = model['clip_grad_norm']
        if type(clip) not in (int, float) or not math.isfinite(clip) or float(clip) <= 0.0:
            raise ModelError('model.clip_grad_norm must be a finite positive number')
        if mode != 'training':
            raise ModelError('model.clip_grad_norm requires training mode')
        if execution != 'direct':
            raise ModelError('model.clip_grad_norm requires execution = "direct"')
        values['clip_grad_norm'] = float(clip)
    if 'lr_schedule' in model:
        schedule = model['lr_schedule']
        allowed = {'name', 'warmup_steps', 'total_steps', 'min_lr', 'gamma', 'step_size'}
        if (not isinstance(schedule, dict) or set(schedule) - allowed
                or schedule.get('name', 'constant') not in ('constant', 'linear', 'cosine', 'step')
                or any(type(schedule.get(k, 1)) is not int or schedule.get(k, 1) < 0
                       for k in ('warmup_steps', 'total_steps', 'step_size'))
                or any(type(schedule.get(k, 0.0)) not in (int, float) or schedule.get(k, 0.0) < 0
                       for k in ('min_lr', 'gamma'))):
            raise ModelError('model.lr_schedule must be {name = "constant"|"linear"|"cosine"|"step", '
                             'warmup_steps, total_steps, min_lr, gamma, step_size}')
        if model.get('execution', 'direct') == 'cuda_graph':
            raise ModelError('a learning-rate schedule needs execution = "direct"')
        values['lr_schedule'] = schedule
    if 'requirements' in model:
        if not isinstance(model['requirements'], list) or any(not isinstance(r, str) for r in model['requirements']):
            raise ModelError('model.requirements must be a list of pip requirement strings')
        values['requirements'] = model['requirements']
    if 'custom_ops' in model:
        from .registry import validate as validate_custom_ops
        try:
            values['custom_ops'] = validate_custom_ops(model['custom_ops'])
        except ValueError as exc:
            raise ModelError(str(exc)) from None
    if model.get('autograd_functions', 'error') not in ('error', 'differentiate'):
        raise ModelError('model.autograd_functions must be "error" or "differentiate"')
    if 'autograd_functions' in model:
        values['autograd_functions'] = model['autograd_functions']
    dropout_mode = model.get('dropout', 'error')
    if dropout_mode not in ('error', 'eval', 'rng'):
        raise ModelError('model.dropout must be "error", "eval", or "rng"')
    if dropout_mode == 'rng' and execution == 'cuda_graph':
        raise ModelError('model.dropout = "rng" requires execution = "direct"')
    values['dropout'] = dropout_mode
    allow_inplace = model.get('allow_inplace', False)
    if type(allow_inplace) is not bool:
        raise ModelError('model.allow_inplace must be true or false')
    values['allow_inplace'] = allow_inplace
    cpu_device_branches = model.get('cpu_device_branches', False)
    if type(cpu_device_branches) is not bool or (cpu_device_branches and mode != 'inference'):
        raise ModelError('model.cpu_device_branches is a Boolean option for inference capture')
    if cpu_device_branches:
        values['cpu_device_branches'] = True
    prepare_mode = model.get('prepare', 'strict')
    if prepare_mode not in ('strict', 'auto_cpu_fp32'):
        raise ModelError('model.prepare must be "strict" or "auto_cpu_fp32"')
    values['prepare'] = prepare_mode
    if 'ignore_index' in model and model['ignore_index'] is not None:
        ign = model['ignore_index']
        if type(ign) is not int:
            raise ModelError('model.ignore_index must be an integer')
        values['ignore_index'] = ign
    label_smoothing = model.get('label_smoothing', 0.0)
    if type(label_smoothing) not in (int, float) or not 0.0 <= float(label_smoothing) < 1.0:
        raise ModelError('model.label_smoothing must be in [0.0, 1.0)')
    values['label_smoothing'] = float(label_smoothing)
    if 'output_key' in model and model['output_key'] is not None:
        if not isinstance(model['output_key'], str) or not model['output_key']:
            raise ModelError('model.output_key must be a nonempty string')
        values['output_key'] = model['output_key']
    if 'output_index' in model and model['output_index'] is not None:
        if type(model['output_index']) is not int or model['output_index'] < 0:
            raise ModelError('model.output_index must be a nonnegative integer')
        values['output_index'] = model['output_index']
    if 'output_key' in values and 'output_index' in values:
        raise ModelError('specify at most one of model.output_key or model.output_index')
    if 'factory_config' in model and model['factory_config'] is not None:
        fc = model['factory_config']
        if (not isinstance(fc, dict) or set(fc) - {'module', 'class', 'kwargs', 'as_kwarg'}
                or not isinstance(fc.get('class'), str) or not fc['class'].isidentifier()):
            raise ModelError('model.factory_config must specify {class, kwargs, optional module, optional as_kwarg}')
        if 'module' in fc and (not isinstance(fc['module'], str) or not fc['module']):
            raise ModelError('model.factory_config.module must be a nonempty string')
        if 'as_kwarg' in fc and (not isinstance(fc['as_kwarg'], str) or not fc['as_kwarg'].isidentifier()):
            raise ModelError('model.factory_config.as_kwarg must be a Python identifier')
        fc_kwargs = fc.get('kwargs', {})
        if not isinstance(fc_kwargs, dict) or not _json_value(fc_kwargs) or any(not k.isidentifier() for k in fc_kwargs):
            raise ModelError('model.factory_config.kwargs must be finite JSON keyword arguments')
        values['factory_config'] = dict(fc)
    if type(model.get('sass_listings', True)) is not bool:
        raise ModelError('model.sass_listings must be true or false')
    values['sass_listings'] = model.get('sass_listings', True)
    if type(values['seed']) is not int or type(values['steps']) is not int or not 1 <= values['steps'] <= 1000:
        raise ModelError('model.seed must be an integer and steps must be in [1, 1000]')
    from .profiling import profile_iterations
    values['profile_iterations'] = model.get('profile_iterations', 1)
    try:
        profile_iterations(values['steps'], values['profile_iterations'])
    except ValueError as exc:
        raise ModelError(f'model.{exc}') from None
    for key in ('learning_rate', 'rtol', 'atol'):
        v = values[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ModelError(f'model.{key} must be finite and nonnegative')
    if not isinstance(values['gpu'], str) or not values['gpu']:
        raise ModelError('model.gpu must be a nonempty string')
    if type(values['budget']) not in (int, float) or not 30 <= values['budget'] <= 1800:
        raise ModelError('model.budget must be in [30, 1800] seconds')
    return values


def verification_failure(report: dict, config: dict, out_dir: Path | None = None) -> ModelError:
    """Explain which checks disagreed with the CPU PyTorch reference, and why that
    usually happens; the full list goes to compile-error.json."""
    checks = report.get('checks', [])
    failed = [c for c in checks if not c.get('passed', True)]
    first = {}
    for check in failed:
        iteration, _, name = check.get('name', '').partition('/')
        first.setdefault(name, (iteration, check))
    earliest = min((int(i) for i, _ in first.values() if i.isdigit()), default=0)
    early = {name.split('/')[0] for name, (i, _) in first.items() if i == str(earliest)}
    bf16 = config.get('math') == BF16_MATH
    reference = 'CPU BF16-operand graph' if bf16 else 'CPU PyTorch reference'
    hints = []
    wrong_ops = sorted(name.split('/', 1)[1] for name in first if name.startswith('custom_op/'))
    if wrong_ops:
        hints.append(f"custom_op kernel {', '.join(wrong_ops)} differs from its own PyTorch reference on the same "
                     "inputs: fix the kernel (or the args/grid/block it is launched with) or the reference")
    if bf16 and early & {'output', 'loss', 'gradient', 'input_gradient'}:
        hints.append('compare the first differing matrix operation using the same FP32 inputs. Small upstream '
                     'FP32 differences can round to different BF16 values and grow in later operations')
    elif 'output' in early or 'loss' in early:
        hints.append('the forward pass already differs: compare the operations near the first failing output '
                     '(a custom_op kernel that does not match its reference, or an operation whose numerics '
                     'differ, e.g. tanh-approximate vs exact GELU); if max_abs is tiny, loosen rtol/atol')
    elif early & {'gradient', 'input_gradient'}:
        hints.append('outputs match but gradients differ: a custom autograd.Function or backward kernel whose '
                     'backward is not the derivative of its forward, or a reduction long enough that FP32 '
                     'summation order matters (loosen rtol/atol)')
    elif early & {'parameter', 'optimizer'}:
        hints.append('outputs and gradients match but optimizer updates differ: Adam/AdamW divides by sqrt(v), '
                     'so a parameter whose true gradient is ~0 (e.g. the key part of a qkv bias) turns rounding '
                     'noise into large steps; drop that bias, or loosen atol')
    hints.append(f"each check compares the A100 result with the {reference} within rtol={config.get('rtol')}, "
                 f"atol={config.get('atol')} (set rtol/atol in [model])")
    order = {'custom_op': 0, 'output': 1, 'loss': 2, 'input_gradient': 3, 'gradient': 4}
    rows = sorted(first.items(), key=lambda item: (int(item[1][0]) if item[1][0].isdigit() else 0,
                                                   order.get(item[0].split('/')[0], 5), item[0]))
    lines = [f"native model verification failed: {len(failed)} of {len(checks)} checks disagree with the "
             f"{reference} ({len(first)} distinct tensors)"]
    for name, (iteration, check) in rows[:12]:
        detail = (f"shape {check.get('actual_shape')} vs {check.get('expected_shape')}" if 'actual_shape' in check
                  else f"{check.get('mismatches')} of {check.get('elements')} elements, max |diff| {check.get('max_abs', 0):.3g}")
        lines.append(f"  step {iteration}: {name}: {detail}")
    if len(rows) > 12:
        lines.append(f"  ... and {len(rows) - 12} more")
    lines += [f"hint: {hint}" for hint in hints]
    error = ModelError("\n".join(lines))
    error.details = {'failed_checks': failed[:500], 'failed_count': len(failed), 'total_checks': len(checks),
                     'first_failure_by_tensor': {name: check for name, (_, check) in first.items()},
                     'hints': hints, 'rtol': config.get('rtol'), 'atol': config.get('atol')}
    return error


def _stream_subprocess(command: list[str], *, env: dict[str, str], timeout: float,
                       tracker, action: str, budget: float) -> tuple[int, str]:
    """Run a local or Modal worker via Popen, streaming stage lines into tracker."""
    proc = subprocess.Popen(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    deadline = time.monotonic() + timeout
    timed_out = threading.Event()

    def _expire() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout, _expire)
    timer.daemon = True
    timer.start()
    diag_chunks: list[str] = []
    diag_len = 0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if timed_out.is_set() or time.monotonic() > deadline:
                _expire()
                break
            consumed = tracker.handle_worker_line(line)
            if not consumed:
                stripped = line.strip()
                if stripped:
                    diag_chunks.append(line)
                    diag_len += len(line)
                    while diag_len > 16384 and len(diag_chunks) > 1:
                        diag_len -= len(diag_chunks.pop(0))
                    if getattr(tracker, 'mode', None) == 'rich':
                        sid = _running_stage_id(tracker)
                        if sid is not None:
                            tracker.detail(sid, stripped)
        remaining = max(0.0, deadline - time.monotonic())
        try:
            rc = proc.wait(timeout=remaining if not timed_out.is_set() else 1.0)
        except subprocess.TimeoutExpired:
            _expire()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
            sid = _running_stage_id(tracker)
            if sid is not None:
                tracker.fail(sid, detail=f'timed out after {budget:g}s budget')
            raise ModelError(f'native model {action} exceeded its {budget:g}s budget') from None
    except BaseException:
        timer.cancel()
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=1.0)
        except (OSError, subprocess.SubprocessError):
            pass
        raise
    finally:
        timer.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
    if timed_out.is_set():
        sid = _running_stage_id(tracker)
        if sid is not None:
            tracker.fail(sid, detail=f'timed out after {budget:g}s budget')
        raise ModelError(f'native model {action} exceeded its {budget:g}s budget')
    return rc, ''.join(diag_chunks)


def _request(request: dict, config: dict, *, tracker=None) -> dict:
    kind, host = resolve_backend(config['build_backend'], config.get('build_host'))
    if kind == 'auto':
        import platform
        kind = 'local' if platform.system() == 'Linux' else 'modal'
    live = bool(request.get('progress', False))
    active_tracker = tracker if tracker is not None else _get_active_tracker()
    if live:
        if active_tracker is not None:
            w_detail = host if kind == 'ssh' else (config.get('gpu') if kind == 'modal' else 'local')
            active_tracker.start('worker', f'Starting {kind} model build worker', detail=w_detail)
        else:
            compile_stage(f'Starting the {kind} model build worker')
    with tempfile.TemporaryDirectory(prefix='oa-model-request-') as d:
        req, res = Path(d) / 'request.json', Path(d) / 'result.json'
        req.write_text(json.dumps(request, allow_nan=False))
        budget = config['budget']
        if kind == 'ssh':
            # Replay re-derives frozen tensor recipe/source contracts. Ship the
            # same checked compiler data on both actions, without running codegen.
            if live and active_tracker is not None:
                def _on_ssh_line(line: str) -> None:
                    if not active_tracker.handle_worker_line(line):
                        stripped = line.strip()
                        if stripped and getattr(active_tracker, 'mode', None) == 'rich':
                            sid = _running_stage_id(active_tracker)
                            if sid is not None:
                                active_tracker.detail(sid, stripped)
                ssh_request(host, req, res, pack(runtime_files(native=True)),
                            'openassembler.modelfront.worker', budget, live=True, on_line=_on_ssh_line)
                if _running_stage_id(active_tracker) == 'worker':
                    active_tracker.done('worker')
            else:
                ssh_request(host, req, res, pack(runtime_files(native=True)),
                            'openassembler.modelfront.worker', budget, **({'live': True} if live else {}))
        else:
            if kind == 'modal':
                from openassembler.runner import modal_ready
                if why := modal_ready():
                    raise ModelError(why)
                command = ['modal', 'run', str(Path(__file__).with_name('modal_app.py')),
                           '--request', str(req), '--result', str(res), '--budget', str(budget),
                           '--gpu', config['gpu']]
            elif kind == 'local':
                command = [sys.executable, '-m', 'openassembler.modelfront.worker',
                           '--request', str(req), '--result', str(res)]
            else:
                raise ModelError(f'unsupported model transport {kind}')
            if request['action'] == 'preflight':
                from .discovery_harness import preflight_environment
                env = preflight_environment()
            else:
                env = dict(os.environ)
                env.pop('NVIDIA_API_KEY', None)
                env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get('PYTHONPATH', '')
            if kind == 'modal' and request.get('source_root'):
                from .requirements import model_requirements
                extra = model_requirements(Path(request['source_root']), config['entrypoint'],
                                           config.get('requirements', []))
                if extra:
                    if active_tracker is not None and getattr(active_tracker, 'mode', None) == 'rich':
                        active_tracker.detail('worker', f"pip: {', '.join(extra)}")
                    else:
                        print(f"model worker packages: {', '.join(extra)}")
                    env['OA_MODEL_PIP'] = '\n'.join(extra)
            if live and active_tracker is not None:
                rc, diag_text = _stream_subprocess(
                    command, env=env, timeout=budget + 300,
                    tracker=active_tracker, action=request['action'], budget=budget,
                )
                if rc == 0 and _running_stage_id(active_tracker) == 'worker':
                    active_tracker.done('worker')
                if rc and not res.is_file():
                    tail = diag_text.strip()[-2000:]
                    sid = _running_stage_id(active_tracker)
                    if sid is not None:
                        brief = tail.splitlines()[-1] if tail else f'exit {rc}'
                        active_tracker.fail(sid, detail=brief[:120])
                    if tail:
                        raise ModelError(f'native model worker failed (exit {rc}):\n{tail}')
                    raise ModelError(f'native model worker failed (exit {rc})')
            else:
                try:
                    done = subprocess.run(command, env=env, text=True, stdout=None if live else subprocess.PIPE,
                                          stderr=None if live else subprocess.STDOUT, timeout=budget + 300)
                except subprocess.TimeoutExpired:
                    raise ModelError(f'native model {request["action"]} exceeded its {budget:g}s budget') from None
                if not live and request['action'] != 'preflight':
                    print(done.stdout, end='')
                if done.returncode and not res.is_file():
                    raise ModelError(f'native model worker failed (exit {done.returncode})')
        if not res.is_file():
            raise ModelError('native model worker returned no result')
        result = json.loads(res.read_text())
        if 'error' in result:
            raise ModelError(result['error'])
        if kind == 'modal' and 'artifact_transfer' in result:
            artifact_path = res.with_name('artifacts.zip')
            if not artifact_path.is_file() or artifact_path.stat().st_size != result['artifact_transfer']['bytes']:
                raise ModelError('the Modal worker returned an incomplete native artifact archive')
            result['artifact_bytes'] = artifact_path.read_bytes()
        return result


def _example_request(paths):
    archives = read_archives(paths)
    if not archives:
        return None, {}
    first = load_batches(archives)[0]
    return first, {'example_batches': [base64.b64encode(blob).decode() for blob in archives]}


def _planned_model_stages(*, assist_mode: str | None, dry_run: bool) -> list[tuple[str, str]]:
    stages: list[tuple[str, str]] = [
        ('scan', 'Scanning repository'),
        ('config', 'Reading model configuration & batches'),
        ('discover', 'Discovering model contract'),
    ]
    if assist_mode:
        stages.append(('assist', f'Assisted model discovery ({assist_mode})'))
    stages.append(('validate', 'Validating shapes & numerical policy'))
    if not dry_run:
        stages.extend([
            ('bundle_src', 'Collecting & packing repository sources'),
            ('worker', 'Starting model build worker'),
            ('unpack', 'Unpacking repository sources on build worker'),
            ('factory', 'Constructing model on CPU'),
            ('inputs', 'Identifying & preparing typed input tensors'),
            ('capture', 'Capturing FX graph & deriving gradients'),
            ('plan', 'Planning graph storage & kernel schedule'),
            ('codegen', 'Assembling native SM80 A100 kernels'),
            ('repo_kernels', 'Compiling repository CUDA, PTX & Python kernels'),
            ('verify', 'Verifying A100 execution vs CPU reference'),
            ('package', 'Packaging model bundle & build report'),
            ('publish', 'Validating & publishing compiled bundle'),
        ])
    return stages


def compile_model_repository(root: Path, out_dir: Path, *, backend: str | None = None,
                             host: str | None = None, gpu: str | None = None,
                             budget: float | None = None, verify: bool = False,
                             dry_run: bool = False, no_sass: bool = False,
                             entrypoint: str | None = None, input_shapes: list | None = None,
                             overrides: dict | None = None, example_batches=None,
                             discovery_assistant=None, progress_mode: str = 'auto',
                             tracker=None, scanned_plan=None, model_only: bool = False,
                             model_config: Path | None = None, **unused) -> int:
    root, out_dir = Path(root).resolve(), Path(out_dir).resolve()
    if unused:
        raise ModelError(f'unsupported model compilation options: {sorted(unused)}')
    if discovery_assistant is not None and discovery_assistant not in ASSIST_MODES:
        raise ModelError(f"discovery assistant must be one of {', '.join(ASSIST_MODES)}")
    if progress_mode not in PROGRESS_MODES:
        raise ModelError(f"progress mode must be one of {', '.join(PROGRESS_MODES)}")
    source_inside_output = root.is_relative_to(out_dir)
    # Dry runs stay read-only and never contact remote/LLM APIs.
    if source_inside_output or (dry_run and discovery_assistant in ('nemotron', 'ollama')):
        eff_assist = None
    elif dry_run and discovery_assistant == 'hybrid':
        eff_assist = 'local'
    else:
        eff_assist = discovery_assistant

    planned = _planned_model_stages(assist_mode=eff_assist, dry_run=dry_run)
    owns_tracker = tracker is None
    if owns_tracker:
        backend_tag = host or (backend if backend and backend != 'auto' else None)
        if gpu:
            backend_tag = f'{backend_tag} · {gpu}' if backend_tag else gpu
        active_tracker = StageTracker(
            title='Model Compile (dry-run)' if dry_run else 'Model Compile',
            target=root.name or str(root),
            backend=backend_tag,
            mode=progress_mode,
            planned_stages=planned,
        )
    else:
        active_tracker = tracker
        active_tracker.title = 'Model Compile (dry-run)' if dry_run else 'Model Compile'
        for sid, label in planned:
            active_tracker.register(sid, label)

    succeeded = False
    finish_summary: str | None = None
    with ExitStack() as stack:
        if owns_tracker:
            stack.enter_context(active_tracker)
        stack.enter_context(_use_tracker(active_tracker))
        try:
            if owns_tracker:
                active_tracker.start('scan', 'Scanning repository')
                active_tracker.done('scan', detail=root.name or str(root))

            t_cfg = time.perf_counter()
            active_tracker.start('config', 'Reading model configuration & batches')
            paths = tuple(Path(path) for path in (example_batches or ()))
            try:
                example, example_request = _example_request(paths)
            except (ValueError, OSError) as exc:
                active_tracker.fail('config', detail=str(exc)[:120], ms=(time.perf_counter() - t_cfg) * 1000)
                raise
            contract = Path(model_config).expanduser().resolve() if model_config is not None else None
            cfg_detail = (contract.name if contract else
                          'openassembler.toml' if (root / 'openassembler.toml').is_file() else 'auto-discovery')
            if paths:
                cfg_detail += f' · {len(paths)} batch(es)'
            if dry_run and discovery_assistant == 'nemotron':
                cfg_detail += ' · local dry-run'
            elif dry_run and discovery_assistant == 'hybrid':
                cfg_detail += ' · offline dry-run'
            active_tracker.done('config', detail=cfg_detail, ms=(time.perf_counter() - t_cfg) * 1000)

            config, inferred_report = _load_config(
                root,
                entrypoint=entrypoint,
                input_shapes=input_shapes,
                out_dir=out_dir,
                overrides=overrides,
                example_batch=example,
                progress=active_tracker,
                discovery_assistant=eff_assist,
                use_cache=not dry_run,
                scanned_plan=scanned_plan,
                model_config=contract,
            )
            if source_inside_output:
                active_tracker.fail('validate', detail='source inside output directory')
                raise ModelError('model source must be outside the output directory')
            inferred = contract is None and not (root / 'openassembler.toml').is_file()
            if no_sass:
                config['sass_listings'] = False
            if backend and backend != 'auto':
                config['build_backend'], config['build_host'] = resolve_backend(backend, host)
            elif host:
                config['build_backend'], config['build_host'] = resolve_backend('ssh', host)
            if gpu is not None:
                config['gpu'] = gpu
            if budget is not None:
                if type(budget) not in (int, float) or not math.isfinite(budget) or not 30 <= budget <= 1800:
                    raise ModelError('native model budget must be in [30,1800] seconds')
                config['budget'] = budget

            transport_label = (f"ssh:{config['build_host']}" if config['build_backend'] == 'ssh'
                               else config['build_backend'])
            active_tracker.backend = (f"{transport_label} · {config['gpu']}"
                                      if config['build_backend'] == 'modal' else transport_label)

            if model_only:
                print('model-only scope excludes standalone repository kernels', flush=True)
            if dry_run:
                succeeded = True
                finish_summary = 'Dry-run plan ready'
                active_tracker.finish(success=True, summary=finish_summary)
                print(f'native model: {root / config["entrypoint"]}:{config["factory"]}, '
                      f'{config["mode"]}, {config["math"]}, transport={config["build_backend"]}; OA GPU code only',
                      flush=True)
                if inferred:
                    kind_label = 'training model' if config['mode'] == 'training' else 'forward model'
                    print(f'auto-discovered {kind_label} with input shapes={config["input_shapes"]} '
                          f'and data types={config["input_dtypes"]}', flush=True)
                print(f'dry run: would capture on CPU, emit OA cubins and publish {out_dir}; nothing was run')
                return 0

            from openassembler.torchfront.frontend import project_files, source_digest
            t_src = time.perf_counter()
            active_tracker.start('bundle_src', 'Collecting & packing repository sources')
            files = project_files(root, out_dir, exclude=(*paths, contract) if contract else paths)
            digest = source_digest(files)
            packed_source = base64.b64encode(pack(files)).decode()
            active_tracker.done('bundle_src', detail=f'{len(files)} file(s)',
                                ms=(time.perf_counter() - t_src) * 1000)

            offered_weights = {}
            weight_snapshot = None
            if (out_dir / 'model-artifacts.json').is_file():
                weight_snapshot = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='oa-model-weights-')))
                offered_weights = snapshot_weights(out_dir, weight_snapshot, digest)
            result = _request({'action': 'compile', 'config': config, 'verify': verify, 'progress': True,
                               'model_only': model_only, 'source_root': str(root),
                               'source_digest': digest,
                               'source': packed_source, **example_request,
                               **({'available_weights': offered_weights} if offered_weights else {})}, config)
            if result.get('report', {}).get('passed') is False:
                if getattr(active_tracker, '_by_id', {}).get('verify') and active_tracker._by_id['verify'].state != 'failed':
                    active_tracker.fail('verify', detail='CPU reference mismatch')
                raise verification_failure(result['report'], config, out_dir)

            t_pub = time.perf_counter()
            active_tracker.start('publish', 'Validating & publishing compiled bundle')
            artifacts = result.get('artifact_bytes')
            if artifacts is None:
                artifacts = base64.b64decode(result['artifacts'], validate=True)
            # Validate in isolation before publishing. The model artifact tree owns its
            # output directory; unrelated native builds and user files are never retired.
            with tempfile.TemporaryDirectory(prefix='oa-model-publish-') as d:
                staging = Path(d)
                unpack_artifacts(artifacts, staging)
                reused = result.get('reused_weights', {})
                restore_reused_weights(staging, weight_snapshot, offered_weights, reused)
                if not (staging / 'plan.json').is_file() or not (staging / 'native-ledger.json').is_file():
                    active_tracker.fail('publish', detail='incomplete bundle')
                    raise ModelError('worker did not produce a complete native model bundle')
                from .runtime import validate_bundle
                validate_bundle(staging)
                metadata_path = staging / 'model.json'
                if not metadata_path.is_file():
                    active_tracker.fail('publish', detail='missing model.json')
                    raise ModelError('worker model metadata is missing')
                metadata = json.loads(metadata_path.read_text())
                if (metadata.get('schema') != 1 or metadata.get('backend') != 'openassembler'
                        or metadata.get('source_root') != str(root) or metadata.get('config') != config
                        or metadata.get('source_digest') != digest or metadata.get('model_only', False) is not model_only):
                    active_tracker.fail('publish', detail='metadata mismatch')
                    raise ModelError('worker model metadata differs from its source/configuration request')
                if inferred or (inferred_report or {}).get('assistance'):
                    from .discovery import config_text
                    (staging / 'inferred-openassembler.toml').write_text(config_text(config))
                    (staging / 'model-discovery.json').write_text(json.dumps(inferred_report, indent=2) + '\n')
                # Bind storage bytes and configuration in addition to executable text.
                manifest = {}
                for p in staging.rglob('*'):
                    if p.is_file() and not p.is_symlink():
                        with p.open('rb') as stream:
                            manifest[p.relative_to(staging).as_posix()] = hashlib.file_digest(stream, 'sha256').hexdigest()
                if any(manifest.get(name) != digest for name, digest in reused.items()):
                    raise ModelError('reused weights differ from the verified local inventory')
                (staging / 'model-artifacts.json').write_text(json.dumps({'schema': 1, 'files': manifest}, indent=2) + '\n')
                with project.output_lock(out_dir):
                    for path in staging.rglob('*'):
                        if path.is_file():
                            project.write_atomic(project.artifact_path(out_dir, path.relative_to(staging).as_posix()),
                                                 path.read_bytes())
            active_tracker.done('publish', detail=f'{len(manifest)} artifact(s)',
                                ms=(time.perf_counter() - t_pub) * 1000)

            passed = bool(result.get('report', {}).get('passed', True))
            succeeded = passed
            finish_summary = 'Model compiled' if passed else 'Model compilation failed'
            active_tracker.finish(success=passed, summary=finish_summary)

            print(f'native model: {root / config["entrypoint"]}:{config["factory"]}, '
                  f'{config["mode"]}, {config["math"]}, transport={config["build_backend"]}; OA GPU code only',
                  flush=True)
            if inferred:
                kind_label = 'training model' if config['mode'] == 'training' else 'forward model'
                print(f'auto-discovered {kind_label} with input shapes={config["input_shapes"]} '
                      f'and data types={config["input_dtypes"]}', flush=True)
            _print_report(result.get('report', {}), out_dir / 'model-build-report.json')
            return 0 if passed else 1
        except KeyboardInterrupt:
            finish_summary = 'Interrupted'
            raise
        finally:
            if not getattr(active_tracker, '_finished', False):
                active_tracker.finish(success=succeeded, summary=finish_summary or ('Complete' if succeeded else 'Failed'))


def resolve_model_output(source: Path, explicit: str | Path | None = None) -> Path | None:
    source = Path(source).resolve()
    candidate = Path(explicit).resolve() if explicit else source
    if (candidate / 'model.json').is_file():
        metadata = json.loads((candidate / 'model.json').read_text())
        if explicit and source != candidate and metadata.get('source_root') not in (None, str(source)):
            raise ModelError('native model output belongs to another source repository')
        return candidate
    candidate = Path(explicit).resolve() if explicit else source / 'output'
    if (candidate / 'model.json').is_file():
        metadata = json.loads((candidate / 'model.json').read_text())
        if source.is_dir() and metadata.get('source_root') not in (None, str(source)):
            raise ModelError('native model output belongs to another source repository')
        return candidate
    return None


def deployment_files(out_dir: Path, *, verification: bool = False) -> dict[str, bytes]:
    """Select only the saved plan, weights and owned native executable modules.

    Compiler diagnostics, reference cubins, caches and unrelated files never
    cross the execution transport. CPU source is included only for verification.
    """
    from .runtime import validate_bundle
    out_dir = Path(out_dir).resolve()
    plan, ledger, _ = validate_bundle(out_dir)
    names = {'plan.json', 'native-ledger.json', 'weights.json', ledger['cubin']}
    if (out_dir / 'model.json').is_file():
        names.add('model.json')
    names.update(record['module'] for record in ledger.get('tensor_kernels', {}).values())
    names.update(record['module'] for record in ledger.get('custom_kernels', {}).values())
    weights = json.loads((out_dir / 'weights.json').read_text())
    if set(weights) != {p['name'] for p in plan['parameters']}:
        raise ModelError('model weight inventory differs from the saved plan')
    names.update(item['path'] for item in weights.values())
    if verification:
        names.add('model-source.zip')
    result = {name: project.artifact_path(out_dir, name).read_bytes() for name in sorted(names)}
    result['model-artifacts.json'] = json.dumps({'schema': 1, 'files': {
        name: hashlib.sha256(data).hexdigest() for name, data in result.items()
    }}, indent=2).encode()
    return result


def export_model(out_dir: Path, destination: Path, *, verification: bool = False) -> Path:
    """Export a portable OA-only deployment ZIP without reference/toolkit data."""
    destination = Path(destination)
    project.write_atomic(destination, pack_artifacts(deployment_files(out_dir, verification=verification)))
    return destination


def run_model_repository(out_dir: Path, *, backend: str = 'auto', host: str | None = None,
                         gpu: str | None = None, budget: float | None = None,
                         verify: bool = False, dry_run: bool = False, example_batches=None) -> int:
    out_dir = Path(out_dir).resolve()
    metadata = json.loads((out_dir / 'model.json').read_text())
    if metadata.get('backend') != 'openassembler' or metadata.get('schema') != 1:
        raise ModelError('model bundle is not an OA native model')
    index_path = out_dir / 'model-artifacts.json'
    if not index_path.is_file():
        raise ModelError('native model artifact inventory is missing; recompile this model')
    index = json.loads(index_path.read_text())
    if index.get('schema') != 1 or not isinstance(index.get('files'), dict):
        raise ModelError('invalid native model artifact inventory')
    for relative, digest in index['files'].items():
        path = project.artifact_path(out_dir, relative)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ModelError(f'native model artifact changed or is missing: {relative}')
    from .runtime import validate_bundle
    validate_bundle(out_dir)
    config = dict(metadata['config'])
    example, example_request = _example_request(example_batches or ())
    if example is not None and list(example.fields) != config.get('input_fields', []):
        raise ModelError('example batch input fields disagree with the saved model')
    if example is not None and list(example.arguments) != config.get('input_args', []):
        raise ModelError('example batch trailing arguments disagree with the saved model')
    if example is not None and (example.shapes != config['input_shapes']
                                or example.dtypes != config['input_dtypes']):
        raise ModelError('example batch input shapes or dtypes disagree with the saved model')
    if backend != 'auto' or host:
        config['build_backend'], config['build_host'] = resolve_backend(backend, host)
    if gpu is not None:
        config['gpu'] = gpu
    if budget is not None:
        if type(budget) not in (int, float) or not math.isfinite(budget) or not 30 <= budget <= 1800:
            raise ModelError('native model budget must be in [30,1800] seconds')
        config['budget'] = budget
    print(f'native model replay: {out_dir}; transport={config["build_backend"]}; OA GPU code only')
    if dry_run:
        print('dry run: would load saved OA cubins and launch the native plan; no compilation or GPU work')
        return 0
    files = deployment_files(out_dir, verification=verify)
    result = _request({'action': 'run', 'config': config, 'verify': verify,
                       'artifacts': base64.b64encode(pack_artifacts(files)).decode(), **example_request}, config)
    report = result['report']
    project.write_atomic(out_dir / 'model-run.json', json.dumps(report, indent=2, allow_nan=False) + '\n')
    _print_report(report, out_dir / 'model-run.json')
    return 0 if report.get('passed') else 1
