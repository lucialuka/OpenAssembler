"""Repository entrypoints and transport for the OA native model compiler.

Capture and reference evaluation run on the CPU. GPU computation is performed
only by the cubins admitted by modelfront.runtime, on every transport.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

from openassembler import project
from openassembler.transport import backend as resolve_backend, runtime_files, ssh_request
from openassembler.torchfront.archive import pack, unpack
from .example_batches import ExampleBatch, load_batches, read_archives
from .precision import BF16_MATH, FP16_MATH, MODEL_MATH_MODES


class ModelError(ValueError):
    pass


def compile_stage(message):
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
                example_batch: ExampleBatch | None = None) -> dict:
    config, _ = _load_config(root, entrypoint=entrypoint, input_shapes=input_shapes, out_dir=out_dir,
                             overrides=overrides, example_batch=example_batch)
    return config


def _load_config(root, *, entrypoint=None, input_shapes=None, out_dir=None, overrides=None,
                 example_batch=None, progress=None, discovery_assistant=None):
    path = Path(root) / 'openassembler.toml'
    report = None

    def discover(entry, shapes, *, dtypes=None, explicit_constructor=False):
        from .discovery import discover_model
        if progress:
            progress('Discovering the model entrypoint, input shapes and data types')
        files, _ = project.walk(Path(root).resolve(), (out_dir or Path(root) / 'output').resolve())
        try:
            result = discover_model(root, files, entrypoint=entry, input_shapes=shapes)
        except ValueError as exc:
            raise ModelError(str(exc)) from None
        if discovery_assistant and not result['ready']:
            from .discovery_assistant import AssistError, assist
            try:
                result = assist(Path(root).resolve(), files, result, entrypoint=entry,
                                input_shapes=shapes, input_dtypes=example_batch.dtypes if example_batch is not None else dtypes,
                                assistant=discovery_assistant, explicit_constructor=explicit_constructor, progress=progress)
            except AssistError as exc:
                reason = result.get('error') or 'Model discovery was incomplete'
                provider = 'Ollama' if discovery_assistant == 'ollama' else 'Nemotron'
                raise ModelError(f'{reason}. {provider} discovery: {exc}') from None
        return result

    ov = {k: v for k, v in (overrides or {}).items() if v is not None}
    eff_ep = entrypoint if entrypoint is not None else ov.get('entrypoint')
    eff_shapes = input_shapes if input_shapes is not None else ov.get('input_shapes')
    if example_batch is not None:
        if eff_shapes is not None and eff_shapes != example_batch.shapes:
            raise ModelError('--input-shapes disagrees with the example batch')
        eff_shapes = example_batch.shapes
    inferred_keys: set[str] = set()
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
        complete_toml = bool(explicit_model.get('entrypoint')) and bool(explicit_model.get('input_shapes'))
        if not complete_toml:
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
            else:
                model = explicit_model
        else:
            model = explicit_model
    else:
        report = discover(eff_ep, eff_shapes)
        if not report['ready']:
            choices = ', '.join(f'{x["entrypoint"]}:{x["factory"]}' for x in report['candidates'][:12])
            raise ModelError((report['error'] or 'no Python model entrypoint found')
                             + (f'. Candidates: {choices}' if choices else ''))
        model = dict(report['model'])
        inferred_keys = set(model)
    if 'optimizer' in ov and ov['optimizer'] != model.get('optimizer'):
        for ok in ('beta1', 'beta2', 'epsilon', 'momentum', 'dampening', 'nesterov', 'amsgrad'):
            if ok not in ov:
                model.pop(ok, None)
    if ov.get('mode') == 'inference' and 'clip_grad_norm' not in ov and 'clip_grad_norm' in inferred_keys:
        model.pop('clip_grad_norm', None)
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
    if not isinstance(dtypes,list) or len(dtypes)!=len(shapes) or any(t not in ('f32','i64','bool') for t in dtypes):
        raise ModelError('model.input_dtypes must declare f32, i64 or bool for each input')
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
    return values, report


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


def _request(request: dict, config: dict) -> dict:
    kind, host = resolve_backend(config['build_backend'], config.get('build_host'))
    if kind == 'auto':
        import platform
        kind = 'local' if platform.system() == 'Linux' else 'modal'
    live = request.get('progress', False)
    if live:
        compile_stage(f'Starting the {kind} model build worker')
    with tempfile.TemporaryDirectory(prefix='oa-model-request-') as d:
        req, res = Path(d) / 'request.json', Path(d) / 'result.json'
        req.write_text(json.dumps(request, allow_nan=False))
        budget = config['budget']
        if kind == 'ssh':
            # Replay re-derives frozen tensor recipe/source contracts. Ship the
            # same checked compiler data on both actions, without running codegen.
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
            env = dict(os.environ)
            env.pop('NVIDIA_API_KEY', None)
            env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get('PYTHONPATH', '')
            if request['action'] == 'preflight':
                env['PYTHONDONTWRITEBYTECODE'] = '1'
            if kind == 'modal' and request.get('source_root'):
                from .requirements import model_requirements
                extra = model_requirements(Path(request['source_root']), config['entrypoint'],
                                           config.get('requirements', []))
                if extra:
                    print(f"model worker packages: {', '.join(extra)}")
                    env['OA_MODEL_PIP'] = '\n'.join(extra)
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
        return result


def _example_request(paths):
    archives = read_archives(paths)
    if not archives:
        return None, {}
    first = load_batches(archives)[0]
    return first, {'example_batches': [base64.b64encode(blob).decode() for blob in archives]}


def compile_model_repository(root: Path, out_dir: Path, *, backend: str | None = None,
                             host: str | None = None, gpu: str | None = None,
                             budget: float | None = None, verify: bool = False,
                             dry_run: bool = False, no_sass: bool = False,
                             entrypoint: str | None = None, input_shapes: list | None = None,
                             overrides: dict | None = None, example_batches=None,
                             discovery_assistant=None, **unused) -> int:
    root, out_dir = Path(root).resolve(), Path(out_dir).resolve()
    if unused:
        raise ModelError(f'unsupported model compilation options: {sorted(unused)}')
    if discovery_assistant is not None:
        from .discovery_assistant import ASSISTANTS
        if discovery_assistant not in ASSISTANTS:
            raise ModelError('discovery assistant must be nemotron or ollama')
    source_inside_output = root.is_relative_to(out_dir)
    compile_stage('Reading the model configuration and example batches')
    if dry_run and discovery_assistant:
        compile_stage('Using local discovery for the dry run')
    paths = tuple(Path(path) for path in (example_batches or ()))
    example, example_request = _example_request(paths)
    config, inferred_report = _load_config(root, entrypoint=entrypoint, input_shapes=input_shapes, out_dir=out_dir,
                                           overrides=overrides, example_batch=example, progress=compile_stage,
                                           discovery_assistant=None if dry_run or source_inside_output else discovery_assistant)
    if source_inside_output:
        raise ModelError('model source must be outside the output directory')
    inferred = not (root / 'openassembler.toml').is_file()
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
    print(f'native model: {root / config["entrypoint"]}:{config["factory"]}, '
          f'{config["mode"]}, {config["math"]}, transport={config["build_backend"]}; OA GPU code only',
          flush=True)
    if inferred:
        kind_label = 'training model' if config['mode'] == 'training' else 'forward model'
        print(f'auto-discovered {kind_label} with input shapes={config["input_shapes"]} '
              f'and data types={config["input_dtypes"]}', flush=True)
    if dry_run:
        print(f'dry run: would capture on CPU, emit OA cubins and publish {out_dir}; nothing was run')
        return 0
    from openassembler.torchfront.frontend import project_files, source_digest
    compile_stage('Collecting repository sources for compilation')
    files = project_files(root, out_dir, exclude=paths)
    digest = source_digest(files)
    result = _request({'action': 'compile', 'config': config, 'verify': verify, 'progress': True,
                       'source_root': str(root),
                       'source_digest': digest,
                       'source': base64.b64encode(pack(files)).decode(), **example_request}, config)
    if result.get('report', {}).get('passed') is False:
        raise verification_failure(result['report'], config, out_dir)
    compile_stage('Validating and publishing the compiled model bundle')
    artifacts = base64.b64decode(result['artifacts'], validate=True)
    # Validate in isolation before publishing. The model artifact tree owns its
    # output directory; unrelated native builds and user files are never retired.
    with tempfile.TemporaryDirectory(prefix='oa-model-publish-') as d:
        staging = Path(d)
        unpack(artifacts, staging)
        if not (staging / 'plan.json').is_file() or not (staging / 'native-ledger.json').is_file():
            raise ModelError('worker did not produce a complete native model bundle')
        from .runtime import validate_bundle
        validate_bundle(staging)
        metadata_path = staging / 'model.json'
        if not metadata_path.is_file():
            raise ModelError('worker model metadata is missing')
        metadata = json.loads(metadata_path.read_text())
        if (metadata.get('schema') != 1 or metadata.get('backend') != 'openassembler'
                or metadata.get('source_root') != str(root) or metadata.get('config') != config
                or metadata.get('source_digest') != digest):
            raise ModelError('worker model metadata differs from its source/configuration request')
        if inferred or (inferred_report or {}).get('assistance'):
            from .discovery import config_text
            (staging / 'inferred-openassembler.toml').write_text(config_text(config))
            (staging / 'model-discovery.json').write_text(json.dumps(inferred_report, indent=2) + '\n')
        # Bind storage bytes and configuration in addition to executable text.
        manifest = {p.relative_to(staging).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in staging.rglob('*') if p.is_file() and not p.is_symlink()}
        (staging / 'model-artifacts.json').write_text(json.dumps({'schema': 1, 'files': manifest}, indent=2) + '\n')
        with project.output_lock(out_dir):
            for path in staging.rglob('*'):
                if path.is_file():
                    project.write_atomic(project.artifact_path(out_dir, path.relative_to(staging).as_posix()),
                                         path.read_bytes())
    _print_report(result.get('report', {}), out_dir / 'model-build-report.json')
    return 0 if result.get('report', {}).get('passed', True) else 1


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
    project.write_atomic(destination, pack(deployment_files(out_dir, verification=verification)))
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
                       'artifacts': base64.b64encode(pack(files)).decode(), **example_request}, config)
    report = result['report']
    project.write_atomic(out_dir / 'model-run.json', json.dumps(report, indent=2, allow_nan=False) + '\n')
    _print_report(report, out_dir / 'model-run.json')
    return 0 if report.get('passed') else 1
