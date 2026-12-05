"""Native model capture/replay worker, shared by Linux, SSH and Modal.

PyTorch is used for CPU capture/reference calculations, tensor storage and DMA.
All workload GPU arithmetic is launched from the OA runtime's native ledger.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager

from openassembler.torchfront.archive import pack, unpack


@contextmanager
def _cpu_capture():
    """Fail before CUDA initialization during user factory/CPU capture work."""
    import torch
    from unittest.mock import patch
    def reject(*args, **kwargs):
        raise ValueError('native model factories and capture must run on CPU; GPU work starts in the OA runtime')
    with patch.object(torch.cuda, '_lazy_init', reject), patch.object(torch.cuda, 'init', reject):
        yield


def _model(root: Path, config: dict):
    import torch
    torch.manual_seed(config['seed'])
    path = root / config['entrypoint']
    # Preserve package context for relative imports and src-layout repositories.
    search_roots = [root, path.parent, root / 'src']
    for directory in reversed(search_roots):
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    import_root = root / 'src' if path.is_relative_to(root / 'src') else root
    parents = list(path.parent.relative_to(import_root).parts)
    # Namespace packages are supported too; non-identifier directories retain
    # the standalone-file loader and their local absolute imports.
    if not all(part.isidentifier() for part in parents):
        parents = []
    with _cpu_capture():
        if parents:
            if str(import_root) not in sys.path:
                sys.path.insert(0, str(import_root))
            name = '.'.join(parents if path.name == '__init__.py' else [*parents, path.stem])
            module = importlib.import_module(name)
            if Path(module.__file__).resolve() != path.resolve():
                raise ValueError(f'model package {name} resolved outside the requested source')
        else:
            name = '_oa_model_' + hashlib.sha256(str(path).encode()).hexdigest()[:12]
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        if config.get('custom_ops'):
            from .registry import apply as apply_custom_ops
            apply_custom_ops(root, config['custom_ops'])
        factory = getattr(module, config['factory'], None)
        if not callable(factory):
            raise ValueError(f'model factory {config["factory"]!r} is missing or not callable')
        fargs = list(config.get('factory_args', []))
        fkwargs = dict(config.get('factory_kwargs', {}))
        fc = config.get('factory_config')
        if fc:
            ep_path = Path(config['entrypoint'])
            same_mod = {None, config['entrypoint'], ep_path.stem,
                        ep_path.with_suffix('').as_posix().replace('/', '.')}
            mod_name = fc.get('module')
            if mod_name in same_mod:
                if fc['class'] == 'SimpleNamespace' and not hasattr(module, 'SimpleNamespace'):
                    from types import SimpleNamespace
                    cfg_cls = SimpleNamespace
                else:
                    cfg_cls = getattr(module, fc['class'])
            elif mod_name == 'types' or fc['class'] == 'SimpleNamespace':
                from types import SimpleNamespace
                cfg_cls = SimpleNamespace
            else:
                rel_py = root / (mod_name.replace('.', '/') + '.py')
                rel_pkg = root / mod_name.replace('.', '/') / '__init__.py'
                local_file = rel_py if rel_py.is_file() else (rel_pkg if rel_pkg.is_file() else None)
                if local_file is not None and local_file.resolve().is_relative_to(root.resolve()):
                    cfg_mod_name = '_oa_cfg_' + hashlib.sha256(str(local_file).encode()).hexdigest()[:12]
                    cfg_spec = importlib.util.spec_from_file_location(cfg_mod_name, local_file)
                    cfg_mod = importlib.util.module_from_spec(cfg_spec)
                    sys.modules[cfg_mod_name] = cfg_mod
                    cfg_spec.loader.exec_module(cfg_mod)
                else:
                    cfg_mod = importlib.import_module(mod_name)
                cfg_cls = getattr(cfg_mod, fc['class'])
            cfg_obj = cfg_cls(**fc.get('kwargs', {}))
            if 'as_kwarg' in fc:
                fkwargs[fc['as_kwarg']] = cfg_obj
            else:
                fargs.insert(0, cfg_obj)
        model = factory(*fargs, **fkwargs)
    if not isinstance(model, torch.nn.Module):
        raise ValueError('model factory must return torch.nn.Module')
    if config.get('prepare', 'strict') == 'auto_cpu_fp32':
        with torch.no_grad():
            for p in model.parameters():
                p.data = p.data.detach().to(device='cpu', dtype=torch.float32).contiguous()
            for _, buf in model.named_buffers():
                if buf.is_floating_point():
                    buf.data = buf.data.detach().to(device='cpu', dtype=torch.float32).contiguous()
                else:
                    buf.data = buf.data.detach().to(device='cpu').contiguous()
    if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('model factory must create FP32 CPU parameters; GPU initialization is outside capture')
    return model.train(config['mode'] == 'training')


def _custom_op_checks(plan: dict, runtime, config: dict) -> list:
    """Compare every custom kernel's output with its own PyTorch reference, on the
    exact inputs it received on the GPU, so a wrong kernel is named directly."""
    import torch
    from .custom import LIVE_OPS
    values = getattr(runtime, '_last', None) or {}
    checks = []
    for step in plan.get('steps', []):
        if step.get('kernel') != 'custom' or step['attrs'].get('entry') not in LIVE_OPS:
            continue
        op = LIVE_OPS[step['attrs']['entry']]
        if any(name not in values for name in step['inputs']) or step['output'] not in values:
            continue
        tensors = [values[name].detach().cpu().clone() for name in step['inputs']]
        arguments = [tensors[i] if kind == 'tensor' else i for kind, i in step['attrs'].get('call', [])]
        with torch.no_grad():
            expected = op.reference(*arguments)
        expected = expected if isinstance(expected, (tuple, list)) else (expected,)
        actual = values[step['output']].detach().cpu().reshape(-1)
        offset = 0
        for index, value in enumerate(expected):
            count = value.numel()
            piece = actual[offset:offset + count].reshape(value.shape) if len(expected) > 1 else actual.reshape(value.shape)
            label = f"0/custom_op/{op.name}" + (f"[{index}]" if len(expected) > 1 else '')
            checks.append(_check(piece, value, label, config))
            offset += -(-count // 4) * 4
    return checks


def learning_rate(config: dict, step: int) -> float:
    """The learning rate of optimizer step `step` (0-based) under [model] lr_schedule:
    linear warmup over warmup_steps, then constant, linear decay, cosine decay to
    min_lr, or a step decay by gamma every step_size steps."""
    base, schedule = config['learning_rate'], config.get('lr_schedule')
    if not schedule:
        return base
    import math
    warmup = schedule.get('warmup_steps', 0)
    if step < warmup:
        return base * (step + 1) / warmup
    name, total = schedule.get('name', 'constant'), max(1, schedule.get('total_steps', config['steps']) - warmup)
    progress, low = min(1.0, (step - warmup) / total), schedule.get('min_lr', 0.0)
    if name == 'linear':
        return low + (base - low) * (1 - progress)
    if name == 'cosine':
        return low + (base - low) * 0.5 * (1 + math.cos(math.pi * progress))
    if name == 'step':
        return base * schedule.get('gamma', 0.1) ** ((step - warmup) // schedule.get('step_size', 1))
    return base


def _check_training_contract(plan: dict, config: dict) -> None:
    """Refuse a training build whose gradients OpenAssembler cannot honour."""
    if config['mode'] != 'training':
        return
    if plan.get('backward_unavailable'):
        raise ValueError('; '.join(plan['backward_unavailable']) + '. Training needs a gradient for every '
                         'custom op: use backward="derive" or give a backward custom_op')
    functions = plan.get('autograd_functions', [])
    if functions and config.get('autograd_functions', 'error') != 'differentiate':
        names = ', '.join(f"{f['name']} (called at {f['where']})" for f in functions)
        raise ValueError(f'custom torch.autograd.Function {names}: OpenAssembler traces its forward and '
                         'differentiates that itself, so your backward would be ignored. Decorate the Function '
                         'with openassembler.ops.custom_op (your forward/backward kernels, or backward="derive"), '
                         'or set autograd_functions = "differentiate" in [model] if its backward is exactly the '
                         'derivative of its forward')


def _examples(config: dict, iteration: int = 0):
    import torch
    generator = torch.Generator(device='cpu').manual_seed(config['seed'] + 103 * iteration)
    result=[]
    for shape,dtype,bounds in zip(config['input_shapes'],config.get('input_dtypes',['f32']*len(config['input_shapes'])),config.get('input_ranges',[[0,1]]*len(config['input_shapes']))):
        if dtype=='f32':value=torch.randn(shape,generator=generator,dtype=torch.float32)*0.25
        elif dtype=='i64':value=torch.randint(bounds[0],bounds[1],shape,generator=generator,dtype=torch.int64)
        else:value=torch.randint(0,2,shape,generator=generator,dtype=torch.int64).bool()
        result.append(value)
    return result


def _check(got, expected, label: str, config: dict) -> dict:
    import torch
    actual = got.detach().cpu()
    expected = expected.detach().cpu()
    if actual.shape != expected.shape:
        return {'name': label, 'passed': False, 'actual_shape': list(actual.shape),
                'expected_shape': list(expected.shape)}
    if actual.dtype != expected.dtype:
        return {'name': label, 'passed': False, 'actual_dtype': str(actual.dtype),
                'expected_dtype': str(expected.dtype)}
    if actual.is_floating_point():
        good = torch.isclose(actual, expected, rtol=config['rtol'], atol=config['atol'])
        max_abs = float((actual - expected).abs().max()) if actual.numel() else 0.0
    else:
        good = actual == expected
        max_abs = float((actual != expected).any().item())
    result = {'name': label, 'passed': bool(good.all()), 'elements': actual.numel(),
              'mismatches': int((~good).sum()),
              'max_abs': max_abs}
    if not result['passed']:
        bad = (~good).reshape(-1).nonzero()
        index = int(bad[0])
        position = list(torch.unravel_index(torch.tensor(index), actual.shape)) if actual.dim() else []
        result['first_mismatch'] = {'index': [int(i) for i in position],
                                    'actual': float(actual.reshape(-1)[index]),
                                    'expected': float(expected.reshape(-1)[index])}
        if actual.dim() == 2:
            rows = sorted({int(i) // actual.shape[1] for i in bad.reshape(-1).tolist()})
            result['mismatching_rows'] = rows[:32]
    return result


def _run(output: Path, config: dict, verify: bool, source_root: Path | None = None) -> dict:
    import torch
    from openassembler.modelfront.runtime import Runtime
    from .profiling import profile_iterations, kernel_distributions
    sampled = profile_iterations(config['steps'], config.get('profile_iterations', 1)) if verify else []
    plan = json.loads((output / 'plan.json').read_text())
    reference = None
    numeric_reference = None
    if verify:
        if source_root is None:
            source_root = output / '_verification_source'
            unpack((output / 'model-source.zip').read_bytes(), source_root)
        reference = _model(source_root, config)
        # Build always snapshots the factory's actual weights. Restore them for
        # replay rather than assuming random initialization remains equivalent.
        saved = json.loads((output / 'weights.json').read_text())
        entries = saved.get('weights', saved) if isinstance(saved, dict) else saved
        if isinstance(entries, list):
            entries = {x['name']: x for x in entries}
        state = {**dict(reference.named_buffers()), **dict(reference.named_parameters())}
        dtype_map = {'f32': torch.float32, 'i64': torch.int64, 'bool': torch.bool}
        with torch.no_grad():
            for parameter in plan['parameters']:
                if parameter['target'] not in state:          # a constant created in forward
                    continue
                item = entries[parameter['name']]
                data = (output / item['path']).read_bytes()
                tensor = torch.frombuffer(bytearray(data), dtype=dtype_map[parameter.get('dtype', 'f32')]).reshape(parameter['shape'])
                state[parameter['target']].copy_(tensor)
        if config['math'] == 'f16_rne_f32_accum' or any(s.get('kernel') == 'dropout_rng' for s in plan.get('steps', [])):
            from openassembler.modelfront.reference import CPUReference
            from openassembler.modelfront.graph import extract_weights
            numeric_reference = CPUReference(plan, extract_weights(reference, plan))
    reference_optimizer=None
    if reference is not None and config['mode']=='training' and numeric_reference is None:
        from .optimizer import optimizer_options,torch_optimizer_kwargs
        policy=optimizer_options(plan.get('optimizer',{}))
        cls={'sgd':torch.optim.SGD,'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[policy['name']]
        kwargs=dict(foreach=False,**torch_optimizer_kwargs(policy))
        reference_optimizer=cls(reference.parameters(),lr=config['learning_rate'],**kwargs)
    runtime = Runtime.load(output)
    from .profiling import audit_profile
    checks, times, launches, guards, audits, device_times = [], [], [], [], [], []
    replay = None
    custom_checks = []
    stable_inputs, stable_target = None, None
    replay_prepare_ms = 0.0
    try:
        for iteration in range(config['steps']):
            if iteration and verify:
                runtime.poison_workspace()
            cpu = [x.requires_grad_(config['mode'] == 'training' and verify and x.dtype == torch.float32) for x in _examples(config, iteration)]
            tensors = {spec['name']: value.to('cuda') for spec, value in zip(plan['inputs'], cpu)}
            if (verify and iteration == 0 and config.get('execution', 'direct') == 'direct'
                    and any(step.get('kernel') == 'custom' for step in plan.get('steps', []))):
                # One extra forward, before any update, to check each custom kernel alone.
                runtime.forward({name: value.detach() for name, value in tensors.items()})
                torch.cuda.synchronize()
                custom_checks = _custom_op_checks(plan, runtime, config)
                runtime.discard_tape()
            if config.get('execution', 'direct') == 'cuda_graph':
                if stable_inputs is None:
                    stable_inputs = tensors
                else:
                    for name, value in tensors.items():
                        stable_inputs[name].copy_(value)
                tensors = stable_inputs
            if reference is not None:
                reference.zero_grad(set_to_none=True)
                if numeric_reference is not None:
                    expected_outputs = numeric_reference.forward(dict(zip((s['name'] for s in plan['inputs']), cpu)))
                else:
                    with _cpu_capture():
                        expected = reference(*cpu)
                    from openassembler.modelfront.graph import flatten_outputs
                    expected_outputs = flatten_outputs(plan, expected)
                expected_values = [expected_outputs[name] for name in plan['outputs']]
            if config['mode'] == 'training':
                rate = learning_rate(config, iteration)
                if reference_optimizer is not None:
                    for group in reference_optimizer.param_groups:
                        group['lr'] = rate
                loss_name = plan.get('loss_output') or (plan['outputs'][0] if len(plan['outputs']) == 1 else None)
                if loss_name is None:
                    raise ValueError('training requires a single model output or output_key/output_index selection')
                shape = plan['buffers'][loss_name]['shape']
                generator=torch.Generator().manual_seed(config['seed']+997+iteration)
                if plan.get('loss') == 'cross_entropy':
                    target = torch.randint(0, shape[-1], tuple(shape[:-1]), generator=generator, dtype=torch.int64)
                    if plan.get('ignore_index') is not None and target.numel() >= 2:
                        target.reshape(-1)[-1] = int(plan['ignore_index'])
                else:
                    target = torch.randn(shape, generator=generator, dtype=torch.float32) * 0.25
                gpu_target = target.to('cuda')
                if config.get('execution', 'direct') == 'cuda_graph':
                    if stable_target is None:
                        stable_target = gpu_target
                        from .replay import TrainingReplay
                        before = time.perf_counter()
                        replay = TrainingReplay(plan, runtime.weights, output, tensors, stable_target,
                                                learning_rate=config['learning_rate'])
                        runtime.close()
                        runtime = replay.runtime
                        replay_prepare_ms = (time.perf_counter()-before)*1000
                    else:
                        stable_target.copy_(gpu_target)
                    gpu_target = stable_target
                torch.cuda.synchronize()
                start = time.perf_counter()
                gpu_start, gpu_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                gpu_start.record()
                if iteration in sampled:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
                        result = replay.run() if replay else runtime.train_step(tensors, gpu_target, rate)
                        gpu_end.record()
                        torch.cuda.synchronize()
                    audits.append({**audit_profile(profile, replay.launch_ledger if replay else runtime.launch_ledger), 'iteration':iteration})
                else:
                    result = replay.run() if replay else runtime.train_step(tensors, gpu_target, rate)
                    gpu_end.record()
                    torch.cuda.synchronize()
                gpu_end.synchronize()
                device_times.append(gpu_start.elapsed_time(gpu_end))
                times.append((time.perf_counter() - start) * 1000)
                if reference is not None:
                    if numeric_reference is not None:
                        expected_step = numeric_reference.train_step(dict(zip(
                            (s['name'] for s in plan['inputs']), cpu)), target, rate)
                        for name in plan['outputs']:
                            checks.append(_check(result['outputs'][name], expected_step['outputs'][name],
                                                 f'{iteration}/output/{name}', config))
                        checks.append(_check(result['loss'].reshape(()), expected_step['loss'].reshape(()),
                                             f'{iteration}/loss', config))
                        for group in ('inputs', 'parameters'):
                            for name, value in expected_step['gradients'][group].items():
                                checks.append(_check(result['gradients'][group][name], value,
                                                     f'{iteration}/gradient/{group}/{name}', config))
                        for name, value in numeric_reference.weights.items():
                            checks.append(_check(runtime.weights[name], value, f'{iteration}/parameter/{name}', config))
                        launches.extend({**entry, 'iteration': iteration} for entry in runtime.launch_ledger)
                        guards.append(runtime.check_canaries())
                        continue
                    pred = expected_outputs[loss_name]
                    if plan.get('loss') == 'cross_entropy':
                        ign = plan.get('ignore_index')
                        ls = float(plan.get('label_smoothing', 0.0))
                        loss = torch.nn.functional.cross_entropy(
                            pred.reshape(-1, shape[-1]),
                            target.reshape(-1),
                            ignore_index=(-100 if ign is None else int(ign)),
                            label_smoothing=ls,
                        )
                    else:
                        loss = torch.nn.functional.mse_loss(pred, target)
                    loss.backward()
                    outputs = result['outputs']
                    for name, value in zip(plan['outputs'], expected_values):
                        checks.append(_check(outputs[name], value, f'{iteration}/output/{name}', config))
                    checks.append(_check(result['loss'].reshape(()), loss, f'{iteration}/loss', config))
                    for spec, value in zip(plan['inputs'], cpu):
                        if value.grad is not None:
                            checks.append(_check(result['gradients']['inputs'][spec['name']], value.grad,
                                                 f'{iteration}/input_gradient/{spec["name"]}', config))
                    for parameter in plan['parameters']:
                        if parameter['target'] not in state:
                            continue
                        name, original = parameter['name'], state[parameter['target']]
                        if isinstance(original, torch.nn.Parameter) and original.grad is not None:
                            checks.append(_check(result['gradients']['parameters'][name], original.grad,
                                                 f'{iteration}/gradient/{name}', config))
                    reference_optimizer.step()
                    if plan.get('optimizer'):
                        native_state=runtime.optimizer_state_dict()
                        from .optimizer import optimizer_state_keys
                        state_keys=set(optimizer_state_keys(plan['optimizer']))
                        expected_names=set(plan['backward']['grad_parameters']) if state_keys else set()
                        if set(native_state['moments'])!=expected_names:
                            raise ValueError('native optimizer state inventory differs from trainable parameters')
                        checks.append({'name':f'{iteration}/optimizer_step','passed':native_state['step']==iteration+1,
                                       'elements':1,'mismatches':int(native_state['step']!=iteration+1),
                                       'max_abs':abs(native_state['step']-iteration-1)})
                        for parameter in plan['parameters']:
                            if parameter['target'] not in state:continue
                            original=state[parameter['target']];name=parameter['name']
                            if original in reference_optimizer.state and name in native_state['moments']:
                                if set(native_state['moments'][name])!=state_keys:raise ValueError('incomplete native optimizer parameter state')
                                for key,refkey in (('momentum','momentum_buffer'),('m','exp_avg'),('v','exp_avg_sq'),('max_v','max_exp_avg_sq')):
                                    if key not in native_state['moments'][name]:continue
                                    checks.append(_check(native_state['moments'][name][key],reference_optimizer.state[original][refkey],f'{iteration}/optimizer/{name}/{key}',config))
                    for parameter in [p for p in plan['parameters'] if p['target'] in state]:
                        checks.append(_check(runtime.weights[parameter['name']], state[parameter['target']],
                                             f'{iteration}/parameter/{parameter["name"]}', config))
            else:
                torch.cuda.synchronize()
                start = time.perf_counter()
                gpu_start, gpu_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                gpu_start.record()
                if iteration in sampled:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
                        outputs = runtime.forward(tensors)
                        gpu_end.record()
                        torch.cuda.synchronize()
                    audits.append({**audit_profile(profile, runtime.launch_ledger), 'iteration':iteration})
                else:
                    outputs = runtime.forward(tensors)
                    gpu_end.record()
                    torch.cuda.synchronize()
                gpu_end.synchronize()
                device_times.append(gpu_start.elapsed_time(gpu_end))
                times.append((time.perf_counter() - start) * 1000)
                if reference is not None:
                    for name, value in zip(plan['outputs'], expected_values):
                        checks.append(_check(outputs[name], value, f'{iteration}/output/{name}', config))
            launches.extend({**entry, 'iteration': iteration} for entry in runtime.launch_ledger)
            if verify:
                guards.append(runtime.check_canaries())
        device = torch.cuda.get_device_properties(0)
        ledger = launches
        if not ledger:
            raise ValueError('native runtime returned no executable launch ledger')
        resources = runtime.kernel_resources() if verify else {}
        profiles = kernel_distributions(audits, ledger, resources)
        profiles['iterations_before_first_profile'] = sampled[0] if sampled else None
        profiles['warmup_scope'] = 'preceding requested iterations, no extra warmup or optimizer updates; zero means no warmup'
        unprofiled = [i for i in range(config['steps']) if i not in sampled]
        checks[:0] = custom_checks
        return {'schema': 1, 'backend': 'openassembler', 'mode': config['mode'],
                'passed': all(c['passed'] for c in checks), 'verified': verify,
                'checks': checks, 'iterations': config['steps'], 'host_step_ms': times,
                'execution': config.get('execution', 'direct'), 'replay_prepare_ms': replay_prepare_ms,
                'cuda_stream_elapsed_ms': device_times,
                'profiled_iterations': sampled,
                'kernel_profiles': profiles,
                'profiler_free_iterations': unprofiled,
                'profiler_free_host_step_ms': [times[i] for i in unprofiled],
                'profiler_free_cuda_stream_elapsed_ms': [device_times[i] for i in unprofiled],
                'timing_scope': 'resident input native model dispatch, synchronization included; profiled and profiler-free iterations labeled separately; allocation/index checks may synchronize; no performance comparator',
                'device': {'name': device.name, 'cc': f'{device.major}.{device.minor}'},
                'launch_count': len(ledger), 'launch_ledger': ledger,
                'canaries': guards, 'changed_inputs': config['steps'] > 1,
                'profiler_native_audits': audits,
                'gpu_codegen_during_replay': 0, 'vendor_compute_launches': 0}
    finally:
        if replay:
            replay.close()
        else:
            runtime.close()


def process(request: dict) -> dict:
    try:
        config = request['config']
        with tempfile.TemporaryDirectory(prefix='oa-native-model-worker-') as d:
            root = Path(d)
            output = root / 'output'
            if request['action'] == 'compile':
                worker_started = time.perf_counter()
                source = root / 'source'
                blob = base64.b64decode(request['source'], validate=True)
                unpack(blob, source)
                unpack_ms = (time.perf_counter()-worker_started)*1000
                from openassembler.modelfront.graph import capture_model, extract_weights
                from openassembler.modelfront.kernels import build_bundle
                started = time.perf_counter()
                model = _model(source, config)
                factory_ms = (time.perf_counter()-started)*1000
                started = time.perf_counter()
                examples = _examples(config)
                examples_ms = (time.perf_counter()-started)*1000
                started = time.perf_counter()
                with _cpu_capture():
                    plan = capture_model(
                        model,
                        examples,
                        math_mode=config['math'],
                        source_root=source,
                        allow_inplace=config.get('allow_inplace', False),
                        dropout=config.get('dropout', 'error'),
                        seed=config.get('seed', 7),
                        output_key=config.get('output_key'),
                        output_index=config.get('output_index'),
                    )
                capture_ms = (time.perf_counter()-started)*1000
                _check_training_contract(plan, config)
                if config.get('optimizer_fusion',False):plan['optimizer_fusion']=True
                if config.get('loss','mse')!='mse':plan['loss']=config['loss']
                if config.get('ignore_index') is not None:plan['ignore_index']=config['ignore_index']
                if config.get('label_smoothing',0.0)>0.0:plan['label_smoothing']=float(config['label_smoothing'])
                if config.get('optimizer_policy',{'name':'sgd'})!={'name':'sgd'}:plan['optimizer']=config['optimizer_policy']
                from .optimization import optimize_plan
                started = time.perf_counter()
                plan = optimize_plan(plan, storage_views=config.get('storage_views', True),
                                     reuse_storage=config.get('reuse_storage', False))
                if config.get('tensor_packing','separate') != 'separate':
                    plan['tensor_packing'] = config['tensor_packing']
                planning_ms = (time.perf_counter()-started)*1000
                started = time.perf_counter()
                cache_dir=__import__('os').environ.get('OPENASSEMBLER_MODEL_CACHE')
                build_bundle(plan,extract_weights(model, plan),output,
                             sass_listings=config.get('sass_listings', True),cache_dir=cache_dir)
                cache_result=json.loads((output/'model-cache-result.json').read_text()) if (output/'model-cache-result.json').is_file() else {'hit':False}
                bundle_ms = (time.perf_counter()-started)*1000
                started = time.perf_counter()
                (output / 'model-source.zip').write_bytes(blob)
                (output / 'model.json').write_text(json.dumps({'schema': 1, 'backend': 'openassembler',
                    'config': config, 'source_root': request.get('source_root'),
                    'source_digest': request['source_digest']}, indent=2))
                metadata_ms = (time.perf_counter()-started)*1000
                # Native source discovery remains independent from the model
                # graph. CUDA/PTX/@kernel translation units are compiled by OA,
                # while host files stay in the retained source bundle.
                from openassembler.repository import native_candidates
                started = time.perf_counter()
                native = native_candidates(source, output)
                discovery_ms = (time.perf_counter()-started)*1000
                started = time.perf_counter()
                if native:
                    from openassembler.build import Options, compile_paths
                    compiled = compile_paths(source, output / 'repository-native',
                                             Options(fallback=None, verify=bool(request.get('verify'))))
                    if compiled.rc:
                        raise ValueError('repository contains unsupported native kernels; no fallback is allowed')
                    # `run REPO --spec ...` resolves these kernels against the caller's checkout.
                    manifest_path = output / 'repository-native' / 'manifest.json'
                    if request.get('source_root') and manifest_path.is_file():
                        manifest = json.loads(manifest_path.read_text())
                        manifest['root'] = request['source_root']
                        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
                repository_build_ms = (time.perf_counter()-started)*1000
                started = time.perf_counter()
                report = _run(output, config, True, source) if request.get('verify') else {
                    'passed': True, 'verified': False, 'backend': 'openassembler',
                    'native_kernels': len(plan['steps']), 'source_native_files': len(native)}
                validation_ms = (time.perf_counter()-started)*1000
                report['compile_stage_ms'] = {'source_unpack': unpack_ms, 'cpu_factory': factory_ms,
                    'cpu_examples': examples_ms, 'cpu_capture_autodiff': capture_ms,
                    'storage_planning': planning_ms, 'native_bundle_and_weights': bundle_ms,
                    'source_metadata': metadata_ms, 'repository_discovery': discovery_ms,
                    'repository_native_build': repository_build_ms, 'application_validation': validation_ms}
                report['compile_worker_total_ms'] = (time.perf_counter()-worker_started)*1000
                if plan.get('notes'):
                    report['notes'] = list(plan['notes'])
                report['compile_stage_scope'] = 'non-overlapping worker-local phases; validation includes GPU work only when requested; excludes request transport, remote startup/wait, final report/archive publication; cache and source timings are nested inside native_bundle_and_weights'
                report['model_bundle_cache']={key:value for key,value in cache_result.items() if key!='native_ledger'}
                (output / 'model-build-report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
                files = {p.relative_to(output).as_posix(): p.read_bytes() for p in output.rglob('*')
                         if p.is_file() and p.name != 'writer.lock'}
                return {'artifacts': base64.b64encode(pack(files)).decode(), 'report': report}
            if request['action'] == 'run':
                unpack(base64.b64decode(request['artifacts'], validate=True), output)
                return {'report': _run(output, config, bool(request.get('verify')))}
            raise ValueError('unknown native model request')
    except Exception as exc:
        traceback.print_exc()
        return {'error': f'native model {request.get("action", "request")} failed: {type(exc).__name__}: {exc}'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    args = parser.parse_args()
    wrapper = Path(__file__).resolve().parents[2] / 'env/cuda.sh'
    if wrapper.is_file():
        wrapper.chmod(wrapper.stat().st_mode | 0o100)
    args.result.write_text(json.dumps(process(json.loads(args.request.read_text())), allow_nan=False))


if __name__ == '__main__':
    main()
