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
import inspect
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager, nullcontext

from openassembler.torchfront.archive import unpack
from .artifact_archive import match_reusable_weights, pack_artifacts, unpack_artifacts, validate_artifact_size, write_artifacts
from .model_rng import NORMAL_OP, replay_normal
from .precision import MATRIX_OPERANDS


@contextmanager
def _cpu_capture():
    """Fail before CUDA initialization during user factory/CPU capture work."""
    import torch
    from unittest.mock import patch
    def reject(*args, **kwargs):
        raise ValueError('native model factories and capture must run on CPU; GPU work starts in the OA runtime')
    # Extension loaders may consult CUDA availability before they inspect
    # their input tensors. Capture and the eager reference use CPU branches.
    with (patch.object(torch.cuda, 'is_available', lambda: False),
          patch.object(torch.cuda, '_lazy_init', reject), patch.object(torch.cuda, 'init', reject)):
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
                    # Use the same package and class identity as the model's
                    # import. Loading a config file under a synthetic name also
                    # breaks its relative imports.
                    if local_file.is_relative_to(root / 'src') and mod_name.startswith('src.'):
                        mod_name = mod_name[4:]
                    cfg_mod = importlib.import_module(mod_name)
                    if Path(cfg_mod.__file__).resolve() != local_file.resolve():
                        raise ValueError(f'model configuration module {mod_name} resolved outside the requested source')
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
                dtype = p.dtype if p.is_complex() else torch.float32
                p.data = p.data.detach().to(device='cpu', dtype=dtype).contiguous()
            for _, buf in model.named_buffers():
                if buf.is_floating_point():
                    buf.data = buf.data.detach().to(device='cpu', dtype=torch.float32).contiguous()
                else:
                    buf.data = buf.data.detach().to(device='cpu').contiguous()
    complex_inference = config['mode'] == 'inference' and config.get('math', 'fp32') == 'fp32'
    allowed = (torch.float32, torch.complex64) if complex_inference else (torch.float32,)
    if any(p.device.type != 'cpu' or p.dtype not in allowed for p in model.parameters()):
        raise ValueError('model factory must create FP32 CPU parameters, or complex64 CPU parameters for FP32 inference')
    method = config.get('forward_method', 'forward')
    if method != 'forward':
        if (not isinstance(method, str) or not method.isidentifier() or method.startswith('_')
                or not inspect.isfunction(inspect.getattr_static(type(model), method, None))):
            raise ValueError(f"selected entrypoint {method!r} must be a public instance method")
    if config.get('input_fields'):
        from .record_inputs import bind_record
        model = bind_record(model, config['input_fields'], method, constants=config.get('record_constants'),
                            arguments=config.get('input_args', ()))
    elif config.get('input_sequences'):
        from .record_inputs import bind_sequences
        model = bind_sequences(model, config['input_sequences'], len(config['input_shapes']), method)
    return model.train(config['mode'] == 'training')


def _capture_method(config):
    return 'forward' if config.get('input_fields') or config.get('input_sequences') else config.get('forward_method', 'forward')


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
        packed = len(expected) > 1 or bool(step['attrs'].get('workspace_sizes'))
        for index, value in enumerate(expected):
            count = value.numel()
            piece = actual[offset:offset + count].reshape(value.shape) if packed else actual.reshape(value.shape)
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


def _apply_training_policy(plan: dict, config: dict) -> None:
    """Keep inferred loss and optimizer settings out of inference kernel selection."""
    if config['mode'] != 'training':
        return
    if config.get('optimizer_fusion', False):
        plan['optimizer_fusion'] = True
    if config.get('loss', 'mse') != 'mse':
        plan['loss'] = config['loss']
    if config.get('ignore_index') is not None:
        plan['ignore_index'] = config['ignore_index']
    if config.get('label_smoothing', 0.0) > 0.0:
        plan['label_smoothing'] = float(config['label_smoothing'])
    if config.get('optimizer_policy', {'name': 'sgd'}) != {'name': 'sgd'}:
        plan['optimizer'] = config['optimizer_policy']
    if config.get('clip_grad_norm') is not None:
        plan['clip_grad_norm'] = float(config['clip_grad_norm'])


def _examples(config: dict, iteration: int = 0, *, plan=None):
    import torch
    generator = torch.Generator(device='cpu').manual_seed(config['seed'] + 103 * iteration)
    result=[]
    for shape,dtype,bounds in zip(config['input_shapes'],config.get('input_dtypes',['f32']*len(config['input_shapes'])),config.get('input_ranges',[[0,1]]*len(config['input_shapes']))):
        if dtype=='f32':value=torch.randn(shape,generator=generator,dtype=torch.float32)*0.25
        elif dtype=='i64':value=torch.randint(bounds[0],bounds[1],shape,generator=generator,dtype=torch.int64)
        elif dtype=='c64':value=torch.view_as_complex(torch.randn([*shape, 2],generator=generator)*0.25)
        else:value=torch.randint(0,2,shape,generator=generator,dtype=torch.int64).bool()
        result.append(value)
    if plan and plan.get('ragged_domains'):
        _ragged_examples(result, config, plan, generator)
    return result


def _ragged_examples(examples, config, plan, generator):
    """Generate correlated EmbeddingBag inputs for the saved model plan."""
    import torch
    from .kernels_ragged import validate_offsets

    positions = {spec['name']: i for i, spec in enumerate(plan['inputs'])}
    offset_groups = {}
    bag_indices = set()
    for domain in plan['ragged_domains']:
        name = domain['indices']
        bag_indices.add(name)
        offset_groups.setdefault(domain['offsets'], []).append(
            (examples[positions[name]].numel(), domain['include_last_offset']))
    ranges = config.get('input_ranges', [[0, 1]] * len(examples))
    for name in sorted(bag_indices):
        i = positions[name]
        lower, upper = ranges[i]
        for domain in plan['index_domains']:
            if domain['name'] == name:
                lower, upper = max(lower, domain['lower']), min(upper, domain['upper'])
        if lower >= upper:
            raise ValueError(f"{name}: input range has no valid embedding indices")
        examples[i] = torch.randint(lower, upper, examples[i].shape, generator=generator, dtype=torch.int64)
    for name, domains in offset_groups.items():
        i = positions[name]
        count = min(tokens for tokens, _ in domains)
        endpoints = {tokens for tokens, last in domains if last}
        if endpoints and endpoints != {count}:
            raise ValueError(f"{name}: shared EmbeddingBag offsets have incompatible token counts")
        offsets = examples[i]
        offsets[0] = 0
        end = offsets.numel() - int(bool(endpoints))
        offsets[1:end] = torch.randint(0, count + 1, (end - 1,), generator=generator).sort().values
        if endpoints:
            offsets[-1] = count
    values = {name: examples[i] for name, i in positions.items()}
    validate_offsets(plan, values)
    # An input can serve multiple operators, including an offset buffer used
    # as an index tensor elsewhere. Check its final values after both writes.
    for domain in plan['index_domains']:
        name = domain['name']
        if name in offset_groups:
            indices = values[name]
            if bool(((indices < domain['lower']) | (indices >= domain['upper'])).any()):
                raise ValueError(f"{name}: generated EmbeddingBag offsets violate the shared embedding index range")


def _check(got, expected, label: str, config: dict, *, extra_atol=None) -> dict:
    import torch
    actual = got.detach().cpu()
    expected = expected.detach().cpu()
    if actual.shape != expected.shape:
        return {'name': label, 'passed': False, 'actual_shape': list(actual.shape),
                'expected_shape': list(expected.shape)}
    if actual.dtype != expected.dtype:
        return {'name': label, 'passed': False, 'actual_dtype': str(actual.dtype),
                'expected_dtype': str(expected.dtype)}
    conditioned = False
    if actual.is_floating_point():
        strict_good = torch.isclose(actual, expected, rtol=config['rtol'], atol=config['atol'])
        if extra_atol is not None:
            extra = extra_atol.detach().cpu()
            finite = torch.isfinite(actual) & torch.isfinite(expected)
            relaxed = finite & ((actual - expected).abs() <= config['atol'] + config['rtol'] * expected.abs() + extra)
            good = torch.where(extra > 0, relaxed, strict_good)
            conditioned = bool((good & ~strict_good).any())
        else:
            good = strict_good
        max_abs = float((actual - expected).abs().max()) if actual.numel() else 0.0
    else:
        good = actual == expected
        max_abs = float((actual != expected).any().item())
    result = {'name': label, 'passed': bool(good.all()), 'elements': actual.numel(),
              'mismatches': int((~good).sum()),
              'max_abs': max_abs}
    if conditioned:
        result['adam_zero_grad_conditioned'] = True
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


def _adam_zero_grad_step_bound(prev_bound, g_oa, g_ref, m_oa, m_ref, v_oa, v_ref, *, step: int, rate: float, policy: dict):
    """Exact propagated Adam/AdamW step-difference bound on zero-gradient noise elements."""
    import torch
    g_oa_c, g_ref_c = g_oa.detach().cpu(), g_ref.detach().cpu()
    m_oa_c, m_ref_c = m_oa.detach().cpu(), m_ref.detach().cpu()
    v_oa_c, v_ref_c = v_oa.detach().cpu(), v_ref.detach().cpu()
    bc1 = 1.0 - float(policy['beta1']) ** step
    bc2 = 1.0 - float(policy['beta2']) ** step
    m_hat_oa, m_hat_ref = m_oa_c / bc1, m_ref_c / bc1
    v_hat_oa, v_hat_ref = v_oa_c / bc2, v_ref_c / bc2
    zero_grad_mask = (
        (g_oa_c.abs() < 1e-6)
        & (g_ref_c.abs() < 1e-6)
        & (m_hat_oa.abs() < 1e-6)
        & (m_hat_ref.abs() < 1e-6)
    )
    eps = float(policy['epsilon'])
    wd = float(policy.get('weight_decay', 0.0)) if policy['name'] == 'adamw' else 0.0
    step_amp = float(rate) * (
        m_hat_oa / (v_hat_oa.sqrt() + eps) - m_hat_ref / (v_hat_ref.sqrt() + eps)
    ).abs()
    prev = torch.zeros_like(g_ref_c) if prev_bound is None else prev_bound
    decay = max(0.0, 1.0 - float(rate) * wd)
    return prev * decay + torch.where(zero_grad_mask, step_amp, torch.zeros_like(step_amp))


def _batch_inputs(batch):
    import torch
    return [torch.from_numpy(value.copy()) for value in batch.inputs]


def _check_example_targets(batches, plan, config):
    if not batches or batches[0].target is None:
        return
    if config['mode'] != 'training':
        raise ValueError('example batch targets require training mode')
    loss_output = plan.get('loss_output') or (plan['outputs'][0] if len(plan['outputs']) == 1 else None)
    if loss_output is None:
        raise ValueError('example batch targets need a single loss output; select output_key or output_index')
    shape = tuple(plan['buffers'][loss_output]['shape'])
    cross_entropy = plan.get('loss') == 'cross_entropy'
    if cross_entropy and not shape:
        raise ValueError('cross-entropy example targets need a model output with a class dimension')
    expected_shape = shape[:-1] if cross_entropy else shape
    expected_dtype = 'int64' if cross_entropy else 'float32'
    for i, batch in enumerate(batches, 1):
        if batch.target.shape != expected_shape or batch.target.dtype.name != expected_dtype:
            raise ValueError(f'example batch {i}: target must have dtype {expected_dtype} and shape {expected_shape}')
        if cross_entropy:
            labels = batch.target
            invalid = (labels < 0) | (labels >= shape[-1])
            if plan.get('ignore_index') is not None:
                invalid &= labels != plan['ignore_index']
            if invalid.any():
                raise ValueError(f'example batch {i}: target contains a class outside [0, {shape[-1]})')


def _run(output: Path, config: dict, verify: bool, source_root: Path | None = None, *, batches=()) -> dict:
    import torch
    from openassembler.modelfront.runtime import Runtime
    from .profiling import profile_iterations, kernel_distributions
    sampled = profile_iterations(config['steps'], config.get('profile_iterations', 1)) if verify else []
    plan = json.loads((output / 'plan.json').read_text())
    _check_example_targets(batches, plan, config)
    reference = None
    numeric_reference = None
    normal_draws = [(plan['buffers'][s['output']]['shape'], s['attrs']) for s in plan['steps']
                    if s['kernel'] == NORMAL_OP]
    if verify:
        if source_root is None:
            source_root = output / '_verification_source'
            unpack((output / 'model-source.zip').read_bytes(), source_root)
        reference = _model(source_root, config)
        method = _capture_method(config)
        eager_forward = reference if method == 'forward' else getattr(reference, method)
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
                if 'complex_shape' in parameter:
                    tensor = torch.view_as_complex(tensor).reshape(parameter['complex_shape'])
                state[parameter['target']].copy_(tensor)
        if config['math'] in MATRIX_OPERANDS or any(s.get('kernel') == 'dropout_rng' for s in plan.get('steps', [])):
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
    from .optimizer import optimizer_options
    opt_policy = optimizer_options(plan.get('optimizer', {}))
    adam_zero_grad_bounds: dict = {}
    adam_zero_grad_conditioned: set[str] = set()
    checks, times, launches, guards, audits, device_times = [], [], [], [], [], []
    replay = None
    custom_checks = []
    stable_inputs, stable_target = None, None
    replay_prepare_ms = 0.0
    try:
        for iteration in range(config['steps']):
            if iteration and verify:
                runtime.poison_workspace()
            batch = batches[iteration % len(batches)] if batches else None
            inputs = _batch_inputs(batch) if batch is not None else _examples(config, iteration, plan=plan)
            cpu = [x.requires_grad_(config['mode'] == 'training' and verify and x.dtype == torch.float32)
                   for x in inputs]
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
                    if config['mode'] != 'training':
                        numeric_reference._rng_step = runtime._rng_step
                        expected_outputs = numeric_reference.forward(dict(zip((s['name'] for s in plan['inputs']), cpu)))
                        expected_values = [expected_outputs[name] for name in plan['outputs']]
                else:
                    draws = replay_normal(torch, normal_draws, runtime._rng_step) if normal_draws else nullcontext()
                    with _cpu_capture(), draws:
                        expected = eager_forward(*cpu)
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
                if batch is not None and batch.target is not None:
                    target = torch.from_numpy(batch.target)
                else:
                    generator = torch.Generator().manual_seed(config['seed'] + 997 + iteration)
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
                        grad_passed_map = {}
                        for group in ('inputs', 'parameters'):
                            for name, value in expected_step['gradients'][group].items():
                                chk = _check(result['gradients'][group][name], value,
                                             f'{iteration}/gradient/{group}/{name}', config)
                                checks.append(chk)
                                if group == 'parameters':
                                    grad_passed_map[name] = chk['passed']
                        if opt_policy['name'] in ('adam', 'adamw') and numeric_reference._optimizer is not None:
                            native_state = runtime.optimizer_state_dict()
                            v_key = 'max_v' if opt_policy.get('amsgrad') else 'v'
                            v_refkey = 'max_exp_avg_sq' if opt_policy.get('amsgrad') else 'exp_avg_sq'
                            for name, ref_w in numeric_reference.weights.items():
                                if (grad_passed_map.get(name) and name in native_state['moments']
                                        and ref_w in numeric_reference._optimizer.state):
                                    nat_m = native_state['moments'][name]
                                    ref_st = numeric_reference._optimizer.state[ref_w]
                                    moments_ok = True
                                    for key, refkey in (('m', 'exp_avg'), ('v', 'exp_avg_sq'), ('max_v', 'max_exp_avg_sq')):
                                        if key in nat_m and refkey in ref_st:
                                            mchk = _check(nat_m[key], ref_st[refkey], f'{iteration}/optimizer/{name}/{key}', config)
                                            checks.append(mchk)
                                            moments_ok = moments_ok and mchk['passed']
                                    if moments_ok and 'm' in nat_m and v_key in nat_m and 'exp_avg' in ref_st and v_refkey in ref_st:
                                        adam_zero_grad_bounds[name] = _adam_zero_grad_step_bound(
                                            adam_zero_grad_bounds.get(name),
                                            result['gradients']['parameters'][name],
                                            expected_step['gradients']['parameters'][name],
                                            nat_m['m'], ref_st['exp_avg'],
                                            nat_m[v_key], ref_st[v_refkey],
                                            step=iteration + 1, rate=rate, policy=opt_policy,
                                        )
                        for name, value in numeric_reference.weights.items():
                            bound = adam_zero_grad_bounds.get(name)
                            chk = _check(runtime.weights[name], value, f'{iteration}/parameter/{name}', config,
                                         extra_atol=(1.05 * bound) if bound is not None else None)
                            if chk.get('adam_zero_grad_conditioned'):
                                adam_zero_grad_conditioned.add(name)
                            checks.append(chk)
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
                    if plan.get('clip_grad_norm') is not None:
                        torch.nn.utils.clip_grad_norm_(reference.parameters(), max_norm=float(plan['clip_grad_norm']))
                    outputs = result['outputs']
                    for name, value in zip(plan['outputs'], expected_values):
                        checks.append(_check(outputs[name], value, f'{iteration}/output/{name}', config))
                    checks.append(_check(result['loss'].reshape(()), loss, f'{iteration}/loss', config))
                    for spec, value in zip(plan['inputs'], cpu):
                        if value.grad is not None:
                            checks.append(_check(result['gradients']['inputs'][spec['name']], value.grad,
                                                 f'{iteration}/input_gradient/{spec["name"]}', config))
                    grad_passed_map = {}
                    for parameter in plan['parameters']:
                        if parameter['target'] not in state:
                            continue
                        name, original = parameter['name'], state[parameter['target']]
                        if isinstance(original, torch.nn.Parameter) and original.grad is not None:
                            chk = _check(result['gradients']['parameters'][name], original.grad,
                                         f'{iteration}/gradient/{name}', config)
                            checks.append(chk)
                            grad_passed_map[name] = chk['passed']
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
                        v_key = 'max_v' if opt_policy.get('amsgrad') else 'v'
                        v_refkey = 'max_exp_avg_sq' if opt_policy.get('amsgrad') else 'exp_avg_sq'
                        for parameter in plan['parameters']:
                            if parameter['target'] not in state:continue
                            original=state[parameter['target']];name=parameter['name']
                            if original in reference_optimizer.state and name in native_state['moments']:
                                if set(native_state['moments'][name])!=state_keys:raise ValueError('incomplete native optimizer parameter state')
                                moments_ok = True
                                for key,refkey in (('momentum','momentum_buffer'),('m','exp_avg'),('v','exp_avg_sq'),('max_v','max_exp_avg_sq')):
                                    if key not in native_state['moments'][name]:continue
                                    mchk = _check(native_state['moments'][name][key],reference_optimizer.state[original][refkey],f'{iteration}/optimizer/{name}/{key}',config)
                                    checks.append(mchk)
                                    moments_ok = moments_ok and mchk['passed']
                                if (opt_policy['name'] in ('adam', 'adamw')
                                        and grad_passed_map.get(name) and moments_ok
                                        and original.grad is not None
                                        and 'm' in native_state['moments'][name]
                                        and v_key in native_state['moments'][name]):
                                    adam_zero_grad_bounds[name] = _adam_zero_grad_step_bound(
                                        adam_zero_grad_bounds.get(name),
                                        result['gradients']['parameters'][name],
                                        original.grad,
                                        native_state['moments'][name]['m'],
                                        reference_optimizer.state[original]['exp_avg'],
                                        native_state['moments'][name][v_key],
                                        reference_optimizer.state[original][v_refkey],
                                        step=iteration + 1, rate=rate, policy=opt_policy,
                                    )
                    for parameter in [p for p in plan['parameters'] if p['target'] in state]:
                        name = parameter['name']
                        bound = adam_zero_grad_bounds.get(name)
                        chk = _check(runtime.weights[name], state[parameter['target']],
                                     f'{iteration}/parameter/{name}', config,
                                     extra_atol=(1.05 * bound) if bound is not None else None)
                        if chk.get('adam_zero_grad_conditioned'):
                            adam_zero_grad_conditioned.add(name)
                        checks.append(chk)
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
        notes = []
        if adam_zero_grad_conditioned:
            notes.append(
                'adam_zero_grad_conditioned: propagated Adam/AdamW zero-gradient FP32 rounding bound applied on '
                + ', '.join(sorted(adam_zero_grad_conditioned))
            )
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
                'canaries': guards, 'changed_inputs': config['steps'] > 1 and len(batches) != 1,
                'input_source': 'example_batches' if batches else 'synthetic',
                'example_batch_count': len(batches),
                'example_targets': bool(batches and batches[0].target is not None),
                'profiler_native_audits': audits,
                'gpu_codegen_during_replay': 0, 'vendor_compute_launches': 0,
                **({'notes': notes} if notes else {})}
    finally:
        if replay:
            replay.close()
        else:
            runtime.close()


def process(request: dict, *, artifact_output: Path | None = None) -> dict:
    active_stage: tuple[str, str, float] | None = None

    def emit(stage_id: str, label: str, state: str = 'running', *,
             detail: str | None = None, ms: float | None = None) -> None:
        nonlocal active_stage
        if state == 'running':
            active_stage = (stage_id, label, time.perf_counter())
        elif active_stage is not None and active_stage[0] == stage_id:
            active_stage = None
        if request.get('progress'):
            from openassembler.ui.progress import emit_worker_stage
            emit_worker_stage(stage_id, label, state, detail=detail, ms=ms)

    try:
        config = request['config']
        from .example_batches import load_batches
        batches = load_batches([base64.b64decode(blob, validate=True) for blob in request.get('example_batches', [])])
        if batches and list(batches[0].fields) != config.get('input_fields', []):
            raise ValueError('example batch input fields disagree with the saved model')
        if batches and list(batches[0].arguments) != config.get('input_args', []):
            raise ValueError('example batch trailing arguments disagree with the saved model')
        if batches and (batches[0].shapes != config['input_shapes'] or batches[0].dtypes != config['input_dtypes']):
            raise ValueError('example batch inputs disagree with the model shapes or dtypes')
        if request['action'] == 'preflight':
            from .graph import preflight_model_graph
            source = Path(request['source_root'])
            with _cpu_capture():
                model = _model(source, config)
                example_inputs = _batch_inputs(batches[0]) if batches else _examples(config)
                result = preflight_model_graph(
                    model, example_inputs,
                    math_mode=config.get('math', 'fp32'), source_root=source, seed=config.get('seed', 7),
                    output_key=config.get('output_key'), output_index=config.get('output_index'),
                    forward_method=_capture_method(config),
                    allow_inplace=config.get('allow_inplace', False), dropout=config.get('dropout', 'error'),
                    cpu_device_branches=config.get('cpu_device_branches', False),
                    autograd_functions=config.get('autograd_functions', 'error'),
                    optimizer_name=config.get('optimizer_policy', {'name': 'sgd'})['name'],
                    mask_examples=(_batch_inputs(batch) for batch in batches[1:]) if batches else None,
                )
                if request.get('check_training') and config.get('mode') == 'training' and result.get('ok'):
                    from .graph import ModelGraphError, capture_model
                    try:
                        plan = capture_model(
                            model, example_inputs,
                            math_mode=config.get('math', 'fp32'), source_root=source,
                            seed=config.get('seed', 7),
                            output_key=config.get('output_key'), output_index=config.get('output_index'),
                            forward_method=_capture_method(config),
                            allow_inplace=config.get('allow_inplace', False),
                            dropout=config.get('dropout', 'error'),
                        )
                        _check_training_contract(plan, config)
                        if config.get('loss', 'mse') != 'mse':
                            plan['loss'] = config['loss']
                        if config.get('ignore_index') is not None:
                            plan['ignore_index'] = config['ignore_index']
                        loss_name = plan.get('loss_output') or (plan['outputs'][0] if len(plan['outputs']) == 1 else None)
                        if loss_name is None:
                            raise ValueError('training requires a single model output or output_key/output_index selection')
                        out_buf = plan['buffers'][loss_name]
                        if out_buf.get('dtype', 'f32') != 'f32':
                            raise ValueError(f"training loss requires an FP32 output tensor, got {out_buf.get('dtype')}")
                        if config.get('loss') == 'cross_entropy' and not out_buf.get('shape'):
                            raise ValueError('cross-entropy training requires a model output with a class dimension')
                        _check_example_targets(batches, plan, config)
                    except (ValueError, ModelGraphError) as exc:
                        result['errors'].append(str(exc))
                        result['ok'] = False
                return result
        with tempfile.TemporaryDirectory(prefix='oa-native-model-worker-') as d:
            root = Path(d)
            output = root / 'output'
            if request['action'] == 'compile':
                worker_started = time.perf_counter()
                emit('unpack', 'Unpacking repository sources on build worker', 'running')
                started = time.perf_counter()
                source = root / 'source'
                blob = base64.b64decode(request['source'], validate=True)
                unpack(blob, source)
                unpack_ms = (time.perf_counter()-started)*1000
                unpacked_files = sum(1 for p in source.rglob('*') if p.is_file())
                emit('unpack', 'Unpacking repository sources on build worker', 'done',
                     detail=f'{unpacked_files} file(s)', ms=unpack_ms)
                from openassembler.modelfront.graph import capture_model, extract_weights
                from openassembler.modelfront.kernels import build_bundle
                factory_ref = f"{config['entrypoint']}:{config['factory']}"
                emit('factory', 'Constructing model on CPU', 'running', detail=factory_ref)
                started = time.perf_counter()
                model = _model(source, config)
                factory_ms = (time.perf_counter()-started)*1000
                params = list(model.parameters())
                param_elems = sum(p.numel() for p in params)
                emit('factory', 'Constructing model on CPU', 'done',
                     detail=f'{factory_ref} · {len(params)} params ({param_elems:,} elems)', ms=factory_ms)
                shapes = config['input_shapes']
                dtypes = config.get('input_dtypes', ['f32'] * len(shapes))
                dtype_label = ', '.join(dtypes) if len(set(dtypes)) > 1 else (dtypes[0] if dtypes else 'f32')
                input_detail = f'{shapes} {dtype_label}' + (f' ({len(batches)} batch(es))' if batches else '')
                emit('inputs', 'Identifying & preparing typed input tensors', 'running', detail=input_detail)
                started = time.perf_counter()
                examples = _batch_inputs(batches[0]) if batches else _examples(config)
                examples_ms = (time.perf_counter()-started)*1000
                emit('inputs', 'Identifying & preparing typed input tensors', 'done',
                     detail=input_detail, ms=examples_ms)
                emit('capture', 'Capturing FX graph & deriving gradients', 'running', detail=config['mode'])
                started = time.perf_counter()
                with _cpu_capture():
                    plan = capture_model(
                        model,
                        examples,
                        math_mode=config['math'],
                        source_root=source,
                        allow_inplace=config.get('allow_inplace', False),
                        cpu_device_branches=config.get('cpu_device_branches', False),
                        dropout=config.get('dropout', 'error'),
                        seed=config.get('seed', 7),
                        output_key=config.get('output_key'),
                        output_index=config.get('output_index'),
                        forward_method=_capture_method(config),
                        mask_examples=(_batch_inputs(batch) for batch in batches[1:]) if batches else None,
                    )
                capture_ms = (time.perf_counter()-started)*1000
                _check_training_contract(plan, config)
                _apply_training_policy(plan, config)
                _check_example_targets(batches, plan, config)
                emit('capture', 'Capturing FX graph & deriving gradients', 'done',
                     detail=f"{len(plan.get('steps', []))} ops · {len(plan.get('parameters', []))} params · {config['mode']}",
                     ms=capture_ms)
                from .optimization import optimize_plan
                emit('plan', 'Planning graph storage & kernel schedule', 'running')
                started = time.perf_counter()
                plan = optimize_plan(plan, storage_views=config.get('storage_views', True),
                                     reuse_storage=config.get('reuse_storage', False),
                                     inference=config['mode'] == 'inference')
                if config.get('tensor_packing','separate') != 'separate':
                    plan['tensor_packing'] = config['tensor_packing']
                planning_ms = (time.perf_counter()-started)*1000
                emit('plan', 'Planning graph storage & kernel schedule', 'done',
                     detail=f"{len(plan.get('steps', []))} steps · {len(plan.get('buffers', {}))} buffers",
                     ms=planning_ms)
                emit('codegen', 'Assembling native SM80 A100 kernels', 'running')
                started = time.perf_counter()
                cache_dir=__import__('os').environ.get('OPENASSEMBLER_MODEL_CACHE')
                ledger = build_bundle(plan,extract_weights(model, plan),output,
                                      sass_listings=config.get('sass_listings', True),cache_dir=cache_dir)
                cache_result=json.loads((output/'model-cache-result.json').read_text()) if (output/'model-cache-result.json').is_file() else {'hit':False}
                bundle_ms = (time.perf_counter()-started)*1000
                cache_label = 'cache hit' if cache_result.get('hit') else 'cache miss'
                if isinstance(ledger, dict):
                    kernel_count = (len(ledger.get('kernels', {}))
                                    + len(ledger.get('tensor_kernels', {}))
                                    + len(ledger.get('custom_kernels', {})))
                else:
                    kernel_count = len(plan.get('steps', []))
                emit('codegen', 'Assembling native SM80 A100 kernels', 'done',
                     detail=f'{cache_label} · {kernel_count} kernel(s)', ms=bundle_ms)
                started = time.perf_counter()
                (output / 'model-source.zip').write_bytes(blob)
                model_only = request.get('model_only') is True
                (output / 'model.json').write_text(json.dumps({'schema': 1, 'backend': 'openassembler',
                    'config': config, 'source_root': request.get('source_root'), 'model_only': model_only,
                    'source_digest': request['source_digest']}, indent=2))
                metadata_ms = (time.perf_counter()-started)*1000
                # Native source discovery remains independent from the model
                # graph. CUDA/PTX/@kernel translation units are compiled by OA,
                # while host files stay in the retained source bundle.
                from openassembler.repository import native_candidates
                started = time.perf_counter()
                native = () if model_only else native_candidates(source, output)
                discovery_ms = (time.perf_counter()-started)*1000
                if native:
                    emit('repo_kernels', 'Compiling repository CUDA, PTX & Python kernels', 'running',
                         detail=f'{len(native)} source file(s)')
                    started = time.perf_counter()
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
                    emit('repo_kernels', 'Compiling repository CUDA, PTX & Python kernels', 'done',
                         detail=f'{len(native)} source file(s)', ms=repository_build_ms)
                else:
                    repository_build_ms = 0.0
                    emit('repo_kernels', 'Compiling repository CUDA, PTX & Python kernels', 'skipped',
                         detail='--model-only' if model_only else 'no standalone repository kernels')
                if request.get('verify'):
                    emit('verify', 'Verifying A100 execution vs CPU reference', 'running',
                         detail=f"{config['steps']} step(s)")
                    started = time.perf_counter()
                    report = _run(output, config, True, source, batches=batches)
                    validation_ms = (time.perf_counter()-started)*1000
                    checks = report.get('checks', [])
                    passed_checks = sum(1 for c in checks if c.get('passed', True))
                    emit('verify', 'Verifying A100 execution vs CPU reference',
                         'done' if report.get('passed', True) else 'failed',
                         detail=f'{passed_checks}/{len(checks)} check(s) passed', ms=validation_ms)
                else:
                    started = time.perf_counter()
                    report = {
                        'passed': True, 'verified': False, 'backend': 'openassembler',
                        'native_kernels': len(plan['steps']), 'source_native_files': len(native),
                        'input_source': 'example_batches' if batches else 'synthetic',
                        'example_batch_count': len(batches)}
                    validation_ms = (time.perf_counter()-started)*1000
                    emit('verify', 'Verifying A100 execution vs CPU reference', 'skipped',
                         detail='--verify not requested')
                report['model_only'] = model_only
                report['compile_stage_ms'] = {'source_unpack': unpack_ms, 'cpu_factory': factory_ms,
                    'cpu_examples': examples_ms, 'cpu_capture_autodiff': capture_ms,
                    'storage_planning': planning_ms, 'native_bundle_and_weights': bundle_ms,
                    'source_metadata': metadata_ms, 'repository_discovery': discovery_ms,
                    'repository_native_build': repository_build_ms, 'application_validation': validation_ms}
                report['compile_worker_total_ms'] = (time.perf_counter()-worker_started)*1000
                if plan.get('notes'):
                    report['notes'] = [*list(plan['notes']), *list(report.get('notes', []))]
                report['compile_stage_scope'] = 'non-overlapping worker-local phases; validation includes GPU work only when requested; excludes request transport, remote startup/wait, final report/archive publication; cache and source timings are nested inside native_bundle_and_weights'
                report['model_bundle_cache']={key:value for key,value in cache_result.items() if key!='native_ledger'}
                emit('package', 'Packaging model bundle & build report', 'running')
                pkg_started = time.perf_counter()
                files = {p.relative_to(output).as_posix(): p for p in output.rglob('*')
                         if p.is_file() and p.name != 'writer.lock'}
                reused = match_reusable_weights(output, request.get('available_weights'))
                if reused:
                    report['artifact_reuse'] = {'files': len(reused), 'bytes': sum(files[name].stat().st_size for name in reused)}
                report_path = output / 'model-build-report.json'
                report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
                files[report_path.name] = report_path
                if reused:
                    validate_artifact_size(files)
                    files = {name: path for name, path in files.items() if name not in reused}
                if artifact_output is None:
                    payload = {"artifacts": base64.b64encode(
                        pack_artifacts({name: path.read_bytes() for name, path in files.items()})).decode()}
                else:
                    payload = {"artifact_transfer": write_artifacts(files, artifact_output)}
                emit('package', 'Packaging model bundle & build report', 'done',
                     detail=f'{len(files)} artifact(s)' + (f', {len(reused)} weights reused' if reused else ''),
                     ms=(time.perf_counter()-pkg_started)*1000)
                return {**payload, 'report': report, **({'reused_weights': reused} if reused else {})}
            if request['action'] == 'run':
                unpack_artifacts(base64.b64decode(request['artifacts'], validate=True), output)
                return {'report': _run(output, config, bool(request.get('verify')), batches=batches)}
            raise ValueError('unknown native model request')
    except Exception as exc:
        if active_stage is not None and request.get('progress'):
            sid, slabel, sstart = active_stage
            from openassembler.ui.progress import emit_worker_stage
            brief = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
            emit_worker_stage(sid, slabel, 'failed', detail=brief,
                              ms=(time.perf_counter() - sstart) * 1000)
        traceback.print_exc()
        return {'error': f'native model {request.get("action", "request")} failed: {type(exc).__name__}: {exc}'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--artifact-output', type=Path)
    args = parser.parse_args()
    wrapper = Path(__file__).resolve().parents[2] / 'env/cuda.sh'
    request = json.loads(args.request.read_text())
    if request['action'] != 'preflight' and wrapper.is_file():
        wrapper.chmod(wrapper.stat().st_mode | 0o100)
    args.result.write_text(json.dumps(process(request, artifact_output=args.artifact_output), allow_nan=False))


if __name__ == '__main__':
    main()
