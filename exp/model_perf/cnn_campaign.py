"""Whole-stack CNN optimization with frozen models and complete training gates."""
from contextlib import ExitStack
import copy
from hashlib import sha256
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import torch

from exp.ml_suite.common import paired
from exp.model_perf.campaign import environment
from exp.model_perf.cnn_reductions import enable
from openassembler.modelfront import kernels, runtime
from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.profiling import audit_profile
from openassembler.modelfront.reference import CPUReference


class PTXRuntime(runtime.Runtime):
    """Research control executing identical emitted PTX through ptxas."""

    def _initialize(self, device):
        loaded = self._module is not None
        super()._initialize(device)
        if loaded:
            return
        from openassembler import build
        from openassembler.container.cubin import text_words, regcount
        from hashlib import sha256
        binary = build.ptxas_build((self.root/'sources/native.ptx').read_text(), 'sm_80')
        (self.root.parent/(self.root.name+'-ptxas-control.cubin')).write_bytes(binary)
        module = self._driver.load(binary)
        self._tensor_modules.append(module)
        for name in self.kernels:
            self._functions[name] = self._driver.function(module, name)
        self.control = {'cubin_sha256': sha256(binary).hexdigest(),
                        'kernels': {name: {'registers': regcount(binary, name),
                                         'text_sha256': sha256(b''.join(word.to_bytes(16,'little') for word in text_words(binary,name))).hexdigest()}
                                    for name in self.kernels}}

    def _launch(self, kernel, inputs, output, **options):
        super()._launch(kernel, inputs, output, **options)
        self.launches[-1].update(compiled_by='ptxas', cubin_sha256=self.control['cubin_sha256'],
                                text_sha256=self.control['kernels'][kernel.name]['text_sha256'])


def snapshot(run, result):
    return {'prediction': result['prediction'], 'loss': result['loss'].reshape(()),
            **{'input/' + name: x for name, x in result['gradients']['inputs'].items()},
            **{'gradient/' + name: x for name, x in result['gradients']['parameters'].items()},
            **{'weight/' + name: x for name, x in run.weights.items()}}


def main(phase, scale, directory):
    sys.path.insert(0, str(Path('tests/whole_stack_tests').resolve()))
    from cases import case_config, model_case
    from gpu_worker import snapshot_torch, optimizer

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    torch.cuda.set_stream(stream)
    matrix = phase == 'matrix-model'
    config = case_config('residual_regression' if matrix else 'cnn_energy', scale)
    _, model, samples, target = model_case(config)
    plan = optimize_plan(capture_model(model, samples, math_mode='fp32'), storage_views=True, reuse_storage=False)
    weights = extract_weights(model, plan)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    runtimes, build_seconds = {}, {}
    for arm in ('incumbent', 'candidate'):
        with ExitStack() as stack:
            if arm == 'incumbent':
                from openassembler.modelfront import kernels_conv_reductions, kernels_register_matmul
                module = kernels_register_matmul if matrix else kernels_conv_reductions
                stack.enter_context(patch.object(module, 'select', lambda base: base))
            if arm == 'candidate' and phase == 'cnn-reductions':
                enable(stack)
            before = perf_counter()
            kernels.build_bundle(plan, weights, directory/arm, sass_listings=True, cache=False)
            build_seconds[arm] = perf_counter() - before
            runtimes[arm] = runtime.Runtime.load(directory/arm)
            runtimes[arm+'_ptxas'] = PTXRuntime.load(directory/arm)

    cpu = copy.deepcopy(model)
    cpu_optimizer = optimizer(config, cpu)
    gpu = {key: copy.deepcopy(model).cuda() for key in ('eager', 'inductor')}
    optimizers = {key: optimizer(config, obj) for key, obj in gpu.items()}
    forwards = {'eager': gpu['eager'], 'inductor': torch.compile(gpu['inductor'], backend='inductor', fullgraph=True, dynamic=False)}
    inputs = {plan['inputs'][0]['name']: samples[0].cuda()}
    torch_input = samples[0].cuda().requires_grad_()
    gpu_target = target.cuda()
    checks = []
    for i in range(4):
        _, _, batch, y = model_case(config, 281126 + i*103)
        x = batch[0].requires_grad_()
        truth = snapshot_torch(cpu, (x,), y, config, cpu_optimizer, cpu)
        inputs[plan['inputs'][0]['name']].copy_(x.detach())
        with torch.no_grad():torch_input.copy_(x.detach())
        gpu_target.copy_(y)
        for arm, obj in runtimes.items():
            if i:obj.poison_workspace()
            result = obj.train_step(inputs, gpu_target, config['lr'])
            obj.synchronize()
            actual = snapshot(obj, result)
            wanted = {'prediction': truth['prediction'], 'loss': truth['loss'].reshape(()),
                      'input/' + plan['inputs'][0]['name']: truth['input_gradient.0']}
            for spec in plan['parameters']:
                wanted['gradient/' + spec['name']] = truth['gradient.' + spec['target']]
                wanted['weight/' + spec['name']] = truth['parameter.' + spec['target']]
            for field, value in actual.items():
                got, expected = value.detach().cpu(), wanted[field]
                close = torch.isclose(got, expected, rtol=2e-4, atol=2e-5)
                row = {'arm': arm, 'iteration': i, 'field': field, 'mismatches': int((~close).sum()),
                       'max_abs': float((got-expected).abs().max()), 'elements': got.numel(),
                       'actual_sha256': sha256(got.numpy().tobytes()).hexdigest(),
                       'expected_sha256': sha256(expected.numpy().tobytes()).hexdigest()}
                checks.append(row)
                assert bool(close.all()), row
            obj.check_canaries()
            assert torch.equal(inputs[plan['inputs'][0]['name']].cpu(), x.detach())
            assert torch.equal(gpu_target.cpu(), y)
            state = obj.optimizer_state_dict()
            assert state['step'] == i+1 and not state['moments']
            if i == 0:
                torch.save({'actual': {key: v.detach().cpu() for key, v in actual.items()}, 'expected': wanted}, directory/f'{arm}-state.pt')
        for arm in gpu:
            gx = x.detach().cuda().requires_grad_()
            actual = snapshot_torch(gpu[arm], (gx,), y.cuda(), config, optimizers[arm], forwards[arm])
            for field, expected in truth.items():
                torch.testing.assert_close(actual[field], expected, rtol=2e-4, atol=2e-5)

    def step(arm):
        return runtimes[arm].train_step(inputs, gpu_target, config['lr'])

    functions = {arm: (lambda arm=arm: step(arm)) for arm in runtimes}
    for arm, model_gpu in gpu.items():
        def train(arm=arm, obj=model_gpu):
            optimizers[arm].zero_grad(set_to_none=True)
            torch_input.grad = None
            pred = forwards[arm](torch_input)
            torch.nn.functional.mse_loss(pred, gpu_target).backward()
            optimizers[arm].step()
        functions[arm] = train
    # Fresh complete-state replay checks use copied original parameters. The
    # captured work must reread inputs and fully replace poisoned intermediates.
    graphs, results = {}, {}
    for arm, obj in runtimes.items():
        for name, value in obj.weights.items():value.copy_(weights[name])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results[arm] = step(arm)
        graphs[arm] = graph
    reference = CPUReference(plan, weights)
    for i in range(4):
        _, _, batch, y = model_case(config, 817513 + i*107)
        inputs[plan['inputs'][0]['name']].copy_(batch[0])
        with torch.no_grad():torch_input.copy_(batch[0])
        gpu_target.copy_(y)
        expected = reference.train_step({plan['inputs'][0]['name']: batch[0]}, y, config['lr'])
        wanted = snapshot(reference, expected)
        for arm, obj in runtimes.items():
            with torch.cuda.stream(torch.cuda.default_stream()):
                torch.cuda._sleep(10000000)
            obj.poison_workspace()
            graphs[arm].replay()
            obj.synchronize()
            actual = snapshot(obj, results[arm])
            for field, value in actual.items():
                got, truth = value.detach().cpu(), wanted[field]
                close = torch.isclose(got, truth, rtol=2e-4, atol=2e-5)
                row = {'arm': arm, 'iteration': i+4, 'field': field, 'mismatches': int((~close).sum()),
                       'max_abs': float((got-truth).abs().max()), 'elements': got.numel(), 'graph_replay': True,
                       'actual_sha256': sha256(got.numpy().tobytes()).hexdigest(),
                       'expected_sha256': sha256(truth.numpy().tobytes()).hexdigest()}
                checks.append(row)
                assert bool(close.all()), row
            obj.check_canaries()
            assert torch.equal(inputs[plan['inputs'][0]['name']].cpu(), batch[0])
            assert torch.equal(gpu_target.cpu(), y)
            if i == 0:
                torch.save({'actual': {key: v.detach().cpu() for key, v in actual.items()}, 'expected': wanted}, directory/f'{arm}-replay-state.pt')
    audits = {}
    for arm, obj in runtimes.items():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            torch.cuda.synchronize()
            step(arm)
            obj.synchronize()
        audits[arm] = audit_profile(prof, obj.launch_ledger)
    def reset_parameters():
        with torch.no_grad():
            for obj in runtimes.values():
                for name, value in obj.weights.items():value.copy_(weights[name])
            for obj in gpu.values():
                parameters = dict(obj.named_parameters())
                for spec in plan['parameters']:parameters[spec['target']].copy_(weights[spec['name']])
    reset_parameters()
    # Match the report's complete direct-dispatch boundary independently of the
    # resident graph intervals. Keep all raw samples and randomized orders.
    rng = random.Random(1729)
    direct = {arm: [] for arm in functions}
    orders = []
    for _ in range(15):
        order = list(functions)
        rng.shuffle(order)
        orders.append(order)
        for arm in order:
            torch.cuda.synchronize()
            before = perf_counter()
            functions[arm]()
            torch.cuda.synchronize()
            direct[arm].append((perf_counter()-before)*1000)
    reset_parameters()
    graphs = paired(functions, repeats=3, samples=15, rounds=3, bound_runtimes=runtimes)
    record = {'passed': True, 'phase': phase, 'config': config, 'environment': environment(),
              'plan': plan, 'build_seconds': build_seconds, 'checks': checks, 'audits': audits,
              'direct_ms': direct, 'direct_orders': orders,
              'direct_median_ms': {arm: statistics.median(values) for arm, values in direct.items()},
              'resident_graph': graphs, 'ledgers': {arm: obj.ledger for arm, obj in runtimes.items()},
              'ptxas_controls': {arm: obj.control for arm, obj in runtimes.items() if isinstance(obj, PTXRuntime)}}
    (directory/'result.json').write_text(json.dumps(record, indent=2))
    for obj in runtimes.values():obj.close()


def run(phase):
    rows = []
    for scale in ('small', 'standard'):
        directory = Path('results')/scale
        directory.mkdir(parents=True, exist_ok=True)
        with (directory/'worker.log').open('w') as log:
            worker = subprocess.run([sys.executable, '-m', 'exp.model_perf.cnn_campaign', phase, scale, str(directory)],
                                    stdout=log, stderr=subprocess.STDOUT, timeout=650)
        assert worker.returncode == 0, (directory/'worker.log').read_text()[-10000:]
        rows.append(json.loads((directory/'result.json').read_text()))
        Path('results/result.json').write_text(json.dumps({'passed': False, 'rows': rows}, indent=2))
    Path('results/result.json').write_text(json.dumps({'passed': True, 'rows': rows}, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
