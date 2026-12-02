"""Original unchanged ragged models, complete training state and native ownership."""
import json
from pathlib import Path
import sys
import time
import torch
from openassembler.modelfront.graph import capture_model, extract_weights
from openassembler.modelfront.kernels import build_bundle
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.runtime import Runtime
from openassembler.modelfront.profiling import audit_trace

sys.path.insert(0, str(Path('tests/whole_stack_tests').resolve()))
from cases import case_config, model_case, loss_fn, optimizer


def run(root):
    root = Path(root); root.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checks, runs, raw, error = [], [], {}, None

    def check(actual, expected, name):
        a, b = actual.detach().cpu().clone(), expected.detach().cpu().clone()
        close = torch.isclose(a, b, rtol=2e-4, atol=2e-5)
        row = dict(name=name, passed=bool(close.all()), elements=a.numel(), max_abs=float((a-b).abs().max()))
        checks.append(row); raw[name] = dict(actual=a, expected=b)
        assert row['passed'], row

    try:
        for scale in ('small', 'standard'):
            config = case_config('ragged_recommender', scale)
            _, model, inputs, target = model_case(config)
            plan = optimize_plan(capture_model(model, inputs), storage_views=True, reuse_storage=False)
            plan['optimizer'] = {'name': 'adamw', 'weight_decay': .01}
            folder = root / scale
            build_bundle(plan, extract_weights(model, plan), folder, sass_listings=False, cache=False)
            rt = Runtime.load(folder); opt = optimizer(config, model)
            try:
                for iteration in range(3):
                    ids = (inputs[0] + iteration) % config['vocab']
                    offsets = inputs[1].clone()
                    if iteration:
                        # Preserve exact captured extents while exercising changed/empty bags.
                        offsets[1:-1] = (offsets[1:-1] + torch.arange(len(offsets)-2)%3-1).clamp(0, len(ids))
                        offsets[1:-1] = offsets[1:-1].sort().values
                    xs = (ids, offsets)
                    target_i = target + .0125*iteration
                    opt.zero_grad(set_to_none=True)
                    expected = model(*xs); loss = loss_fn(config, expected, target_i); loss.backward()
                    gpu = {spec['name']: x.cuda() for spec, x in zip(plan['inputs'], xs)}
                    before = {key: value.cpu().clone() for key, value in gpu.items()}
                    if iteration: rt.poison_workspace()
                    torch.cuda.synchronize(); start = time.perf_counter()
                    value = rt.train_step(gpu, target_i.cuda(), lr=config['lr'])
                    rt.synchronize(); elapsed = time.perf_counter()-start
                    prefix = f'{scale}/{iteration}/'
                    check(value['prediction'], expected, prefix+'output')
                    check(value['loss'], loss, prefix+'loss')
                    for spec in plan['parameters']:
                        parameter = dict(model.named_parameters())[spec['target']]
                        check(value['gradients']['parameters'][spec['name']], parameter.grad, prefix+'gradient/'+spec['target'])
                    assert value['gradients']['inputs'] == {}
                    opt.step()
                    for spec in plan['parameters']:
                        parameter = dict(model.named_parameters())[spec['target']]
                        check(rt.weights[spec['name']], parameter, prefix+'parameter/'+spec['target'])
                        check(rt._optimizer_state[spec['name']]['m'], opt.state[parameter]['exp_avg'], prefix+'m/'+spec['target'])
                        check(rt._optimizer_state[spec['name']]['v'], opt.state[parameter]['exp_avg_sq'], prefix+'v/'+spec['target'])
                    assert all(torch.equal(value.cpu(), before[key]) for key, value in gpu.items())
                    assert rt._optimizer_step == iteration+1
                    guards = rt.check_canaries(); assert guards['passed'], guards
                    runs.append(dict(scale=scale, iteration=iteration, guards=guards, launches=list(rt.launch_ledger),
                                     direct_observation_seconds=elapsed, passed=True))
                    print(scale, iteration, 'passed', elapsed, flush=True)
                seed = torch.ones_like(value['prediction'])
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                    rt.forward(gpu, require_tape=True)
                    rt.backward({plan['outputs'][0]: seed}); rt.synchronize()
                path = folder/'trace.json'; profile.export_chrome_trace(str(path))
                audit = audit_trace(json.loads(path.read_text()), rt.launch_ledger)
                assert audit['passed'], audit
                runs.append(dict(scale=scale, profiler=audit, passed=True))
            finally:
                rt.close()
        # Hardware primitives independently cover both modes, offset spellings,
        # duplicate rows, empty bags, non-warp widths and inactive tail threads.
        for mode in ('sum', 'mean'):
            for last in (False, True):
                class Primitive(torch.nn.Module):
                    def __init__(self):
                        super().__init__(); self.weight = torch.nn.Parameter(torch.randn(19, 35)*.2)
                    def forward(self, indices, offsets):
                        return torch.nn.functional.embedding_bag(indices, self.weight, offsets, mode=mode, include_last_offset=last)
                model = Primitive()
                ids = torch.tensor([18, 1, 1, 18, 1, 3, 3, 1, 0])
                offsets = torch.tensor([0, 0, 3, 3, 8, 9, 9] if last else [0, 0, 3, 3, 8, 9])
                plan = optimize_plan(capture_model(model, (ids, offsets)), storage_views=True, reuse_storage=True)
                folder = root / f'{mode}-{last}'
                build_bundle(plan, extract_weights(model, plan), folder, sass_listings=False, cache=False)
                rt = Runtime.load(folder)
                try:
                    expected = model(ids, offsets); seed = torch.randn_like(expected); expected.backward(seed)
                    gpu = {'indices': ids.cuda(), 'offsets': offsets.cuda()}
                    rt.forward(gpu); rt.poison_workspace()
                    actual = rt.forward(gpu, require_tape=True)
                    gradients = rt.backward({plan['outputs'][0]: seed.cuda()})
                    check(actual[plan['outputs'][0]], expected, f'{mode}-{last}/output')
                    check(gradients['parameters']['parameter:weight'], model.weight.grad, f'{mode}-{last}/gradient')
                    guards = rt.check_canaries(); assert guards['passed']
                    assert torch.equal(gpu['indices'].cpu(), ids) and torch.equal(gpu['offsets'].cpu(), offsets)
                    runs.append(dict(primitive=f'{mode}-{last}', guards=guards, launches=list(rt.launch_ledger), passed=True))
                finally: rt.close()
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        import traceback
        traceback.print_exc()
    finally:
        torch.save(raw, root/'tensors.pt')
        report = dict(passed=error is None, error=error, checks=checks, runs=runs, rtol=2e-4, atol=2e-5,
                      device=str(torch.cuda.get_device_properties(0)), torch=torch.__version__)
        (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    if error: raise RuntimeError(error)
