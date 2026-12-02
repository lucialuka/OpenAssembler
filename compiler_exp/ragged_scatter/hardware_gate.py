"""Paired original-model training, exact tiny gradients, launch ownership and timing."""
import copy
import json
from pathlib import Path
import statistics
import sys
import time
import torch

from openassembler.modelfront.graph import capture_model,extract_weights
from openassembler.modelfront.kernels import build_bundle
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.profiling import audit_trace
from openassembler.modelfront.runtime import Runtime

sys.path.insert(0,str(Path('tests/whole_stack_tests').resolve()))
from cases import case_config,model_case,loss_fn,optimizer


def run(root):
    root=Path(root);root.mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checks,runs,raw,timings=[],[],{},[];error=None

    def check(actual,expected,name,exact=False):
        a,b=actual.detach().cpu().clone(),expected.detach().cpu().clone()
        torch.testing.assert_close(a,b,rtol=0 if exact else 2e-4,atol=0 if exact else 2e-5)
        row=dict(name=name,passed=True,elements=a.numel(),max_abs=float((a-b).abs().max()),exact=exact)
        checks.append(row);raw[name]=dict(actual=a,expected=b)

    try:
        for scale in ('small','standard'):
            config=case_config('ragged_recommender',scale)
            _,base_model,inputs,target=model_case(config)
            runtimes={}
            try:
                for variant in ('deterministic','scatter_cas'):
                    model=copy.deepcopy(base_model)
                    captured=capture_model(model,inputs)
                    if variant=='deterministic':captured.pop('ragged_gradient',None)
                    else:captured['ragged_gradient']='scatter_cas'
                    plan=optimize_plan(captured,storage_views=True,reuse_storage=False)
                    plan['optimizer']={'name':'adamw','weight_decay':.01}
                    folder=root/(scale+'-'+variant)
                    build_bundle(plan,extract_weights(model,plan),folder,sass_listings=False,cache=False)
                    rt=Runtime.load(folder);runtimes[variant]=rt;opt=optimizer(config,model)
                    for iteration in range(3):
                        ids=(inputs[0]+iteration)%config['vocab'];offsets=inputs[1].clone()
                        if iteration:
                            offsets[1:-1]=(offsets[1:-1]+torch.arange(len(offsets)-2)%3-1).clamp(0,len(ids))
                            offsets[1:-1]=offsets[1:-1].sort().values
                        xs=(ids,offsets);target_i=target+.0125*iteration
                        opt.zero_grad(set_to_none=True);expected=model(*xs);loss=loss_fn(config,expected,target_i);loss.backward()
                        gpu={spec['name']:x.cuda()for spec,x in zip(plan['inputs'],xs)}
                        before={key:value.cpu().clone()for key,value in gpu.items()}
                        if iteration:rt.poison_workspace()
                        value=rt.train_step(gpu,target_i.cuda(),lr=config['lr']);prefix=f'{scale}/{variant}/{iteration}/'
                        check(value['prediction'],expected,prefix+'output');check(value['loss'],loss,prefix+'loss')
                        for spec in plan['parameters']:
                            parameter=dict(model.named_parameters())[spec['target']]
                            check(value['gradients']['parameters'][spec['name']],parameter.grad,prefix+'gradient/'+spec['target'])
                        assert value['gradients']['inputs']=={};opt.step()
                        for spec in plan['parameters']:
                            parameter=dict(model.named_parameters())[spec['target']]
                            check(rt.weights[spec['name']],parameter,prefix+'parameter/'+spec['target'])
                            check(rt._optimizer_state[spec['name']]['m'],opt.state[parameter]['exp_avg'],prefix+'m/'+spec['target'])
                            check(rt._optimizer_state[spec['name']]['v'],opt.state[parameter]['exp_avg_sq'],prefix+'v/'+spec['target'])
                        assert all(torch.equal(value.cpu(),before[key])for key,value in gpu.items())
                        assert rt._optimizer_step==iteration+1
                        guards=rt.check_canaries();assert guards['passed']
                        runs.append(dict(scale=scale,variant=variant,iteration=iteration,guards=guards,launches=list(rt.launch_ledger),passed=True))
                    seed=torch.ones_like(value['prediction'])
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])as profile:
                        rt.forward(gpu,require_tape=True);rt.backward({plan['outputs'][0]:seed});rt.synchronize()
                    path=folder/'trace.json';profile.export_chrome_trace(str(path));audit=audit_trace(json.loads(path.read_text()),rt.launch_ledger)
                    assert audit['passed'];runs.append(dict(scale=scale,variant=variant,profiler=audit,passed=True))
                # Pair same retained shapes, input values and current weights.
                # lr=0 preserves parameters while optimizer arithmetic still runs.
                # All timers include direct host dispatch/validation/synchronization.
                gpu={spec['name']:x.cuda()for spec,x in zip(plan['inputs'],inputs)};gpu_target=target.cuda()
                samples={name:[]for name in runtimes}
                for _ in range(3):
                    for rt in runtimes.values():rt.train_step(gpu,gpu_target,lr=0);rt.synchronize()
                for sample in range(9):
                    order=('deterministic','scatter_cas')if sample%2==0 else('scatter_cas','deterministic')
                    for name in order:
                        rt=runtimes[name];rt.synchronize();start=time.perf_counter()
                        rt.train_step(gpu,gpu_target,lr=0);rt.synchronize()
                        samples[name].append((time.perf_counter()-start)*1000)
                summaries={name:dict(samples_ms=values,median_ms=statistics.median(values),min_ms=min(values),max_ms=max(values))for name,values in samples.items()}
                speedup=summaries['deterministic']['median_ms']/summaries['scatter_cas']['median_ms']
                timings.append(dict(scale=scale,variants=summaries,speedup=speedup,warmup=3,samples=9,
                                    scope='complete native direct training step, lr=0, resident inputs, host validation/dispatch and synchronization included; compilation/allocation/transfers excluded'))
                print(scale,'passed; full-step speedup',speedup,flush=True)
            finally:
                for rt in runtimes.values():rt.close()
        for mode in ('sum','mean'):
            for last in (False,True):
                class Primitive(torch.nn.Module):
                    def __init__(self):
                        super().__init__();self.weight=torch.nn.Parameter(torch.randn(19,35)*.2)
                    def forward(self,indices,offsets):
                        return torch.nn.functional.embedding_bag(indices,self.weight,offsets,mode=mode,include_last_offset=last)
                model=Primitive();ids=torch.tensor([18,1,1,18,1,3,3,1,0])
                offsets=torch.tensor([0,0,3,3,8,9,9]if last else[0,0,3,3,8,9])
                plan=optimize_plan(capture_model(model,(ids,offsets)),storage_views=True,reuse_storage=True)
                plan['ragged_gradient']='scatter_cas'
                folder=root/f'primitive-{mode}-{last}';build_bundle(plan,extract_weights(model,plan),folder,sass_listings=False,cache=False)
                rt=Runtime.load(folder)
                try:
                    expected=model(ids,offsets);seed=torch.randn_like(expected);expected.backward(seed)
                    gpu={'indices':ids.cuda(),'offsets':offsets.cuda()}
                    rt.forward(gpu);rt.poison_workspace();actual=rt.forward(gpu,require_tape=True)
                    gradients=rt.backward({plan['outputs'][0]:seed.cuda()})
                    check(actual[plan['outputs'][0]],expected,f'primitive-{mode}-{last}/output')
                    check(gradients['parameters']['parameter:weight'],model.weight.grad,f'primitive-{mode}-{last}/gradient')
                    guards=rt.check_canaries();assert guards['passed']
                    runs.append(dict(primitive=f'{mode}-{last}',guards=guards,passed=True))
                finally:rt.close()
        for mode in ('sum','mean'):
            class Tiny(torch.nn.Module):
                def __init__(self):
                    super().__init__();self.weight=torch.nn.Parameter(torch.ones(5,3))
                def forward(self,indices,offsets):
                    return torch.nn.functional.embedding_bag(indices,self.weight,offsets,mode=mode,include_last_offset=True)
            model=Tiny();ids=torch.tensor([1,1,2,1]);offsets=torch.tensor([0,0,2,4,4])
            tiny=torch.finfo(torch.float32).tiny
            seed=torch.tensor([[0,0,0],[tiny/4,-tiny/2,tiny/8],[tiny/8,tiny/4,-tiny/8],[0,0,0]])
            model(ids,offsets).backward(seed)
            plan=capture_model(model,(ids,offsets));plan['ragged_gradient']='scatter_cas';folder=root/f'tiny-{mode}'
            build_bundle(plan,extract_weights(model,plan),folder,sass_listings=False,cache=False);rt=Runtime.load(folder)
            try:
                gpu={'indices':ids.cuda(),'offsets':offsets.cuda()}
                rt.forward(gpu)
                for iteration in range(2):
                    rt.poison_workspace();rt.forward(gpu,require_tape=True)
                    gradients=rt.backward({plan['outputs'][0]:seed.cuda()})
                    check(gradients['parameters']['parameter:weight'],model.weight.grad,f'tiny-{mode}/{iteration}/gradient',True)
                    guards=rt.check_canaries();assert guards['passed']
                    runs.append(dict(tiny=mode,iteration=iteration,guards=guards,passed=True))
            finally:rt.close()
    except Exception as exc:
        import traceback
        traceback.print_exc();error=dict(type=type(exc).__name__,message=str(exc))
    finally:torch.save(raw,root/'tensors.pt')
    report=dict(passed=error is None,error=error,checks=checks,runs=runs,timings=timings,rtol=2e-4,atol=2e-5,
                device=str(torch.cuda.get_device_properties(0)),torch=torch.__version__)
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if error:raise RuntimeError(error)
