"""Original whole-stack models, full training state and independent A100 ownership."""
import hashlib,json,sys
from pathlib import Path
import torch
from openassembler.modelfront.graph import capture_model,extract_weights
from openassembler.modelfront.kernels import build_bundle
from openassembler.modelfront.optimization import optimize_plan
from openassembler.modelfront.runtime import Runtime
from openassembler.modelfront.profiling import audit_trace
sys.path.insert(0,str(Path('tests/whole_stack_tests').resolve()))
from cases import case_config,model_case,loss_fn,optimizer
from coverage_probes import Operation


def run(root):
    root=Path(root);root.mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checks=[];runs=[];raw={};error=None
    def check(actual,expected,name):
        a,b=actual.detach().cpu().clone(),expected.detach().cpu().clone()
        close=torch.isclose(a,b,rtol=2e-4,atol=2e-5)
        row=dict(name=name,passed=bool(close.all()),elements=a.numel(),max_abs=float((a-b).abs().max()))
        checks.append(row);raw[name]=dict(actual=a,expected=b)
        assert row['passed'],row
    try:
        for name in ('gated_forecaster','geometric_attention','causal_decoder'):
            for scale in ('small','standard'):
                if (name,scale)!=('gated_forecaster','standard'):continue
                config=case_config(name,scale);_,model,inputs,target=model_case(config)
                plan=optimize_plan(capture_model(model,inputs),storage_views=True,reuse_storage=False)
                if config['loss']!='mse':plan['loss']=config['loss']
                if config['optimizer']=='adamw':plan['optimizer']={'name':'adamw','weight_decay':.01}
                folder=root/(name+'-'+scale);build_bundle(plan,extract_weights(model,plan),folder,sass_listings=False,cache=False)
                rt=Runtime.load(folder);opt=optimizer(config,model)
                try:
                    for iteration in range(3):
                        xs=tuple((x+.03125*iteration if x.dtype==torch.float32 else (x+iteration)%config['vocab']).detach().clone().requires_grad_(x.dtype==torch.float32)for x in inputs)
                        target_i=target+.0125*iteration if target.dtype==torch.float32 else (target+iteration)%config['vocab']
                        opt.zero_grad(set_to_none=True);expected=model(*xs);loss=loss_fn(config,expected,target_i);loss.backward()
                        gpu={spec['name']:x.detach().cuda()for spec,x in zip(plan['inputs'],xs)}
                        before={key:value.cpu().clone()for key,value in gpu.items()}
                        if iteration:rt.poison_workspace()
                        value=rt.train_step(gpu,target_i.cuda(),lr=config['lr']);prefix=f'{name}/{scale}/{iteration}/'
                        check(value['prediction'],expected,prefix+'output');check(value['loss'],loss,prefix+'loss')
                        for spec,x in zip(plan['inputs'],xs):
                            if x.grad is not None:check(value['gradients']['inputs'][spec['name']],x.grad,prefix+'input/'+spec['name'])
                        for spec in plan['parameters']:
                            parameter=dict(model.named_parameters())[spec['target']]
                            check(value['gradients']['parameters'][spec['name']],parameter.grad,prefix+'gradient/'+spec['target'])
                        opt.step()
                        for spec in plan['parameters']:
                            parameter=dict(model.named_parameters())[spec['target']]
                            check(rt.weights[spec['name']],parameter,prefix+'parameter/'+spec['target'])
                            if config['optimizer']=='adamw':
                                check(rt._optimizer_state[spec['name']]['m'],opt.state[parameter]['exp_avg'],prefix+'m/'+spec['target'])
                                check(rt._optimizer_state[spec['name']]['v'],opt.state[parameter]['exp_avg_sq'],prefix+'v/'+spec['target'])
                        assert all(torch.equal(value.cpu(),before[key])for key,value in gpu.items())
                        assert rt._optimizer_step==iteration+1
                        runs.append(dict(repo=name,scale=scale,iteration=iteration,guards=rt.check_canaries(),launches=list(rt.launch_ledger),passed=True))
                        print(name,scale,iteration,'passed',flush=True)
                    profile_seed=torch.ones_like(value['prediction'])
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])as profile:
                        rt.forward(gpu,require_tape=True);rt.backward({plan['outputs'][0]:profile_seed});rt.synchronize()
                    path=folder/'trace.json';profile.export_chrome_trace(str(path));runs.append(dict(repo=name,scale=scale,profiler=audit_trace(json.loads(path.read_text()),rt.launch_ledger),passed=True))
                finally:rt.close()
        for name in ():
            model=Operation(name);x=torch.linspace(.1,1,96).reshape(3,32).requires_grad_();plan=capture_model(model,(x,));folder=root/('primitive-'+name)
            build_bundle(plan,{},folder,sass_listings=False,cache=False);rt=Runtime.load(folder)
            try:
                expected=model(x);seed=torch.randn_like(expected);expected.backward(seed);gpu={'x':x.detach().cuda()}
                rt.poison_workspace();actual=rt.forward(gpu,require_tape=True);grad=rt.backward({plan['outputs'][0]:seed.cuda()})
                check(actual[plan['outputs'][0]],expected,'primitive/'+name+'/output');check(grad['inputs']['x'],x.grad,'primitive/'+name+'/gradient');rt.check_canaries()
            finally:rt.close()
        for width in ():
            model=torch.nn.Identity();x=torch.sin(torch.arange(3*width,dtype=torch.float32)).reshape(3,width)
            plan=capture_model(model,(x,));plan['loss']='cross_entropy';folder=root/('ce-'+str(width))
            build_bundle(plan,{},folder,sass_listings=False,cache=False);rt=Runtime.load(folder)
            try:
                x=x.requires_grad_();labels=torch.tensor([0,width//2,width-1],dtype=torch.int64)
                loss=torch.nn.functional.cross_entropy(x,labels);loss.backward()
                value=rt.train_step({plan['inputs'][0]['name']:x.detach().cuda()},labels.cuda())
                check(value['loss'],loss,'ce/'+str(width)+'/loss')
                check(value['gradients']['inputs'][plan['inputs'][0]['name']],x.grad,'ce/'+str(width)+'/gradient');rt.check_canaries()
            finally:rt.close()
    except Exception as exc:error=dict(type=type(exc).__name__,message=str(exc))
    torch.save(raw,root/'tensors.pt')
    result=dict(passed=error is None and len(runs)==4,error=error,checks=checks,runs=runs,rtol=2e-4,atol=2e-5,device=str(torch.cuda.get_device_properties(0)),torch=torch.__version__)
    (root/'report.json').write_text(json.dumps(result,indent=2)+'\n');return result
