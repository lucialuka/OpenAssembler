"""Isolated-process, correctness-first A100 diagnostic worker."""
from pathlib import Path
import argparse
import collections
import copy
import ctypes as C
import hashlib
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import traceback
import torch
from cases import CONFIG,case_config,model_case,kernel_cases,public_kernel_contract,loss_fn,optimizer,tensor_contract

def sha(data):return hashlib.sha256(data).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+'\n')
def command(args):
    p=subprocess.run(args,capture_output=True,text=True,timeout=90)
    return {'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
def environment():
    import triton,openassembler
    from openassembler.gpu.cuda_driver import Driver
    props=torch.cuda.get_device_properties(0)
    return {'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
            'oa':openassembler.__version__,'triton':triton.__version__,'cuda_runtime':torch.version.cuda,
            'gpu':props.name,'gpu_memory_bytes':props.total_memory,'compute_capability':[props.major,props.minor],
            'driver':vars(Driver().info()),'nvcc':command(['nvcc','--version']),
            'ptxas':command(['ptxas','--version']),'nvidia_smi':command(['nvidia-smi']),
            'math_policy':CONFIG['precision'],'tf32':False}
def check(actual,expected,label,model=False):
    a=actual.detach().cpu().double();b=expected.detach().cpu().double()
    good=torch.isclose(a,b,rtol=CONFIG['model_rtol' if model else 'kernel_rtol'],
                       atol=CONFIG['model_atol' if model else 'kernel_atol'])
    error=(a-b).abs();finite=error[torch.isfinite(error)]
    return {'name':label,'passed':bool(good.all()),'elements':a.numel(),
            'mismatches':int((~good).sum()),'max_abs_finite':float(finite.max()) if finite.numel() else None}
def summary(values):
    ordered=sorted(values)
    def q(f):
        at=(len(ordered)-1)*f;lo=int(at);hi=min(lo+1,len(ordered)-1)
        return ordered[lo]+(ordered[hi]-ordered[lo])*(at-lo)
    return {'median':statistics.median(values),'min':min(values),'max':max(values),
            'p10':q(.1),'p90':q(.9),'iqr':q(.75)-q(.25)}
def paired_bench(candidates,repetitions,graphs,validators=None):
    """Randomized paired samples; no correctness work inside the intervals."""
    results={};rng=random.Random(CONFIG['seed']);orders=[]
    for name,fn in candidates.items():
        for _ in range(CONFIG['warmups']):fn()
        torch.cuda.synchronize();record={'samples':[],'direct_samples':[]};results[name]=record
        if graphs:
            try:
                started=time.perf_counter();graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(repetitions):fn()
                graph.replay();torch.cuda.synchronize()
                if validators and name in validators:validators[name]()
                record['graph_prepare_ms']=(time.perf_counter()-started)*1000
                record['_graph']=graph
            except Exception as e:record['graph_status']='not-supported: '+str(e)
    for sample in range(CONFIG['samples']):
        order=list(candidates);rng.shuffle(order);orders.append(order)
        for name in order:
            fn=candidates[name];record=results[name]
            if '_graph' in record:
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record();record['_graph'].replay();b.record();b.synchronize()
                record['samples'].append(a.elapsed_time(b)*1000/repetitions)
            torch.cuda.synchronize();a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            started=time.perf_counter();a.record()
            for _ in range(repetitions):fn()
            enqueue=time.perf_counter();b.record();b.synchronize();finished=time.perf_counter()
            record['direct_samples'].append({'gpu_interval_us':a.elapsed_time(b)*1000/repetitions,
                'host_enqueue_us':(enqueue-started)*1e6/repetitions,
                'synchronized_wall_us':(finished-started)*1e6/repetitions})
    for name,record in results.items():
        record.pop('_graph',None)
        if record['samples']:record['cuda_graph_gpu_us']=summary(record['samples'])
        record['direct_gpu_interval_us']=summary([x['gpu_interval_us'] for x in record['direct_samples']])
        record['host_enqueue_us']=summary([x['host_enqueue_us'] for x in record['direct_samples']])
        record['synchronized_wall_us']=summary([x['synchronized_wall_us'] for x in record['direct_samples']])
    return {'candidates':results,'orders':orders,'repetitions':repetitions,'units':'microseconds per invocation',
            'direct_gpu_scope':'CUDA event interval includes GPU idle time while host enqueues; not pure kernel duration'}

class Guarded:
    def __init__(self,value=None,shape=None,dtype=torch.float32):
        self.shape=tuple(value.shape) if value is not None else tuple(shape)
        self.dtype=value.dtype if value is not None else dtype
        self.size=1
        for d in self.shape:self.size*=d
        self.sentinel=12345 if self.dtype==torch.int64 else 12345.5
        self.base=torch.full((self.size+128,),self.sentinel,device='cuda',dtype=self.dtype)
        self.value=self.base[64:64+self.size].reshape(self.shape)
        if value is not None:self.value.copy_(value);self.original=value.clone()
        else:self.value.fill_(float('nan'));self.original=None
    def check(self,label):
        guard=torch.cat((self.base[:64],self.base[64+self.size:])).cpu()
        passed=bool((guard==self.sentinel).all())
        if self.original is not None:passed=passed and torch.equal(self.value.cpu(),self.original)
        return {'name':label,'passed':passed,'scope':'64 typed elements before/after, entire input immutable'}

class NativeLaunch:
    def __init__(self,driver,binary,entry,case,args):
        self.driver=driver;self.module=driver.load(binary);self.fn=driver.function(self.module,entry)
        self.resources=driver.func_attrs(self.fn);self.case=case
        self.values=[C.c_uint64(a.data_ptr()) if isinstance(a,torch.Tensor) else
                     C.c_float(a) if isinstance(a,float) else C.c_int32(a) for a in args]
        self.pointers=(C.c_void_p*len(args))(*[C.cast(C.byref(x),C.c_void_p) for x in self.values])
    def rebind(self,args):
        for slot,value in zip(self.values,args):
            slot.value=value.data_ptr() if isinstance(value,torch.Tensor) else value
    def __call__(self):
        c=self.case;self.driver.ck(self.driver.cu.cuLaunchKernel(self.fn,*c['grid'],*c['block'],0,
            C.c_void_p(torch.cuda.current_stream().cuda_stream),self.pointers,None),'whole-stack kernel launch')

def artifact(binary,path,entry):
    path=Path(path);path.write_bytes(binary)
    dis=command(['nvdisasm',str(path)]);path.with_suffix('.sass').write_text(dis['stdout']+dis['stderr'])
    counts=collections.Counter(re.findall(r'/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)',dis['stdout']))
    return {'sha256':sha(binary),'bytes':len(binary),'sass_instruction_count':sum(counts.values()),
            'sass_mnemonics':dict(counts),'disassembly_returncode':dis['returncode'],'entry':entry}

def gemm_cases(config,seed=None):
    """Untuned FP32 GEMM anchors, with shapes taken from the original models."""
    from openassembler.modelfront.kernels import emit_kernel
    from cases import ROOT
    g=torch.Generator().manual_seed(CONFIG['seed'] if seed is None else seed)
    m,k=config['batch'],config['width'];n=config['hidden']*(2 if config['repo']=='gated_forecaster' else 1)
    x=torch.randn((m,k),generator=g)*.25;w=torch.randn((n,k),generator=g)*.25
    kernel=emit_kernel('linear',[{'shape':[m,k]},{'shape':[n,k]}],{'shape':[m,n]})
    path=ROOT/'generated'/f'{config["repo"]}-{config["scale"]}-gemm.ptx';path.parent.mkdir(exist_ok=True)
    path.write_text('.version 8.0\n.target sm_80\n.address_size 64\n\n'+kernel.ptx)
    yield {'name':'linear_anchor','source':str(path),'arguments':[x,w,'out'],
           'outputs':{'out':(m,n)},'expected':{'out':x.double()@w.double().t()},
           'grid':kernel.grid,'block':(kernel.threads,1,1),'n':m*n,'m':m,'k':k,'output_width':n,
           'scope':'component FP32 GEMM A @ W.T; OA incumbent model emitter; no bias or tensor-core precision substitution',
           'algorithm_search':'none; cuBLAS torch.mm default heuristic; Triton fixed 32x64x32/four warps'}

def kernel_run(config,kernel_name,out,make_cases=kernel_cases):
    from openassembler.build import compile_paths,Options
    from openassembler.frontend import to_ptx_module
    from openassembler.gpu.cuda_driver import Driver
    from openassembler.modelfront.profiling import audit_trace
    from triton_kernels import launcher
    case=next(x for x in make_cases(config) if x['name']==kernel_name)
    result={'contract':public_kernel_contract(case),'candidates':{},'source_sha256':sha(Path(case['source']).read_bytes())}
    write(out/'result.json',result)
    ptx=None;entry=None;binaries={}
    try:
        started=time.perf_counter();ptx,names,notes=to_ptx_module(Path(case['source']),arch='sm_80')
        result['frontend_ms']=(time.perf_counter()-started)*1000;entry=names[0]
        (out/'source.ptx').write_text(ptx);result['ptx_sha256']=sha(ptx.encode());result['entries']=names
        result['frontend_status']='passed'
    except Exception as e:result['frontend_status']='unsupported';result['frontend_error']=str(e)
    if ptx is not None:
        cold=[]
        for label in ('first','warm_process'):
            start=time.perf_counter();cubin=out/f'ptxas-{label}.cubin'
            p=command(['ptxas','-arch=sm_80','-O3','-v',str(out/'source.ptx'),'-o',str(cubin)])
            cold.append({'state':label,'wall_ms':(time.perf_counter()-start)*1000,**p})
            if p['returncode']==0:binaries['ptxas']=cubin.read_bytes()
        result['candidates']['ptxas']={'status':'built' if 'ptxas' in binaries else 'failed','builds':cold}
    else:result['candidates']['ptxas']={'status':'not-run','reason':'No identical OA PTX emitted'}
    builds=[]
    for label in ('first','warm_process'):
        try:
            start=time.perf_counter();root=out/('oa-'+label)
            built=compile_paths(Path(case['source']),root,Options(fallback=None,dump_ptx=True))
            build={'state':label,'wall_ms':(time.perf_counter()-start)*1000,'returncode':built.rc,
                   'sources':[s.entry(False) for s in built.built],'errors':built.errors,
                   'cache':'fresh output directory; process encoder/tool OS caches may be warm; no artifact-cache claim'}
            builds.append(build)
            if built.rc==0:
                source=built.built[0];path=root/source.paths(False)['cubin'];binary=path.read_bytes()
                from openassembler.native_ownership import validate
                validate(source.entry(False),binary)
                emitted=(root/source.paths(False)['ptx']).read_bytes()
                build['ptx_sha256']=sha(emitted);build['identical_ptx']=ptx is not None and emitted==ptx.encode()
                if not build['identical_ptx']:raise AssertionError('Same-PTX identity gate failed')
                binaries['oa']=binary
        except Exception as e:builds.append({'state':label,'error':str(e),'traceback':traceback.format_exc()})
    result['candidates']['oa']={'status':'built' if 'oa' in binaries else 'unsupported','builds':builds}
    result['candidates']['triton']={'status':'pending','config':'256 element vector / four warps; reduction nextpow2 width / four warps; no autotuning'}
    if kernel_name.startswith('bag_mean'):
        result['candidates']['triton']['config']='one program per bag, nextpow2(width), four warps, scalar offset loop; no autotuning'
    if kernel_name=='linear_anchor':
        result['candidates']['triton']['config']='32x64x32, four warps, IEEE FP32 tl.dot, no autotuning'
        result['candidates']['cublas']={'status':'pending','scope':'torch.mm(A,W.T,out=Y); default cuBLAS heuristic; no explicit algorithm search'}
    torch.cuda.init();torch.cuda.current_stream();driver=Driver();launches={};storage={};audits={}
    for candidate in [name for name in ('ptxas','triton','oa','cublas') if name in result['candidates']]:
        record=result['candidates'][candidate]
        if candidate in ('oa','ptxas') and candidate not in binaries:continue
        checks=[]
        try:
            for iteration in range(2):
                c=next(x for x in make_cases(config,CONFIG['seed']+iteration*103) if x['name']==kernel_name)
                allocated=[];outputs={k:Guarded(shape=shape) for k,shape in c['outputs'].items()};args=[]
                for arg in c['arguments']:
                    if isinstance(arg,torch.Tensor):
                        item=Guarded(arg);allocated.append(item);args.append(item.value)
                    elif isinstance(arg,str):args.append(outputs[arg].value)
                    else:args.append(arg)
                if candidate=='triton':raw=launcher(c,args)
                elif candidate=='cublas':raw=lambda args=args:torch.mm(args[0],args[1].t(),out=args[2])
                else:raw=NativeLaunch(driver,binaries[candidate],entry,c,args)
                if candidate in ('oa','ptxas'):record['resources']=raw.resources
                def invoke(raw=raw,outputs=outputs,c=c):
                    if c.get('zero_outputs'):
                        for item in outputs.values():driver.memset_async(item.value.data_ptr(),0,item.value.numel()*4,torch.cuda.current_stream().cuda_stream)
                    return raw()
                torch.cuda.synchronize();start=time.perf_counter();compiled=invoke();torch.cuda.synchronize()
                if iteration==0:record['first_invocation_ms']=(time.perf_counter()-start)*1000
                else:record['cached_invocation_ms']=(time.perf_counter()-start)*1000
                if candidate=='triton' and iteration==0 and hasattr(compiled,'asm'):
                    for suffix,data in compiled.asm.items():
                        if isinstance(data,bytes):(out/('triton.'+suffix)).write_bytes(data)
                        elif isinstance(data,str):(out/('triton.'+suffix)).write_text(data)
                    record['resources']={'registers':compiled.n_regs,'spill_count':compiled.n_spills,
                                         'shared_bytes':compiled.metadata.shared}
                    if 'cubin' in compiled.asm:record['artifact']=artifact(compiled.asm['cubin'],out/'triton.cubin',compiled.name)
                for key,item in outputs.items():checks.append(check(item.value,c['expected'][key],f'input{iteration}.{key}'))
                for i,item in enumerate(allocated+list(outputs.values())):checks.append(item.check(f'input{iteration}.guard{i}'))
                if not all(x['passed'] for x in checks):raise AssertionError('Correctness gate failed')
                if iteration==1:
                    launches[candidate]=invoke;storage[candidate]=(allocated,outputs,raw)
            record['status']='passed';record['checks']=checks
            if candidate in binaries:record['artifact']=artifact(binaries[candidate],out/f'{candidate}.cubin',entry)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profile:
                launches[candidate]();torch.cuda.synchronize()
            profile.export_chrome_trace(str(out/f'{candidate}-trace.json'))
            if candidate=='oa':
                record['launch_audit']=audit_trace(json.loads((out/f'{candidate}-trace.json').read_text()),[{'entry':entry}])
                record['vendor_compute_launches']=0
            else:
                trace=json.loads((out/f'{candidate}-trace.json').read_text())
                counts=collections.Counter(e['name'] for e in trace['traceEvents'] if e.get('cat')=='kernel')
                record['observed_compute_launches']=dict(counts)
        except Exception as e:
            record.update(status='failed',error=str(e),checks=checks,traceback=traceback.format_exc());launches.pop(candidate,None)
        write(out/'result.json',result)
    if launches:
        def validator(candidate):
            allocated,outputs,raw=storage[candidate]
            c=next(x for x in make_cases(config,CONFIG['seed']+103) if x['name']==kernel_name)
            checks=[check(item.value,c['expected'][key],'graph_replay.'+key) for key,item in outputs.items()]
            checks.extend(item.check('graph.guard') for item in allocated+list(outputs.values()))
            if not all(x['passed'] for x in checks):raise AssertionError('CUDA graph replay correctness/guard gate failed')
        result['timings']=paired_bench(launches,CONFIG['kernel_repetitions'],True,
                                     {name:lambda name=name:validator(name) for name in launches})
        t=result['timings']['candidates']
        result['speed_ratios']={}
        if 'oa' in t:
            for name in t:
                if name!='oa':
                    for scope in ('cuda_graph_gpu_us','synchronized_wall_us'):
                        if scope in t[name] and scope in t['oa']:
                            result['speed_ratios'][name+'.'+scope]=t[name][scope]['median']/t['oa'][scope]['median']
    return result

def snapshot_torch(model,inputs,target,config,opt,forward,timings=None):
    opt.zero_grad(set_to_none=True)
    for value in inputs:
        if value.grad is not None:value.grad=None
    if timings is not None:torch.cuda.synchronize();started=time.perf_counter()
    pred=forward(*inputs);loss=loss_fn(config,pred,target)
    if timings is not None:
        torch.cuda.synchronize();timings['forward_and_loss_ms']=(time.perf_counter()-started)*1000;started=time.perf_counter()
    loss.backward()
    if timings is not None:
        torch.cuda.synchronize();timings['backward_ms']=(time.perf_counter()-started)*1000;started=time.perf_counter()
    result={'prediction':pred.detach().cpu().clone(),'loss':loss.detach().cpu().clone()}
    for i,value in enumerate(inputs):
        if value.requires_grad:result['input_gradient.'+str(i)]=value.grad.detach().cpu().clone()
    for key,p in model.named_parameters():result['gradient.'+key]=p.grad.detach().cpu().clone()
    if timings is not None:timings['output_and_gradient_snapshot_ms']=(time.perf_counter()-started)*1000;started=time.perf_counter()
    opt.step()
    if timings is not None:
        torch.cuda.synchronize();timings['optimizer_update_ms']=(time.perf_counter()-started)*1000;started=time.perf_counter()
    for key,p in model.named_parameters():
        result['parameter.'+key]=p.detach().cpu().clone()
        for state,value in opt.state[p].items():
            result['optimizer.'+key+'.'+state]=value.detach().cpu().clone() if isinstance(value,torch.Tensor) else torch.tensor(value)
    if timings is not None:timings['parameter_and_optimizer_snapshot_ms']=(time.perf_counter()-started)*1000
    return result

def model_run(config,out):
    from openassembler.modelfront.graph import capture_model,extract_weights
    from openassembler.modelfront.optimization import optimize_plan
    from openassembler.modelfront.kernels import build_bundle
    from openassembler.modelfront.optimizer import optimizer_options
    from openassembler.modelfront.profiling import audit_trace
    from openassembler.modelfront.runtime import Runtime
    result={'contract':config,'candidates':{},'transfer_ms':[]};started=time.perf_counter()
    _,cpu_model,initial,target=model_case(config);result['cpu_factory_ms']=(time.perf_counter()-started)*1000
    result['inputs']=[tensor_contract(x) for x in initial];result['weights_sha256']=sha(b''.join(x.detach().numpy().tobytes() for x in cpu_model.state_dict().values()))
    plan=None;runtime=None;stage='capture'
    try:
        start=time.perf_counter();plan=capture_model(cpu_model,initial,math_mode='fp32');result['capture_ms']=(time.perf_counter()-start)*1000
        stage='planning';start=time.perf_counter();plan=optimize_plan(plan,storage_views=True,reuse_storage=False)
        plan['loss']=config['loss'];plan['optimizer']=optimizer_options({'name':config['optimizer']})
        result['planning_ms']=(time.perf_counter()-start)*1000;write(out/'plan.json',plan)
        result['plan_sha256']=sha((out/'plan.json').read_bytes());result['forward_ops']=dict(collections.Counter(s['kernel'] for s in plan['steps']))
        result['backward_ops']=dict(collections.Counter(s['kernel'] for s in plan['backward']['steps'])) if isinstance(plan.get('backward'),dict) else None
        stage='build';record={'status':'building','builds':[]};result['candidates']['oa']=record;write(out/'result.json',result)
        for label in ('first','warm_cache'):
            start=time.perf_counter();root=out/('oa-'+label)
            ledger=build_bundle(plan,extract_weights(cpu_model,plan),root,sass_listings=True,cache_dir=out/'model-cache')
            record['builds'].append({'state':label,'wall_ms':(time.perf_counter()-start)*1000,
                'cache_result':json.loads((root/'model-cache-result.json').read_text()),'kernel_contracts':len(ledger['kernels'])})
            write(out/'result.json',result)
        stage='startup';start=time.perf_counter();runtime=Runtime.load(out/'oa-warm_cache');record['load_ms']=(time.perf_counter()-start)*1000
        record['status']='built'
    except Exception as e:
        result[stage+'_failure_wall_ms']=(time.perf_counter()-start)*1000
        result['candidates']['oa']={**result['candidates'].get('oa',{}),'status':'unsupported' if stage in ('capture','planning') else 'failed',
            'stage':stage,'error':str(e),'traceback':traceback.format_exc()}
    # CPU reference trajectories, including changed floating inputs and integer tokens.
    reference=copy.deepcopy(cpu_model);ref_opt=optimizer(config,reference);expected=[];batches=[]
    for step in range(CONFIG['correctness_steps']):
        _,_,inputs,y=model_case(config,CONFIG['seed']+step*103)
        inputs=tuple(x.requires_grad_(x.dtype==torch.float32) for x in inputs)
        expected.append(snapshot_torch(reference,inputs,y,config,ref_opt,reference));batches.append((inputs,y))
    live={};candidates={}
    for name in ('eager','inductor'):
        record={'status':'pending','scope':'unchanged whole model and original loss/optimizer; compile wraps model forward/backward, optimizer is host-dispatched Torch'}
        result['candidates'][name]=record
        try:
            model=copy.deepcopy(cpu_model).cuda();opt=optimizer(config,model)
            forward=torch.compile(model,backend='inductor',fullgraph=True,dynamic=False) if name=='inductor' else model
            checks=[]
            for step,(inputs,y) in enumerate(batches):
                start=time.perf_counter();gpu_inputs=tuple(x.detach().cuda().requires_grad_(x.dtype==torch.float32) for x in inputs);gpu_y=y.cuda();torch.cuda.synchronize()
                result['transfer_ms'].append({'candidate':name,'step':step,'wall_ms':(time.perf_counter()-start)*1000})
                start=time.perf_counter();phases={};got=snapshot_torch(model,gpu_inputs,gpu_y,config,opt,forward,phases);torch.cuda.synchronize()
                record.setdefault('gate_step_phases_ms',[]).append(phases)
                if step==0:record['first_training_step_ms']=(time.perf_counter()-start)*1000
                for key,value in expected[step].items():checks.append(check(got[key],value,f'step{step}.{key}',True))
            record['checks']=checks
            if not all(x['passed'] for x in checks):raise AssertionError('Full model training gate failed')
            record['status']='passed';live[name]=(model,opt,forward,gpu_inputs,gpu_y)
            def train(model=model,opt=opt,forward=forward,inputs=gpu_inputs,y=gpu_y):
                opt.zero_grad(set_to_none=True)
                for x in inputs:
                    if x.requires_grad:x.grad=None
                loss_fn(config,forward(*inputs),y).backward();opt.step()
            candidates[name]=train
        except Exception as e:record.update(status='failed',error=str(e),traceback=traceback.format_exc())
        write(out/'result.json',result)
    if runtime is not None:
        record=result['candidates']['oa'];checks=[]
        try:
            for step,(inputs,y) in enumerate(batches):
                if step:runtime.poison_workspace()
                values={spec['name']:x.detach().cuda() for spec,x in zip(plan['inputs'],inputs)}
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    got=runtime.train_step(values,y.cuda(),config['lr']);torch.cuda.synchronize()
                checks.append(check(got['prediction'],expected[step]['prediction'],f'step{step}.prediction',True))
                checks.append(check(got['loss'],expected[step]['loss'],f'step{step}.loss',True))
                grads=got['gradients']
                for spec in plan['parameters']:
                    key=spec['name'];target_name=spec['target']
                    checks.append(check(grads['parameters'][key],expected[step]['gradient.'+target_name],f'step{step}.gradient.{target_name}',True))
                    checks.append(check(runtime.weights[key],expected[step]['parameter.'+target_name],f'step{step}.parameter.{target_name}',True))
                for i,spec in enumerate(plan['inputs']):
                    key='input_gradient.'+str(i)
                    if key in expected[step]:checks.append(check(grads['inputs'][spec['name']],expected[step][key],f'step{step}.{key}',True))
                state=runtime.optimizer_state_dict()
                write(out/f'oa-optimizer-step{step}.json',state)
                checks.append({'name':f'step{step}.optimizer_step','passed':state['step']==step+1,'elements':1})
                for spec in plan['parameters']:
                    for key,value in state['moments'].get(spec['name'],{}).items():
                        refkey={'m':'exp_avg','v':'exp_avg_sq','max_v':'max_exp_avg_sq','momentum':'momentum_buffer'}[key]
                        checks.append(check(torch.tensor(value) if not isinstance(value,torch.Tensor) else value,
                            expected[step]['optimizer.'+spec['target']+'.'+refkey],f'step{step}.optimizer.{spec["target"]}.{key}',True))
                prof.export_chrome_trace(str(out/f'oa-step{step}-trace.json'))
                record.setdefault('audits',[]).append(audit_trace(json.loads((out/f'oa-step{step}-trace.json').read_text()),runtime.launch_ledger))
                record.setdefault('launch_ledgers',[]).append(copy.deepcopy(runtime.launch_ledger))
                record.setdefault('guards',[]).append(runtime.check_canaries())
            record['checks']=checks
            if not all(x['passed'] for x in checks):raise AssertionError('OA complete training gate failed')
            record['status']='passed';record['vendor_compute_launches']=0
            gpu_y=y.cuda();candidates['oa']=lambda:runtime.train_step(values,gpu_y,config['lr'])
        except Exception as e:record.update(status='failed',error=str(e),checks=checks,traceback=traceback.format_exc())
    # Compare complete inference from the checked third-step weights, including
    # explicitly wired custom kernels. Hybrid rows are never OA-only rows.
    inference={};inference_records={};keep_hybrid=[]
    cpu_inputs=batches[-1][0];gpu_inputs=tuple(x.detach().cuda() for x in cpu_inputs)
    with torch.no_grad():expected_prediction=reference(*tuple(x.detach() for x in cpu_inputs)).detach()
    for name,(model,opt,forward,_,_) in live.items():
        def infer(forward=forward):
            with torch.no_grad():return forward(*gpu_inputs)
        inference[name]=infer
    if runtime is not None and result['candidates']['oa'].get('status')=='passed':
        def infer_oa():return next(iter(runtime.forward(dict(zip((s['name'] for s in plan['inputs']),gpu_inputs))).values()))
        inference['oa']=infer_oa
    for candidate in ('oa','ptxas','triton'):
        name='hybrid_'+candidate
        try:
            from hybrid import inference_model
            model,record,keep=inference_model(reference,config,candidate,out);keep_hybrid.append((model,keep))
            def infer_hybrid(model=model):
                with torch.no_grad():return model(*gpu_inputs)
            inference[name]=infer_hybrid;inference_records[name]=record
        except Exception as e:inference_records[name]={'status':'not-run','reason':str(e),'scope':'manual custom-kernel substitution plus Torch; inference only'}
    for name,fn in list(inference.items()):
        record=inference_records.setdefault(name,{})
        try:
            torch.cuda.synchronize();start=time.perf_counter();prediction=fn();torch.cuda.synchronize()
            record['first_inference_call_ms']=(time.perf_counter()-start)*1000
            c=check(prediction,expected_prediction,'complete_prediction_from_step3_weights',True);record['checks']=[c]
            if not c['passed']:raise AssertionError('Complete inference correctness gate failed')
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                fn();torch.cuda.synchronize()
            prof.export_chrome_trace(str(out/(name+'-inference-trace.json')))
            trace=json.loads((out/(name+'-inference-trace.json')).read_text())
            events=[e for e in trace['traceEvents'] if e.get('cat')=='kernel']
            record['compute_launches']=dict(collections.Counter(e['name'] for e in events))
            record['profile_kernel_us']=[{'entry':e['name'],'duration_us':e.get('dur')} for e in events]
            if name=='oa':record['audit']=audit_trace(trace,runtime.launch_ledger)
            record['status']='passed'
        except Exception as e:record.update(status='failed',error=str(e),traceback=traceback.format_exc());inference.pop(name,None)
    result['inference']=inference_records
    if inference:result['inference_timings']=paired_bench(inference,CONFIG['model_repetitions'],False)
    if candidates:
        result['training_timings']=paired_bench(candidates,CONFIG['model_repetitions'],False)
        t=result['training_timings']['candidates'];result['speed_ratios']={}
        if 'oa' in t:
            result['speed_ratios']={name:t[name]['synchronized_wall_us']['median']/t['oa']['synchronized_wall_us']['median'] for name in t if name!='oa'}
    if runtime is not None:runtime.close()
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--scale',required=True)
    p.add_argument('--kernel');p.add_argument('--gemm',action='store_true');p.add_argument('--out',required=True);args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    started=time.perf_counter()
    try:
        write(out/'environment.json',environment());config=case_config(args.repo,args.scale)
        result=kernel_run(config,args.kernel,out,gemm_cases if args.gemm else kernel_cases) if args.kernel else model_run(config,out)
        result['worker_wall_ms']=(time.perf_counter()-started)*1000;write(out/'result.json',result)
        print(json.dumps({'repo':args.repo,'scale':args.scale,'kernel':args.kernel,'statuses':{k:v['status'] for k,v in result['candidates'].items()}}),flush=True)
    except BaseException as e:
        failure={'error':str(e),'traceback':traceback.format_exc(),'worker_wall_ms':(time.perf_counter()-started)*1000}
        write(out/'worker-failure.json',failure);print(json.dumps(failure),flush=True);raise
if __name__=='__main__':main()
