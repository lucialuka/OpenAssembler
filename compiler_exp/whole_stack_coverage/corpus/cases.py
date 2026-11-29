"""Workload factories and independent mathematical contracts; no compiler imports."""
from pathlib import Path
import importlib.util
import json
import math
import torch

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'suite.json').read_text())

def load_repo(name):
    spec = importlib.util.spec_from_file_location('whole_stack_' + name, ROOT / 'repos' / name / 'model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def case_config(name, scale):
    row = next(row for row in CONFIG['cases'] if row['repo'] == name)
    return {**row[scale], 'repo': name, 'scale': scale, 'loss': row['loss'],
            'optimizer': row['optimizer'], 'lr': row['lr']}

def model_case(config, seed=None):
    seed = CONFIG['seed'] if seed is None else seed
    torch.manual_seed(seed)
    module = load_repo(config['repo'])
    model = module.create_model(config)
    inputs = module.example_inputs(config, torch.Generator().manual_seed(seed + 1))
    with torch.no_grad():
        output = model(*inputs)
    g = torch.Generator().manual_seed(seed + 2)
    target = (torch.randint(output.shape[-1], (output.shape[0],), generator=g)
              if config['loss'] == 'cross_entropy' else torch.randn(output.shape, generator=g) * .2)
    return module, model, inputs, target

def loss_fn(config, prediction, target):
    if config['loss'] == 'cross_entropy':
        return torch.nn.functional.cross_entropy(prediction, target)
    return torch.nn.functional.mse_loss(prediction, target)

def optimizer(config, model):
    if config['optimizer'] == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=config['lr'], betas=(.9,.999), eps=1e-8,
                                 weight_decay=.01, foreach=False, fused=False)
    return torch.optim.SGD(model.parameters(), lr=config['lr'], foreach=False)

def tensor_contract(tensor):
    return {'shape': list(tensor.shape), 'strides': list(tensor.stride()),
            'dtype': str(tensor.dtype), 'layout': str(tensor.layout)}

def kernel_cases(config, seed=None):
    """Every output is independently computed in FP64 (FP32 inputs promoted)."""
    g = torch.Generator().manual_seed(CONFIG['seed'] if seed is None else seed)
    def rand(*shape):
        return torch.randn(shape, generator=g) * .25
    def record(name, source, arguments, outputs, expected, grid, block=(128,1,1), **meta):
        return {'name':name, 'source':str(ROOT/'repos'/config['repo']/'kernels'/source),
                'arguments':arguments, 'outputs':outputs, 'expected':expected,
                'grid':grid, 'block':block, **meta}
    name = config['repo']
    if name == 'residual_regression':
        n = config['batch'] * config['width']; x, r, dy = rand(n), rand(n), rand(n)
        yield record('residual_relu','residual_relu.py',[x,r,'out',n],{'out':(n,)},
                     {'out':torch.relu(x.double()+r.double())},(math.ceil(n/128),1,1),n=n)
        dx = dy.double() * ((x.double()+r.double()) > 0)
        yield record('residual_relu_backward','residual_relu_backward.py',[x,r,dy,'dx','dr',n],
                     {'dx':(n,), 'dr':(n,)},{'dx':dx,'dr':dx},(math.ceil(n/128),1,1),n=n)
    elif name == 'cnn_energy':
        rows = config['batch']*config['channels']; width = config['height']*config['width']
        x, dy = rand(rows,width), rand(rows)
        yield record('energy_pool','energy_pool.py',[x,'out',width],{'out':(rows,)},
                     {'out':x.double().square().mean(1)},(rows,1,1),n=rows*width,width=width,rows=rows)
        yield record('energy_pool_backward','energy_pool_backward.py',[x,dy,'dx',rows*width,width],
                     {'dx':(rows,width)},{'dx':2*x.double()*dy.double()[:,None]/width},
                     (math.ceil(rows*width/128),1,1),n=rows*width,width=width)
    elif name == 'gated_forecaster':
        rows,width=config['batch'],config['hidden']; x,dy=rand(rows,2*width),rand(rows,width)
        gate,value=x.double().chunk(2,-1); sig=torch.sigmoid(gate)
        yield record('swiglu','swiglu.py',[x,'out',rows*width,width],{'out':(rows,width)},
                     {'out':gate*sig*value},(math.ceil(rows*width/128),1,1),n=rows*width,width=width)
        dp=torch.cat((dy.double()*value*sig*(1+gate*(1-sig)),dy.double()*gate*sig),-1)
        yield record('swiglu_backward','swiglu_backward.py',[x,dy,'dp',rows*width,width],
                     {'dp':(rows,2*width)},{'dp':dp},(math.ceil(rows*width/128),1,1),n=rows*width,width=width)
    elif name == 'causal_decoder':
        rows,width=config['batch']*config['length'],config['width']; x,w=rand(rows,width),rand(width)+1
        epsilon=1e-5
        expected=x.double()*torch.rsqrt(x.double().square().mean(1,keepdim=True)+epsilon)*w.double()
        yield record('rmsnorm','rmsnorm.py',[x,w,'out',width,epsilon],{'out':(rows,width)},
                     {'out':expected},(rows,1,1),n=rows*width,width=width,rows=rows,epsilon=epsilon)
    elif name == 'ragged_recommender':
        module=load_repo(name);indices,offsets=module.example_inputs(config,g)
        table=rand(config['vocab'],config['width']); width=config['width'];rows=config['bags']
        means=[];dy=rand(rows,width);dt=torch.zeros_like(table,dtype=torch.float64)
        for b in range(rows):
            ids=indices[offsets[b]:offsets[b+1]]
            means.append(table.double()[ids].mean(0))
            dt.index_add_(0,ids,dy[b].double().expand(len(ids),width)/len(ids))
        yield record('bag_mean','bag_mean.py',[table,indices,offsets,'out',rows*width,width],
                     {'out':(rows,width)},{'out':torch.stack(means)},(math.ceil(rows*width/128),1,1),
                     n=rows*width,width=width,rows=rows)
        yield record('bag_mean_backward','bag_mean_backward.cu',[indices,offsets,dy,'dtable',rows*width,width],
                     {'dtable':tuple(table.shape)},{'dtable':dt},(math.ceil(rows*width/128),1,1),
                     n=rows*width,width=width,rows=rows,zero_outputs=True)
    elif name == 'geometric_attention':
        count,dimensions=config['points'],config['dimensions'];points=rand(count,dimensions)
        expected=(points.double()[:,None,:]-points.double()[None,:,:]).square().sum(-1)
        yield record('squared_distance','squared_distance.cu',[points,'out',count,dimensions],
                     {'out':(count,count)},{'out':expected},(math.ceil(count*count/128),1,1),
                     n=count*count,count=count,dimensions=dimensions)

def public_kernel_contract(case):
    return {key: value for key,value in case.items() if key not in ('arguments','outputs','expected')} | {
        'arguments':[tensor_contract(x) if isinstance(x,torch.Tensor) else x for x in case['arguments']],
        'outputs':{k:list(v) for k,v in case['outputs'].items()},
        'rtol':CONFIG['kernel_rtol'],'atol':CONFIG['kernel_atol'],
        'zero_initialization_in_timed_region':case.get('zero_outputs',False)}
