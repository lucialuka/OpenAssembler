"""Selected independent boundaries; never substitutions for rejected workloads."""
import json
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class Operation(nn.Module):
    def __init__(self,name):super().__init__();self.name=name
    def forward(self,x):
        if self.name=='relu':return torch.relu(x)
        if self.name=='sigmoid':return torch.sigmoid(x)
        if self.name=='sum':return x.sum(-1)
        if self.name=='mean':return x.mean(-1)
        if self.name=='multiply':return x*x
        if self.name=='subtract':return x-x
        if self.name=='divide':return x/2.0
        if self.name=='negate':return -x
        if self.name=='square_method':return x.square()
        if self.name=='rsqrt':return torch.rsqrt(x)
        if self.name=='sqrt':return torch.sqrt(x)
        if self.name=='silu':return F.silu(x)
        if self.name=='chunk':return x.chunk(2,-1)[0]
        if self.name=='split':return x.split(16,-1)[0]
        if self.name=='strided_slice':return x[:,::2]
        if self.name=='softmax':return torch.softmax(x,-1)
        if self.name=='dropout':return F.dropout(x,.1,True)
        if self.name=='data_branch':
            if x.sum()>0:return x
            return x*x
        return x

def run(out):
    from openassembler.modelfront.graph import capture_model
    from openassembler.modelfront.kernels import emit_kernel
    rows=[];x=torch.linspace(.1,1,96).reshape(3,32)
    tests=[(name,Operation(name),(x,)) for name in ('relu','sigmoid','sum','mean','multiply','subtract','divide',
        'negate','square_method','rsqrt','sqrt','silu','chunk','split','strided_slice','softmax','dropout','data_branch')]
    tests += [('fp16_storage',Operation('relu'),(x.half(),)),('bf16_storage',Operation('relu'),(x.bfloat16(),)),
        ('fp64_storage',Operation('relu'),(x.double(),)),('noncontiguous_input',Operation('relu'),(x[:,::2],)),
        ('empty_input',Operation('relu'),(torch.empty(0,32),)),
        ('embedding_control',nn.Embedding(64,16),(torch.tensor([1,2,2],dtype=torch.int64),)),
        ('embedding_padding',nn.Embedding(64,16,padding_idx=0),(torch.tensor([1,2,2],dtype=torch.int64),))]
    for name,model,inputs in tests:
        start=time.perf_counter()
        try:
            plan=capture_model(model,inputs)
            rows.append({'name':name,'status':'accepted','scope':'CPU capture/autodiff only; not a GPU correctness or performance claim',
                'forward_kernels':[step['kernel'] for step in plan['steps']],
                'backward_kernels':[step['kernel'] for step in plan['backward']['steps']]})
        except Exception as e:rows.append({'name':name,'status':'unsupported','error':str(e)})
        rows[-1]['wall_ms']=(time.perf_counter()-start)*1000
    for classes in (1024,1025,2048,4096):
        try:
            kernel=emit_kernel('ce_rows',[{'shape':[3,classes]},{'shape':[3],'dtype':'i64'}],{'shape':[3]})
            rows.append({'name':'ce_classes_'+str(classes),'status':'accepted','scope':'kernel contract/emission only'})
        except Exception as e:rows.append({'name':'ce_classes_'+str(classes),'status':'unsupported','error':str(e)})
    Path(out).write_text(json.dumps({'rows':rows,'torch':torch.__version__,
        'selection':'targeted workload boundaries, not a random real-world support rate'},indent=2)+'\n')
if __name__=='__main__':
    import sys
    torch.set_num_threads(2);run(sys.argv[1])
