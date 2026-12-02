"""Validate the complete zero/scatter region with poisoned native state and guards."""
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE)]
if '--candidate' in sys.argv:
    from install_candidate import install
    install()
import torch
from openassembler import build
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_ragged import emit_scatter_kernel
from openassembler.ptx.parse import parse_module
from openassembler.ptx.interp import Launch as PLaunch,run_kernel
from openassembler.emu.machine import Launch,Machine,Memory
from openassembler.emu.program import load_listing
from tests.backend_harness import listing


def payload(t):
    return struct.pack('<'+('q'if t.dtype==torch.int64 else'f')*t.numel(),*t.flatten().tolist())


def cases():
    torch.manual_seed(192)
    for mode in ('sum','mean'):
        for last in (False,True):
            for singleton in (False,True):
                ids=torch.tensor([1]if singleton else[1,1,6,1,6])
                offsets=torch.tensor(([0,1]if last else[0])if singleton else([0,0,2,2,5,5]if last else[0,0,2,2,5]))
                weight=torch.randn(7,3,requires_grad=True);attrs=dict(mode=mode,include_last_offset=last)
                expected=torch.nn.functional.embedding_bag(ids,weight,offsets,**attrs);seed=torch.randn_like(expected)
                expected.backward(seed)
                yield ids,offsets,seed,weight.grad,attrs,False
    # A hardware FTZ atomic would lose these contributions. CAS must preserve
    # subnormal FP32 addition and the all-zero rows written by initialization.
    for mode in ('sum','mean'):
        ids=torch.tensor([1,1,2,1]);offsets=torch.tensor([0,0,2,4,4])
        tiny=torch.finfo(torch.float32).tiny
        seed=torch.tensor([[0,0,0],[tiny/4,-tiny/2,tiny/8],[tiny/8,tiny/4,-tiny/8],[0,0,0]])
        expected=torch.zeros(5,3)
        for bag in range(4):
            begin,end=map(int,offsets[bag:bag+2]);length=end-begin
            if length:expected.index_add_(0,ids[begin:end],(seed[bag]/length if mode=='mean'else seed[bag]).expand(length,-1))
        yield ids,offsets,seed,expected,dict(mode=mode,include_last_offset=True),True


def main():
    rows=[];guard=b'\xa5'*64
    for case,(ids,offsets,seed,expected,attrs,exact)in enumerate(cases()):
        tensors=[ids,offsets,seed];specs=[dict(shape=list(t.shape),dtype='i64'if t.dtype==torch.int64 else'f32')for t in tensors]
        out=dict(shape=list(expected.shape));kernels=[emit_kernel('fill',[],out,dict(value=0.0)),emit_scatter_kernel(specs,out,attrs)]
        source='.version 8.7\n.target sm_80\n.address_size 64\n'+'\n'.join(k.ptx for k in kernels)
        module=parse_module(source);pointers=[0x100000000+i*0x100000 for i in range(4)]
        before=[payload(t)for t in tensors]+[bytes([0xff])*expected.numel()*4]
        for level in ('safe','mined','sched','opt'):
            programs=[]
            for kernel in kernels:
                code,labels,words,_,regs=build.generate(module.kernels[kernel.name],'sm_80',level)
                assert words;programs.append(load_listing(listing(code,labels)))
            for engine in ('ptx','normal','poisoned'):
                memory=Memory()
                for address,data in zip(pointers,before):memory.write_bytes(address-64,guard+data+guard)
                for kernel,program in zip(kernels,programs):
                    addresses=pointers if kernel.op!='fill'else pointers[-1:]
                    params=dict(zip(['a0','a1','a2','output'],addresses))if kernel.op!='fill'else{'output':pointers[-1]}
                    for cx in range(kernel.grid[0]):
                        if engine=='ptx':run_kernel(module,kernel.name,PLaunch(grid=kernel.grid,block=(128,1,1),ctaid=(cx,0,0),params=params),memory)
                        else:Machine(program,Launch(grid=kernel.grid,block=(128,1,1),ctaid=(cx,0,0),params=struct.pack('<'+'Q'*len(addresses),*addresses),poison=0xdeadbeef if engine=='poisoned'else None),memory).run()
                for address,data in zip(pointers[:-1],before[:-1]):assert bytes(memory.read(address-64+i,1)for i in range(len(data)+128))==guard+data+guard
                data=bytes(memory.read(pointers[-1]+i,1)for i in range(expected.numel()*4))
                actual=torch.tensor(struct.unpack('<'+'f'*expected.numel(),data)).reshape(expected.shape)
                torch.testing.assert_close(actual,expected,rtol=0 if exact else 2e-4,atol=0 if exact else 2e-5)
                for off in (-64,expected.numel()*4):assert bytes(memory.read(pointers[-1]+off+i,1)for i in range(64))==guard
                rows.append(dict(case=case,mode=attrs['mode'],last=attrs['include_last_offset'],level=level,engine=engine,exact_subnormal=exact,passed=True,elements=actual.numel()))
        print(case,attrs,'passed',flush=True)
    (HERE/('candidate-offline.json'if'--candidate'in sys.argv else'production-offline.json')).write_text(json.dumps(dict(passed=True,checks=len(rows),results=rows),indent=2)+'\n')
    print('Passed',len(rows),'complete zero/scatter executions')


if __name__=='__main__':main()
