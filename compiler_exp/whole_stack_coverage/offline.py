"""Independent full-byte/native numerical controls for new primitive kernels."""
import hashlib,json,struct,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT),str(HERE)]
from install_candidate import install
install()
import torch
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_coverage import normalize_index
from openassembler import build
from openassembler.ptx.parse import parse_module
from openassembler.ptx.interp import Interp,Launch as PLaunch
from openassembler.emu.machine import Machine,Memory,Launch
from openassembler.emu.program import load_listing
from tests.backend_harness import listing

def payload(t):
    values=t.flatten().tolist();return struct.pack('<'+('q' if t.dtype==torch.int64 else 'f')*len(values),*values)

def cases():
    x=torch.linspace(.125,2,39).reshape(3,13)
    for op in ('sqrt','rsqrt'):yield op,[x],getattr(torch,op)(x),{}
    yield 'divide',[x,x+.25],x/(x+.25),{}
    full=torch.arange(30,dtype=torch.float32).reshape(2,3,5)/7
    for key in ((slice(None),None,slice(None),slice(None,None,2)),(1,Ellipsis),(0,1,2),(Ellipsis,slice(1,4,2))):
        shape,index=normalize_index(list(full.shape),key);selected=full[key].contiguous()
        yield 'basic_slice',[full],selected,dict(index=index)
        grad=selected+.125;expected=torch.zeros_like(full);expected[key]=grad
        yield 'basic_slice_backward',[grad],expected,dict(index=index)
    for width in (1025,2048,4096):
        logits=torch.sin(torch.arange(width*2,dtype=torch.float32).reshape(2,width))*.5
        labels=torch.tensor([0,width-1],dtype=torch.int64)
        losses=torch.nn.functional.cross_entropy(logits,labels,reduction='none')
        gradient=torch.softmax(logits,-1);gradient[0,0]-=1;gradient[1,-1]-=1;gradient/=2
        yield 'ce_rows',[logits,labels],losses,{}
        yield 'ce_grad',[logits,labels],gradient,{}

if __name__=='__main__':
    torch.set_num_threads(1);rows=[];guard=b'\xa5'*64
    for case,(op,tensors,expected,attrs) in enumerate(cases()):
        specs=[dict(shape=list(t.shape),dtype='i64'if t.dtype==torch.int64 else'f32')for t in tensors]
        kernel=emit_kernel(op,specs,dict(shape=list(expected.shape)),attrs);module=parse_module(kernel.ptx)
        pointers=[0x100000000+i*0x100000 for i in range(len(tensors)+1)];names=[*(f'a{i}'for i in range(len(tensors))),'output'];params=dict(zip(names,pointers))
        before=[payload(t) for t in tensors]+[bytes([0xd3])*expected.numel()*4]
        for level in ('safe','opt'):
            code,labels,words,_,regs=build.generate(module.kernels[kernel.name],'sm_80',level);program=load_listing(listing(code,labels))
            for engine in ('ptx','normal','poisoned'):
                memory=Memory()
                for address,data in zip(pointers,before):memory.write_bytes(address-64,guard+data+guard)
                for cx in range(kernel.grid[0]):
                    if engine=='ptx':Interp(module,kernel.name,PLaunch(grid=kernel.grid,block=(128,1,1),ctaid=(cx,0,0),params=params),memory).run()
                    else:Machine(program,Launch(grid=kernel.grid,block=(128,1,1),ctaid=(cx,0,0),params=struct.pack('<'+'Q'*len(pointers),*pointers),poison=0xdeadbeef if engine=='poisoned'else None),memory).run()
                for address,data in zip(pointers[:-1],before[:-1]):assert bytes(memory.read(address-64+i,1)for i in range(len(data)+128))==guard+data+guard
                data=bytes(memory.read(pointers[-1]+i,1)for i in range(expected.numel()*4));actual=torch.tensor(struct.unpack('<'+'f'*expected.numel(),data)).reshape(expected.shape)
                torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-5)
                for off in (-64,expected.numel()*4):assert bytes(memory.read(pointers[-1]+off+i,1)for i in range(64))==guard
                rows.append(dict(case=case,op=op,engine=engine,level=level,passed=True,registers=regs,elements=expected.numel(),max_abs=float((actual-expected).abs().max())))
        print(case,op,'passed',flush=True)
    (HERE/'offline.json').write_text(json.dumps(dict(passed=True,results=rows,source_hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in [*(HERE/('candidate-'+name+'.py')for name in ('graph','kernels','reference')),HERE/'kernels_coverage.py',Path(__file__)]}),indent=2)+'\n')
    print('Passed',len(rows),'complete native/PTX numerical executions')
