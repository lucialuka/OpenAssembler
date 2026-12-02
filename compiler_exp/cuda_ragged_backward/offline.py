"""Complete PTX/native/poisoned execution at all four optimization levels."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE)]
from fixtures import cases,inputs,check,GRID,THREADS,N,CHOICE,GUARD


def execute(case,seed,mode,level):
    from openassembler.build import generate
    from openassembler.ptx.parse import parse_module
    from openassembler.ptx.interp import Launch as PLaunch,run_kernel
    from openassembler.emu.machine import Launch,Machine,Memory
    from openassembler.emu.program import load_listing
    from tests.backend_harness import listing
    module=parse_module(case['source']); code,labels,words,_,regs=generate(module.kernels[case['entry']],'sm_80',level)
    before=inputs(case,seed,mode); addresses={name:0x100000000+i*0x100000 for i,name in enumerate(before)}
    params={**addresses,'n':N,'mode':mode} if case['kind']=='atomic' else {**addresses,'n':N,'choice':CHOICE}
    packed=struct.pack('<QQQII',*(addresses[key]for key in ('output','state','input')),N,mode) if case['kind']=='atomic' else struct.pack('<QQI4xQ',addresses['output'],addresses['input'],N,CHOICE)
    rows=[]
    for engine in ('ptx','normal','poisoned'):
        memory=Memory()
        for name,data in before.items():memory.write_bytes(addresses[name]-256,GUARD+data+GUARD)
        for cta in range(GRID[0]):
            if engine=='ptx':run_kernel(module,case['entry'],PLaunch(grid=GRID,block=(THREADS,1,1),ctaid=(cta,0,0),params=params),memory)
            else:Machine(load_listing(listing(code,labels)),Launch(grid=GRID,block=(THREADS,1,1),ctaid=(cta,0,0),params=packed,poison=0xdeadbeef if engine=='poisoned' else None),memory).run()
        actual={name:bytes(memory.read(addresses[name]+i,1)for i in range(len(data)))for name,data in before.items()}
        for name,data in before.items():
            for offset in (-256,len(data)):assert bytes(memory.read(addresses[name]+offset+i,1)for i in range(256))==GUARD
        result=check(case,before,actual,mode=mode)
        rows.append(dict(name=case['name'],level=level,seed=seed,mode=mode,engine=engine,registers=regs,**result))
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidate',action='store_true');args=parser.parse_args()
    if args.candidate:
        from install_candidate import install
        install()
    rows=[]
    for case in cases():
        for mode in ((0,1)if case['kind']=='atomic' else (0,)):
            for seed in (1,2):
                for level in ('safe','mined','sched','opt'):rows+=execute(case,seed,mode,level)
        print(case['name'],'passed',flush=True)
    output=HERE/('candidate-offline.json'if args.candidate else'production-offline.json')
    output.write_text(json.dumps(dict(passed=True,results=rows,checks=len(rows)),indent=2)+'\n')
    print('Passed',len(rows),'complete numerical checks')


if __name__=='__main__':main()
