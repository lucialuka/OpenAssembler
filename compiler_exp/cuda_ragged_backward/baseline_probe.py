"""Retain actual original PTX rejections and existing native encoder observations."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE)]
from openassembler import build
from openassembler.backend import ra
from openassembler.ptx.parse import parse_module
source=(HERE/'corpus/original.ptx').read_text()
kernel=parse_module(source).kernels['bag_mean_backward']; rows=[]
for level in ('safe','mined','sched','opt'):
    try: build.generate(kernel,'sm_80',level)
    except ra.NotSupported as error: rows.append(dict(level=level,error=str(error)))
    else: raise AssertionError('baseline unexpectedly accepted')
(HERE/'baseline-rejections.json').write_text(json.dumps(rows,indent=2)+'\n')
from install_candidate import install
install()
for level in ('safe','mined','sched','opt'):
    _,_,words,_,regs=build.generate(kernel,'sm_80',level)
    print(level,len(words),regs)
pairs=[json.loads(line)for line in (ROOT/'corpus/sm_80/pairs.jsonl').read_text().splitlines()]
selected=[row for row in pairs if row['text'] in ('I2F.S64 R6, R2','I2F.U64 R6, R2','I2F.S64.RZ R6, R2','I2F.U64.RZ R6, R2','ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU PT, R8, [R2.64], R7')]
assert len(selected)==5
(HERE/'recovered-encodings.json').write_text(json.dumps(selected,indent=2)+'\n')
