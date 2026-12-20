"""Independent source-lane arithmetic, rejoined paths and exact preserved state."""
import json
from pathlib import Path
import random
import struct

import pytest

from openassembler.backend import ra
from openassembler.build import generate
from openassembler.emu.machine import Launch,Machine,Memory
from openassembler.emu.program import load_listing
from openassembler.ptx.interp import Launch as PTXLaunch, NotModeled, run_kernel
from openassembler.ptx.parse import parse_module
from tests.backend_harness import listing

CASES=json.loads((Path(__file__).parent/'data/shuffle_fixtures.json').read_text())

PARTIAL = """
.version 8.4
.target sm_80
.address_size 64
.visible .entry partial_shuffle(.param .u64 output) {
    .reg .pred %p;
    .reg .u32 %lane, %input, %result;
    .reg .u64 %base, %offset;
    mov.u32 %lane, %tid.x;
    setp.ge.u32 %p, %lane, 8;
    @%p bra DONE;
    add.u32 %input, %lane, 100;
    setp.ge.u32 %p, %lane, 4;
    @%p bra HIGH;
    shfl.sync.up.b32 %result, %input, 1, 0, 0x0f;
    bra STORE;
HIGH:
    shfl.sync.idx.b32 %result, %input, 4, 31, 0xf0;
STORE:
    ld.param.u64 %base, [output];
    mul.wide.u32 %offset, %lane, 4;
    add.u64 %base, %base, %offset;
    st.global.u32 [%base], %result;
DONE:
    ret;
}
"""


@pytest.mark.parametrize("level", ["safe", "opt"])
def test_constant_shuffle_masks_run_in_separate_lane_groups(level):
    module = parse_module(PARTIAL)
    code, labels, *_ = generate(module.kernels["partial_shuffle"], "sm_80", level)
    prog = load_listing(listing(code, labels))
    for engine in ("ptx", "sass"):
        mem, output = Memory(), 0x100000000
        if engine == "ptx":
            run_kernel(module, "partial_shuffle", PTXLaunch(block=(32, 1, 1), params={"output": output}), mem)
        else:
            Machine(prog, Launch(block=(32, 1, 1), params=struct.pack("<Q", output)), mem).run()
        assert [mem.read(output + 4 * i, 4) for i in range(8)] == [100, 100, 101, 102, 104, 104, 104, 104]


@pytest.mark.parametrize("old,new,error", [
    ("0x0f", "0x07", "executing live lanes"),
    ("0x0f", "0x1f", "executing live lanes"),
    ("%input, 4, 31", "%input, 3, 31", "active source lane"),
])
def test_partial_shuffle_rejects_unmatched_members_or_absent_sources(old, new, error):
    mod = parse_module(PARTIAL.replace(old, new))
    with pytest.raises(NotModeled, match=error):
        run_kernel(mod, "partial_shuffle", PTXLaunch(block=(32, 1, 1), params={"output": 0x100000000}), Memory())


def expected(case,values,delta):
    transformed=[value^0x76543210 if i%32<16 else(value+19)&0xffffffff for i,value in enumerate(values)]
    result=[]
    for i in range(len(values)):
        lane=i%32;b=(33 if case['source_kind']=='literal'else delta if case['source_kind']=='parameter'else transformed[i]if case['source_kind']=='aliased'else lane*13+7)&31
        if case['mode']=='idx':source=b
        elif case['mode']=='up':source=lane-b if lane>=b else lane
        elif case['mode']=='down':source=lane+b if lane+b<=31 else lane
        else:source=lane^b
        result.append(transformed[i-lane+source])
    return result


@pytest.mark.parametrize('level',['safe','mined','sched','opt'])
@pytest.mark.parametrize('case',CASES,ids=lambda case:case['name'])
def test_full_warp_shuffle_independent_indices_after_reconvergence(case,level):
    module=parse_module(case['source']);code,labels,words,_,_=generate(module.kernels[case['name']],'sm_80',level)
    assert words
    for delta in (0,1,17,31,32,33,0xffffffff):
        rng=random.Random(15052+delta);values=[rng.getrandbits(32)for _ in range(128)]
        raw=struct.pack('<128I',*values);reference=expected(case,values,delta);guard=b'\xa5'*64
        for engine in ('sass','poisoned','ptx'):
            memory=Memory();out,inp=0x100000000,0x100010000
            memory.write_bytes(inp-64,guard+raw+guard);memory.write_bytes(out-64,guard+bytes(512)+guard)
            if engine=='ptx':run_kernel(module,case['name'],PTXLaunch(block=(128,1,1),params={'output':out,'input':inp,'delta':delta}),memory)
            else:Machine(load_listing(listing(code,labels)),Launch(block=(128,1,1),params=struct.pack('<QQI',out,inp,delta),poison=0xdeadbeef if engine=='poisoned'else None),memory).run()
            assert[memory.read(out+4*i,4)for i in range(128)]==reference
            assert bytes(memory.read(inp+i,1)for i in range(512))==raw
            for address in(out,inp):
                for offset in(-64,512):assert bytes(memory.read(address+offset+i,1)for i in range(64))==guard


@pytest.mark.parametrize('instruction',[
    'shfl.sync.idx.b32 %result,%value,%b,31,%b;',
    'shfl.sync.down.b32 %result,%value,%b,31,0;',
    'shfl.sync.up.b32 %result,%value,%b,31,0xffffffff;',
    'shfl.sync.idx.b32 %result,%value,%b,0x101f,0xffffffff;',
    '@%branch shfl.sync.idx.b32 %result,%value,%b,31,0xffffffff;',
    'shfl.sync.idx.b64 %result,%value,%b,31,0xffffffff;',
    'shfl.sync.unknown.b32 %result,%value,%b,31,0xffffffff;',
])
def test_unadmitted_shuffle_mask_clamp_predicate_and_type_reject(instruction):
    original=CASES[0]['source'];old='shfl.sync.idx.b32 %result,%value,33,31,0xffffffff;'
    assert old in original
    with pytest.raises(ra.NotSupported,match='PTX line|shuffle|shfl'):
        generate(parse_module(original.replace(old,instruction)).kernels[CASES[0]['name']],'sm_80','safe')
