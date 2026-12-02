"""Independent full-buffer checks for wide scalar and FP32 atomic admission."""
import struct
import pytest

from openassembler.build import generate
from openassembler.backend import ra
from openassembler.emu.machine import Launch, Machine, Memory
from openassembler.emu.program import load_listing
from openassembler.ptx.interp import Launch as PLaunch, run_kernel
from openassembler.ptx.parse import parse_module
from tests.backend_harness import listing
from tests.ragged_scalar_helpers import cases, inputs, check, GRID, THREADS, N, CHOICE, GUARD

CASES=list(cases())


@pytest.mark.parametrize('level',['safe','mined','sched','opt'])
@pytest.mark.parametrize('seed',[1,2])
@pytest.mark.parametrize('case,mode',[(case,mode)for case in CASES for mode in ((0,1)if case['kind']=='atomic' else(0,))],
                         ids=[case['name']+'-'+str(mode)for case in CASES for mode in ((0,1)if case['kind']=='atomic' else(0,))])
def test_complete_bits_predication_aliases_atomics_and_guards(case,mode,seed,level):
    module=parse_module(case['source']);code,labels,words,_,_=generate(module.kernels[case['entry']],'sm_80',level)
    assert words
    before=inputs(case,seed,mode);addresses={name:0x100000000+i*0x100000 for i,name in enumerate(before)}
    params={**addresses,'n':N,'mode':mode}if case['kind']=='atomic' else{**addresses,'n':N,'choice':CHOICE}
    packed=struct.pack('<QQQII',*(addresses[name]for name in ('output','state','input')),N,mode)if case['kind']=='atomic' else struct.pack('<QQI4xQ',addresses['output'],addresses['input'],N,CHOICE)
    for engine in ('ptx','normal','poisoned'):
        memory=Memory()
        for name,data in before.items():memory.write_bytes(addresses[name]-256,GUARD+data+GUARD)
        for cta in range(GRID[0]):
            if engine=='ptx':run_kernel(module,case['entry'],PLaunch(grid=GRID,block=(THREADS,1,1),ctaid=(cta,0,0),params=params),memory)
            else:Machine(load_listing(listing(code,labels)),Launch(grid=GRID,block=(THREADS,1,1),ctaid=(cta,0,0),params=packed,poison=0xdeadbeef if engine=='poisoned'else None),memory).run()
        actual={name:bytes(memory.read(addresses[name]+i,1)for i in range(len(data)))for name,data in before.items()}
        assert check(case,before,actual,mode=mode)['passed']
        for name,data in before.items():
            for offset in (-256,len(data)):assert bytes(memory.read(addresses[name]+offset+i,1)for i in range(256))==GUARD


@pytest.mark.parametrize('operation',[
    'cvt.rm.f32.s64 %f,%v;', 'cvt.rn.f32.s64 %f,{%v,%v};',
    'cvt.rn.f64.s64 %v,%v;', 'neg.u64 %v,%v;', 'not.s64 %v,%v;',
    'atom.shared.add.f32 %f,[%address],%f;', 'atom.acquire.gpu.global.add.f32 %f,[%address],%f;',
    'atom.relaxed.sys.global.add.f32 %f,[%address],%f;', 'atom.global.add.f64 %f,[%address],%f;',
    'atom.global.add.f32 %f,[%address+1],%f;', 'atom.global.add.f32 %f,[%address],{%f,%f};',
    'red.release.gpu.global.add.f32 [%address],%f;'])
def test_unvalidated_rounding_types_scopes_and_operands_reject(operation):
    source=f'''.version 8.7
.target sm_80
.address_size 64
.entry invalid(.param .u64 p){{
.reg .b64 %address,%v; .reg .f32 %f;
ld.param.u64 %address,[p]; mov.u64 %v,0; mov.f32 %f,0f00000000;
{operation} st.global.f32 [%address],%f; ret; }}'''
    with pytest.raises(ra.NotSupported,match='contract|requires'):
        generate(parse_module(source).kernels['invalid'],'sm_80','safe')


@pytest.mark.parametrize('clobber',[2,3])
def test_wide_conversion_source_stays_live_until_async_collection(clobber):
    from openassembler.backend.compile import Out,schedule
    code=schedule([Out('I2F.S64 R4, R2',True,[2,3],[4]),
                   Out(f'MOV R{clobber}, 0x1',False,[],[clobber]),
                   Out('STG.E [R6.64], R4',False,[6,7,4],[])])
    read_barrier=code[0][1].rbar
    assert read_barrier != 7
    assert code[1][1].wait & (1<<read_barrier)


@pytest.mark.parametrize('form',['global.add.noftz.f32','shared.add.f32','relaxed.sys.global.add.f32','add.f32'])
def test_reference_rejects_unmodeled_float_atomic_semantics(form):
    from openassembler.ptx.interp import NotModeled
    source=f'''.version 8.7
.target sm_80
.address_size 64
.entry invalid(.param .u64 p){{
.reg .u64 %address; .reg .f32 %value,%old;
ld.param.u64 %address,[p]; mov.f32 %value,0f3f800000;
atom.{form} %old,[%address],%value; ret; }}'''
    module=parse_module(source);memory=Memory();memory.write(0x100000000,4,0)
    with pytest.raises(NotModeled,match='float atomics'):
        run_kernel(module,'invalid',PLaunch(block=(1,1,1),params={'p':0x100000000}),memory)
