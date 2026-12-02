"""Exact independent references for full-width conversions, unary ops and atomics."""
from collections import Counter
import math
import random
import struct

HEADER = '.version 8.7\n.target sm_80\n.address_size 64\n'
LANES, N, THREADS, GRID, BINS = 96, 67, 32, (3, 1, 1), 17
GUARD, SENTINEL, MASK = b'\xa5'*256, 0x13579bdf, (1<<64)-1
CHOICE = 0xfedcba9876543211


def pack32(values): return struct.pack('<'+'I'*len(values), *values)
def pack64(values): return struct.pack('<'+'Q'*len(values), *values)
def unpack32(raw): return list(struct.unpack('<'+'I'*(len(raw)//4), raw))
def unpack64(raw): return list(struct.unpack('<'+'Q'*(len(raw)//8), raw))


def integer_float_bits(value, signed, rounding):
    """Integer-only IEEE binary32 conversion, independent of emulator FP code."""
    value &= MASK
    if signed and value>>63: value -= 1<<64
    sign, magnitude = int(value<0), abs(value)
    if not magnitude: return 0
    exponent = magnitude.bit_length()-1
    shift = max(0, exponent-23)
    significand = magnitude>>shift if shift else magnitude<<(23-exponent)
    if shift and rounding == 'rn':
        remainder = magnitude & ((1<<shift)-1)
        half = 1<<(shift-1)
        significand += int(remainder>half or remainder==half and significand&1)
        if significand == 1<<24: significand >>= 1; exponent += 1
    return sign<<31 | (exponent+127)<<23 | significand & 0x7fffff


def float_add_bits(old, value):
    def flushed(bits): return bits & 0x80000000 if bits & 0x7f800000 == 0 else bits
    a, b = [struct.unpack('<f', struct.pack('<I', flushed(x)))[0] for x in (old,value)]
    result = a+b
    try: raw = struct.unpack('<I', struct.pack('<f', result))[0]
    except OverflowError: raw = 0xff800000 if result<0 else 0x7f800000
    return flushed(raw)


def same_float(a,b):
    nan = lambda bits: bits & 0x7f800000 == 0x7f800000 and bits & 0x7fffff != 0
    return a == b or nan(a) and nan(b)


def cases():
    for signed in (True,False):
        for rounding in ('rn','rz'):
            dtype = 's64' if signed else 'u64'; name = f'convert_{rounding}_{dtype}'
            literal = -9223372036854775807 if signed else 18446744073709551615
            body = f'''.visible .entry {name}(.param .u64 output,.param .u64 input,.param .u32 n,.param .u64 choice) {{
.reg .b64 %o,%i,%p,%q,%v,%save,%choice; .reg .u32 %t,%c,%lane,%n,%j; .reg .f32 %f<4>; .reg .pred %tail,%take;
ld.param.u64 %o,[output]; ld.param.u64 %i,[input]; ld.param.u32 %n,[n]; ld.param.u64 %choice,[choice];
mov.u32 %t,%tid.x; mov.u32 %c,%ctaid.x; mad.lo.u32 %lane,%c,32,%t;
setp.ge.u32 %tail,%lane,%n; @%tail bra done;
mul.wide.u32 %p,%lane,8; add.u64 %p,%i,%p; ld.global.u64 %v,[%p]; mov.b64 %save,%v;
cvt.{rounding}.f32.{dtype} %f0,%v; cvt.{rounding}.f32.{dtype} %f1,%choice;
cvt.{rounding}.f32.{dtype} %f2,{literal}; mov.b32 %f3,{SENTINEL};
neg.s64 %v,%v; rem.u32 %j,%lane,2; setp.eq.u32 %take,%j,0;
@%take cvt.{rounding}.f32.{dtype} %f3,%save;
mul.wide.u32 %q,%lane,16; add.u64 %q,%o,%q;
st.global.f32 [%q],%f0; st.global.f32 [%q+4],%f1; st.global.f32 [%q+8],%f2; st.global.f32 [%q+12],%f3;
done: ret; }}'''
            yield dict(name=name, entry=name, kind='conversion', signed=signed, rounding=rounding, literal=literal, source=HEADER+body)
    body = f'''.visible .entry unary64(.param .u64 output,.param .u64 input,.param .u32 n,.param .u64 choice) {{
.reg .b64 %o,%i,%p,%q,%v,%choice,%a,%b,%c,%d,%e,%f; .reg .u32 %t,%cta,%lane,%n; .reg .pred %tail;
ld.param.u64 %o,[output]; ld.param.u64 %i,[input]; ld.param.u32 %n,[n]; ld.param.u64 %choice,[choice];
mov.u32 %t,%tid.x; mov.u32 %cta,%ctaid.x; mad.lo.u32 %lane,%cta,32,%t;
setp.ge.u32 %tail,%lane,%n; @%tail bra done;
mul.wide.u32 %p,%lane,8; add.u64 %p,%i,%p; ld.global.u64 %v,[%p];
neg.s64 %a,%v; not.b64 %v,%v; mov.b64 %b,%v;
neg.s64 %c,%choice; not.b64 %d,%choice;
neg.s64 %e,9223372036854775808; not.b64 %f,0xffffffffffffffff;
mul.wide.u32 %q,%lane,48; add.u64 %q,%o,%q;
st.global.u64 [%q],%a; st.global.u64 [%q+8],%b; st.global.u64 [%q+16],%c;
st.global.u64 [%q+24],%d; st.global.u64 [%q+32],%e; st.global.u64 [%q+40],%f;
done: ret; }}'''
    yield dict(name='unary64',entry='unary64',kind='unary',source=HEADER+body)
    for family in ('atom','red'):
        for prefix in ('global','relaxed.gpu.global'):
            name = family+'_'+prefix.replace('.','_')
            operation = f'{family}.{prefix}.add.f32 '+('%old,[%address+4],%value;' if family=='atom' else '[%address+4],%value;')
            body = f'''.visible .entry {name}(.param .u64 output,.param .u64 state,.param .u64 input,.param .u32 n,.param .u32 mode) {{
.reg .b64 %o,%s,%i,%p,%q,%address; .reg .u32 %t,%cta,%lane,%n,%mode,%bin,%j; .reg .f32 %old,%value; .reg .pred %tail,%take,%contended;
ld.param.u64 %o,[output]; ld.param.u64 %s,[state]; ld.param.u64 %i,[input]; ld.param.u32 %n,[n]; ld.param.u32 %mode,[mode];
mov.u32 %t,%tid.x; mov.u32 %cta,%ctaid.x; mad.lo.u32 %lane,%cta,32,%t;
setp.ge.u32 %tail,%lane,%n; @%tail bra done;
mul.wide.u32 %p,%lane,4; add.u64 %q,%i,%p; ld.global.f32 %value,[%q];
setp.ne.u32 %contended,%mode,0; rem.u32 %j,%lane,{BINS}; selp.u32 %bin,%j,%lane,%contended;
mul.wide.u32 %q,%bin,4; add.u64 %address,%s,%q;
rem.u32 %j,%lane,2; setp.eq.u32 %take,%j,0; mov.b32 %old,{SENTINEL};
@%take {operation}
add.u64 %q,%o,%p; st.global.f32 [%q],%old;
done: ret; }}'''
            yield dict(name=name,entry=name,kind='atomic',family=family,source=HEADER+body)


def inputs(case,seed=1,mode=0):
    if case['kind'] != 'atomic':
        edge = [0,1,MASK,1<<63,(1<<63)-1,(1<<32)-1,1<<32,(1<<24)-1,(1<<24)+1,(1<<24)+3]
        for power in (25,31,32,47,53,62,63): edge += [(1<<power)-1,(1<<power)+1,(1<<power)+(1<<max(0,power-24)), MASK^((1<<power)-1)]
        rng=random.Random(seed); data=(edge+[rng.getrandbits(64) for _ in range(LANES)])[:LANES]
        size=16 if case['kind']=='conversion' else 48
        return dict(output=pack32([SENTINEL]*(LANES*size//4)), input=pack64(data))
    edges = [0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,
             0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc01234]
    state=[0x12345678]+([0x3e800000]*BINS if mode else [edges[(i+seed)%len(edges)] for i in range(LANES)])
    data=[0x3f000000]*LANES if mode else [edges[(i*3+seed+1)%len(edges)] for i in range(LANES)]
    return dict(output=pack32([SENTINEL]*LANES),state=pack32(state),input=pack32(data))


def check(case,before,actual,n=N,mode=0):
    assert actual['input']==before['input'], 'input changed'
    if case['kind']!='atomic':
        data=unpack64(before['input']); wanted=[]
        for i,value in enumerate(data):
            if case['kind']=='conversion':
                convert=lambda x:integer_float_bits(x,case['signed'],case['rounding'])
                wanted.extend([convert(value),convert(CHOICE),convert(case['literal']),convert(value) if i%2==0 else SENTINEL] if i<n else [SENTINEL]*4)
            else:
                wanted.extend([(-value)&MASK,(~value)&MASK,(-CHOICE)&MASK,(~CHOICE)&MASK,1<<63,0] if i<n else [SENTINEL|(SENTINEL<<32)]*6)
        assert actual['output']==(pack32(wanted) if case['kind']=='conversion' else pack64(wanted)),case['name']
    else:
        old,values,output,state=map(unpack32,(before['state'],before['input'],actual['output'],actual['state']))
        assert state[0]==old[0]
        assert all(output[i]==SENTINEL for i in range(LANES) if i>=n or i%2 or case['family']=='red')
        for bin_index in range(BINS if mode else LANES):
            participants=[i for i in range(n) if i%2==0 and (i%BINS if mode else i)==bin_index]
            initial=old[bin_index+1]
            if mode:
                expected=struct.unpack('<I',struct.pack('<f',.25+.5*len(participants)))[0]
                assert state[bin_index+1]==expected
                if case['family']=='atom':
                    expected_returns=[struct.unpack('<I',struct.pack('<f',.25+.5*i))[0] for i in range(len(participants))]
                    assert Counter(output[i] for i in participants)==Counter(expected_returns)
            else:
                expected=float_add_bits(initial,values[bin_index]) if participants else initial
                assert same_float(state[bin_index+1],expected),(case['name'],bin_index,hex(state[bin_index+1]),hex(expected))
                if participants and case['family']=='atom': assert output[bin_index]==initial
    return dict(passed=True,compared_bytes=sum(map(len,actual.values())))
