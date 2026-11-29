"""Measured deterministic warp reductions for FP32 NCHW CNN training.

Each lane accumulates every 32nd term with separate FP32 multiply/add.
A fixed five-shuffle tree combines lanes. Unknown shapes retain serial order.
"""
from dataclasses import replace
from hashlib import sha256
import math

from .kernels import canonical


def conv_weight(base):
    if base.op != 'conv2d_dw':
        return base
    (batch, outputs, oh, ow), (_, channels, height, width) = base.inputs
    _, _, kh, kw = base.output
    sh, sw = base.attrs['stride']
    ph, pw = base.attrs['padding']
    dh, dw = base.attrs['dilation']
    terms = batch * oh * ow
    count = math.prod(base.output)
    signature = {'baseline': base.signature, 'implementation': 'warp_weight_gradient', 'warps': 4}
    name = 'oa_conv_dw_' + sha256(canonical(signature)).hexdigest()[:20]
    lines = [f'''.visible .entry {name}(.param .u64 gradient,.param .u64 input,.param .u64 output) {{
.reg .b32 %r<32>; .reg .b64 %d<10>; .reg .f32 %f<5>; .reg .pred %p<8>;
ld.param.u64 %d0,[gradient]; ld.param.u64 %d1,[input]; ld.param.u64 %d2,[output];
mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5;
mad.lo.u32 %r4,%r1,4,%r3; setp.ge.u32 %p0,%r4,{count}; @%p0 bra done;
div.u32 %r5,%r4,{channels*kh*kw}; rem.u32 %r6,%r4,{channels*kh*kw};
div.u32 %r7,%r6,{kh*kw}; rem.u32 %r8,%r6,{kh*kw};
div.u32 %r9,%r8,{kw}; rem.u32 %r10,%r8,{kw};
mul.lo.u32 %r9,%r9,{dh}; sub.s32 %r9,%r9,{ph};
mul.lo.u32 %r10,%r10,{dw}; sub.s32 %r10,%r10,{pw};
mov.u32 %r11,%r2; mov.f32 %f0,0f00000000;
loop:
div.u32 %r12,%r11,{oh*ow}; rem.u32 %r13,%r11,{oh*ow};
div.u32 %r14,%r13,{ow}; rem.u32 %r15,%r13,{ow};
mad.lo.u32 %r16,%r14,{sh},%r9; mad.lo.u32 %r17,%r15,{sw},%r10;
setp.ge.s32 %p1,%r16,0; setp.lt.s32 %p2,%r16,{height}; and.pred %p1,%p1,%p2;
setp.ge.s32 %p2,%r17,0; and.pred %p1,%p1,%p2;
setp.lt.s32 %p2,%r17,{width}; and.pred %p1,%p1,%p2;
setp.lt.u32 %p2,%r11,{terms}; and.pred %p1,%p1,%p2;
mad.lo.u32 %r18,%r12,{channels},%r7; mad.lo.u32 %r18,%r18,{height},%r16;
mad.lo.u32 %r18,%r18,{width},%r17;
mad.lo.u32 %r19,%r12,{outputs},%r5; mad.lo.u32 %r19,%r19,{oh*ow},%r13;
mul.wide.u32 %d3,%r18,4; add.u64 %d4,%d1,%d3;
mul.wide.u32 %d5,%r19,4; add.u64 %d6,%d0,%d5;
mov.f32 %f1,0f00000000; mov.f32 %f2,0f00000000;
@%p1 ld.global.f32 %f1,[%d4]; @%p1 ld.global.f32 %f2,[%d6];
mul.rn.f32 %f3,%f1,%f2; add.rn.f32 %f0,%f0,%f3;
add.u32 %r11,%r11,32; setp.lt.u32 %p3,%r11,{(terms+31)//32*32}; @%p3 bra loop;''']
    for delta in (16, 8, 4, 2, 1):
        lines += [f'shfl.sync.bfly.b32 %f1,%f0,{delta},31,0xffffffff; add.rn.f32 %f0,%f0,%f1;']
    lines += ['setp.ne.u32 %p0,%r2,0; @%p0 bra done;',
              'mul.wide.u32 %d7,%r4,4; add.u64 %d8,%d2,%d7; st.global.f32 [%d8],%f0;', 'done: ret; }']
    return replace(base, name=name, ptx='\n'.join(lines), grid=((count+3)//4, 1, 1), threads=128)


def nchw_sum(base):
    if (base.op != 'sum_to' or len(base.inputs[0]) != 4 or len(base.output) != 4
            or base.output[1:] != (base.inputs[0][1], 1, 1)
            or base.output[0] not in (1, base.inputs[0][0])):
        return base
    batch, channels, height, width = base.inputs[0]
    spatial = height*width
    reduce_batch = base.output[0] == 1
    terms = (batch if reduce_batch else 1)*spatial
    count = math.prod(base.output)
    signature = {'baseline': base.signature, 'implementation': 'warp_nchw_sum', 'warps': 4}
    name = 'oa_nchw_sum_' + sha256(canonical(signature)).hexdigest()[:20]
    lines = [f'''.visible .entry {name}(.param .u64 input,.param .u64 output) {{
.reg .b32 %r<16>; .reg .b64 %d<6>; .reg .f32 %f<3>; .reg .pred %p<4>;
ld.param.u64 %d0,[input]; ld.param.u64 %d1,[output];
mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5;
mad.lo.u32 %r4,%r1,4,%r3; setp.ge.u32 %p0,%r4,{count}; @%p0 bra done;
mov.u32 %r5,%r2; mov.f32 %f0,0f00000000;
loop:
setp.lt.u32 %p1,%r5,{terms};''']
    if reduce_batch:
        lines += [f'div.u32 %r6,%r5,{spatial}; rem.u32 %r7,%r5,{spatial};',
                  f'mad.lo.u32 %r8,%r6,{channels},%r4; mad.lo.u32 %r8,%r8,{spatial},%r7;']
    else:
        lines += [f'mad.lo.u32 %r8,%r4,{spatial},%r5;']
    lines += ['mul.wide.u32 %d2,%r8,4; add.u64 %d3,%d0,%d2;',
              'mov.f32 %f1,0f00000000; @%p1 ld.global.f32 %f1,[%d3]; add.rn.f32 %f0,%f0,%f1;',
              f'add.u32 %r5,%r5,32; setp.lt.u32 %p2,%r5,{(terms+31)//32*32}; @%p2 bra loop;']
    for delta in (16, 8, 4, 2, 1):
        lines += [f'shfl.sync.bfly.b32 %f1,%f0,{delta},31,0xffffffff; add.rn.f32 %f0,%f0,%f1;']
    lines += ['setp.ne.u32 %p0,%r2,0; @%p0 bra done;',
              'mul.wide.u32 %d4,%r4,4; add.u64 %d5,%d1,%d4; st.global.f32 [%d5],%f0;', 'done: ret; }']
    return replace(base, name=name, ptx='\n'.join(lines), grid=((count+3)//4, 1, 1), threads=128)



CONV_WEIGHT_INPUTS = frozenset({
    ((2, 12, 23, 29), (2, 3, 23, 29)),
    ((2, 12, 23, 29), (2, 12, 23, 29)),
    ((8, 32, 32, 32), (8, 3, 32, 32)),
    ((8, 32, 32, 32), (8, 32, 32, 32)),
})
NCHW_SUM_INPUTS = frozenset({(2, 12, 23, 29), (8, 32, 32, 32)})


def select(kernel):
    if (kernel.op == 'conv2d_dw' and kernel.inputs in CONV_WEIGHT_INPUTS and kernel.output[2:] == (3, 3)
            and kernel.attrs == {'stride': [1, 1], 'padding': [1, 1], 'dilation': [1, 1]}):
        return conv_weight(kernel)
    if kernel.op == 'sum_to' and kernel.inputs[0] in NCHW_SUM_INPUTS:
        return nchw_sum(kernel)
    return kernel
