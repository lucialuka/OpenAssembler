"""Measured FP32 SIMT matrix tile with eight ordered accumulators per thread."""
from dataclasses import replace
from hashlib import sha256

from .kernels_matmul import _dimensions


def register_tile(base):
    m, n, k, ar, ak, bc, bk = _dimensions(base)
    name = 'oa_register_mm_' + sha256(base.ptx.encode()).hexdigest()[:20]
    params = [f'.param .u64 a{i}' for i in range(len(base.inputs))] + ['.param .u64 output']
    lines = [f'.visible .entry {name}({",".join(params)}) {{',
             '.reg .b32 %r<36>; .reg .b64 %d<16>; .reg .f32 %f<24>; .reg .pred %p<8>;',
             '.shared .align 4 .b8 tile[2176];']
    for i in range(len(base.inputs)):
        lines.append(f'ld.param.u64 %d{i},[a{i}];')
    lines += ['ld.param.u64 %d3,[output]; mov.u32 %r0,%tid.x;',
              'mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ctaid.y;',
              'and.b32 %r3,%r0,15; shr.u32 %r4,%r0,4;',
              'mul.lo.u32 %r5,%r1,32; mul.lo.u32 %r6,%r2,32; mov.u32 %r7,0; mov.u32 %r30,tile;']
    lines += [f'mov.f32 %f{i},0f00000000;' for i in range(8)]
    lines += ['loop:']
    for which, row_stride, k_stride, width, shared_base, shared_stride in (
            (0, ar, ak, m, 0, 8), (1, bc, bk, n, 1024, 9)):
        for j in range(2):
            lines += [f'add.u32 %r8,%r0,{j*128}; shr.u32 %r9,%r8,3; and.b32 %r10,%r8,7;',
                      f'add.u32 %r11,%r9,%r{6 if which==0 else 5}; add.u32 %r12,%r7,%r10;',
                      f'setp.lt.u32 %p0,%r11,{width}; setp.lt.u32 %p1,%r12,{k}; and.pred %p2,%p0,%p1;',
                      f'mul.lo.u32 %r13,%r11,{row_stride}; mad.lo.u32 %r13,%r12,{k_stride},%r13;',
                      f'mul.wide.u32 %d4,%r13,4; add.u64 %d5,%d{which},%d4;',
                      'mov.f32 %f8,0f00000000; @%p2 ld.global.f32 %f8,[%d5];',
                      f'mad.lo.u32 %r14,%r9,{shared_stride},%r10; mad.lo.u32 %r14,%r14,4,{shared_base};',
                      'add.u32 %r14,%r30,%r14; st.shared.f32 [%r14],%f8;']
    lines += ['bar.sync 0;', 'mad.lo.u32 %r15,%r4,32,%r30; mad.lo.u32 %r16,%r3,36,1024; add.u32 %r16,%r30,%r16;']
    for q in range(8):
        for i in range(4):
            lines += [f'ld.shared.f32 %f{8+i},[%r15+{i*256+q*4}];']
        for j in range(2):
            lines += [f'ld.shared.f32 %f{12+j},[%r16+{j*576+q*4}];']
        for i in range(4):
            for j in range(2):
                lines += [f'mul.rn.f32 %f14,%f{8+i},%f{12+j}; add.rn.f32 %f{i*2+j},%f{i*2+j},%f14;']
    lines += ['bar.sync 0;', f'add.u32 %r7,%r7,8; setp.lt.u32 %p3,%r7,{k}; @%p3 bra loop;',
              'add.u32 %r17,%r6,%r4; add.u32 %r18,%r5,%r3;']
    for i in range(4):
        for j in range(2):
            acc = i*2+j
            lines += [f'add.u32 %r19,%r17,{i*8}; add.u32 %r20,%r18,{j*16};',
                      f'setp.lt.u32 %p0,%r19,{m}; setp.lt.u32 %p1,%r20,{n}; and.pred %p2,%p0,%p1;']
            if len(base.inputs) == 3:
                lines += ['mul.wide.u32 %d6,%r20,4; add.u64 %d7,%d2,%d6;',
                          f'mov.f32 %f15,0f00000000; @%p2 ld.global.f32 %f15,[%d7]; add.rn.f32 %f{acc},%f{acc},%f15;']
            lines += [f'mad.lo.u32 %r21,%r19,{n},%r20; mul.wide.u32 %d8,%r21,4; add.u64 %d9,%d3,%d8;',
                      f'@%p2 st.global.f32 [%d9],%f{acc};']
    lines += ['ret;', '}']
    return replace(base, name=name, ptx='\n'.join(lines), grid=((n+31)//32, (m+31)//32, 1), threads=128)


REGISTER_TILE_SHAPES = frozenset({(256, 768, 256), (128, 768, 128), (256, 256, 768)})


def select(kernel):
    if kernel.op == 'linear' and _dimensions(kernel)[:3] in REGISTER_TILE_SHAPES:
        return register_tile(kernel)
    return kernel
