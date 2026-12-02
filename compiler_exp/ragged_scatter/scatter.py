# Keep launch-bound small regions on the existing gather. This conservative
# threshold separates the retained report cases; it is not a learned cost model.
SCATTER_SCAN_THRESHOLD = 1 << 30


def scatter_selected(policy, indices, output):
    return policy == 'scatter_cas' or (policy == 'auto_cas' and
        math.prod(output['shape']) * math.prod(indices['shape']) >= SCATTER_SCAN_THRESHOLD)


def emit_scatter_kernel(inputs, output, attrs=None):
    """Accumulate into a freshly zeroed dense gradient using exact FP32 CAS.

    The public plan owns zeroing and same-stream ordering. Per-update FP32
    addition preserves subnormals; inter-thread accumulation order is unspecified.
    """
    from .kernels import KernelSpec, canonical, shape_of
    # Share the full existing ragged shape/dtype/attribute validation.
    emit_ragged_kernel('embedding_bag_grad', inputs, output, attrs)
    attrs=dict(attrs or {})
    shapes=tuple(shape_of(x,dtypes=('i64','f32'))for x in inputs);out=shape_of(output)
    bags,width=shapes[2];tokens=shapes[0][0]
    name='oa_model_'+hashlib.sha256(canonical({'op':'embedding_bag_scatter_cas','inputs':shapes,'output':out,'attrs':attrs})).hexdigest()[:20]
    lines=[f'.visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 a2,.param .u64 output) {{',
           '.reg .u32 %r<20>; .reg .b64 %d<12>; .reg .f32 %f<4>; .reg .pred %p<4>;',
           'ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2]; ld.param.u64 %d3,[output];',
           'mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;',
           f'setp.ge.u32 %p0,%r2,{bags*width}; @%p0 bra done;',
           f'div.u32 %r3,%r2,{width}; rem.u32 %r4,%r2,{width};',
           'mul.wide.u32 %d4,%r3,8; add.u64 %d5,%d1,%d4; ld.global.u64 %d6,[%d5]; cvt.u32.u64 %r5,%d6;',
           f'add.u32 %r6,%r3,1; mov.u32 %r7,{tokens};']
    if not attrs['include_last_offset']:
        lines += [f'setp.ge.u32 %p1,%r6,{bags}; @%p1 bra have_end;']
    lines += ['ld.global.u64 %d6,[%d5+8]; cvt.u32.u64 %r7,%d6;', 'have_end:',
              'setp.ge.u32 %p1,%r5,%r7; @%p1 bra done;',
              'mul.wide.u32 %d4,%r2,4; add.u64 %d5,%d2,%d4; ld.global.f32 %f0,[%d5];']
    if attrs['mode']=='mean':
        lines += ['sub.u32 %r8,%r7,%r5; cvt.rn.f32.u32 %f1,%r8; div.rn.f32 %f0,%f0,%f1;']
    lines += ['loop:',
              'mul.wide.u32 %d4,%r5,8; add.u64 %d5,%d0,%d4; ld.global.u64 %d6,[%d5]; cvt.u32.u64 %r9,%d6;',
              f'mad.lo.u32 %r9,%r9,{width},%r4; mul.wide.u32 %d4,%r9,4; add.u64 %d7,%d3,%d4;',
              'mov.u32 %r10,0;', 'retry:',
              'mov.b32 %f2,%r10; add.rn.f32 %f2,%f2,%f0; mov.b32 %r11,%f2;',
              'atom.global.cas.b32 %r12,[%d7],%r10,%r11;',
              'setp.ne.u32 %p2,%r12,%r10; mov.b32 %r10,%r12; @%p2 bra retry;',
              'add.u32 %r5,%r5,1; setp.lt.u32 %p1,%r5,%r7; @%p1 bra loop;',
              'done:', 'ret;', '}']
    return KernelSpec(name,'embedding_bag_scatter_cas',shapes,out,attrs,((bags*width+127)//128,1,1),128,'\n'.join(lines)+'\n')
