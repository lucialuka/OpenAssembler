"""Bounded dense FP32 EmbeddingBag with deterministic duplicate accumulation."""
import hashlib
import math

RAGGED_OPS = frozenset({'embedding_bag', 'embedding_bag_grad'})


def ragged_domains(plan, specs):
    """Derive input obligations from executable steps, never caller annotations."""
    domains = []
    external = {spec['name'] for spec in plan.get('inputs', [])}
    for step in plan.get('steps', []):
        if step.get('kernel') != 'embedding_bag':
            continue
        indices, offsets, _ = step['inputs']
        if indices not in external or offsets not in external:
            raise ValueError('EmbeddingBag indices and offsets must be external validated inputs')
        domain = {'indices': indices, 'offsets': offsets,
                  'tokens': specs[indices]['shape'][0],
                  'include_last_offset': step['attrs']['include_last_offset']}
        if domain not in domains:
            domains.append(domain)
    return domains


def validate_offsets(plan, values):
    """Check complete int64 offset values on the host before any native launch."""
    for domain in plan.get('ragged_domains', []):
        offsets = values[domain['offsets']].detach().cpu()
        count = domain['tokens']
        if (int(offsets[0]) != 0 or bool((offsets < 0).any()) or bool((offsets > count).any())
                or bool((offsets[1:] < offsets[:-1]).any())
                or domain['include_last_offset'] and int(offsets[-1]) != count):
            raise ValueError(f"{domain['offsets']}: EmbeddingBag offsets must start at zero, be nondecreasing within [0, {count}] and end at the token count when include_last_offset=True")


def emit_ragged_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of
    attrs = dict(attrs or {})
    out = shape_of(output)
    shapes = tuple(shape_of(x, dtypes=('i64', 'f32')) for x in inputs)
    valid = (op in RAGGED_OPS and len(shapes) == 3
             and [x.get('dtype', 'f32') for x in inputs] == ['i64', 'i64', 'f32']
             and len(shapes[0]) == len(shapes[1]) == 1 and len(shapes[2]) == len(out) == 2
             and set(attrs) == {'mode', 'include_last_offset'}
             and attrs['mode'] in ('sum', 'mean') and type(attrs['include_last_offset']) is bool)
    if valid:
        bags = shapes[1][0] - int(attrs['include_last_offset'])
        valid = bags > 0 and (out == (bags, shapes[2][1]) if op == 'embedding_bag'
                             else shapes[2] == (bags, out[1]))
    if not valid:
        raise ValueError(f'invalid {op} shapes, dtypes or attributes')
    width = out[1]
    tokens = shapes[0][0]
    name = 'oa_model_' + hashlib.sha256(canonical({'op': op, 'inputs': shapes, 'output': out, 'attrs': attrs})).hexdigest()[:20]
    lines = [f'.visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 a2,.param .u64 output) {{',
             '.reg .b32 %r<24>; .reg .b64 %d<10>; .reg .f32 %f<4>; .reg .pred %p<6>;',
             'ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2]; ld.param.u64 %d3,[output];',
             'mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;',
             f'setp.ge.u32 %p0,%r2,{math.prod(out)}; @%p0 bra done;',
             f'div.u32 %r3,%r2,{width}; rem.u32 %r4,%r2,{width}; mov.f32 %f0,0f00000000;']

    def load(pointer, index, target, kind='f32', size=4):
        lines.extend([f'mul.wide.u32 %d4,{index},{size}; add.u64 %d5,%d{pointer},%d4;',
                      f'ld.global.{kind} {target},[%d5];'])

    def offset(index, target):
        # Full int64 values are checked against MAX_ELEMENTS before launch.
        load(1, index, '%d6', 'u64', 8)
        lines.append(f'cvt.u32.u64 {target},%d6;')

    if op == 'embedding_bag':
        offset('%r3', '%r5')
        lines += ['add.u32 %r6,%r3,1;', f'mov.u32 %r7,{tokens};']
        if attrs['include_last_offset']:
            offset('%r6', '%r7')
        else:
            lines += [f'setp.ge.u32 %p1,%r6,{bags}; @%p1 bra have_end;']
            offset('%r6', '%r7')
            lines += ['have_end:']
        lines += ['sub.u32 %r8,%r7,%r5;', 'loop:', 'setp.ge.u32 %p1,%r5,%r7; @%p1 bra finish;']
        load(0, '%r5', '%d6', 'u64', 8)
        lines += ['cvt.u32.u64 %r9,%d6;', f'mad.lo.u32 %r9,%r9,{width},%r4;']
        load(2, '%r9', '%f1')
        lines += ['add.rn.f32 %f0,%f0,%f1; add.u32 %r5,%r5,1; bra loop;', 'finish:']
        if attrs['mode'] == 'mean':
            lines += ['setp.eq.u32 %p1,%r8,0; @%p1 bra store;',
                      'cvt.rn.f32.u32 %f1,%r8; div.rn.f32 %f0,%f0,%f1;']
    else:
        # Each output element owns its complete reduction and writes even zero.
        # Token-order gather avoids FP32 atomic ordering and zero-fill races.
        lines += ['mov.u32 %r5,0;', 'loop:', f'setp.ge.u32 %p1,%r5,{tokens}; @%p1 bra store;']
        load(0, '%r5', '%d6', 'u64', 8)
        lines += ['cvt.u32.u64 %r9,%d6; setp.ne.u32 %p2,%r9,%r3; @%p2 bra next;',
                  f'mov.u32 %r10,0; mov.u32 %r11,{bags};', 'search:',
                  'add.u32 %r12,%r10,1; setp.ge.u32 %p2,%r12,%r11; @%p2 bra found;',
                  'add.u32 %r12,%r10,%r11; shr.u32 %r12,%r12,1;']
        offset('%r12', '%r13')
        lines += ['setp.le.u32 %p2,%r13,%r5; selp.u32 %r10,%r12,%r10,%p2;',
                  'selp.u32 %r11,%r11,%r12,%p2; bra search;', 'found:']
        if attrs['mode'] == 'mean':
            offset('%r10', '%r6')
            lines += ['add.u32 %r12,%r10,1;', f'mov.u32 %r7,{tokens};']
            if attrs['include_last_offset']:
                offset('%r12', '%r7')
            else:
                lines += [f'setp.ge.u32 %p3,%r12,{bags}; @%p3 bra have_end;']
                offset('%r12', '%r7')
                lines += ['have_end:']
            lines += ['sub.u32 %r8,%r7,%r6; cvt.rn.f32.u32 %f2,%r8;']
        lines += [f'mad.lo.u32 %r9,%r10,{width},%r4;']
        load(2, '%r9', '%f1')
        if attrs['mode'] == 'mean':
            lines += ['div.rn.f32 %f1,%f1,%f2;']
        lines += ['add.rn.f32 %f0,%f0,%f1;', 'next:', 'add.u32 %r5,%r5,1; bra loop;']
    lines += ['store:', 'mul.wide.u32 %d4,%r2,4; add.u64 %d5,%d3,%d4; st.global.f32 [%d5],%f0;', 'done:', 'ret;', '}']
    return KernelSpec(name, op, shapes, out, attrs, ((math.prod(out)+127)//128, 1, 1), 128, '\n'.join(lines)+'\n')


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
