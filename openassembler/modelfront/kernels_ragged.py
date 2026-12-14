"""Bounded dense FP32 EmbeddingBag with deterministic duplicate accumulation."""
import hashlib
import math

RAGGED_OPS = frozenset({'embedding_bag', 'embedding_bag_grad'})
# Keep the scalar scan for small model plans. Estimate its work from capture
# shapes so a bundle has one stable kernel inventory for variable-length input.
TILED_GRAD_SCAN_THRESHOLD = 1 << 30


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
        count = int(values[domain['indices']].shape[0])
        if count >= 2**32:
            raise ValueError(f"{domain['indices']}: EmbeddingBag token count exceeds u32 range")
        if (int(offsets[0]) != 0 or bool((offsets < 0).any()) or bool((offsets > count).any())
                or bool((offsets[1:] < offsets[:-1]).any())
                or domain['include_last_offset'] and int(offsets[-1]) != count):
            raise ValueError(f"{domain['offsets']}: EmbeddingBag offsets must start at zero, be nondecreasing within [0, {count}] and end at the token count when include_last_offset=True")


def _tiled_bag_gradient(shapes, out, attrs):
    """One warp owns 32 vocabulary rows and 32 columns of the dense gradient.

    Lanes read the same token and update adjacent columns of its row. Each
    column has one owner. Walking the bags and tokens in input order preserves
    the scalar kernel's FP32 addition order, including duplicate indices.
    """
    from .kernels import KernelSpec, canonical

    vocab, width = out
    bags = shapes[2][0]
    column_tiles = (width + 31) // 32
    name = 'oa_bag_grad_' + hashlib.sha256(canonical([shapes, out, attrs])).hexdigest()[:20]
    lines = [
        f'.visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 a2,'
        '.param .u64 output,.param .u32 tokens) {',
        '.reg .u32 %r<32>; .reg .b64 %d<12>; .reg .f32 %f<4>; .reg .pred %p<8>;',
        '.shared .align 4 .b8 accum[4096];',
        'ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2];',
        'ld.param.u64 %d3,[output]; ld.param.u32 %r14,[tokens];',
        'mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;',
        f'div.u32 %r2,%r1,{column_tiles}; shl.b32 %r2,%r2,5;',  # first vocabulary row
        f'rem.u32 %r3,%r1,{column_tiles}; mad.lo.u32 %r3,%r3,32,%r0;',  # column
        f'setp.lt.u32 %p0,%r3,{width};',
        'mov.u32 %r4,accum; mad.lo.u32 %r4,%r0,4,%r4;',  # lane's first shared slot
        'mov.u32 %r5,0; mov.f32 %f0,0f00000000;',
        'clear_rows:', 'mad.lo.u32 %r6,%r5,128,%r4; st.shared.f32 [%r6],%f0;',
        'add.u32 %r5,%r5,1; setp.lt.u32 %p1,%r5,32; @%p1 bra clear_rows;',
        'mov.u32 %r7,0; mov.u32 %r8,0;',  # bag and its validated start offset
        'bags:', 'mul.wide.u32 %d4,%r7,8; add.u64 %d5,%d1,%d4;',
    ]
    if not attrs['include_last_offset']:
        lines += [f'setp.eq.u32 %p1,%r7,{bags-1}; mov.u32 %r9,%r14; @%p1 bra have_end;']
    lines += [
        'ld.global.u64 %d6,[%d5+8]; cvt.u32.u64 %r9,%d6;',
        'have_end:', 'setp.eq.u32 %p1,%r8,%r9; @%p1 bra next_bag;',
        f'mad.lo.u32 %r10,%r7,{width},%r3; mul.wide.u32 %d4,%r10,4; add.u64 %d5,%d2,%d4;',
        'mov.f32 %f0,0f00000000; @%p0 ld.global.f32 %f0,[%d5];',
    ]
    if attrs['mode'] == 'mean':
        lines += ['sub.u32 %r10,%r9,%r8; cvt.rn.f32.u32 %f1,%r10; div.rn.f32 %f0,%f0,%f1;']
    lines += [
        'tokens_loop:', 'mul.wide.u32 %d4,%r8,8; add.u64 %d5,%d0,%d4;',
        'ld.global.u64 %d6,[%d5]; cvt.u32.u64 %r12,%d6; sub.u32 %r12,%r12,%r2;',
        'setp.ge.u32 %p2,%r12,32; @%p2 bra advance;',
        'mad.lo.u32 %r6,%r12,128,%r4; ld.shared.f32 %f2,[%r6];',
        'add.rn.f32 %f2,%f2,%f0; st.shared.f32 [%r6],%f2;',
        'advance:', 'add.u32 %r8,%r8,1; setp.lt.u32 %p1,%r8,%r9; @%p1 bra tokens_loop;',
        'next_bag:', f'add.u32 %r7,%r7,1; setp.lt.u32 %p1,%r7,{bags}; @%p1 bra bags;',
        '@!%p0 bra done; mov.u32 %r5,0;',
        'write_rows:', f'add.u32 %r18,%r2,%r5; setp.ge.u32 %p1,%r18,{vocab}; @%p1 bra done;',
        'mad.lo.u32 %r6,%r5,128,%r4; ld.shared.f32 %f2,[%r6];',
        f'mad.lo.u32 %r19,%r18,{width},%r3; mul.wide.u32 %d4,%r19,4; add.u64 %d5,%d3,%d4;',
        'st.global.f32 [%d5],%f2; add.u32 %r5,%r5,1; setp.lt.u32 %p1,%r5,32; @%p1 bra write_rows;',
        'done:', 'ret;', '}',
    ]
    grid = ((vocab + 31) // 32 * column_tiles, 1, 1)
    return KernelSpec(name, 'embedding_bag_grad', shapes, out, attrs, grid, 32, '\n'.join(lines) + '\n')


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
    if op == 'embedding_bag_grad' and math.prod(out) * shapes[0][0] >= TILED_GRAD_SCAN_THRESHOLD:
        return _tiled_bag_gradient(shapes, out, attrs)
    width = out[1]
    name = 'oa_model_' + hashlib.sha256(canonical({'op': op, 'inputs': shapes, 'output': out, 'attrs': attrs, 'dynamic_tokens': True})).hexdigest()[:20]
    lines = [f'.visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 a2,.param .u64 output,.param .u32 tokens) {{',
             '.reg .b32 %r<24>; .reg .b64 %d<10>; .reg .f32 %f<4>; .reg .pred %p<6>;',
             'ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2]; ld.param.u64 %d3,[output]; ld.param.u32 %r14,[tokens];',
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
        lines += ['add.u32 %r6,%r3,1;', 'mov.u32 %r7,%r14;']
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
        lines += ['mov.u32 %r5,0;', 'loop:', 'setp.ge.u32 %p1,%r5,%r14; @%p1 bra store;']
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
            lines += ['add.u32 %r12,%r10,1;', 'mov.u32 %r7,%r14;']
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
