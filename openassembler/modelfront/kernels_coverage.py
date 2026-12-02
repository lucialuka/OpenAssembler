"""FP32 algebra and materialized basic indexing for native model graphs."""
import hashlib
import math

COVERAGE_OPS = frozenset({'sqrt', 'rsqrt', 'divide', 'basic_slice', 'basic_slice_backward'})


def normalize_index(shape, key):
    key = key if isinstance(key, tuple) else (key,)
    if sum(item is Ellipsis for item in key) > 1:
        raise ValueError('basic indexing accepts at most one ellipsis')
    consumed = sum(item is not None and item is not Ellipsis for item in key)
    if consumed > len(shape):
        raise ValueError('too many tensor indices')
    expanded = []
    for item in key:
        expanded.extend([slice(None)] * (len(shape)-consumed) if item is Ellipsis else [item])
    if not any(item is Ellipsis for item in key):
        expanded.extend([slice(None)] * (len(shape)-consumed))
    spec, output, axis = [], [], 0
    for item in expanded:
        if item is None:
            spec.append(None)
            output.append(1)
            continue
        length = shape[axis]
        axis += 1
        if type(item) is int:
            index = item + length if item < 0 else item
            if not 0 <= index < length:
                raise ValueError('basic tensor index outside its dimension')
            spec.append(index)
        elif isinstance(item, slice):
            if any(value is not None and type(value) is not int for value in (item.start,item.stop,item.step)):
                raise ValueError('tensor slice bounds must be static integers')
            if item.step is not None and item.step <= 0:
                raise ValueError('tensor slice step must be positive')
            start, stop, step = item.indices(length)
            count = len(range(start, stop, step))
            if count == 0:
                raise ValueError('empty tensor slices are unsupported')
            spec.append([start, step, count])
            output.append(count)
        else:
            raise ValueError('only static integer, positive slice, None and ellipsis indices are supported')
    if len(shape) > 4 or len(output) > 4:
        raise ValueError('basic tensor indexing requires rank at most four')
    return output, spec


def slice_shape(shape, spec):
    if not isinstance(spec, list):
        raise ValueError('basic slice index metadata must be a list')
    axis, output = 0, []
    for item in spec:
        if item is None:
            output.append(1)
            continue
        if axis >= len(shape):
            raise ValueError('basic slice has too many source axes')
        length = shape[axis]
        axis += 1
        if type(item) is int:
            if not 0 <= item < length:
                raise ValueError('basic slice integer outside source dimension')
        elif (isinstance(item,list) and len(item)==3 and all(type(value) is int for value in item)):
            start, step, count = item
            if start < 0 or step < 1 or count < 1 or start+(count-1)*step >= length:
                raise ValueError('basic slice extent outside source dimension')
            output.append(count)
        else:
            raise ValueError('invalid basic slice metadata')
    if axis != len(shape) or max(len(shape),len(output)) > 4:
        raise ValueError('basic slice source/output rank mismatch')
    return tuple(output)


def emit_coverage_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of
    shapes = tuple(shape_of(value) for value in inputs)
    out, attrs = shape_of(output), dict(attrs or {})
    if op in ('sqrt','rsqrt','divide'):
        if attrs or len(shapes) != (2 if op=='divide' else 1) or any(shape!=out for shape in shapes):
            raise ValueError('FP32 algebra requires matching shapes and exact arity')
    elif op in ('basic_slice','basic_slice_backward'):
        if len(shapes)!=1 or set(attrs)!={'index'}:
            raise ValueError('basic slice requires one tensor and index metadata')
        full = shapes[0] if op=='basic_slice' else out
        selected = out if op=='basic_slice' else shapes[0]
        if slice_shape(full,attrs['index'])!=selected:
            raise ValueError('basic slice metadata disagrees with tensor shapes')
    else:
        raise ValueError('unsupported coverage operator')
    signature = dict(op=op,inputs=shapes,output=out,attrs=attrs)
    name = 'oa_model_'+hashlib.sha256(canonical(signature)).hexdigest()[:20]
    params = [f'.param .u64 a{i}' for i in range(len(shapes))]+['.param .u64 output']
    lines = [f'.visible .entry {name}({",".join(params)}) {{',
             '.reg .b32 %r<16>; .reg .b64 %d<8>; .reg .f32 %f<4>; .reg .pred %p<3>;']
    for i in range(len(shapes)):
        lines.append(f'ld.param.u64 %d{i},[a{i}];')
    lines += [f'ld.param.u64 %d2,[output]; mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;',
              f'mad.lo.u32 %r2,%r1,128,%r0; setp.ge.u32 %p0,%r2,{math.prod(out)}; @%p0 bra done;']
    if op in ('sqrt','rsqrt','divide'):
        lines += ['mul.wide.u32 %d3,%r2,4; add.u64 %d4,%d0,%d3; ld.global.f32 %f0,[%d4];']
        if op=='divide':
            lines += ['add.u64 %d4,%d1,%d3; ld.global.f32 %f1,[%d4]; div.rn.f32 %f0,%f0,%f1;']
        else:
            mnemonic = 'sqrt.rn.f32' if op=='sqrt' else 'rsqrt.approx.ftz.f32'
            lines.append(f'{mnemonic} %f0,%f0;')
    else:
        lines += ['mov.u32 %r3,0; mov.f32 %f0,0f00000000;']
        input_axis = output_axis = 0
        for item in attrs['index']:
            if item is None:
                output_axis += 1
                continue
            stride = math.prod(full[input_axis+1:])
            if op=='basic_slice':
                if type(item) is int:
                    lines.append(f'add.u32 %r3,%r3,{item*stride};')
                else:
                    start,step,count=item
                    output_stride=math.prod(selected[output_axis+1:])
                    lines += [f'div.u32 %r4,%r2,{output_stride}; rem.u32 %r4,%r4,{count};',
                              f'mad.lo.u32 %r4,%r4,{step},{start}; mad.lo.u32 %r3,%r4,{stride},%r3;']
                    output_axis += 1
            else:
                lines += [f'div.u32 %r4,%r2,{stride}; rem.u32 %r4,%r4,{full[input_axis]};']
                if type(item) is int:
                    lines.append(f'setp.ne.u32 %p1,%r4,{item}; @%p1 bra store;')
                else:
                    start,step,count=item
                    lines += [f'setp.lt.u32 %p1,%r4,{start}; @%p1 bra store;',
                              f'sub.u32 %r4,%r4,{start}; rem.u32 %r5,%r4,{step}; setp.ne.u32 %p1,%r5,0; @%p1 bra store;',
                              f'div.u32 %r4,%r4,{step}; setp.ge.u32 %p1,%r4,{count}; @%p1 bra store;',
                              f'mad.lo.u32 %r3,%r4,{math.prod(selected[output_axis+1:])},%r3;']
                    output_axis += 1
            input_axis += 1
        lines += ['mul.wide.u32 %d3,%r3,4; add.u64 %d4,%d0,%d3; ld.global.f32 %f0,[%d4];','store:']
    lines += ['mul.wide.u32 %d3,%r2,4; add.u64 %d4,%d2,%d3; st.global.f32 [%d4],%f0;', 'done:', 'ret;', '}', '']
    return KernelSpec(name,op,shapes,out,attrs,((math.prod(out)+127)//128,1,1),128,'\n'.join(lines))


def emit_wide_cross_entropy(op, inputs, output, attrs=None):
    """Stable warp reductions with constant register use for large vocabularies."""
    from .kernels import KernelSpec, canonical, shape_of, _float
    shapes = tuple(shape_of(value, dtypes=('f32','i64')) for value in inputs)
    out = shape_of(output)
    if (op not in ('ce_rows','ce_grad') or attrs or len(shapes)!=2 or len(shapes[0])!=2
            or inputs[0].get('dtype','f32')!='f32' or inputs[1].get('dtype')!='i64'
            or shapes[1]!=shapes[0][:1] or out!=(shapes[0][:1] if op=='ce_rows' else shapes[0])):
        raise ValueError('invalid wide cross-entropy shapes, dtypes or attributes')
    rows,width=shapes[0]
    signature=dict(op=op,inputs=shapes,output=out,attrs={})
    name='oa_model_'+hashlib.sha256(canonical(signature)).hexdigest()[:20]
    params = '.param .u64 a0,.param .u64 a1,.param .u64 output' + (',.param .u64 status' if op == 'ce_rows' else '')
    lines=[f'.visible .entry {name}({params}) {{',
           '.reg .b32 %r<64>; .reg .b64 %d<16>; .reg .f32 %f<12>; .reg .pred %p<8>;',
           'ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[output];',
           'mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5;',
           f'mad.lo.u32 %r4,%r1,4,%r3; setp.ge.u32 %p0,%r4,{rows}; @%p0 bra done;',
           f'mul.lo.u32 %r5,%r4,{width}; mov.u32 %r6,%r2; mov.f32 %f0,0fff800000;',
           'max_loop:', f'setp.lt.u32 %p1,%r6,{width}; mov.f32 %f1,0fff800000;',
           'add.u32 %r7,%r5,%r6; mul.wide.u32 %d3,%r7,4; add.u64 %d4,%d0,%d3;',
           '@%p1 ld.global.f32 %f1,[%d4]; max.f32 %f0,%f0,%f1;',
           f'add.u32 %r6,%r6,32; setp.lt.u32 %p2,%r6,{((width+31)//32)*32}; @%p2 bra max_loop;']
    for delta in (16,8,4,2,1):
        lines += [f'shfl.sync.bfly.b32 %f2,%f0,{delta},31,0xffffffff;', 'max.f32 %f0,%f0,%f2;']
    lines += ['mov.u32 %r6,%r2; mov.f32 %f3,0f00000000;', 'sum_loop:',
              f'setp.lt.u32 %p1,%r6,{width}; mov.f32 %f1,0fff800000;',
              'add.u32 %r7,%r5,%r6; mul.wide.u32 %d3,%r7,4; add.u64 %d4,%d0,%d3;',
              '@%p1 ld.global.f32 %f1,[%d4]; sub.rn.f32 %f1,%f1,%f0;',
              f'mul.rn.f32 %f1,%f1,{_float(math.log2(math.e))}; ex2.approx.ftz.f32 %f1,%f1;',
              'add.rn.f32 %f3,%f3,%f1;',
              f'add.u32 %r6,%r6,32; setp.lt.u32 %p2,%r6,{((width+31)//32)*32}; @%p2 bra sum_loop;']
    for delta in (16,8,4,2,1):
        lines += [f'shfl.sync.bfly.b32 %f2,%f3,{delta},31,0xffffffff;', 'add.rn.f32 %f3,%f3,%f2;']
    lines += ['mul.wide.u32 %d3,%r4,8; add.u64 %d4,%d1,%d3; ld.global.u64 %d5,[%d4]; cvt.u32.u64 %r8,%d5;']
    if op=='ce_rows':
        from .kernels_semantics import checked_index
        checked_index(lines, '%d5', width)
        lines += ['cvt.u32.u64 %r8,%d5; setp.ne.u32 %p1,%r2,0; @%p1 bra done;',
                  'add.u32 %r7,%r5,%r8; mul.wide.u32 %d3,%r7,4; add.u64 %d4,%d0,%d3; ld.global.f32 %f1,[%d4];',
                  f'lg2.approx.ftz.f32 %f2,%f3; mul.rn.f32 %f2,%f2,{_float(math.log(2))};',
                  'sub.rn.f32 %f1,%f0,%f1; add.rn.f32 %f1,%f1,%f2; @!%p7 mov.f32 %f1,0f7fc00000;',
                  'mul.wide.u32 %d3,%r4,4; add.u64 %d4,%d2,%d3; st.global.f32 [%d4],%f1;']
    else:
        lines += ['rcp.approx.ftz.f32 %f4,%f3; mov.u32 %r6,%r2;', 'grad_loop:',
                  f'setp.lt.u32 %p1,%r6,{width}; mov.f32 %f1,0fff800000;',
                  'add.u32 %r7,%r5,%r6; mul.wide.u32 %d3,%r7,4; add.u64 %d4,%d0,%d3;',
                  '@%p1 ld.global.f32 %f1,[%d4]; sub.rn.f32 %f1,%f1,%f0;',
                  f'mul.rn.f32 %f1,%f1,{_float(math.log2(math.e))}; ex2.approx.ftz.f32 %f1,%f1;',
                  'mul.rn.f32 %f1,%f1,%f4; setp.eq.u32 %p2,%r6,%r8;',
                  f'selp.f32 %f2,{_float(1.0)},0f00000000,%p2; sub.rn.f32 %f1,%f1,%f2;',
                  f'mul.rn.f32 %f1,%f1,{_float(1/rows)}; add.u64 %d4,%d2,%d3; @%p1 st.global.f32 [%d4],%f1;',
                  f'add.u32 %r6,%r6,32; setp.lt.u32 %p2,%r6,{((width+31)//32)*32}; @%p2 bra grad_loop;']
    lines += ['done:','ret;','}','']
    return KernelSpec(name,op,shapes,out,{},((rows+3)//4,1,1),128,'\n'.join(lines))
