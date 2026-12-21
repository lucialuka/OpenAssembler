"""Mixed-input semantics (broadcast, embeddings, masked softmax, CE, optimizers); deterministic FP32."""
import hashlib
import math

from .model_rng import NORMAL_OP, RNG_OPS

INTEGER_OPS = frozenset({"i64_add", "i64_sub", "i64_mul", "i64_xor", "i64_remainder", "i64_abs", "i64_clamp", "i64_narrow", "one_hot"})
SEMANTIC_OPS=INTEGER_OPS | RNG_OPS | frozenset({'i64_compare','broadcast_add','broadcast_mul','broadcast_to','sum_to','embedding','embedding_grad','broadcast_affine','broadcast_center_affine',
                       'masked_softmax','ce_rows','ce_grad','mean','ce_mean','inv_valid',
                       'grad_norm_sq','clip_grad_coef','clip_grad_scale',
                       'adam_m','adam_v','adam_update','adam_fused',
                       'sgd_buffer_init','sgd_buffer','sgd_update','adam_max'})
AUX_DTYPES=('f32','i64','bool')
# Checked indexing and guarded commits take a trailing ``status`` pointer.
STATUS_OPS=frozenset({'one_hot','index_sum','index_sum_sorted','scatter_add','embedding','gather','linear_gather','index_select','ce_rows','state_commit_checked',
                      'matrix_inverse','argsort_pass','masked_indices','jacobi_svd','boolean_guard'})


def checked_index(lines,value,bound):
    """%p7 := 0 <= value < bound (int64). Out-of-range values are replaced by
    0 for memory safety, flagged in *status and turned into NaN results."""
    lines += [f'setp.lt.u64 %p7,{value},{bound}; selp.b64 {value},{value},0,%p7;',
              '@!%p7 ld.param.u64 %d15,[status]; mov.u32 %r63,1; @!%p7 st.global.u32 [%d15],%r63;']

def broadcast_shape(*shapes):
    rank=max(map(len,shapes));result=[1]*rank
    for shape in shapes:
        for i,dim in enumerate((1,)*(rank-len(shape))+tuple(shape)):
            if result[i] not in (1,dim) and dim!=1:raise ValueError('incompatible broadcast dimensions')
            result[i]=max(result[i],dim)
    if rank>8:raise ValueError('broadcast rank must be at most eight')
    return tuple(result)


def emit_semantic_kernel(op,inputs,output,attrs=None):
    from .kernels_optimizer import OPTIMIZER_OPS,emit_optimizer_kernel
    if op in OPTIMIZER_OPS:return emit_optimizer_kernel(op,inputs,output,attrs)
    from .kernels import KernelSpec,canonical,shape_of,_float
    attrs=dict(attrs or {})
    out_dtype=output.get('dtype','f32')
    out=shape_of(output,dtypes=AUX_DTYPES if op=='broadcast_to' else ('i64',) if op in INTEGER_OPS else ('f32',))
    shapes=tuple(shape_of(s,dtypes=AUX_DTYPES) for s in inputs)
    types=[s.get('dtype','f32') for s in inputs]
    valid=False
    if op in ("i64_add", "i64_sub", "i64_mul", "i64_xor"):
        valid = types == ["i64", "i64"] and broadcast_shape(*shapes) == out and not attrs
    elif op == "i64_compare":
        valid = (types == ["i64", "i64"] and broadcast_shape(*shapes) == out and set(attrs) == {"relation"}
                 and attrs["relation"] in ("lt", "le", "gt", "ge", "eq", "ne"))
    elif op == "i64_remainder":
        divisor = attrs.get("divisor")
        valid = (types == ["i64"] and shapes[0] == out and set(attrs) == {"divisor"}
                 and type(divisor) is int and 1 <= divisor < 2**63 and not divisor & (divisor - 1))
    elif op in ("i64_abs", "i64_narrow"):
        valid = types == ["i64"] and shapes[0] == out and not attrs
    elif op == "i64_clamp":
        valid = (types == ["i64"] and shapes[0] == out and set(attrs) == {"min", "max"}
                 and all(type(v) is int and -(1 << 63) <= v < (1 << 63) for v in attrs.values()))
    elif op == "one_hot":
        valid = (types == ["i64"] and len(out) >= 1 and out[:-1] == shapes[0] and not attrs)
    elif op=='broadcast_to':
        valid=len(shapes)==1 and types==[out_dtype] and broadcast_shape(shapes[0],out)==out and len(shapes[0])<=len(out) and not attrs
    elif op in ('broadcast_add','broadcast_mul'):
        valid=len(shapes)==2 and types==['f32','f32'] and broadcast_shape(*shapes)==out and not attrs
    elif op in ('broadcast_affine', 'broadcast_center_affine'):
        arity = 3 if op == 'broadcast_affine' else 4
        valid = (len(shapes) == arity and types == ['f32'] * arity and shapes[0] == out
                 and broadcast_shape(*shapes) == out and not attrs)
    elif op=='sum_to':
        valid=len(shapes)==1 and types==['f32'] and broadcast_shape(shapes[0],out)==shapes[0] and len(out)<=len(shapes[0]) and not attrs
    elif op=='embedding':
        valid=len(shapes)==2 and types==['i64','f32'] and len(shapes[1])==2 and out==(*shapes[0],shapes[1][1]) and not attrs
    elif op=='embedding_grad':
        valid=len(shapes)==2 and types==['i64','f32'] and len(out)==2 and shapes[1]==(*shapes[0],out[1]) and not attrs
    elif op=='masked_softmax':
        valid=(len(shapes) in (1,2) and types[0]=='f32' and out==shapes[0] and 2<=len(out)<=4
               and set(attrs)=={'causal'} and type(attrs['causal']) is bool
               and (len(shapes)==1 or types[1]=='bool' and broadcast_shape(shapes[0],shapes[1])==out and not attrs['causal']))
    elif op in ('ce_rows','ce_grad'):
        if set(attrs)-{'ignore_index','label_smoothing'}:
            raise ValueError(f'invalid {op} attributes')
        ign=attrs.get('ignore_index')
        ls=float(attrs.get('label_smoothing',0.0))
        if ign is not None and type(ign) is not int:
            raise ValueError('cross_entropy ignore_index must be an integer or None')
        if not 0.0<=ls<=1.0 or not math.isfinite(ls):
            raise ValueError('cross_entropy label_smoothing must be in [0, 1]')
        norm_attrs={}
        if ign is not None:norm_attrs['ignore_index']=ign
        if ls!=0.0:norm_attrs['label_smoothing']=ls
        attrs=norm_attrs
        expected_types=['f32','i64','f32'] if (op=='ce_grad' and ign is not None) else ['f32','i64']
        valid=(len(shapes)==len(expected_types) and types==expected_types and len(shapes[0])>=2
               and shapes[0][-1]<=1024 and shapes[1]==shapes[0][:-1]
               and (len(shapes)<3 or math.prod(shapes[2])==1)
               and out==(shapes[0][:-1] if op=='ce_rows' else shapes[0]))
    elif op=='mean':valid=len(shapes)==1 and types==['f32'] and math.prod(out)==1 and not attrs
    elif op=='inv_valid':
        valid=(len(shapes)==1 and types==['i64'] and math.prod(out)==1
               and set(attrs)=={'ignore_index'} and type(attrs['ignore_index']) is int)
    elif op=='ce_mean':
        valid=(len(shapes)==2 and types==['f32','f32'] and math.prod(out)==1
               and math.prod(shapes[1])==1 and not attrs)
    elif op=='grad_norm_sq':
        valid=len(shapes)==1 and types==['f32'] and math.prod(out)==1 and not attrs
    elif op=='clip_grad_coef':
        valid=(len(shapes)==1 and types==['f32'] and math.prod(out)==1
               and set(attrs)=={'max_norm'}
               and isinstance(attrs['max_norm'],(int,float)) and not isinstance(attrs['max_norm'],bool)
               and math.isfinite(attrs['max_norm']) and float(attrs['max_norm'])>0.0)
        if valid:
            attrs={'max_norm':float(attrs['max_norm'])}
    elif op=='clip_grad_scale':
        valid=(len(shapes)==2 and types==['f32','f32'] and shapes[0]==out
               and math.prod(shapes[1])==1 and not attrs)
    elif op == NORMAL_OP:
        valid = (not inputs and len(out) <= 8 and set(attrs) == {"seed", "op_salt"}
                 and type(attrs["seed"]) is int and type(attrs["op_salt"]) is int
                 and 0 <= attrs["op_salt"] <= 0xffffffff)
    elif op in RNG_OPS:
        valid=(len(shapes)==1 and types==['f32'] and shapes[0]==out
               and set(attrs)=={'p','seed','op_salt'}
               and isinstance(attrs['p'],(int,float)) and not isinstance(attrs['p'],bool)
               and 0.0<float(attrs['p'])<1.0
               and type(attrs['seed']) is int and type(attrs['op_salt']) is int)
        if valid:
            attrs={'p':float(attrs['p']),'seed':int(attrs['seed']),'op_salt':int(attrs['op_salt'])}
    elif op.startswith('adam_'):
        from .optimizer import optimizer_options
        attrs=optimizer_options(attrs)
        if op=='adam_fused' and attrs.get('amsgrad',False):raise ValueError('AMSGrad requires split optimizer updates')
        valid=attrs['name'] in ('adam','adamw') and len(shapes)==(4 if op in ('adam_update','adam_fused') else 3) and all(s==out for s in shapes) and all(t=='f32' for t in types)
    if not valid:raise ValueError(f'invalid {op} shapes, dtypes or attributes')
    if op=='masked_softmax' and out[-1]>1024:
        from .kernels import KernelSpec
        from .kernels_general import wide_rows
        return wide_rows(KernelSpec('',op,shapes,out,attrs,(1,1,1),1,''),
                         causal_length=out[-2] if attrs['causal'] else None,
                         mask_shape=shapes[1] if len(shapes)==2 else None)
    # Dtypes are fixed by each op contract, hence cannot collide with FP32 operators.
    sig={'op':op,'inputs':shapes,'output':out,'attrs':attrs}
    if op=='broadcast_to' and out_dtype!='f32':sig['dtype']=out_dtype
    name='oa_model_'+hashlib.sha256(canonical(sig)).hexdigest()[:20]
    params=[f'.param .u64 a{i}' for i in range(len(inputs))]+['.param .u64 output']
    if op in ('adam_update','adam_fused'):params+=['.param .f32 rate','.param .f32 correction1','.param .f32 correction2']
    if op in RNG_OPS:params.append('.param .u64 rng_step')
    if op in STATUS_OPS:params.append('.param .u64 status')
    lines=[f'.visible .entry {name}({",".join(params)}) {{',
           '.reg .b32 %r<64>; .reg .b64 %d<16>; .reg .f32 %f<120>; .reg .pred %p<8>;']
    for i in range(len(inputs)):lines += [f'ld.param.u64 %d{i},[a{i}];']
    lines+=['ld.param.u64 %d4,[output]; mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;']
    count=math.prod(out);grid=((count+127)//128,1,1);threads=128
    def index(flat,full,target,dst):
        padded=(1,)*(len(full)-len(target))+tuple(target)
        lines.append(f'mov.u32 {dst},0;')
        for axis,dim in enumerate(full):
            if padded[axis]==1:continue
            stride=math.prod(full[axis+1:]);ts=math.prod(padded[axis+1:])
            lines.extend([f'div.u32 %r30,{flat},{stride}; rem.u32 %r30,%r30,{dim};',f'mad.lo.u32 {dst},%r30,{ts},{dst};'])
    def load(base,idx,reg,size=4,kind='f32'):
        lines.extend([f'mul.wide.u32 %d10,{idx},{size}; add.u64 %d11,%d{base},%d10;',f'ld.global.{kind} {reg},[%d11];'])
    def store(idx,reg='%f0'):
        lines.extend([f'mul.wide.u32 %d10,{idx},4; add.u64 %d11,%d4,%d10;',f'st.global.f32 [%d11],{reg};'])
    if op in RNG_OPS:
        n_quads=(count+3)//4
        grid=((n_quads+127)//128,1,1)
        k0_init=attrs['seed']&0xFFFFFFFF;k1_init=((attrs['seed']>>32)^attrs['op_salt'])&0xFFFFFFFF
        lines += [
            'ld.param.u64 %d5,[rng_step]; mov.b64 {%r8,%r9},%d5;',
            f'mad.lo.u32 %r2,%r1,128,%r0; setp.ge.u32 %p0,%r2,{n_quads}; @%p0 bra done;',
            f'mov.u32 %r10,%r2; mov.u32 %r11,0; mov.u32 %r12,%r8; mov.u32 %r13,%r9;',
            f'mov.u32 %r14,{k0_init:#x}; mov.u32 %r15,{k1_init:#x};',
        ]
        for rnd in range(10):
            lines += [
                'mul.lo.u32 %r16,%r10,0xd2511f53; mul.hi.u32 %r17,%r10,0xd2511f53;',
                'mul.lo.u32 %r18,%r12,0xcd9e8d57; mul.hi.u32 %r19,%r12,0xcd9e8d57;',
                'xor.b32 %r10,%r19,%r11; xor.b32 %r10,%r10,%r14;',
                'xor.b32 %r12,%r17,%r13; xor.b32 %r12,%r12,%r15;',
                'mov.u32 %r11,%r18; mov.u32 %r13,%r16;',
            ]
            if rnd<9:
                lines += ['add.u32 %r14,%r14,0x9e3779b9; add.u32 %r15,%r15,0xbb67ae85;']
        lines += ['shl.b32 %r20,%r2,2;']

        if op == NORMAL_OP:
            # Midpoints of 23-bit uniform bins lie strictly between zero and one.
            for j in range(4):
                lines += [f'shr.u32 %r22,%r{10+j},9; cvt.rn.f32.u32 %f{j},%r22;',
                          f'add.rn.f32 %f{j},%f{j},{_float(0.5)}; mul.rn.f32 %f{j},%f{j},{_float(2**-23)};']
            for pair in (0, 2):
                lines += [f'lg2.approx.f32 %f4,%f{pair}; mul.rn.f32 %f4,%f4,{_float(-2 * math.log(2))};',
                          'sqrt.rn.f32 %f4,%f4;',
                          f'mul.rn.f32 %f5,%f{pair+1},{_float(math.tau)};',
                          'cos.approx.f32 %f6,%f5; sin.approx.f32 %f7,%f5;',
                          'mul.rn.f32 %f6,%f4,%f6; mul.rn.f32 %f7,%f4,%f7;']
                for lane, reg in enumerate(('%f6', '%f7'), pair):
                    lines += [f'add.u32 %r21,%r20,{lane}; setp.ge.u32 %p1,%r21,{count}; @%p1 bra done;']
                    store('%r21', reg)
        else:
            p_val = attrs['p']
            inv_keep, p_hex = _float(1.0/(1.0-p_val)), _float(p_val)
            for j in range(4):
                lines += [
                    f'add.u32 %r21,%r20,{j}; setp.ge.u32 %p1,%r21,{count}; @%p1 bra done;',
                    f'cvt.u64.u32 %d6,%r{10+j}; cvt.rn.f32.u64 %f1,%d6;',
                    'mul.rn.f32 %f1,%f1,0f2f800000;',
                    f'setp.ge.f32 %p2,%f1,{p_hex};',
                    'mul.wide.u32 %d10,%r21,4; add.u64 %d11,%d0,%d10; ld.global.f32 %f0,[%d11];',
                    f'mul.rn.f32 %f0,%f0,{inv_keep}; selp.f32 %f0,%f0,0f00000000,%p2;',
                    'add.u64 %d11,%d4,%d10; st.global.f32 [%d11],%f0;',
                ]
    elif op=='inv_valid':
        warps=4;grid=(1,1,1);threads=128;total=math.prod(shapes[0]);ign=attrs['ignore_index']
        lines=[lines[0],'.shared .align 4 .b8 partials[16];']+lines[1:]
        lines+=['mov.u32 %r2,0; mov.u32 %r3,%r0;',
                'iv_loop:',f'setp.ge.u32 %p0,%r3,{total}; @%p0 bra iv_done;',
                'mul.wide.u32 %d10,%r3,8; add.u64 %d11,%d0,%d10; ld.global.s64 %d12,[%d11];',
                f'setp.ne.s64 %p1,%d12,{ign}; selp.u32 %r4,1,0,%p1; add.u32 %r2,%r2,%r4;',
                f'add.u32 %r3,%r3,{threads}; bra iv_loop;','iv_done:']
        for delta in (16,8,4,2,1):
            lines+=[f'shfl.sync.bfly.b32 %r4,%r2,{delta},31,0xffffffff; add.u32 %r2,%r2,%r4;']
        lines+=['and.b32 %r5,%r0,31; shr.u32 %r6,%r0,5; mov.u32 %r7,partials; mad.lo.u32 %r8,%r6,4,%r7;',
                'setp.eq.u32 %p1,%r5,0; @%p1 st.shared.u32 [%r8],%r2; bar.sync 0;',
                'setp.ne.u32 %p2,%r6,0; @%p2 bra done;',
                f'setp.lt.u32 %p1,%r5,{warps}; mad.lo.u32 %r8,%r5,4,%r7; mov.u32 %r2,0;',
                '@%p1 ld.shared.u32 %r2,[%r8];']
        for delta in (16,8,4,2,1):
            lines+=[f'shfl.sync.bfly.b32 %r4,%r2,{delta},31,0xffffffff; add.u32 %r2,%r2,%r4;']
        lines+=['max.u32 %r2,%r2,1; cvt.u64.u32 %d12,%r2; cvt.rn.f32.u64 %f0,%d12;',
                'div.rn.f32 %f0,0f3f800000,%f0;',
                'setp.eq.u32 %p1,%r0,0; @%p1 st.global.f32 [%d4],%f0;']
    elif op=='ce_mean':
        warps=4;grid=(1,1,1);threads=128;total=math.prod(shapes[0])
        lines=[lines[0],'.shared .align 4 .b8 partials[16];']+lines[1:]
        lines+=['mov.f32 %f0,0f00000000; mov.u32 %r3,%r0;',
                'cm_loop:',f'setp.ge.u32 %p0,%r3,{total}; @%p0 bra cm_done;',
                'mul.wide.u32 %d10,%r3,4; add.u64 %d11,%d0,%d10; ld.global.f32 %f1,[%d11];',
                f'add.rn.f32 %f0,%f0,%f1; add.u32 %r3,%r3,{threads}; bra cm_loop;','cm_done:']
        for delta in (16,8,4,2,1):
            lines+=[f'shfl.sync.bfly.b32 %f1,%f0,{delta},31,0xffffffff; add.rn.f32 %f0,%f0,%f1;']
        lines+=['and.b32 %r5,%r0,31; shr.u32 %r6,%r0,5; mov.u32 %r7,partials; mad.lo.u32 %r8,%r6,4,%r7;',
                'setp.eq.u32 %p1,%r5,0; @%p1 st.shared.f32 [%r8],%f0; bar.sync 0;',
                'setp.ne.u32 %p2,%r6,0; @%p2 bra done;',
                f'setp.lt.u32 %p1,%r5,{warps}; mad.lo.u32 %r8,%r5,4,%r7; mov.f32 %f0,0f00000000;',
                '@%p1 ld.shared.f32 %f0,[%r8];']
        for delta in (16,8,4,2,1):
            lines+=[f'shfl.sync.bfly.b32 %f1,%f0,{delta},31,0xffffffff; add.rn.f32 %f0,%f0,%f1;']
        lines+=['ld.global.f32 %f2,[%d1]; mul.rn.f32 %f0,%f0,%f2;',
                'setp.eq.u32 %p1,%r0,0; @%p1 st.global.f32 [%d4],%f0;']
    elif op in ('grad_norm_sq','clip_grad_coef'):
        warps=4;grid=(1,1,1);threads=128;total=math.prod(shapes[0])
        lbl='gns' if op=='grad_norm_sq' else 'cgc'
        lines=[lines[0],'.shared .align 4 .b8 partials[16];']+lines[1:]
        lines+=['mov.f32 %f0,0f00000000; mov.u32 %r3,%r0;',
                f'{lbl}_loop:',f'setp.ge.u32 %p0,%r3,{total}; @%p0 bra {lbl}_done;',
                'mul.wide.u32 %d10,%r3,4; add.u64 %d11,%d0,%d10; ld.global.f32 %f1,[%d11];']
        if op=='grad_norm_sq':
            lines+=['mul.rn.f32 %f1,%f1,%f1;']
        lines+=[f'add.rn.f32 %f0,%f0,%f1; add.u32 %r3,%r3,{threads}; bra {lbl}_loop;',f'{lbl}_done:']
        for delta in (16,8,4,2,1):
            lines+=[f'shfl.sync.bfly.b32 %f1,%f0,{delta},31,0xffffffff; add.rn.f32 %f0,%f0,%f1;']
        lines+=['and.b32 %r5,%r0,31; shr.u32 %r6,%r0,5; mov.u32 %r7,partials; mad.lo.u32 %r8,%r6,4,%r7;',
                'setp.eq.u32 %p1,%r5,0; @%p1 st.shared.f32 [%r8],%f0; bar.sync 0;',
                'setp.ne.u32 %p2,%r6,0; @%p2 bra done;',
                f'setp.lt.u32 %p1,%r5,{warps}; mad.lo.u32 %r8,%r5,4,%r7; mov.f32 %f0,0f00000000;',
                '@%p1 ld.shared.f32 %f0,[%r8];']
        for delta in (16,8,4,2,1):
            lines+=[f'shfl.sync.bfly.b32 %f1,%f0,{delta},31,0xffffffff; add.rn.f32 %f0,%f0,%f1;']
        if op=='grad_norm_sq':
            lines+=['setp.eq.u32 %p1,%r0,0; @%p1 st.global.f32 [%d4],%f0;']
        else:
            lines+=['setp.eq.u32 %p1,%r0,0; @!%p1 bra done;',
                    f'sqrt.rn.f32 %f1,%f0; add.rn.f32 %f1,%f1,{_float(1e-6)};',
                    f'div.rn.f32 %f0,{_float(attrs["max_norm"])},%f1;',
                    'setp.nan.f32 %p3,%f0,%f0; min.f32 %f0,%f0,0f3f800000;',
                    'selp.f32 %f0,0f7fc00000,%f0,%p3; st.global.f32 [%d4],%f0;']
    elif op in ('masked_softmax','ce_rows','ce_grad'):
        rows=math.prod(shapes[0][:-1]);width=shapes[0][-1];chunks=(width+31)//32
        grid=((rows+3)//4,1,1)
        ign=attrs.get('ignore_index');ls=attrs.get('label_smoothing',0.0)
        lines += ['and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5; mad.lo.u32 %r4,%r1,4,%r3;',
                  f'setp.ge.u32 %p0,%r4,{rows}; @%p0 bra done;']
        for j in range(chunks):
            lines += [f'add.u32 %r5,%r2,{j*32}; setp.lt.u32 %p1,%r5,{width};',
                      f'mad.lo.u32 %r6,%r4,{width},%r5;']
            if op=='masked_softmax' and attrs['causal']:
                lines += [f'rem.u32 %r7,%r4,{out[-2]}; setp.le.u32 %p2,%r5,%r7; and.pred %p1,%p1,%p2;']
            elif op=='masked_softmax' and len(inputs)==2:
                index('%r6',out,shapes[1],'%r8')
                lines += ['mov.u32 %r9,0; mul.wide.u32 %d10,%r8,1; add.u64 %d11,%d1,%d10;',
                          '@%p1 ld.global.u8 %r9,[%d11]; setp.ne.u32 %p2,%r9,0; and.pred %p1,%p1,%p2;']
            lines += [f'selp.u32 %r{32+j},1,0,%p1;',f'mov.f32 %f{j},0fff800000;',
                      'mul.wide.u32 %d10,%r6,4; add.u64 %d11,%d0,%d10;',f'@%p1 ld.global.f32 %f{j},[%d11];']
        def reduce(kind,base,target):
            lines.append(f'mov.f32 %f{target},%f{base};')
            for j in range(1,chunks):lines.append(f'{kind}.f32 %f{target},%f{target},%f{base+j};')
            for delta in (16,8,4,2,1):lines.extend([f'shfl.sync.bfly.b32 %f119,%f{target},{delta},31,0xffffffff;',f'{kind}.f32 %f{target},%f{target},%f119;'])
        reduce('max',0,96)
        lines += ['setp.eq.f32 %p3,%f96,0fff800000; @%p3 mov.f32 %f96,0f00000000;']
        if op=='ce_rows' and ls>0.0:
            lines += ['mov.f32 %f101,0f00000000;']
            for j in range(chunks):
                lines += [f'setp.ne.u32 %p2,%r{32+j},0; @%p2 add.rn.f32 %f101,%f101,%f{j};']
            for delta in (16,8,4,2,1):
                lines += [f'shfl.sync.bfly.b32 %f119,%f101,{delta},31,0xffffffff;','add.rn.f32 %f101,%f101,%f119;']
        for j in range(chunks):
            lines += [f'sub.rn.f32 %f{64+j},%f{j},%f96; mul.rn.f32 %f{64+j},%f{64+j},{_float(math.log2(math.e))};',
                      f'ex2.approx.ftz.f32 %f{64+j},%f{64+j}; setp.eq.u32 %p2,%r{32+j},0; @%p2 mov.f32 %f{64+j},0f00000000;']
        reduce('add',64,97)
        lines += [f'max.f32 %f98,%f97,{_float(1e-30)}; rcp.approx.ftz.f32 %f98,%f98;']
        if op=='ce_rows':
            load(1,'%r4','%d12',8,'u64')
            if ign is not None:
                lines += [f'setp.eq.s64 %p6,%d12,{ign}; selp.u64 %d12,0,%d12,%p6;']
            checked_index(lines,'%d12',width)
            lines += ['cvt.u32.u64 %r8,%d12;',f'mad.lo.u32 %r8,%r4,{width},%r8;']
            load(0,'%r8','%f99')
            lines += [f'lg2.approx.ftz.f32 %f100,%f97; mul.rn.f32 %f100,%f100,{_float(math.log(2))};',
                      'sub.rn.f32 %f0,%f96,%f99; add.rn.f32 %f0,%f0,%f100;']
            if ls>0.0:
                lines += [f'mul.rn.f32 %f102,%f101,{_float(1.0/width)};',
                          'add.rn.f32 %f103,%f96,%f100; sub.rn.f32 %f103,%f103,%f102;',
                          f'mul.rn.f32 %f0,%f0,{_float(1.0-ls)}; fma.rn.f32 %f0,%f103,{_float(ls)},%f0;']
            lines += ['selp.f32 %f0,%f0,0f7fc00000,%p7;']
            if ign is not None:
                lines += ['selp.f32 %f0,0f00000000,%f0,%p6;']
            lines += ['setp.ne.u32 %p2,%r2,0; @%p2 bra done;']
            store('%r4')
        else:
            if op=='ce_grad':
                load(1,'%r4','%d12',8,'u64');lines+=['cvt.u32.u64 %r8,%d12;']
                if ign is not None:
                    lines += [f'setp.eq.s64 %p6,%d12,{ign};','ld.global.f32 %f102,[%d2];']
                    inv_scale='%f102'
                else:
                    inv_scale=_float(1/rows)
            for j in range(chunks):
                lines += [f'add.u32 %r5,%r2,{32*j}; setp.lt.u32 %p1,%r5,{width};',f'mad.lo.u32 %r6,%r4,{width},%r5;',f'mul.rn.f32 %f0,%f{64+j},%f98;']
                if op=='ce_grad':
                    lines += [f'setp.eq.u32 %p2,%r5,%r8;']
                    if ls>0.0:
                        lines += [f'selp.f32 %f1,{_float(1.0-ls)},0f00000000,%p2;',
                                  f'add.rn.f32 %f1,%f1,{_float(ls/width)};']
                    else:
                        lines += [f'selp.f32 %f1,{_float(1)},0f00000000,%p2;']
                    lines += [f'sub.rn.f32 %f0,%f0,%f1; mul.rn.f32 %f0,%f0,{inv_scale};']
                    if ign is not None:
                        lines += ['selp.f32 %f0,0f00000000,%f0,%p6;']
                lines+=['mul.wide.u32 %d10,%r6,4; add.u64 %d11,%d4,%d10; @%p1 st.global.f32 [%d11],%f0;']
    else:
        lines += [f'mad.lo.u32 %r2,%r1,128,%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;']
        if op in INTEGER_OPS:
            if op == "one_hot":
                lines += [f"div.u32 %r3,%r2,{out[-1]}; rem.u32 %r4,%r2,{out[-1]};"]
                load(0, "%r3", "%d12", 8, "u64")
                checked_index(lines, "%d12", out[-1])
                lines += ["cvt.u32.u64 %r5,%d12; setp.eq.u32 %p1,%r4,%r5;",
                          "and.pred %p1,%p1,%p7; selp.b64 %d12,1,0,%p1;"]
            elif op == "i64_clamp":
                load(0, "%r2", "%d12", 8, "u64")
                for test, bound in (("lt", attrs["min"]), ("gt", attrs["max"])):
                    lines += [f"mov.b64 %d13,{bound & ((1<<64)-1):#x};",
                              f"setp.{test}.s64 %p1,%d12,%d13; selp.b64 %d12,%d13,%d12,%p1;"]
            elif op == "i64_remainder":
                load(0, "%r2", "%d12", 8, "u64")
                lines.append(f"and.b64 %d12,%d12,{attrs['divisor'] - 1:#x};")
            elif op == "i64_abs":
                load(0, "%r2", "%d12", 8, "u64")
                lines.append("setp.lt.s64 %p1,%d12,0; @%p1 sub.u64 %d12,0,%d12;")
            elif op == "i64_narrow":
                load(0, "%r2", "%d12", 8, "s64")
                lines.append("cvt.s32.s64 %r4,%d12; cvt.s64.s32 %d12,%r4;")
            else:
                for i, operand in enumerate(shapes):
                    index("%r2", out, operand, "%r3")
                    load(i, "%r3", f"%d{12+i}", 8, "u64")
                instr = {"i64_mul": "mul.lo.u64", "i64_xor": "xor.b64"}.get(op, op[4:] + ".u64")
                lines.append(f"{instr} %d12,%d12,%d13;")
            lines += ["mul.wide.u32 %d10,%r2,8; add.u64 %d11,%d4,%d10; st.global.u64 [%d11],%d12;"]
        elif op == "i64_compare":
            for i, operand in enumerate(shapes):
                index("%r2", out, operand, "%r3")
                load(i, "%r3", f"%d{12+i}", 8, "s64")
            lines += [f"setp.{attrs['relation']}.s64 %p1,%d12,%d13;",
                      "selp.f32 %f0,0f3f800000,0f00000000,%p1;"]
        elif op=='broadcast_to':
            index('%r2',out,shapes[0],'%r3')
            if out_dtype=='f32':load(0,'%r3','%f0')
            elif out_dtype=='i64':
                load(0,'%r3','%d6',8,'s64')
                lines+=['mul.wide.u32 %d10,%r2,8; add.u64 %d11,%d4,%d10; st.global.s64 [%d11],%d6;','bra done;']
            else:
                load(0,'%r3','%r30',1,'u8')
                lines+=['cvt.u64.u32 %d10,%r2; add.u64 %d11,%d4,%d10; st.global.u8 [%d11],%r30;','bra done;']
        elif op in ('broadcast_add','broadcast_mul'):
            for i,s in enumerate(shapes):index('%r2',out,s,'%r3');load(i,'%r3',f'%f{i}')
            lines.append(f'{"add" if op.endswith("add") else "mul"}.rn.f32 %f0,%f0,%f1;')
        elif op in ('broadcast_affine', 'broadcast_center_affine'):
            load(0, '%r2', '%f0')
            for i, shape in enumerate(shapes[1:], 1):
                if i == 1 or shape != shapes[i-1]:
                    index('%r2', out, shape, '%r3')
                load(i, '%r3', f'%f{i}')
            if len(shapes) == 4:
                lines.append('add.rn.f32 %f0,%f0,%f3;')
            lines += ['mul.rn.f32 %f0,%f0,%f1;', 'add.rn.f32 %f0,%f0,%f2;']
        elif op=='sum_to':
            full=shapes[0];padded=(1,)*(len(full)-len(out))+out
            # Base coordinates in full tensor; enumerate only reduced axes.
            lines += ['mov.u32 %r3,0;']
            for a,dim in enumerate(padded):
                if dim!=1:
                    lines += [f'div.u32 %r30,%r2,{math.prod(padded[a+1:])}; rem.u32 %r30,%r30,{dim};',f'mad.lo.u32 %r3,%r30,{math.prod(full[a+1:])},%r3;']
            reduced=tuple(full[a] if padded[a]==1 else 1 for a in range(len(full)))
            lines += ['mov.u32 %r4,0; mov.f32 %f0,0f00000000;','loop:','mov.u32 %r5,%r3;']
            for a,dim in enumerate(reduced):
                if dim!=1:lines += [f'div.u32 %r30,%r4,{math.prod(reduced[a+1:])}; rem.u32 %r30,%r30,{dim};',f'mad.lo.u32 %r5,%r30,{math.prod(full[a+1:])},%r5;']
            load(0,'%r5','%f1')
            lines += ['add.rn.f32 %f0,%f0,%f1;',f'add.u32 %r4,%r4,1; setp.lt.u32 %p1,%r4,{math.prod(reduced)}; @%p1 bra loop;']
        elif op=='embedding':
            width=shapes[1][1]
            lines += [f'div.u32 %r3,%r2,{width}; rem.u32 %r4,%r2,{width};']
            load(0,'%r3','%d12',8,'u64');checked_index(lines,'%d12',shapes[1][0])
            lines+=['cvt.u32.u64 %r3,%d12;',f'mad.lo.u32 %r3,%r3,{width},%r4;']
            load(1,'%r3','%f0');lines.append('@!%p7 mov.f32 %f0,0f7fc00000;')
        elif op=='embedding_grad':
            width=out[1];tokens=math.prod(shapes[0])
            lines += [f'div.u32 %r3,%r2,{width}; rem.u32 %r4,%r2,{width}; mov.u32 %r5,0; mov.f32 %f0,0f00000000;','loop:']
            load(0,'%r5','%d12',8,'u64');lines+=['cvt.u32.u64 %r6,%d12; setp.ne.u32 %p1,%r6,%r3; @%p1 bra next;',f'mad.lo.u32 %r6,%r5,{width},%r4;']
            load(1,'%r6','%f1');lines+=['add.rn.f32 %f0,%f0,%f1;','next:',f'add.u32 %r5,%r5,1; setp.lt.u32 %p1,%r5,{tokens}; @%p1 bra loop;']
        elif op=='mean':
            lines += ['mov.f32 %f0,0f00000000; mov.u32 %r3,0;','loop:'];load(0,'%r3','%f1')
            lines += ['add.rn.f32 %f0,%f0,%f1;',f'add.u32 %r3,%r3,1; setp.lt.u32 %p1,%r3,{math.prod(shapes[0])}; @%p1 bra loop;',f'mul.rn.f32 %f0,%f0,{_float(1/math.prod(shapes[0]))};']
        elif op=='clip_grad_scale':
            load(0,'%r2','%f0')
            lines += ['ld.global.f32 %f1,[%d1]; mul.rn.f32 %f0,%f0,%f1;']
        elif op in ('adam_m','adam_v'):
            # Inputs: previous moment, raw gradient, weight. Coupled decay for Adam only.
            for i in range(3):load(i,'%r2',f'%f{i}')
            if attrs.get('maximize',False):lines += ['neg.f32 %f1,%f1;']
            if attrs['name']=='adam':lines += [f'mul.rn.f32 %f2,%f2,{_float(attrs["weight_decay"])}; add.rn.f32 %f1,%f1,%f2;']
            if op=='adam_m':
                lines += [f'sub.rn.f32 %f1,%f1,%f0; mul.rn.f32 %f1,%f1,{_float(1-attrs["beta1"])}; add.rn.f32 %f0,%f0,%f1;']
            else:
                lines += [f'mul.rn.f32 %f0,%f0,{_float(attrs["beta2"])}; mul.rn.f32 %f1,%f1,%f1; mul.rn.f32 %f1,%f1,{_float(1-attrs["beta2"])}; add.rn.f32 %f0,%f0,%f1;']
        elif op=='adam_fused':
            # ABI: weight, m, v, gradient, output weight; all reads precede writes.
            for i in range(4):load(i,'%r2',f'%f{i}')
            if attrs.get('maximize',False):lines += ['neg.f32 %f3,%f3;']
            lines += ['ld.param.f32 %f4,[rate]; ld.param.f32 %f5,[correction1]; ld.param.f32 %f6,[correction2];']
            if attrs['name']=='adam':
                lines += [f'mul.rn.f32 %f7,%f0,{_float(attrs["weight_decay"])}; add.rn.f32 %f3,%f3,%f7;']
            lines += [f'sub.rn.f32 %f7,%f3,%f1; mul.rn.f32 %f7,%f7,{_float(1-attrs["beta1"])}; add.rn.f32 %f1,%f1,%f7;',
                      f'mul.rn.f32 %f2,%f2,{_float(attrs["beta2"])}; mul.rn.f32 %f7,%f3,%f3; mul.rn.f32 %f7,%f7,{_float(1-attrs["beta2"])}; add.rn.f32 %f2,%f2,%f7;',
                      'mul.wide.u32 %d10,%r2,4; add.u64 %d11,%d1,%d10; st.global.f32 [%d11],%f1;',
                      'add.u64 %d11,%d2,%d10; st.global.f32 [%d11],%f2;',
                      'sqrt.rn.f32 %f2,%f2; div.rn.f32 %f2,%f2,%f6;',
                      f'add.rn.f32 %f2,%f2,{_float(attrs["epsilon"])}; div.rn.f32 %f1,%f1,%f2; mul.rn.f32 %f1,%f1,%f5;']
            if attrs['name']=='adamw':lines += [f'mul.rn.f32 %f7,%f4,{_float(attrs["weight_decay"])}; sub.rn.f32 %f7,{_float(1)},%f7; mul.rn.f32 %f0,%f0,%f7;']
            lines += ['sub.rn.f32 %f0,%f0,%f1;']
        elif op=='adam_update':
            # Inputs: weight, new m, new v, gradient (last pointer records use and identity).
            for i in range(3):load(i,'%r2',f'%f{i}')
            lines += ['ld.param.f32 %f3,[rate]; ld.param.f32 %f4,[correction1]; ld.param.f32 %f5,[correction2];',
                      'sqrt.rn.f32 %f2,%f2; div.rn.f32 %f2,%f2,%f5;',f'add.rn.f32 %f2,%f2,{_float(attrs["epsilon"])};',
                      'div.rn.f32 %f1,%f1,%f2; mul.rn.f32 %f1,%f1,%f4;']
            if attrs['name']=='adamw':lines += [f'mul.rn.f32 %f6,%f3,{_float(attrs["weight_decay"])}; sub.rn.f32 %f6,{_float(1)},%f6; mul.rn.f32 %f0,%f0,%f6;']
            lines += ['sub.rn.f32 %f0,%f0,%f1;']
        if out_dtype == 'f32':
            store('%r2')
    lines += ['done:','ret;','}']
    kernel = KernelSpec(name,op,shapes,out,attrs,grid,threads,'\n'.join(lines)+'\n')
    from . import kernels_general as general
    if op=='sum_to':return general.sum_to(kernel)
    if op=='mean':return general.block_sum(kernel,math.prod(shapes[0]),'x',1/math.prod(shapes[0]))
    if op=='embedding_grad' and out[1]<=1024:return general.embedding_grad(kernel)
    return kernel
