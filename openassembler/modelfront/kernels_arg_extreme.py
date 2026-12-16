"""FP32 index reductions with PyTorch's first-index tie rule."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, MAX_ELEMENTS, canonical, shape_of


ARG_EXTREME_OPS = frozenset({"argmax", "argmin", "argmax_partials", "argmin_partials", "arg_extreme_finish"})
ARG_TILE = 1024


def arg_geometry(shape, dim, keepdim):
    """Return the number of fibers, axis extent, element stride, and result shape."""
    rank = len(shape)
    if type(keepdim) is not bool:
        raise ValueError("argmax/argmin keepdim must be a static Boolean")
    if dim is not None and (type(dim) is not int or not -max(rank, 1) <= dim < max(rank, 1)):
        raise ValueError("argmax/argmin dim must be a static integer in range")
    if dim is None or not rank:
        return 1, math.prod(shape), 1, (1,) * rank if keepdim else ()
    axis = dim % rank
    result = (*shape[:axis], *((1,) if keepdim else ()), *shape[axis + 1:])
    return math.prod(result), shape[axis], math.prod(shape[axis + 1:]), result


def arg_partial_shape(fibers, width):
    return fibers, (width + ARG_TILE - 1) // ARG_TILE


def split_arg_reduction(fibers, width, stride):
    return stride == 1 and width >= 8192 and fibers < 128


def emit_arg_extreme(op, inputs, output, attrs):
    attrs = dict(attrs or {})
    out = shape_of(output, dtypes=("i64",))
    finish = op == "arg_extreme_finish"
    partial = op.endswith("_partials")
    if len(inputs) != 1:
        raise ValueError("arg index reduction needs one operand")
    shape = shape_of(inputs[0], dtypes=("i64",) if finish else ("f32",))
    if finish:
        extent = attrs.get("width")
        if (set(attrs) != {"width"} or type(extent) is not int or not 1 <= extent <= MAX_ELEMENTS
                or shape != arg_partial_shape(math.prod(out), extent) or shape[-1] <= 1):
            raise ValueError("arg index finalization requires the tile winners for each output")
        fibers, width, stride = shape[0], shape[1], 1
    else:
        if set(attrs) != {"dim", "keepdim"}:
            raise ValueError("arg index reduction requires dim and keepdim")
        fibers, width, stride, expected = arg_geometry(shape, attrs["dim"], attrs["keepdim"])
        if partial:
            expected = arg_partial_shape(fibers, width)
            if stride != 1 or expected[-1] <= 1:
                raise ValueError("arg index partials require contiguous fibers with at least two tiles")
        if out != expected:
            raise ValueError("arg index reduction output shape disagrees with dim and keepdim")
    return _emit(op, shape, out, attrs, fibers, width, stride, partial, finish)


def _warp_winner(lines, offsets=(16, 8, 4, 2, 1)):
    # Keep the greatest inverse index among lanes tied for the winning value.
    lines.append("mov.u32 %r14,%r9;")
    for offset in offsets:
        lines.append(f"shfl.sync.bfly.b32 %r12,%r9,{offset},31,0xffffffff; max.u32 %r9,%r9,%r12;")
    lines.append("setp.ne.u32 %p1,%r14,%r9; @%p1 mov.u32 %r10,0;")
    for offset in offsets:
        lines.append(f"shfl.sync.bfly.b32 %r12,%r10,{offset},31,0xffffffff; max.u32 %r10,%r10,%r12;")


def _emit(op, shape, out, attrs, fibers, width, stride, partial, finish):
    tiles = arg_partial_shape(fibers, width)[1] if partial else 1
    columns = 4 if not (partial or finish) and stride >= 4 and width >= 5 and fibers >= 64 else 0
    serial = not (partial or finish or columns) and (width == 1 or stride >= 32)
    warp = bool(columns) or (not (partial or serial) and width <= 2048)
    threads = 64 if warp and not columns and stride == 1 else 128
    group = threads if serial else threads // 32 if warp else 1
    if columns:
        columns_per_block = group * columns
        blocks_per_outer = (stride + columns_per_block - 1) // columns_per_block
        blocks = fibers // stride * blocks_per_outer
    else:
        blocks = (fibers * tiles + group - 1) // group
    grid = (blocks, 1, 1)
    name = f"oa_{op}_" + hashlib.sha256(canonical([shape, out, attrs])).hexdigest()[:16]
    lines = [
        f".visible .entry {name}(.param .u64 input,.param .u64 output) {{",
        ".reg .b32 %r<21>; .reg .b64 %d<5>; .reg .pred %p<4>;",
    ]
    if not (serial or warp):
        lines.append(f".shared .align 8 .b8 winners[{threads // 32 * 8}];")
    lines += ["ld.param.u64 %d0,[input]; ld.param.u64 %d1,[output];",
              "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; and.b32 %r8,%r0,31;"]
    if columns:
        lines += [f"div.u32 %r16,%r1,{blocks_per_outer}; rem.u32 %r3,%r1,{blocks_per_outer};",
                  "shr.u32 %r7,%r0,5; and.b32 %r14,%r8,3; mad.lo.u32 %r14,%r7,4,%r14;",
                  f"mad.lo.u32 %r15,%r3,{columns_per_block},%r14; min.u32 %r14,%r15,{stride - 1};",
                  f"mad.lo.u32 %r2,%r16,{stride},%r14; shr.u32 %r5,%r8,2;"]
    elif serial:
        lines += [f"mad.lo.u32 %r2,%r1,{group},%r0; mov.u32 %r5,0;"]
    elif partial:
        lines += [f"div.u32 %r2,%r1,{tiles}; rem.u32 %r3,%r1,{tiles};",
                  f"mad.lo.u32 %r5,%r3,{ARG_TILE},%r0;"]
    elif warp:
        lines += [f"shr.u32 %r3,%r0,5; mad.lo.u32 %r2,%r1,{group},%r3; mov.u32 %r5,%r8;"]
    else:
        lines += ["mov.u32 %r2,%r1; mov.u32 %r5,%r0;"]
    if not columns and group > 1 and fibers % group:
        lines += [f"setp.ge.u32 %p0,%r2,{fibers}; @%p0 bra done;"]
    if stride == 1:
        lines += [f"mul.lo.u32 %r4,%r2,{width};"]
    else:
        lines += [f"div.u32 %r7,%r2,{stride}; rem.u32 %r14,%r2,{stride};",
                  f"mad.lo.u32 %r4,%r7,{width * stride},%r14;"]
    if partial:
        lines += [f"add.u32 %r6,%r3,1; mul.lo.u32 %r6,%r6,{ARG_TILE}; min.u32 %r6,%r6,{width};"]
    else:
        lines.append(f"mov.u32 %r6,{width};")
    step = 1 if serial else 32 // columns if columns else 32 if warp else threads
    lines += ["mov.u32 %r9,0; mov.u32 %r10,0;"]
    if not finish and stride == 1 and (width >= 256 or partial):
        # Issue independent coalesced loads before comparing their keys. The
        # scalar loop still handles every partial group and shifted address.
        lines += [f"scan_four: add.u32 %r7,%r5,{3 * step}; setp.ge.u32 %p0,%r7,%r6; @%p0 bra scan;",
                  "add.u32 %r7,%r5,%r4; mul.wide.u32 %d2,%r7,4; add.u64 %d2,%d0,%d2;"]
        for i in range(4):
            lines.append(f"ld.global.u32 %r{17 + i},[%d2+{i * step * 4}];")
        for i in range(4):
            lines += [f"mov.u32 %r11,%r{17 + i}; add.u32 %r7,%r5,{i * step};",
                      *_arg_update(op, "%r7")]
        lines += [f"add.u32 %r5,%r5,{4 * step}; bra scan_four;"]
    lines += [
              "scan: setp.ge.u32 %p0,%r5,%r6; @%p0 bra reduce;",
              f"mad.lo.u32 %r7,%r5,{stride},%r4; mul.wide.u32 %d2,%r7,{8 if finish else 4};",
              "add.u64 %d2,%d0,%d2;"]
    if finish:
        lines += ["ld.global.v2.u32 {%r11,%r12},[%d2];",
                  "setp.eq.u32 %p2,%r12,%r9; setp.gt.u32 %p3,%r11,%r10; and.pred %p2,%p2,%p3;",
                  "setp.gt.u32 %p1,%r12,%r9; or.pred %p1,%p1,%p2;",
                  "@%p1 mov.u32 %r9,%r12; @%p1 mov.u32 %r10,%r11;"]
    else:
        lines += ["ld.global.u32 %r11,[%d2];", *_arg_update(op, "%r5")]
    lines += [f"add.u32 %r5,%r5,{step}; bra scan;", "reduce:"]
    if not serial:
        _warp_winner(lines, (16, 8, 4) if columns else (16, 8, 4, 2, 1))
        if not warp:
            lines += ["shr.u32 %r3,%r0,5; mov.u32 %r7,winners; mad.lo.u32 %r14,%r3,8,%r7;",
                      "setp.eq.u32 %p1,%r8,0; @%p1 st.shared.v2.u32 [%r14],{%r10,%r9}; bar.sync 0;",
                      "setp.ne.u32 %p1,%r3,0; @%p1 bra done;",
                      f"setp.lt.u32 %p1,%r8,{threads // 32}; mad.lo.u32 %r14,%r8,8,%r7;",
                      "mov.u32 %r9,0; mov.u32 %r10,0; @%p1 ld.shared.v2.u32 {%r10,%r9},[%r14];"]
            _warp_winner(lines)
        lines += [f"setp.ge.u32 %p1,%r8,{columns or 1}; @%p1 bra done;"]
    if columns:
        lines += [f"setp.ge.u32 %p1,%r15,{stride}; @%p1 bra done;"]
    lines += [f"mul.wide.u32 %d2,%r{1 if partial else 2},8; add.u64 %d2,%d1,%d2;"]
    if partial:
        lines += ["st.global.v2.u32 [%d2],{%r10,%r9};"]
    else:
        lines += ["not.b32 %r10,%r10; cvt.u64.u32 %d3,%r10; st.global.u64 [%d2],%d3;"]
    lines += ["done: ret;", "}"]
    return KernelSpec(name, op, (shape,), out, attrs, grid, threads, "\n".join(lines) + "\n")


def _arg_update(op, index):
    # Canonicalize zero and make every NaN win. Each lane visits source
    # positions in order and retains the first equal match.
    return ["and.b32 %r14,%r11,0x7fffffff; setp.eq.u32 %p0,%r14,0; @%p0 mov.u32 %r11,0;",
            "shr.s32 %r13,%r11,31; or.b32 %r13,%r13,0x80000000; xor.b32 %r12,%r11,%r13;",
            *(["not.b32 %r12,%r12;"] if op.startswith("argmin") else []),
            "setp.gt.u32 %p0,%r14,0x7f800000; @%p0 mov.u32 %r12,0xffffffff;",
            f"setp.gt.u32 %p1,%r12,%r9; @%p1 mov.u32 %r9,%r12; @%p1 not.b32 %r10,{index};"]
