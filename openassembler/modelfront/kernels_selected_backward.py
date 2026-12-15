"""FP32 derivatives for selected linear projections."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, canonical, shape_of
from .kernels_general import GEMM_TILES, choose_tile

NONFINITE_TILE_ELEMENTS = 4096
_THREADS = 128


def _kernel(op, shapes, output, grid, registers, body):
    name = "oa_shortlist_" + hashlib.sha256(canonical([op, shapes, output])).hexdigest()[:20]
    args = [f".param .u64 a{i}" for i in range(len(shapes))] + [".param .u64 output"]
    ptx = [f".visible .entry {name}({','.join(args)}) {{", registers, *body, "}"]
    return KernelSpec(name, op, shapes, output, {}, (grid, 1, 1), _THREADS, "\n".join(ptx) + "\n")


def _warp_any(value, tmp):
    return [f"shfl.sync.bfly.b32 {tmp},{value},{delta},31,0xffffffff; or.b32 {value},{value},{tmp};"
            for delta in (16, 8, 4, 2, 1)]


def nonfinite_tile_shape(weight):
    return ((math.prod(weight) + NONFINITE_TILE_ELEMENTS - 1) // NONFINITE_TILE_ELEMENTS,)


def nonzero_row_shape(gradient):
    return ((gradient[0] + 31) // 32, gradient[1])


def selected_gradient_policy(op, gradient, operand, index):
    rows, width = gradient
    picks = index[-1]
    min_rows = 128 if op == "linear_dw" else 32
    return (min_rows <= rows <= 512 and 4096 <= width <= 32768 and 128 <= operand[1] <= 512
            and 4 <= picks <= 32 and math.prod(index[:-1]) == rows)


def emit_selected_backward(op, inputs, output, attrs=None):
    if attrs or len(inputs) != (1 if op in ("nonfinite_tiles", "nonzero_rows") else 4):
        raise ValueError(f"invalid {op} operands or attributes")
    if op == "nonfinite_tiles":
        return _emit_nonfinite_tiles(inputs[0], output)
    if op == "nonzero_rows":
        return _emit_nonzero_rows(inputs[0], output)
    if op == "linear_dx_selected":
        return _emit_selected_dx(inputs, output)
    return _emit_selected_dw(inputs, output)


def _emit_nonfinite_tiles(weight, flags):
    """Reduce FP32 exponent checks to one Boolean for each contiguous tile."""
    weights = shape_of(weight)
    size = math.prod(weights)
    output = shape_of(flags, dtypes=("bool",))
    if output != nonfinite_tile_shape(weights):
        raise ValueError("nonfinite tiles need one flag per 4,096 input elements")
    lines = [
        ".shared .align 4 .b8 bad_warp[16];",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mov.u32 %r2,%r0; mov.u32 %r3,0;",
        f"scan: mad.lo.u32 %r4,%r1,{NONFINITE_TILE_ELEMENTS},%r2;",
        f"setp.ge.u32 %p0,%r4,{size}; @%p0 bra reduce;",
        "mul.wide.u32 %d2,%r4,4; add.u64 %d2,%d0,%d2; ld.global.u32 %r5,[%d2];",
        "and.b32 %r5,%r5,0x7f800000; setp.eq.u32 %p0,%r5,0x7f800000;",
        "@%p0 mov.u32 %r3,1;",
        f"add.u32 %r2,%r2,{_THREADS}; setp.lt.u32 %p0,%r2,{NONFINITE_TILE_ELEMENTS}; @%p0 bra scan;",
        "reduce:",
        *_warp_any("%r3", "%r5"),
        "and.b32 %r4,%r0,31; setp.eq.u32 %p0,%r4,0;",
        "shr.u32 %r4,%r0,5; mov.u32 %r6,bad_warp; mad.lo.u32 %r4,%r4,4,%r6;",
        "@%p0 st.shared.u32 [%r4],%r3; bar.sync 0;",
        "setp.ne.u32 %p0,%r0,0; @%p0 bra done;",
        "ld.shared.u32 %r2,[%r6]; ld.shared.u32 %r3,[%r6+4];",
        "ld.shared.u32 %r4,[%r6+8]; ld.shared.u32 %r5,[%r6+12];",
        "or.b32 %r2,%r2,%r3; or.b32 %r4,%r4,%r5; or.b32 %r2,%r2,%r4;",
        "cvt.u64.u32 %d2,%r1; add.u64 %d2,%d1,%d2; st.global.u8 [%d2],%r2;",
        "done: ret;",
    ]
    return _kernel("nonfinite_tiles", (weights,), output, output[0],
                   ".reg .b32 %r<8>; .reg .b64 %d<4>; .reg .pred %p<2>;", lines)


def _emit_selected_dx(inputs, output):
    """Use sorted unique class IDs to retain the dense kernel's FMA order."""
    gradient, weight = (shape_of(s) for s in inputs[:2])
    index = shape_of(inputs[2], dtypes=("i64",))
    flags = shape_of(inputs[3], dtypes=("bool",))
    output = shape_of(output)
    if len(gradient) != 2 or len(weight) != 2 or len(index) < 2:
        raise ValueError("selected input gradients need two matrices and batched indices")
    m, n = gradient
    nw, k = weight
    picks = index[-1]
    if (nw != n or output != (m, k) or math.prod(index[:-1]) != m or picks > 32
            or flags != nonfinite_tile_shape(weight) or n >= (1 << 27)):
        raise ValueError("invalid selected input gradient operands")
    blocks = (k + _THREADS - 1) // _THREADS
    lines = [
        f".shared .align 4 .b8 ordered[{picks * 4}];",
        ".shared .align 4 .b8 bad_warp[16];",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2];",
        "ld.param.u64 %d3,[a3]; ld.param.u64 %d4,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
        f"div.u32 %r2,%r1,{blocks}; rem.u32 %r3,%r1,{blocks}; mad.lo.u32 %r3,%r3,128,%r0;",
        "mov.u32 %r4,ordered; mov.u32 %r5,bad_warp;",
        # Every block checks all weights, including unselected rows. A
        # zero upstream gradient times NaN or infinity still affects dX.
        "mov.u32 %r6,%r0; mov.u32 %r7,0;",
        f"flags: setp.ge.u32 %p0,%r6,{flags[0]}; @%p0 bra reduce;",
        "cvt.u64.u32 %d5,%r6; add.u64 %d5,%d3,%d5; ld.global.u8 %r8,[%d5];",
        "or.b32 %r7,%r7,%r8; add.u32 %r6,%r6,128; bra flags;",
        "reduce:",
        *_warp_any("%r7", "%r8"),
        "and.b32 %r6,%r0,31; setp.eq.u32 %p0,%r6,0;",
        "shr.u32 %r6,%r0,5; mad.lo.u32 %r6,%r6,4,%r5; @%p0 st.shared.u32 [%r6],%r7;",
        "setp.ge.u32 %p0,%r0,32; @%p0 bra ready;",
        f"mov.u32 %r8,{n}; setp.ge.u32 %p1,%r0,{picks}; @%p1 bra rank_start;",
        f"mad.lo.u32 %r6,%r2,{picks},%r0;",
        "mul.wide.u32 %d5,%r6,8; add.u64 %d5,%d2,%d5; ld.global.u64 %d6,[%d5];",
        f"setp.lt.u64 %p2,%d6,{n}; @%p2 cvt.u32.u64 %r8,%d6;",
        # Include the lane in the sort key so equal classes have distinct ranks.
        "rank_start: mad.lo.u32 %r9,%r8,32,%r0; mov.u32 %r10,0; mov.u32 %r6,0;",
        "rank: shfl.sync.idx.b32 %r11,%r9,%r6,31,0xffffffff;",
        "setp.lt.u32 %p2,%r11,%r9; @%p2 add.u32 %r10,%r10,1;",
        f"add.u32 %r6,%r6,1; setp.lt.u32 %p2,%r6,{picks}; @%p2 bra rank;",
        "@%p1 bra ready; mad.lo.u32 %r10,%r10,4,%r4; st.shared.u32 [%r10],%r8;",
        "ready: bar.sync 0;",
        f"setp.ge.u32 %p0,%r3,{k}; @%p0 bra done;",
        "ld.shared.u32 %r6,[%r5]; ld.shared.u32 %r7,[%r5+4];",
        "ld.shared.u32 %r8,[%r5+8]; ld.shared.u32 %r9,[%r5+12];",
        "or.b32 %r6,%r6,%r7; or.b32 %r8,%r8,%r9; or.b32 %r6,%r6,%r8;",
        "setp.ne.u32 %p0,%r6,0; @%p0 bra dense_start;",
        f"mov.u32 %r7,{n}; mov.u32 %r6,0; mov.f32 %f0,0f00000000;",
        "sparse: mad.lo.u32 %r10,%r6,4,%r4; ld.shared.u32 %r8,[%r10];",
        f"setp.ge.u32 %p0,%r8,{n}; @%p0 bra check_zero;",
        "setp.eq.u32 %p0,%r7,%r8; @%p0 bra sparse_next; mov.u32 %r7,%r8;",
    ]
    term = [
        f"mad.lo.u32 %r9,%r2,{n},%r8; mul.wide.u32 %d5,%r9,4; add.u64 %d5,%d0,%d5;",
        f"mad.lo.u32 %r9,%r8,{k},%r3; mul.wide.u32 %d6,%r9,4; add.u64 %d6,%d1,%d6;",
        "ld.global.f32 %f1,[%d5]; ld.global.f32 %f2,[%d6]; fma.rn.f32 %f0,%f1,%f2,%f0;",
    ]
    lines += [
        *term,
        f"sparse_next: add.u32 %r6,%r6,1; setp.lt.u32 %p0,%r6,{picks}; @%p0 bra sparse;",
        # A skipped positive zero can change the sign of an underflowed zero.
        # Re-run that output over the complete reduction to retain its bits.
        "check_zero: mov.b32 %r9,%f0; setp.ne.u32 %p0,%r9,0x80000000; @%p0 bra store;",
        "dense_start: mov.u32 %r8,0; mov.f32 %f0,0f00000000;",
        "dense:", *term,
        f"add.u32 %r8,%r8,1; setp.lt.u32 %p0,%r8,{n}; @%p0 bra dense;",
    ]
    # The ordinary tiled kernel executes a final zero-filled tile when needed.
    if n % GEMM_TILES[choose_tile(1, m, k)][2]:
        lines.append("add.rn.f32 %f0,%f0,0f00000000;")
    lines += [
        f"store: mad.lo.u32 %r9,%r2,{k},%r3; mul.wide.u32 %d5,%r9,4; add.u64 %d5,%d4,%d5;",
        "st.global.f32 [%d5],%f0; done: ret;",
    ]
    return _kernel("linear_dx_selected", (gradient, weight, index, flags), output, m * blocks,
                   ".reg .b32 %r<16>; .reg .b64 %d<12>; .reg .f32 %f<4>; .reg .pred %p<4>;", lines)


def _emit_nonzero_rows(gradient, output):
    """Encode the rows with nonzero upstream gradients, 32 rows per word."""
    shape = shape_of(gradient)
    if len(shape) != 2:
        raise ValueError("nonzero row masks require a matrix")
    m, n = shape
    out = shape_of(output, dtypes=("i64",))
    if out != nonzero_row_shape(shape):
        raise ValueError("nonzero row masks need one word per class and group of 32 rows")
    groups = out[0]
    tiles = (n + _THREADS - 1) // _THREADS
    lines = [
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
        f"div.u32 %r2,%r1,{tiles}; rem.u32 %r3,%r1,{tiles}; mad.lo.u32 %r3,%r3,128,%r0;",
        f"setp.ge.u32 %p0,%r3,{n}; @%p0 bra done;",
        "mul.lo.u32 %r4,%r2,32; mov.u32 %r5,0; mov.u32 %r6,0;",
        f"mad.lo.u32 %r8,%r4,{n},%r3; mul.wide.u32 %d2,%r8,4; add.u64 %d2,%d0,%d2;",
        "next: ld.global.u32 %r7,[%d2]; and.b32 %r7,%r7,0x7fffffff; setp.ne.u32 %p0,%r7,0;",
        "shl.b32 %r8,1,%r5; @%p0 or.b32 %r6,%r6,%r8;",
        f"add.u64 %d2,%d2,{n*4}; add.u32 %r5,%r5,1; setp.ge.u32 %p0,%r5,32; @%p0 bra store;",
        f"add.u32 %r4,%r4,1; setp.lt.u32 %p0,%r4,{m}; @%p0 bra next;",
        f"store: mad.lo.u32 %r8,%r2,{n},%r3; mul.wide.u32 %d2,%r8,8; add.u64 %d2,%d1,%d2;",
        "cvt.u64.u32 %d3,%r6; st.global.u64 [%d2],%d3; done: ret;",
    ]
    return _kernel("nonzero_rows", (shape,), out, groups * tiles,
                 ".reg .b32 %r<12>; .reg .b64 %d<5>; .reg .pred %p<4>;", lines)


def _emit_selected_dw(inputs, output):
    """Accumulate only occupied rows while producing a dense weight gradient."""
    gradient, features = (shape_of(tensor) for tensor in inputs[:2])
    mask_shape = shape_of(inputs[2], dtypes=("i64",))
    flag_shape = shape_of(inputs[3], dtypes=("bool",))
    out = shape_of(output)
    if len(gradient) != 2 or len(features) != 2:
        raise ValueError("selected weight gradients require matrices")
    m, n = gradient
    feature_rows, k = features
    if (feature_rows != m or out != (n, k) or mask_shape != nonzero_row_shape(gradient)
            or flag_shape != nonfinite_tile_shape(features)):
        raise ValueError("invalid selected weight gradient operands")
    groups = mask_shape[0]
    values = min(8, (k + 31) // 32)
    group_features = 32 * values
    tiles = (k + group_features - 1) // group_features
    # One warp per output projection row, each lane owns consecutive 32-column tiles.
    lines = [
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2];",
        "ld.param.u64 %d3,[a3]; ld.param.u64 %d4,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
        "and.b32 %r2,%r0,31; shr.u32 %r3,%r0,5;",
        f"div.u32 %r4,%r1,{tiles}; rem.u32 %r5,%r1,{tiles};",
        f"mad.lo.u32 %r4,%r4,4,%r3; mad.lo.u32 %r5,%r5,{group_features},%r2;",
        f"setp.ge.u32 %p0,%r4,{n}; @%p0 bra done;",
        "mov.u32 %r6,0;",
        "scan: cvt.u64.u32 %d5,%r6; add.u64 %d5,%d3,%d5; ld.global.u8 %r7,[%d5];",
        "setp.ne.u32 %p0,%r7,0; @%p0 bra dense_start;",
        f"add.u32 %r6,%r6,1; setp.lt.u32 %p0,%r6,{flag_shape[0]}; @%p0 bra scan;",
    ]
    if k % group_features:
        lines.extend(f"add.u32 %r{20+v},%r5,{32*v}; setp.lt.u32 %p{2+v},%r{20+v},{k};"
                     for v in range(values))
    set_zero = [f"mov.f32 %f{v},0f00000000;" for v in range(values)]
    lines += [
        *set_zero,
        "mov.u32 %r8,0; mul.wide.u32 %d8,%r4,8; add.u64 %d8,%d2,%d8;",
        "group: ld.global.u64 %d6,[%d8]; cvt.u32.u64 %r9,%d6;",
        "setp.eq.u32 %p0,%r9,0; @%p0 bra next_group;",
        # Reverse and count leading zero bits to visit the next smallest row.
        "row: brev.b32 %r10,%r9; clz.b32 %r10,%r10; mad.lo.u32 %r11,%r8,32,%r10;",
    ]
    fma = [
        f"mad.lo.u32 %r12,%r11,{n},%r4; mul.wide.u32 %d6,%r12,4; add.u64 %d6,%d0,%d6;",
        f"mad.lo.u32 %r12,%r11,{k},%r5; mul.wide.u32 %d7,%r12,4; add.u64 %d7,%d1,%d7;",
        "ld.global.f32 %f16,[%d6];",
    ]
    for v in range(values):
        guard = f"@%p{v+2} " if k % group_features else ""
        fma.append(f"{guard}ld.global.f32 %f{8+v},[%d7+{v*128}];")
    for v in range(values):
        guard = f"@%p{v+2} " if k % group_features else ""
        fma.append(f"{guard}fma.rn.f32 %f{v},%f16,%f{8+v},%f{v};")
    lines += [
        *fma,
        "sub.u32 %r10,%r9,1; and.b32 %r9,%r9,%r10; setp.ne.u32 %p0,%r9,0; @%p0 bra row;",
        f"next_group: add.u64 %d8,%d8,{n*8}; add.u32 %r8,%r8,1;",
        f"setp.lt.u32 %p0,%r8,{groups}; @%p0 bra group;",
    ]
    for v in range(values):
        lines.append(f"mov.b32 %r10,%f{v}; setp.eq.u32 %p0,%r10,0x80000000; @%p0 bra dense_start;")
    lines += [
        "bra store;", "dense_start:", *set_zero,
    ]
    if k % group_features:
        for v in range(values):
            lines.append(f"add.u32 %r{20+v},%r5,{32*v}; setp.lt.u32 %p{2+v},%r{20+v},{k};")
    lines += [
        "mov.u32 %r11,0;", "dense:", *fma,
        f"add.u32 %r11,%r11,1; setp.lt.u32 %p0,%r11,{m}; @%p0 bra dense;",
    ]
    if m % GEMM_TILES[choose_tile(1, n, k)][2]:
        lines.extend(f"add.rn.f32 %f{v},%f{v},0f00000000;" for v in range(values))
    lines += [f"store: mad.lo.u32 %r12,%r4,{k},%r5; mul.wide.u32 %d6,%r12,4; add.u64 %d6,%d4,%d6;"]
    for v in range(values):
        guard = f"@%p{v+2} " if k % group_features else ""
        lines.append(f"{guard}st.global.f32 [%d6+{v*128}],%f{v};")
    lines += ["done: ret;"]
    return _kernel("linear_dw_selected", (gradient, features, mask_shape, flag_shape), out, ((n + 3) // 4) * tiles,
                 ".reg .b32 %r<28>; .reg .b64 %d<10>; .reg .f32 %f<17>; .reg .pred %p<11>;", lines)
