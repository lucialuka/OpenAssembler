"""A checked linear projection that evaluates only the requested output rows."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, canonical, shape_of
from .kernels_general import GEMM_TILES, choose_tile, dense_linear_tile
from .kernels_indexing import wrap_negative_index
from .kernels_semantics import checked_index


def selected_linear_policy(data, weight, index, *, shared=False):
    if len(data) != 2 or len(weight) != 2 or len(index) < 2:
        return None
    _, k = data
    n, _ = weight
    count = index[-1]
    rows = math.prod(index[:-1])
    if not 128 <= k <= 1024 or k % 32 or n < 512 or count > 64 or n < 16 * count:
        return None
    if rows < 32 or count <= 8 or (rows < 256 and count <= 16):
        if rows <= 128 or (shared and rows <= 256 and count <= 8):
            return {"picks_per_block": 4, "whole_depth": True}
        return {"picks_per_block": 4}
    if count >= 24 and (k >= 512 or n == 512):
        return {"picks_per_block": 16}
    return {"picks_per_block": 8}


def pack_shared_projection(data, weight, count, fused, *, original_tile=None):
    """Use a compact dense projection across the measured row and depth range."""
    rows, depth = data
    width = weight[0]
    if not (32 <= rows <= 512 and 128 <= depth <= 4096 and 32 <= count <= 512 and width >= 8 * count):
        return False
    dense = original_tile or dense_linear_tile(rows, width, depth) or choose_tile(1, rows, width)
    selected = choose_tile(1, rows, count)
    # Padding executes an FMA with zeros. Retain whether that operation
    # occurs so an underflowed negative zero keeps the original sign.
    if bool(depth % GEMM_TILES[dense][2]) != bool(depth % GEMM_TILES[selected][2]):
        return False
    return fused is None or (rows >= 256 and depth >= 1024)


def packed_projection_attrs(rows, depth, picks):
    if depth < 256:
        return {}
    previous = choose_tile(1, rows, picks)
    wide_output = previous == "64x64" and 384 <= depth <= 1024
    deep_reduction = depth == 1024 and min(rows, picks) >= 384
    tile = "16x32" if wide_output or deep_reduction else "32x32x32"
    previous_depth = GEMM_TILES[previous][2]
    tile_depth = GEMM_TILES[tile][2]
    if bool(depth % previous_depth) != bool(depth % tile_depth):
        return {}
    return {"forward_tile": tile, "vector_loads": tile == "32x32x32" and depth % tile_depth == 0}


def _whole_depth(k, n, vector):
    """Stage a complete dot product for small row counts."""
    pitch = (k + (4 if vector else 1)) * 4
    lines = [
        "mov.u32 %r14,%r0;",
        f"load_a: setp.ge.u32 %p1,%r14,{k}; @%p1 bra load_b_start;",
        f"mad.lo.u32 %r16,%r1,{k},%r14;",
        "mul.wide.u32 %d5,%r16,4; add.u64 %d5,%d0,%d5; ld.global.f32 %f1,[%d5];",
        "mad.lo.u32 %r12,%r14,4,%r5; st.shared.f32 [%r12],%f1;",
        "add.u32 %r14,%r14,128; bra load_a;",
        "load_b_start: mad.lo.u32 %r18,%r4,4,%r7; ld.shared.u32 %r19,[%r18];",
        f"setp.lt.u32 %p2,%r19,{n}; mad.lo.u32 %r20,%r4,{pitch},%r6;",
        "mov.u32 %r15,%r3;",
        f"load_b: setp.ge.u32 %p1,%r15,{k}; @%p1 bra dot_start;",
        f"mad.lo.u32 %r16,%r19,{k},%r15; mul.wide.u32 %d6,%r16,4; add.u64 %d6,%d1,%d6;",
        "mov.f32 %f2,0f00000000; @%p2 ld.global.f32 %f2,[%d6];",
        "mad.lo.u32 %r12,%r15,4,%r20; st.shared.f32 [%r12],%f2;",
        "add.u32 %r15,%r15,32; bra load_b;",
        "dot_start: bar.sync 0; @%p0 bra dot_done;",
        f"mad.lo.u32 %r13,%r0,{pitch},%r6;",
        "mov.u32 %r14,0; mov.f32 %f0,0f00000000;",
        "dot:",
    ]
    if vector:
        lines += ["ld.shared.v4.f32 {%f3,%f4,%f5,%f6},[%r5];", "ld.shared.v4.f32 {%f7,%f8,%f9,%f10},[%r13];"]
    else:
        for lane in range(4):
            lines += [f"ld.shared.f32 %f{3+lane},[%r5+{lane*4}];", f"ld.shared.f32 %f{7+lane},[%r13+{lane*4}];"]
    lines.extend(f"fma.rn.f32 %f0,%f{3+lane},%f{7+lane},%f0;" for lane in range(4))
    lines += ["add.u32 %r5,%r5,16; add.u32 %r13,%r13,16;",
              f"add.u32 %r14,%r14,4; setp.lt.u32 %p1,%r14,{k}; @%p1 bra dot;",
              "dot_done:"]
    return lines


def _depth_tiles(k, n, picks):
    lines = [
        # A warp stages 32 adjacent elements from one selected weight row.
        # The extra shared column keeps the per-output reads bank-strided by one.
        "mad.lo.u32 %r12,%r3,4,%r5; mad.lo.u32 %r13,%r0,132,%r6;",
        "mov.u32 %r14,0; mov.f32 %f0,0f00000000;",
        "tile: add.u32 %r15,%r14,%r3;",
        f"mad.lo.u32 %r16,%r1,{k},%r15;",
        "mul.wide.u32 %d5,%r16,4; add.u64 %d5,%d0,%d5;",
        "setp.eq.u32 %p1,%r4,0; @%p1 ld.global.f32 %f1,[%d5]; @%p1 st.shared.f32 [%r12],%f1;",
    ]
    for offset in range(0, picks, 4):
        lines += [
            f"add.u32 %r17,%r4,{offset}; mad.lo.u32 %r18,%r17,4,%r7;",
            "ld.shared.u32 %r19,[%r18];",
            f"setp.lt.u32 %p2,%r19,{n}; mov.f32 %f2,0f00000000;",
            f"mad.lo.u32 %r16,%r19,{k},%r15; mul.wide.u32 %d6,%r16,4; add.u64 %d6,%d1,%d6;",
            "@%p2 ld.global.f32 %f2,[%d6];",
            f"mad.lo.u32 %r20,%r17,132,%r6; mad.lo.u32 %r20,%r3,4,%r20; st.shared.f32 [%r20],%f2;",
        ]
    lines += ["bar.sync 0; @%p0 bra next_tile;"]
    # Keep the same FP32 FMA order as the unfused linear kernel.
    for base in range(0, 32, 4):
        for lane in range(4):
            offset = (base + lane) * 4
            lines += [f"ld.shared.f32 %f{3+lane},[%r5+{offset}];",
                      f"ld.shared.f32 %f{7+lane},[%r13+{offset}];"]
        lines.extend(f"fma.rn.f32 %f0,%f{3+lane},%f{7+lane},%f0;" for lane in range(4))
    lines += [
        f"next_tile: bar.sync 0; add.u32 %r14,%r14,32; setp.lt.u32 %p1,%r14,{k}; @%p1 bra tile;",
    ]
    return lines


def emit_selected_linear(inputs, output, attrs):
    attrs = dict(attrs or {})
    whole = attrs.pop("whole_depth", False)
    wrap = attrs.pop("wrap_negative", False)
    if len(inputs) not in (3, 4) or set(attrs) != {"picks_per_block"}:
        raise ValueError("selected linear requires a source, weight, optional bias and indices")
    picks = attrs["picks_per_block"]
    if type(picks) is not int or picks not in (4, 8, 16):
        raise ValueError("selected linear needs four, eight or sixteen picks per block")
    data, weight, *bias = (shape_of(spec) for spec in inputs[:-1])
    index = shape_of(inputs[-1], dtypes=("i64",))
    out = shape_of(output)
    shared = len(index) == 1
    if len(data) != 2 or len(weight) != 2 or not index or type(wrap) is not bool or (wrap and not shared):
        raise ValueError("selected linear needs matrix inputs and an index vector or batched indices")
    m, k = data
    n, wk = weight
    count = index[-1]
    rows = m if shared else math.prod(index[:-1])
    groups = (count + picks - 1) // picks
    matches = bool(out) and out[-1] == count and math.prod(out[:-1]) == m if shared else out == index
    if not matches or rows > m or wk != k or k % 32 or groups > 65535 or (bias and bias[0] != (n,)):
        raise ValueError("selected linear requires complete 32-value K tiles and matching output shapes")
    if type(whole) is not bool or (whole and (picks != 4 or k > 1024)):
        raise ValueError("whole-depth selected linear needs four picks per block and at most 1,024 input features")
    attrs = {"picks_per_block": picks}
    if whole:
        attrs["whole_depth"] = True
    if wrap:
        attrs["wrap_negative"] = True
    shapes = (data, weight, *bias, index)
    name = "oa_model_" + hashlib.sha256(canonical(["linear_gather", shapes, out, attrs])).hexdigest()[:20]
    args = [f".param .u64 a{i}" for i in range(len(inputs))]
    args += [".param .u64 output", ".param .u64 status"]
    vector = shared and whole
    align = 16 if vector else 4
    pitch = k + (4 if vector else 1) if whole else 33
    lines = [
        f".visible .entry {name}({','.join(args)}) {{",
        ".reg .b32 %r<64>; .reg .b64 %d<16>; .reg .f32 %f<12>; .reg .pred %p<8>;",
        f".shared .align {align} .b8 input_tile[{k * 4 if whole else 128}];",
        f".shared .align {align} .b8 weight_tile[{picks * pitch * 4}];",
        f".shared .align 4 .b8 selected_rows[{picks * 4}];",
    ]
    lines += [f"ld.param.u64 %d{i},[a{i}];" for i in range(len(inputs))]
    lines += [
        "ld.param.u64 %d4,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ctaid.y;",
        "and.b32 %r3,%r0,31; shr.u32 %r4,%r0,5;",
        "mov.u32 %r5,input_tile; mov.u32 %r6,weight_tile; mov.u32 %r7,selected_rows;",
        f"mad.lo.u32 %r8,%r2,{picks},%r0;",
        "mad.lo.u32 %r9,%r0,4,%r7;",
        f"setp.ge.u32 %p0,%r0,{picks}; @%p0 bra selected;",
        f"mov.u32 %r10,{n}; setp.ge.u32 %p1,%r8,{count}; @%p1 bra save_index;",
    ]
    index_offset = "%r8"
    if not shared:
        lines.append(f"mad.lo.u32 %r11,%r1,{count},%r8;")
        index_offset = "%r11"
    lines.append(f"mul.wide.u32 %d5,{index_offset},8; add.u64 %d5,%d{len(inputs)-1},%d5; ld.global.u64 %d12,[%d5];")
    if wrap:
        wrap_negative_index(lines, n)
    checked_index(lines, "%d12", n)
    lines += [
        f"cvt.u32.u64 %r10,%d12; selp.u32 %r10,%r10,{n},%p7;",
        "save_index: st.shared.u32 [%r9],%r10;",
        "selected: bar.sync 0;",
    ]
    lines.extend(_whole_depth(k, n, vector) if whole else _depth_tiles(k, n, picks))
    lines += [
        f"@%p0 bra done; setp.ge.u32 %p1,%r8,{count}; @%p1 bra done;",
        f"ld.shared.u32 %r10,[%r9]; setp.lt.u32 %p2,%r10,{n};",
    ]
    if bias:
        lines += [
            "mul.wide.u32 %d5,%r10,4; add.u64 %d5,%d2,%d5;",
            "@%p2 ld.global.f32 %f1,[%d5]; @%p2 add.rn.f32 %f0,%f0,%f1;",
        ]
    lines += [
        "@!%p2 mov.f32 %f0,0f7fc00000;",
        f"mad.lo.u32 %r11,%r1,{count},%r8; mul.wide.u32 %d5,%r11,4;",
        "add.u64 %d5,%d4,%d5; st.global.f32 [%d5],%f0;",
        "done: ret;", "}",
    ]
    return KernelSpec(name, "linear_gather", shapes, out, attrs, (rows, groups, 1),
                      128, "\n".join(lines) + "\n")
