"""Checked tensor indexing with deterministic gradients."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, canonical, shape_of
from .kernels_semantics import AUX_DTYPES, checked_index


INDEXING_OPS = frozenset({"index_sum", "index_sum_sorted", "scatter_add", "gather", "gather_backward", "index_select", "index_select_backward", "index_select_mask",
                          "shortlist_grad"})
_STORAGE = {"f32": (4, "f32", "%f0"), "i64": (8, "u64", "%d5"), "bool": (1, "u8", "%r9")}
COLUMN_TILES = (8, 16, 32)


def gather_axis(source, indices, dim):
    if (not source or type(dim) is not int or not -len(source) <= dim < len(source)
            or len(source) != len(indices)):
        raise ValueError("gather needs equal positive ranks and a dimension within the input rank")
    axis = dim % len(source)
    if any(i != axis and size > source[i] for i, size in enumerate(indices)):
        raise ValueError("gather index dimensions outside the selected axis must fit the input")
    return axis


def index_select_axis(source, indices, dim):
    if type(dim) is not int or not -len(source) <= dim < len(source) or len(indices) != 1:
        raise ValueError("index_select requires a one-dimensional index and a fixed axis in the input rank")
    return dim % len(source)


def wrap_negative_index(lines, bound, *, value="%d12", predicate="%p6"):
    # Add the width once before unsigned comparison. Values below -width
    # retain a negative sign and fail the full-width check.
    lines += [f"setp.lt.s64 {predicate},{value},0;", f"@{predicate} add.u64 {value},{value},{bound};"]


def index_select_mask_shape(source, indices, axis):
    words = (indices[0] + 31) // 32
    return (source[axis], words + (1 < words <= 32))


def _emit_index_select_mask(inputs, output, attrs):
    if len(inputs) != 1 or set(attrs) != {"wrap_negative"} or type(attrs["wrap_negative"]) is not bool:
        raise ValueError("invalid index_select mask contract")
    indices = shape_of(inputs[0], dtypes=("i64",))
    out = shape_of(output, dtypes=("i64",))
    if len(out) != 2 or len(indices) != 1 or out != index_select_mask_shape(out, indices, 0):
        raise ValueError("index_select mask needs one word per 32 picks per source position")
    width, pitch = out
    picks = indices[0]
    words = (picks + 31) // 32
    summary = pitch != words
    count = width * pitch
    name = "oa_model_" + hashlib.sha256(canonical(["index_select_mask", indices, out, attrs])).hexdigest()[:20]
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 output) {{",
        ".reg .b32 %r<12>; .reg .b64 %d<13>; .reg .pred %p<7>;",
    ]
    lines += [
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; shr.u32 %r2,%r0,5;",
        "and.b32 %r3,%r0,31; mad.lo.u32 %r4,%r1,4,%r2;",
    ]
    if summary:
        # One warp owns the entire map for a source position and keeps the
        # summary in registers while it writes successive mask words.
        lines += [f"setp.ge.u32 %p0,%r4,{width}; @%p0 bra done;",
                  "mov.u32 %r5,%r4; mov.u32 %r6,0; mov.u32 %r9,0;",
                  "mask_word:",
                  f"mad.lo.u32 %r4,%r5,{pitch},%r6; add.u32 %r4,%r4,1;"]
    else:
        lines += [f"setp.ge.u32 %p0,%r4,{count}; @%p0 bra done;",
                  f"div.u32 %r5,%r4,{words}; rem.u32 %r6,%r4,{words};"]
    lines += [
        "mad.lo.u32 %r7,%r6,32,%r3;", f"setp.lt.u32 %p1,%r7,{picks};",
        "mul.wide.u32 %d2,%r7,8; add.u64 %d2,%d0,%d2; mov.u64 %d12,0x8000000000000000;",
        "@%p1 ld.global.u64 %d12,[%d2]; cvt.u64.u32 %d3,%r5;",
    ]
    if attrs["wrap_negative"]:
        wrap_negative_index(lines, width)
    lines += ["setp.eq.u64 %p2,%d12,%d3; vote.sync.ballot.b32 %r8,%p2,0xffffffff;"]
    if picks % 32:
        lines += [f"setp.eq.u32 %p3,%r6,{words - 1};", f"@%p3 and.b32 %r8,%r8,{(1 << (picks % 32)) - 1};"]
    lines += [
        "mul.wide.u32 %d2,%r4,8; add.u64 %d2,%d1,%d2; cvt.u64.u32 %d3,%r8;",
        "setp.eq.u32 %p0,%r3,0; @%p0 st.global.u64 [%d2],%d3;",
    ]
    if summary:
        lines += [
            "setp.ne.u32 %p4,%r8,0; selp.u32 %r10,1,0,%p4; shl.b32 %r10,%r10,%r6; or.b32 %r9,%r9,%r10;",
            f"add.u32 %r6,%r6,1; setp.lt.u32 %p5,%r6,{words}; @%p5 bra mask_word;",
            f"mul.wide.u32 %d2,%r5,{pitch * 8}; add.u64 %d2,%d1,%d2; cvt.u64.u32 %d3,%r9;",
            "setp.eq.u32 %p0,%r3,0; @%p0 st.global.u64 [%d2],%d3;",
        ]
    lines += ["done: ret;", "}"]
    work = width if summary else count
    return KernelSpec(name, "index_select_mask", (indices,), out, attrs, ((work + 3) // 4, 1, 1), 128,
                      "\n".join(lines) + "\n")


def _mapped_select_gradient(lines, source, values, axis, pitch):
    stride = math.prod(source[axis + 1:])
    lines += ["mov.f32 %f0,0f00000000;", "ld.param.u64 %d1,[a2];"]
    _fiber_address(lines, source, values, axis)
    lines += [
        f"div.u32 %r5,%r2,{stride}; rem.u32 %r5,%r5,{source[axis]};",
        f"mul.wide.u32 %d3,%r5,{pitch * 8}; add.u64 %d3,%d1,%d3;",
    ]
    _sum_masked_seeds(lines, values[axis], pitch, stride)


def _sum_masked_seeds(lines, picks, pitch, stride):
    """Accumulate pick bits in order from the mask at d3 and seed row at r3."""
    words = (picks + 31) // 32
    summary = pitch != words
    if summary:
        lines += [
            "ld.global.u32 %r9,[%d3]; add.u64 %d3,%d3,8;",
            f"and.b32 %r9,%r9,{(1 << words) - 1};",
            "mask_loop: setp.eq.u32 %p2,%r9,0; @%p2 bra write;",
            "brev.b32 %r6,%r9; clz.b32 %r6,%r6; mul.wide.u32 %d6,%r6,8; add.u64 %d6,%d3,%d6;",
            "ld.global.u32 %r7,[%d6]; setp.eq.u32 %p2,%r7,0; @%p2 bra next_mask;",
        ]
    else:
        lines += ["mov.u32 %r6,0;", "mask_loop: ld.global.u32 %r7,[%d3]; setp.eq.u32 %p2,%r7,0; @%p2 bra next_mask;"]
    lines += [
        "pick_loop: brev.b32 %r8,%r7; clz.b32 %r8,%r8; mad.lo.u32 %r8,%r6,32,%r8;",
        # The index was checked by index_select_mask. Check its upper bound
        # here too so a malformed mask cannot extend the gradient read.
        f"setp.lt.u32 %p4,%r8,{picks};",
        f"mad.lo.u32 %r8,%r8,{stride},%r3; mul.wide.u32 %d4,%r8,4; add.u64 %d4,%d0,%d4;",
        "@%p4 ld.global.f32 %f1,[%d4]; @%p4 add.rn.f32 %f0,%f0,%f1;",
        "add.u32 %r8,%r7,0xffffffff; and.b32 %r7,%r7,%r8;",
        "setp.ne.u32 %p2,%r7,0; @%p2 bra pick_loop;",
    ]
    if summary:
        lines += ["next_mask: add.u32 %r8,%r9,0xffffffff; and.b32 %r9,%r9,%r8; bra mask_loop;"]
    else:
        lines += ["next_mask: add.u64 %d3,%d3,8; add.u32 %r6,%r6,1;", f"setp.lt.u32 %p3,%r6,{words}; @%p3 bra mask_loop;"]


def _emit_shortlist_grad(inputs, output, attrs):
    if len(inputs) != 3 or set(attrs) != {"wrap_negative"} or type(attrs["wrap_negative"]) is not bool:
        raise ValueError("shortlist gradients need seeds, an index vector and its mask")
    seeds = shape_of(inputs[0])
    indices, mask = (shape_of(s, dtypes=("i64",)) for s in inputs[1:])
    out = shape_of(output)
    if (not seeds or len(indices) != 1 or len(mask) != 2 or indices[0] != seeds[-1]
            or mask != index_select_mask_shape(mask, indices, 0)
            or out != (math.prod(seeds[:-1]), indices[0])):
        raise ValueError("shortlist gradient shapes must agree with the picks and mask")
    width, pitch = mask
    rows, picks = out
    count = rows * picks
    shapes = (seeds, indices, mask)
    name = "oa_model_" + hashlib.sha256(canonical(["shortlist_grad", shapes, out, attrs])).hexdigest()[:20]
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 a2,.param .u64 output) {{",
        ".reg .b32 %r<10>; .reg .b64 %d<13>; .reg .f32 %f<2>; .reg .pred %p<7>;",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2]; ld.param.u64 %d5,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
        f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
        f"rem.u32 %r4,%r2,{picks}; sub.u32 %r3,%r2,%r4; mov.f32 %f0,0f00000000;",
        "mul.wide.u32 %d3,%r4,8; add.u64 %d3,%d1,%d3; ld.global.u64 %d12,[%d3];",
    ]
    if attrs["wrap_negative"]:
        wrap_negative_index(lines, width)
    lines += [
        f"setp.ge.u64 %p1,%d12,{width}; @%p1 bra write;",
        f"cvt.u32.u64 %r5,%d12; mul.wide.u32 %d3,%r5,{pitch * 8}; add.u64 %d3,%d2,%d3;",
    ]
    _sum_masked_seeds(lines, picks, pitch, 1)
    lines += ["write: mul.wide.u32 %d4,%r2,4; add.u64 %d4,%d5,%d4; st.global.f32 [%d4],%f0; done: ret;", "}"]
    return KernelSpec(name, "shortlist_grad", shapes, out, attrs, ((count + 127) // 128, 1, 1), 128,
                      "\n".join(lines) + "\n")


def gather_backward_policy(source, indices, axis):
    """Select a row or column schedule for uncropped fibers."""
    if source[:axis] != indices[:axis] or source[axis + 1:] != indices[axis + 1:]:
        return {}
    outer = math.prod(source[:axis])
    width, picks = source[axis], indices[axis]
    if axis == len(source) - 1:
        if outer >= 32 and width >= 8192 and 4 <= picks <= 32:
            return {"wide_fiber": True}
        if outer >= 32 and width * picks >= 8192 and width + 2 * picks <= 8192:
            return {"shared_fiber": True}
        return {}
    inner = math.prod(source[axis + 1:])
    tile = 8
    # Keep enough independent blocks to amortize shared initialization and
    # CTA barriers. The A100 sweep favored eight adjacent coordinates.
    if (inner >= tile and outer * ((inner + tile - 1) // tile) >= 32
            and width * picks >= 128 and tile * (width + 2 * picks) <= 8192):
        return {"shared_columns": tile, "column_unroll": 4}
    return {}


def _fiber_address(lines, shape, target, axis, *, check=False):
    """Map a flat element to its target offset with the gather coordinate set to zero."""
    inner = math.prod(shape[axis + 1:])
    if shape[:axis] == target[:axis] and shape[axis + 1:] == target[axis + 1:]:
        lines += [f"div.u32 %r3,%r2,{shape[axis] * inner};",
                  f"rem.u32 %r4,%r2,{inner};",
                  f"mad.lo.u32 %r3,%r3,{target[axis] * inner},%r4;"]
        return
    lines.append("mov.u32 %r3,0;")
    for i, size in enumerate(shape):
        if i == axis or size == 1:
            continue
        source_stride = math.prod(shape[i + 1:])
        target_stride = math.prod(target[i + 1:])
        lines += [f"div.u32 %r4,%r2,{source_stride}; rem.u32 %r4,%r4,{size};"]
        if check and size > target[i]:
            lines += [f"setp.ge.u32 %p1,%r4,{target[i]}; @%p1 bra write;"]
        lines += [f"mad.lo.u32 %r3,%r4,{target_stride},%r3;"]


def _gather_backward_rows(name, first, source, attrs):
    """Own one final-axis fiber per CTA and scatter duplicates in source order."""
    width, picks = source[-1], first[-1]
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 output) {{",
        ".reg .b32 %r<16>; .reg .b64 %d<12>; .reg .f32 %f<3>; .reg .pred %p<5>;",
        f".shared .align 4 .b8 row_grad[{width * 4}];",
        f".shared .align 4 .b8 ordered_index[{picks * 4}];",
        f".shared .align 4 .b8 ordered_seed[{picks * 4}];",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
        "mov.u32 %r2,row_grad; mov.u32 %r3,ordered_index; mov.u32 %r4,ordered_seed;",
        "mov.u32 %r5,%r0; mov.u32 %r9,0;",
        f"zero: setp.ge.u32 %p0,%r5,{width}; @%p0 bra fetch_start;",
        "mad.lo.u32 %r6,%r5,4,%r2; st.shared.u32 [%r6],%r9; add.u32 %r5,%r5,128; bra zero;",
        "fetch_start: mov.u32 %r5,%r0;",
        f"fetch: setp.ge.u32 %p0,%r5,{picks}; @%p0 bra accumulate_start;",
        f"mad.lo.u32 %r7,%r1,{picks},%r5;",
        "mul.wide.u32 %d3,%r7,4; add.u64 %d4,%d0,%d3; ld.global.f32 %f0,[%d4];",
        "mul.wide.u32 %d3,%r7,8; add.u64 %d4,%d1,%d3; ld.global.u64 %d5,[%d4];",
        f"setp.lt.u64 %p1,%d5,{width}; cvt.u32.u64 %r8,%d5; selp.u32 %r8,%r8,{width},%p1;",
        "mad.lo.u32 %r6,%r5,4,%r3; st.shared.u32 [%r6],%r8;",
        "mad.lo.u32 %r6,%r5,4,%r4; st.shared.f32 [%r6],%f0;",
        "add.u32 %r5,%r5,128; bra fetch;",
        "accumulate_start: bar.sync 0;",
        "setp.ne.u32 %p0,%r0,0; @%p0 bra store_start; mov.u32 %r5,0;",
        "accumulate: mad.lo.u32 %r6,%r5,4,%r3; ld.shared.u32 %r8,[%r6];",
        f"setp.lt.u32 %p1,%r8,{width}; @!%p1 bra next;",
        "mad.lo.u32 %r6,%r5,4,%r4; ld.shared.f32 %f0,[%r6];",
        "mad.lo.u32 %r6,%r8,4,%r2; ld.shared.f32 %f1,[%r6];",
        "add.rn.f32 %f1,%f1,%f0; st.shared.f32 [%r6],%f1;",
        f"next: add.u32 %r5,%r5,1; setp.lt.u32 %p0,%r5,{picks}; @%p0 bra accumulate;",
        "store_start: bar.sync 0; mov.u32 %r5,%r0;",
        f"store: setp.ge.u32 %p0,%r5,{width}; @%p0 bra done;",
        "mad.lo.u32 %r6,%r5,4,%r2; ld.shared.f32 %f0,[%r6];",
        f"mad.lo.u32 %r7,%r1,{width},%r5;",
        "mul.wide.u32 %d3,%r7,4; add.u64 %d4,%d2,%d3; st.global.f32 [%d4],%f0;",
        "add.u32 %r5,%r5,128; bra store; done: ret;",
        "}",
    ]
    return KernelSpec(name, "gather_backward", (first, first), source, attrs,
                      (math.prod(source[:-1]), 1, 1), 128, "\n".join(lines) + "\n")


def _gather_backward_wide_rows(name, picked, source, attrs, compact_indices=None):
    """Initialize one row per CTA, then write each selected value once."""
    width, picks = source[-1], picked[-1]
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 output) {{",
        ".reg .b32 %r<12>; .reg .b64 %d<8>; .reg .f32 %f<3>; .reg .pred %p<4>;",
        f".shared .align 4 .b8 ordered_index[{picks * 4}];",
        f".shared .align 4 .b8 ordered_seed[{picks * 4}];",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
        f"mul.lo.u32 %r2,%r1,{width}; mul.wide.u32 %d3,%r2,4; add.u64 %d2,%d2,%d3;",
        "mov.u32 %r3,ordered_index; mov.u32 %r4,ordered_seed;",
        f"setp.ge.u32 %p0,%r0,{picks}; @%p0 bra zero_start;",
        f"mad.lo.u32 %r5,%r1,{picks},%r0;",
        f"mul.wide.u32 %d3,{'%r0' if compact_indices else '%r5'},8; add.u64 %d3,%d1,%d3; ld.global.u64 %d4,[%d3];",
        "mul.wide.u32 %d3,%r5,4; add.u64 %d3,%d0,%d3; ld.global.f32 %f0,[%d3];",
    ]
    if attrs.get("wrap_negative"):
        wrap_negative_index(lines, width, value="%d4", predicate="%p2")
    lines += [
        f"setp.lt.u64 %p1,%d4,{width}; cvt.u32.u64 %r6,%d4; selp.u32 %r6,%r6,{width},%p1;",
        "mad.lo.u32 %r5,%r0,4,%r3; st.shared.u32 [%r5],%r6;",
        "mad.lo.u32 %r5,%r0,4,%r4; st.shared.f32 [%r5],%f0;",
        "zero_start: mov.u32 %r7,%r0; mov.u32 %r8,0;",
    ]
    if width % 4 == 0:
        lines += [
            f"zero: setp.ge.u32 %p2,%r7,{width // 4}; @%p2 bra ready;",
            "mul.wide.u32 %d3,%r7,16; add.u64 %d3,%d2,%d3;",
            "st.global.v4.u32 [%d3],{%r8,%r8,%r8,%r8};",
        ]
    else:
        lines += [
            f"zero: setp.ge.u32 %p2,%r7,{width}; @%p2 bra ready;",
            "mul.wide.u32 %d3,%r7,4; add.u64 %d3,%d2,%d3; st.global.u32 [%d3],%r8;",
        ]
    lines += [
        "add.u32 %r7,%r7,128; bra zero;",
        "ready: bar.sync 0; @%p0 bra done; @!%p1 bra done;",
        "mov.u32 %r7,0; mov.f32 %f1,0f00000000;",
        # After the initialization barrier, a destination is owned by its
        # first occurrence. Every owner sums matching seeds in picked order.
        "sum: mad.lo.u32 %r5,%r7,4,%r3; ld.shared.u32 %r9,[%r5];",
        "setp.ge.u32 %p3,%r7,%r0; setp.eq.u32 %p2,%r6,%r9;",
        "@%p3 bra add_seed; @%p2 bra done; add_seed:",
        "mad.lo.u32 %r5,%r7,4,%r4; @%p2 ld.shared.f32 %f2,[%r5];",
        "@%p2 add.rn.f32 %f1,%f1,%f2;",
        f"add.u32 %r7,%r7,1; setp.lt.u32 %p2,%r7,{picks}; @%p2 bra sum;",
        "mul.wide.u32 %d3,%r6,4; add.u64 %d3,%d2,%d3; st.global.f32 [%d3],%f1;",
        "done: ret;", "}",
    ]
    op = "index_select_backward" if compact_indices else "gather_backward"
    return KernelSpec(name, op, (picked, compact_indices or picked), source, attrs,
                      (math.prod(source[:-1]), 1, 1), 128, "\n".join(lines) + "\n")


def _accumulate_column_groups(picks, pitch, width):
    """Issue independent shared reads ahead of the ordered destination updates."""
    def group(count, label):
        lines = [f"mad.lo.u32 %r12,%r10,{pitch},%r8;", f"mad.lo.u32 %r13,%r10,{pitch},%r9;"]
        for i in range(count):
            lines += [f"ld.shared.u32 %r{16+i},[%r12+{i*pitch}];",
                      f"ld.shared.f32 %f{3+i},[%r13+{i*pitch}];"]
        for i in range(count):
            lines += [f"setp.lt.u32 %p2,%r{16+i},{width}; @!%p2 bra {label}_{i};",
                      f"mad.lo.u32 %r12,%r{16+i},{pitch},%r7; ld.shared.f32 %f1,[%r12];",
                      f"add.rn.f32 %f1,%f1,%f{3+i}; st.shared.f32 [%r12],%f1;",
                      f"{label}_{i}:"]
        return lines

    lines = ["mov.u32 %r10,0;"]
    main = picks // 4 * 4
    if main:
        lines += ["accumulate_unroll:", *group(4, "main_done"),
                  f"add.u32 %r10,%r10,4; setp.lt.u32 %p1,%r10,{main}; @%p1 bra accumulate_unroll;"]
    if picks != main:
        lines += group(picks - main, "tail_done")
    return lines


def _gather_backward_columns(name, indices, source, attrs):
    """A CTA owns adjacent suffix coordinates of one outer slice."""
    axis, tile = attrs["dim"], attrs["shared_columns"]
    width, picks = source[axis], indices[axis]
    inner = math.prod(source[axis + 1:])
    groups = (inner + tile - 1) // tile
    rows_per_pass = 128 // tile
    pitch = tile * 4
    unroll = attrs.get("column_unroll")
    accum = _accumulate_column_groups(picks, pitch, width) if unroll else [
        "mov.u32 %r10,0;",
        f"accumulate: mad.lo.u32 %r12,%r10,{pitch},%r8; ld.shared.u32 %r15,[%r12];",
        f"setp.lt.u32 %p2,%r15,{width}; @!%p2 bra next;",
        f"mad.lo.u32 %r12,%r10,{pitch},%r9; ld.shared.f32 %f0,[%r12];",
        f"mad.lo.u32 %r12,%r15,{pitch},%r7; ld.shared.f32 %f1,[%r12];",
        "add.rn.f32 %f1,%f1,%f0; st.shared.f32 [%r12],%f1;",
        f"next: add.u32 %r10,%r10,1; setp.lt.u32 %p1,%r10,{picks}; @%p1 bra accumulate;",
    ]
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 output) {{",
        f".reg .b32 %r<24>; .reg .b64 %d<12>; .reg .f32 %f<{8 if unroll else 3}>; .reg .pred %p<5>;",
        f".shared .align 4 .b8 destinations[{width * pitch}];",
        f".shared .align 4 .b8 ordered_indices[{picks * pitch}];",
        f".shared .align 4 .b8 ordered_seeds[{picks * pitch}];",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
        f"div.u32 %r2,%r1,{groups}; rem.u32 %r3,%r1,{groups};",
        f"rem.u32 %r4,%r0,{tile}; div.u32 %r5,%r0,{tile};",
        f"mad.lo.u32 %r6,%r3,{tile},%r4; setp.lt.u32 %p0,%r6,{inner};",
        "mov.u32 %r7,destinations; mov.u32 %r8,ordered_indices; mov.u32 %r9,ordered_seeds;",
        "mad.lo.u32 %r7,%r4,4,%r7; mad.lo.u32 %r8,%r4,4,%r8; mad.lo.u32 %r9,%r4,4,%r9;",
        "mov.u32 %r10,%r5; mov.u32 %r11,0;",
        f"zero: setp.ge.u32 %p1,%r10,{width}; @%p1 bra fetch_start;",
        f"mad.lo.u32 %r12,%r10,{pitch},%r7; st.shared.u32 [%r12],%r11;",
        f"add.u32 %r10,%r10,{rows_per_pass}; bra zero;",
        "fetch_start: @!%p0 bra accumulate_start; mov.u32 %r10,%r5;",
        f"mad.lo.u32 %r13,%r2,{picks * inner},%r6;",
        f"fetch: setp.ge.u32 %p1,%r10,{picks}; @%p1 bra accumulate_start;",
        f"mad.lo.u32 %r14,%r10,{inner},%r13;",
        "mul.wide.u32 %d3,%r14,8; add.u64 %d3,%d1,%d3; ld.global.u64 %d4,[%d3];",
        "mul.wide.u32 %d3,%r14,4; add.u64 %d3,%d0,%d3; ld.global.f32 %f0,[%d3];",
        f"setp.lt.u64 %p2,%d4,{width}; cvt.u32.u64 %r15,%d4; selp.u32 %r15,%r15,{width},%p2;",
        f"mad.lo.u32 %r12,%r10,{pitch},%r8; st.shared.u32 [%r12],%r15;",
        f"mad.lo.u32 %r12,%r10,{pitch},%r9; st.shared.f32 [%r12],%f0;",
        f"add.u32 %r10,%r10,{rows_per_pass}; bra fetch;",
        # Only one lane accumulates each fiber, visiting picks in their input order.
        "accumulate_start: bar.sync 0;",
        f"setp.lt.u32 %p1,%r0,{tile}; and.pred %p1,%p0,%p1; @!%p1 bra store_start;",
        *accum,
        "store_start: bar.sync 0; @!%p0 bra done; mov.u32 %r10,%r5;",
        f"mad.lo.u32 %r13,%r2,{width * inner},%r6;",
        f"store: setp.ge.u32 %p1,%r10,{width}; @%p1 bra done;",
        f"mad.lo.u32 %r12,%r10,{pitch},%r7; ld.shared.f32 %f0,[%r12];",
        f"mad.lo.u32 %r14,%r10,{inner},%r13;",
        "mul.wide.u32 %d3,%r14,4; add.u64 %d3,%d2,%d3; st.global.f32 [%d3],%f0;",
        f"add.u32 %r10,%r10,{rows_per_pass}; bra store; done: ret;",
        "}",
    ]
    return KernelSpec(name, "gather_backward", (indices, indices), source, attrs,
                      (math.prod(source[:axis]) * groups, 1, 1), 128, "\n".join(lines) + "\n")


def _emit_sorted_index_sum(inputs, output, attrs):
    if len(inputs) != 2 or attrs != {"dim": 0}:
        raise ValueError("sorted accumulation requires values and one index vector on axis zero")
    messages = shape_of(inputs[0])
    indices = shape_of(inputs[1], dtypes=("i64",))
    out = shape_of(output)
    if len(out) != 2 or len(indices) != 1 or messages != (indices[0], out[1]):
        raise ValueError("sorted accumulation expects [points, channels] and [points] to [cells, channels]")
    length, (rows, cols) = indices[0], out
    size = rows * cols
    op = "index_sum_sorted"
    name = "oa_model_" + hashlib.sha256(canonical([op, messages, indices, out])).hexdigest()[:20]
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 output,.param .u64 status) {{",
        ".reg .b32 %r<12>; .reg .b64 %d<8>; .reg .pred %p<3>; .reg .f32 %f<3>;",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
        # Validate every sorted key, including keys beyond the final output row.
        f"setp.ge.u32 %p0,%r2,{length}; @%p0 bra sum_begin;",
        "mul.wide.u32 %d4,%r2,8; add.u64 %d4,%d1,%d4; ld.global.u64 %d5,[%d4];",
        f"setp.ge.u64 %p0,%d5,{rows}; @%p0 bra invalid;",
        "setp.eq.u32 %p0,%r2,0; @%p0 bra sum_begin;",
        "sub.u64 %d4,%d4,8; ld.global.u64 %d6,[%d4]; setp.le.u64 %p0,%d6,%d5; @%p0 bra sum_begin;",
        "invalid: ld.param.u64 %d3,[status]; atom.global.cas.b32 %r9,[%d3],0,1;",
        f"sum_begin: setp.ge.u32 %p0,%r2,{size}; @%p0 bra done;",
        f"div.u32 %r3,%r2,{cols}; rem.u32 %r4,%r2,{cols}; cvt.u64.u32 %d7,%r3;",
        f"mov.u32 %r5,0; mov.u32 %r6,{length};",
        "search: add.u32 %r7,%r5,%r6; shr.u32 %r7,%r7,1;",
        "mul.wide.u32 %d4,%r7,8; add.u64 %d4,%d1,%d4; ld.global.s64 %d5,[%d4];",
        "setp.lt.s64 %p0,%d5,%d7; add.u32 %r8,%r7,1;",
        "selp.u32 %r5,%r8,%r5,%p0; selp.u32 %r6,%r6,%r7,%p0;",
        "setp.lt.u32 %p0,%r5,%r6; @%p0 bra search;",
        "mov.f32 %f0,0f00000000;",
        f"accumulate: setp.ge.u32 %p0,%r5,{length}; @%p0 bra store;",
        "mul.wide.u32 %d4,%r5,8; add.u64 %d4,%d1,%d4; ld.global.u64 %d5,[%d4];",
        "setp.ne.u64 %p0,%d5,%d7; @%p0 bra store;",
        f"mad.lo.u32 %r8,%r5,{cols},%r4; mul.wide.u32 %d4,%r8,4;",
        "add.u64 %d4,%d0,%d4; ld.global.f32 %f1,[%d4]; add.rn.f32 %f0,%f0,%f1;",
        "add.u32 %r5,%r5,1; bra accumulate;",
        "store: mul.wide.u32 %d4,%r2,4; add.u64 %d4,%d2,%d4; st.global.f32 [%d4],%f0;",
        "done: ret;", "}",
    ]
    return KernelSpec(name, op, (messages, indices), out, attrs,
                      ((max(size, length) + 127)//128, 1, 1), 128, "\n".join(lines) + "\n")


def emit_indexing_kernel(op, inputs, output, attrs=None):
    attrs = dict(attrs or {})
    if op == "index_sum_sorted":
        return _emit_sorted_index_sum(inputs, output, attrs)
    if op == "index_select_mask":
        return _emit_index_select_mask(inputs, output, attrs)
    if op == "shortlist_grad":
        return _emit_shortlist_grad(inputs, output, attrs)
    scatter = op == "scatter_add"
    select = op in ("index_select", "index_select_backward", "index_sum")
    wrap = attrs.pop("wrap_negative", False) if select else False
    if op == "index_sum" and (wrap is not False or set(attrs) != {"dim"}):
        raise ValueError("indexed accumulation requires one axis and nonnegative indices")
    mapped = op == "index_select_backward" and len(inputs) == 3
    shared = attrs.pop("shared_fiber", None)
    wide = attrs.pop("wide_fiber", None)
    columns = attrs.pop("shared_columns", None)
    unroll = attrs.pop("column_unroll", None)
    if (len(inputs) != (3 if mapped or scatter else 2) or set(attrs) != {"dim"} or type(wrap) is not bool
            or (scatter and any(value is not None for value in (wide, shared, columns, unroll)))
            or (select and any(value is not None for value in (shared, columns, unroll))) or (wide and mapped)):
        raise ValueError(f"invalid {op} operands or attributes")
    if unroll is not None and (columns is None or type(unroll) is not int or unroll != 4):
        raise ValueError("gather column unrolling requires shared columns and a group size of four")
    backward = op in ("gather_backward", "index_select_backward", "index_sum", "scatter_add")
    dtypes = ("f32",) if backward else AUX_DTYPES
    first, indices = shape_of(inputs[0], dtypes=dtypes), shape_of(inputs[1], dtypes=("i64",))
    out = shape_of(output, dtypes=dtypes)
    dtype = output.get("dtype", "f32")
    source, values = (out, first) if backward else (first, out)
    axis = (index_select_axis if select else gather_axis)(source, indices, attrs["dim"])
    expected = (*source[:axis], *indices, *source[axis + 1:]) if select else indices
    if values != expected or inputs[0].get("dtype", "f32") != dtype:
        raise ValueError(f"invalid {op} shapes or data types")
    # All ABI-relevant values, including integer/Boolean storage, are hashed.
    attrs = {"dim": axis, "dtype": dtype}
    shapes = (first, indices)
    if scatter:
        if shape_of(inputs[2]) != out:
            raise ValueError("scatter_add base and output must have the same FP32 shape")
        shapes = (*shapes, out)
    if select:
        attrs["wrap_negative"] = wrap
    if mapped:
        mask_shape = shape_of(inputs[2], dtypes=("i64",))
        if mask_shape != index_select_mask_shape(source, indices, axis):
            raise ValueError("index_select gradient mask shape disagrees with the source and index")
        shapes = (*shapes, mask_shape)
    if shared is not None:
        if (shared is not True or not backward or axis != len(source) - 1 or source[:-1] != indices[:-1]
                or source[-1] + 2 * indices[-1] > 8192):
            raise ValueError("gather shared fibers need a final-axis gather with matching outer shapes and at most 32 KiB")
        attrs["shared_fiber"] = True
    if wide is not None:
        if (wide is not True or shared is not None or columns is not None or not backward
                or axis != len(source) - 1 or source[:-1] != values[:-1] or values[-1] > 32):
            raise ValueError("gather wide fibers need matching outer dimensions and at most 32 final-axis picks")
        attrs["wide_fiber"] = True
    if columns is not None:
        if (shared is not None or not backward or type(columns) is not int or columns not in COLUMN_TILES
                or axis == len(source) - 1
                or source[:axis] != indices[:axis] or source[axis + 1:] != indices[axis + 1:]
                or columns * (source[axis] + 2 * indices[axis]) > 8192):
            raise ValueError("gather shared columns need matching non-gather dimensions and at most 32 KiB")
        attrs["shared_columns"] = columns
        if unroll is not None:
            attrs["column_unroll"] = unroll
    name = "oa_model_" + hashlib.sha256(canonical([op, *shapes, out, attrs])).hexdigest()[:20]
    if shared:
        return _gather_backward_rows(name, first, out, attrs)
    if wide:
        return _gather_backward_wide_rows(name, first, out, attrs, indices if select else None)
    if columns is not None:
        return _gather_backward_columns(name, first, out, attrs)
    params = ".param .u64 a0,.param .u64 a1"
    if mapped or scatter:
        params += ",.param .u64 a2"
    params += ",.param .u64 output"
    if not backward or op in ("index_sum", "scatter_add"):
        params += ",.param .u64 status"
    count = math.prod(out)
    lines = [f".visible .entry {name}({params}) {{",
             ".reg .b32 %r<64>; .reg .b64 %d<16>; .reg .f32 %f<2>; .reg .pred %p<8>;",
             "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
             f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
             "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[output];"]
    size, kind, value = _STORAGE[dtype]
    stride = math.prod(source[axis + 1:])
    picks = values[axis]
    if mapped:
        _mapped_select_gradient(lines, source, values, axis, mask_shape[1])
    elif backward:
        # One thread owns each destination. Reduce that fiber in index order,
        # including duplicates, without floating-point atomics or a zero pass.
        seed_stride = math.prod(values[axis + 1:])
        if scatter:
            lines += ["ld.param.u64 %d3,[a2]; mul.wide.u32 %d4,%r2,4; add.u64 %d3,%d3,%d4;",
                      "ld.global.f32 %f0,[%d3];"]
        else:
            lines.append("mov.f32 %f0,0f00000000;")
        _fiber_address(lines, source, values, axis, check=True)
        lines += [f"div.u32 %r5,%r2,{stride}; rem.u32 %r5,%r5,{source[axis]};", "cvt.u64.u32 %d5,%r5;"]
        if select:
            lines.append("mov.u64 %d3,%d1;")
        else:
            lines.append("mul.wide.u32 %d3,%r3,8; add.u64 %d3,%d1,%d3;")
        lines += ["mul.wide.u32 %d4,%r3,4; add.u64 %d4,%d0,%d4;", "mov.u32 %r6,0;",
                  "index_loop: ld.global.u64 %d12,[%d3];"]
        if wrap:
            wrap_negative_index(lines, source[axis])
        if op in ("index_sum", "scatter_add"):
            checked_index(lines, "%d12", source[axis])
            lines.append("@!%p7 mov.f32 %f0,0f7fc00000;")
        lines += ["setp.eq.u64 %p2,%d12,%d5;",
                  "@%p2 ld.global.f32 %f1,[%d4]; @%p2 add.rn.f32 %f0,%f0,%f1;",
                  f"add.u64 %d3,%d3,{8 if select else seed_stride * 8}; add.u64 %d4,%d4,{seed_stride * 4};",
                  f"add.u32 %r6,%r6,1; setp.lt.u32 %p3,%r6,{picks}; @%p3 bra index_loop;"]
    else:
        _fiber_address(lines, values, source, axis)
        index = "%r2"
        if select:
            lines.append(f"div.u32 %r6,%r2,{stride}; rem.u32 %r6,%r6,{picks};")
            index = "%r6"
        lines.append(f"mul.wide.u32 %d3,{index},8; add.u64 %d3,%d1,%d3; ld.global.u64 %d12,[%d3];")
        if wrap:
            wrap_negative_index(lines, source[axis])
        checked_index(lines, "%d12", source[axis])
        lines += ["cvt.u32.u64 %r5,%d12;", f"mad.lo.u32 %r3,%r5,{stride},%r3;",
                  f"mul.wide.u32 %d4,%r3,{size}; add.u64 %d4,%d0,%d4;",
                  f"@%p7 ld.global.{kind} {value},[%d4];"]
        move = {"f32": "f32", "i64": "u64", "bool": "u32"}[dtype]
        lines.append(f"@!%p7 mov.{move} {value},{'0f7fc00000' if dtype == 'f32' else 0};")
    lines += ["write:", f"mul.wide.u32 %d3,%r2,{size}; add.u64 %d3,%d2,%d3;",
              f"st.global.{kind} [%d3],{value};", "done: ret;", "}"]
    return KernelSpec(name, op, shapes, out, attrs, ((count + 127) // 128, 1, 1), 128,
                      "\n".join(lines) + "\n")
