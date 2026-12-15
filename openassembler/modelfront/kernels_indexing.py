"""Checked gather and a deterministic dense derivative."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, canonical, shape_of
from .kernels_semantics import AUX_DTYPES, checked_index


INDEXING_OPS = frozenset({"gather", "gather_backward"})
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


def _gather_backward_wide_rows(name, indices, source, attrs):
    """Initialize one row per CTA, then write each selected value once."""
    width, picks = source[-1], indices[-1]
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
        "mul.wide.u32 %d3,%r5,8; add.u64 %d3,%d1,%d3; ld.global.u64 %d4,[%d3];",
        "mul.wide.u32 %d3,%r5,4; add.u64 %d3,%d0,%d3; ld.global.f32 %f0,[%d3];",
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
    return KernelSpec(name, "gather_backward", (indices, indices), source, attrs,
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


def emit_indexing_kernel(op, inputs, output, attrs=None):
    attrs = dict(attrs or {})
    shared = attrs.pop("shared_fiber", None)
    wide = attrs.pop("wide_fiber", None)
    columns = attrs.pop("shared_columns", None)
    unroll = attrs.pop("column_unroll", None)
    if len(inputs) != 2 or set(attrs) != {"dim"}:
        raise ValueError(f"invalid {op} operands or attributes")
    if unroll is not None and (columns is None or type(unroll) is not int or unroll != 4):
        raise ValueError("gather column unrolling requires shared columns and a group size of four")
    backward = op == "gather_backward"
    dtypes = ("f32",) if backward else AUX_DTYPES
    first, indices = shape_of(inputs[0], dtypes=dtypes), shape_of(inputs[1], dtypes=("i64",))
    out = shape_of(output, dtypes=dtypes)
    dtype = output.get("dtype", "f32")
    source, values = (out, first) if backward else (first, out)
    if values != indices or inputs[0].get("dtype", "f32") != dtype:
        raise ValueError(f"invalid {op} shapes or data types")
    axis = gather_axis(source, indices, attrs["dim"])
    # All ABI-relevant values, including integer/Boolean storage, are hashed.
    attrs = {"dim": axis, "dtype": dtype}
    if shared is not None:
        if (shared is not True or not backward or axis != len(source) - 1 or source[:-1] != indices[:-1]
                or source[-1] + 2 * indices[-1] > 8192):
            raise ValueError("gather shared fibers need a final-axis gather with matching outer shapes and at most 32 KiB")
        attrs["shared_fiber"] = True
    if wide is not None:
        if (wide is not True or shared is not None or columns is not None or not backward
                or axis != len(source) - 1 or source[:-1] != indices[:-1] or indices[-1] > 32):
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
    name = "oa_model_" + hashlib.sha256(canonical([op, first, indices, out, attrs])).hexdigest()[:20]
    if shared:
        return _gather_backward_rows(name, first, out, attrs)
    if wide:
        return _gather_backward_wide_rows(name, first, out, attrs)
    if columns is not None:
        return _gather_backward_columns(name, first, out, attrs)
    params = ".param .u64 a0,.param .u64 a1,.param .u64 output"
    if not backward:
        params += ",.param .u64 status"
    count = math.prod(out)
    lines = [f".visible .entry {name}({params}) {{",
             ".reg .b32 %r<64>; .reg .b64 %d<16>; .reg .f32 %f<2>; .reg .pred %p<8>;",
             "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
             f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
             "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[output];"]
    size, kind, value = _STORAGE[dtype]
    if backward:
        # One thread owns each destination. Reduce that fiber in index order,
        # including duplicates, without floating-point atomics or a zero pass.
        source_stride = math.prod(source[axis + 1:])
        index_stride = math.prod(indices[axis + 1:])
        lines += ["mov.f32 %f0,0f00000000;"]
        _fiber_address(lines, source, indices, axis, check=True)
        lines += [f"div.u32 %r5,%r2,{source_stride}; rem.u32 %r5,%r5,{source[axis]};",
                  "cvt.u64.u32 %d5,%r5;",
                  "mul.wide.u32 %d3,%r3,8; add.u64 %d3,%d1,%d3;",
                  "mul.wide.u32 %d4,%r3,4; add.u64 %d4,%d0,%d4;",
                  "mov.u32 %r6,0;",
                  "index_loop: ld.global.u64 %d12,[%d3]; setp.eq.u64 %p2,%d12,%d5;",
                  "@%p2 ld.global.f32 %f1,[%d4]; @%p2 add.rn.f32 %f0,%f0,%f1;",
                  f"add.u64 %d3,%d3,{index_stride * 8}; add.u64 %d4,%d4,{index_stride * 4};",
                  f"add.u32 %r6,%r6,1; setp.lt.u32 %p3,%r6,{indices[axis]}; @%p3 bra index_loop;"]
    else:
        _fiber_address(lines, indices, source, axis)
        lines += ["mul.wide.u32 %d3,%r2,8; add.u64 %d3,%d1,%d3; ld.global.u64 %d12,[%d3];"]
        checked_index(lines, "%d12", source[axis])
        stride = math.prod(source[axis + 1:])
        lines += ["cvt.u32.u64 %r5,%d12;", f"mad.lo.u32 %r3,%r5,{stride},%r3;",
                  f"mul.wide.u32 %d4,%r3,{size}; add.u64 %d4,%d0,%d4;",
                  f"@%p7 ld.global.{kind} {value},[%d4];"]
        move = {"f32": "f32", "i64": "u64", "bool": "u32"}[dtype]
        lines.append(f"@!%p7 mov.{move} {value},{'0f7fc00000' if dtype == 'f32' else 0};")
    lines += ["write:", f"mul.wide.u32 %d3,%r2,{size}; add.u64 %d3,%d2,%d3;",
              f"st.global.{kind} [%d3],{value};", "done: ret;", "}"]
    return KernelSpec(name, op, (first, indices), out, attrs, ((count + 127) // 128, 1, 1), 128,
                      "\n".join(lines) + "\n")
