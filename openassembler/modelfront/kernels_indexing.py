"""Checked gather and a deterministic dense derivative."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, canonical, shape_of
from .kernels_semantics import AUX_DTYPES, checked_index


INDEXING_OPS = frozenset({"gather", "gather_backward"})
_STORAGE = {"f32": (4, "f32", "%f0"), "i64": (8, "u64", "%d5"), "bool": (1, "u8", "%r9")}


def gather_axis(source, indices, dim):
    if (not source or type(dim) is not int or not -len(source) <= dim < len(source)
            or len(source) != len(indices)):
        raise ValueError("gather needs equal positive ranks and a dimension within the input rank")
    axis = dim % len(source)
    if any(i != axis and size > source[i] for i, size in enumerate(indices)):
        raise ValueError("gather index dimensions outside the selected axis must fit the input")
    return axis


def prefer_shared_gather(source, indices, axis):
    """Use shared fibers for sufficiently wide, independent final-axis gathers."""
    return (axis == len(source) - 1 and source[:-1] == indices[:-1]
            and math.prod(source[:-1]) >= 32
            and source[-1] * indices[-1] >= 8192
            and source[-1] + 2 * indices[-1] <= 8192)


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


def emit_indexing_kernel(op, inputs, output, attrs=None):
    attrs = dict(attrs or {})
    shared = attrs.pop("shared_fiber", None)
    if len(inputs) != 2 or set(attrs) != {"dim"}:
        raise ValueError(f"invalid {op} operands or attributes")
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
    name = "oa_model_" + hashlib.sha256(canonical([op, first, indices, out, attrs])).hexdigest()[:20]
    if shared:
        return _gather_backward_rows(name, first, out, attrs)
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
