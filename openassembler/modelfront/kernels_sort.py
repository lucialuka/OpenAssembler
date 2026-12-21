"""Stable index ordering with one reusable kernel for bitonic passes."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, canonical, shape_of


def sort_geometry(shape, dim):
    if type(dim) is not int or not -len(shape) <= dim < len(shape):
        raise ValueError("argsort needs a fixed axis in a positive-rank tensor")
    dim %= len(shape)
    width = shape[dim]
    padded = 1 << (width - 1).bit_length()
    rows = math.prod(shape) // width
    if rows * padded > 2**28:
        raise ValueError("argsort's padded index buffers exceed the tensor storage limit")
    return dim, width, padded, rows, math.prod(shape[dim + 1:])


def emit_argsort_pass(inputs, output, attrs):
    attrs = dict(attrs or {})
    if len(inputs) != 3 or set(attrs) != {"dim", "descending"} or type(attrs.get("descending")) is not bool:
        raise ValueError("invalid argsort pass contract")
    keys = shape_of(inputs[0], dtypes=("f32", "i64"))
    indices = shape_of(inputs[1], dtypes=("i64",))
    stage = shape_of(inputs[2], dtypes=("i64",))
    out = shape_of(output, dtypes=("i64",))
    dim, width, padded, rows, inner = sort_geometry(keys, attrs["dim"])
    if indices != (rows, padded) or out != indices or stage != (2,) or padded < 2:
        raise ValueError("argsort pass indices or stage shape disagree with its input axis")
    attrs["dim"] = dim
    integer = inputs[0].get("dtype", "f32") == "i64"
    signature = ["argsort_pass", keys, out, attrs]
    if integer:
        signature.append("i64")
    name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    compare = "gt" if attrs["descending"] else "lt"
    if integer:
        data_type, size = "s64", 8
        first, second = "%d14", "%d15"
        padding_key = "0x8000000000000000" if attrs["descending"] else "0x7fffffffffffffff"
    else:
        data_type, size = "f32", 4
        first, second = "%f0", "%f1"
        padding_key = "0fff800000" if attrs["descending"] else "0f7f800000"
    count = rows * padded
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 a2,.param .u64 output,.param .u64 status) {{",
        ".reg .b32 %r<16>; .reg .b64 %d<16>; .reg .f32 %f<3>; .reg .pred %p<12>;",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
        f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2]; ld.param.u64 %d3,[output];",
        "mul.wide.u32 %d4,%r2,8; add.u64 %d4,%d3,%d4;",
        "ld.global.u64 %d5,[%d2]; ld.global.u64 %d6,[%d2+8];",
        f"setp.gt.u64 %p0,%d5,{padded}; setp.ge.u64 %p1,%d6,%d5; setp.eq.u64 %p2,%d6,0;",
        "or.pred %p0,%p0,%p1; or.pred %p0,%p0,%p2; @%p0 bra invalid;",
        "cvt.u32.u64 %r3,%d5; cvt.u32.u64 %r4,%d6;",
        f"div.u32 %r5,%r2,{padded}; rem.u32 %r6,%r2,{padded}; xor.b32 %r7,%r6,%r4;",
        f"mad.lo.u32 %r7,%r5,{padded},%r7;",
        "mul.wide.u32 %d7,%r2,8; add.u64 %d7,%d1,%d7; ld.global.u64 %d8,[%d7];",
        "mul.wide.u32 %d7,%r7,8; add.u64 %d7,%d1,%d7; ld.global.u64 %d9,[%d7];",
        f"setp.ge.u64 %p0,%d8,{padded}; setp.ge.u64 %p1,%d9,{padded}; or.pred %p0,%p0,%p1; @%p0 bra invalid;",
        f"div.u32 %r8,%r5,{inner}; rem.u32 %r9,%r5,{inner}; mad.lo.u32 %r10,%r8,{width * inner},%r9;",
        f"setp.lt.u64 %p0,%d8,{width}; setp.lt.u64 %p1,%d9,{width};",
        "cvt.u32.u64 %r11,%d8; cvt.u32.u64 %r12,%d9;",
        f"mad.lo.u32 %r11,%r11,{inner},%r10; mad.lo.u32 %r12,%r12,{inner},%r10;",
        f"mul.wide.u32 %d10,%r11,{size}; add.u64 %d10,%d0,%d10;",
        f"mul.wide.u32 %d11,%r12,{size}; add.u64 %d11,%d0,%d11;",
        f"mov.{data_type} {first},{padding_key}; mov.{data_type} {second},{padding_key};",
        f"@%p0 ld.global.{data_type} {first},[%d10]; @%p1 ld.global.{data_type} {second},[%d11];",
        f"setp.{compare}.{data_type} %p3,{first},{second}; setp.eq.{data_type} %p4,{first},{second};",
        "setp.lt.u64 %p5,%d8,%d9;",
        "and.pred %p4,%p4,%p5; or.pred %p3,%p3,%p4;",
        "and.b32 %r13,%r6,%r3; and.b32 %r14,%r6,%r4;",
        "setp.ne.u32 %p6,%r13,0; setp.ne.u32 %p7,%r14,0; xor.pred %p8,%p6,%p7;",
        "xor.pred %p9,%p3,%p8; selp.b64 %d12,%d8,%d9,%p9; st.global.u64 [%d4],%d12; bra done;",
        "invalid: ld.param.u64 %d13,[status]; mov.u32 %r15,1; st.global.u32 [%d13],%r15;",
        "mov.u64 %d12,0; st.global.u64 [%d4],%d12;",
        "done: ret;", "}",
    ]
    return KernelSpec(name, "argsort_pass", (keys, indices, stage), out, attrs,
                      ((count + 127) // 128, 1, 1), 128, "\n".join(lines) + "\n")


def emit_argsort_layout(inputs, output, attrs):
    attrs = dict(attrs or {})
    if len(inputs) != 1 or set(attrs) != {"dim"}:
        raise ValueError("invalid argsort output layout contract")
    out = shape_of(output, dtypes=("i64",))
    indices = shape_of(inputs[0], dtypes=("i64",))
    dim, width, padded, rows, inner = sort_geometry(out, attrs["dim"])
    if indices != (rows, padded):
        raise ValueError("argsort layout needs padded indices for each input fiber")
    attrs["dim"] = dim
    name = "oa_model_" + hashlib.sha256(canonical(["argsort_layout", indices, out, attrs])).hexdigest()[:20]
    count = math.prod(out)
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 output) {{",
        ".reg .b32 %r<12>; .reg .b64 %d<7>; .reg .pred %p<2>;",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
        f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
        f"div.u32 %r3,%r2,{width * inner}; rem.u32 %r4,%r2,{inner}; mad.lo.u32 %r5,%r3,{inner},%r4;",
        f"div.u32 %r6,%r2,{inner}; rem.u32 %r7,%r6,{width}; mad.lo.u32 %r8,%r5,{padded},%r7;",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
        "mul.wide.u32 %d2,%r8,8; add.u64 %d2,%d0,%d2; ld.global.u64 %d3,[%d2];",
        "mul.wide.u32 %d4,%r2,8; add.u64 %d4,%d1,%d4; st.global.u64 [%d4],%d3;",
        "done: ret;", "}",
    ]
    return KernelSpec(name, "argsort_layout", (indices,), out, attrs,
                      ((count + 127) // 128, 1, 1), 128, "\n".join(lines) + "\n")
