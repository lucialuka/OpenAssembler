"""Ordered prefix products on a fixed axis and their reverse recurrence."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, canonical, shape_of


def emit_cumprod(op, inputs, output, attrs):
    shape = shape_of(output)
    shapes = tuple(shape_of(spec) for spec in inputs)
    backward = op == "cumprod_backward"
    attrs = dict(attrs or {})
    dim = attrs.get("dim")
    if (len(shapes) != (3 if backward else 1) or any(dims != shape for dims in shapes)
            or set(attrs) != {"dim"} or type(dim) is not int or not -len(shape) <= dim < len(shape)):
        raise ValueError(f"{op} requires equal FP32 shapes and a fixed scan axis")
    dim %= len(shape)
    attrs["dim"] = dim
    width = shape[dim]
    stride = math.prod(shape[dim + 1:])
    fibers = math.prod(shape) // width
    name = "oa_model_" + hashlib.sha256(canonical([op, shapes, shape, attrs])).hexdigest()[:20]
    params = [*(f".param .u64 a{i}" for i in range(len(inputs))), ".param .u64 output"]
    lines = [
        f".visible .entry {name}({','.join(params)}) {{",
        ".reg .b32 %r<8>; .reg .b64 %d<8>; .reg .f32 %f<5>; .reg .pred %p<3>;",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
        f"setp.ge.u32 %p0,%r2,{fibers}; @%p0 bra done;",
        f"div.u32 %r3,%r2,{stride}; rem.u32 %r4,%r2,{stride};",
        f"mad.lo.u32 %r5,%r3,{width * stride},%r4;",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d3,[output];",
    ]
    if backward:
        # If y[t] = y[t-1]*x[t], the reverse recurrence sends
        # x[t]*adjoint to y[t-1]. It continues through zero factors.
        lines += [
            "ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[a2]; mov.f32 %f0,0f00000000;",
            f"add.u32 %r5,%r5,{(width - 1) * stride}; mov.u32 %r6,{width - 1};",
            "loop: mul.wide.u32 %d4,%r5,4; add.u64 %d5,%d0,%d4; ld.global.f32 %f1,[%d5];",
            "add.rn.f32 %f0,%f0,%f1; mov.f32 %f2,0f3f800000;",
            f"add.u64 %d5,%d2,%d4; sub.u64 %d5,%d5,{4 * stride}; setp.ne.u32 %p1,%r6,0;",
            "@%p1 ld.global.f32 %f2,[%d5]; mul.rn.f32 %f3,%f0,%f2;",
            "add.u64 %d5,%d3,%d4; st.global.f32 [%d5],%f3; @!%p1 bra done;",
            "add.u64 %d5,%d1,%d4; ld.global.f32 %f1,[%d5]; mul.rn.f32 %f0,%f0,%f1;",
            f"sub.u32 %r5,%r5,{stride}; sub.u32 %r6,%r6,1; bra loop;",
        ]
    else:
        lines += [
            "mov.f32 %f0,0f3f800000; mov.u32 %r6,0;",
            "loop: mul.wide.u32 %d4,%r5,4; add.u64 %d5,%d0,%d4; ld.global.f32 %f1,[%d5];",
            "mul.rn.f32 %f0,%f0,%f1; add.u64 %d5,%d3,%d4; st.global.f32 [%d5],%f0;",
            f"add.u32 %r5,%r5,{stride}; add.u32 %r6,%r6,1; setp.lt.u32 %p1,%r6,{width}; @%p1 bra loop;",
        ]
    lines += ["done: ret;", "}"]
    return KernelSpec(name, op, shapes, shape, attrs, ((fibers + 127) // 128, 1, 1), 128, "\n".join(lines) + "\n")
