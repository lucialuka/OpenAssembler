"""Exact-shape contiguous concatenation and slice derivatives for cache buckets."""
from __future__ import annotations

import hashlib
import math

CONCAT_OPS = frozenset({"concat", "slice_axis"})


def emit_concat_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of

    shapes = tuple(shape_of(x, dtypes=("f32", "i64", "bool")) for x in inputs)
    out = shape_of(output, dtypes=("f32", "i64", "bool"))
    attrs = dict(attrs or {})
    dtype = output.get("dtype", "f32")
    rank, axis = len(out), attrs.get("axis")
    if (op not in CONCAT_OPS or not 1 <= rank <= 5 or type(axis) is not int or not 0 <= axis < rank
            or any(len(x) != rank for x in shapes)
            or any(x.get("dtype", "f32") != dtype for x in inputs)):
        raise ValueError("concat/slice requires rank-one through rank-five tensors of matching dtype and a valid axis")
    if op == "concat":
        if len(shapes) < 2 or set(attrs) != {"axis"}:
            raise ValueError("concat needs at least two tensors and an axis")
        expected = list(shapes[0]); expected[axis] = sum(s[axis] for s in shapes)
        if tuple(expected) != out or any(any(s[i] != out[i] for i in range(rank) if i != axis) for s in shapes):
            raise ValueError("concatenation shapes disagree")
    else:
        start = attrs.get("start")
        if (len(shapes) != 1 or set(attrs) != {"axis", "start"} or type(start) is not int
                or start < 0 or start + out[axis] > shapes[0][axis]
                or any(shapes[0][i] != out[i] for i in range(rank) if i != axis)):
            raise ValueError("slice axis bounds/shapes disagree")
    outer, inner = math.prod(out[:axis]), math.prod(out[axis+1:])
    width = out[axis] * inner
    signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
    if dtype != "f32":
        signature["dtype"] = dtype
    name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    itemsize = {"f32": 4, "i64": 8, "bool": 1}[dtype]
    ld_op = {"f32": "ld.global.f32", "i64": "ld.global.s64", "bool": "ld.global.u8"}[dtype]
    st_op = {"f32": "st.global.f32", "i64": "st.global.s64", "bool": "st.global.u8"}[dtype]
    val_reg = {"f32": "%f", "i64": "%d_val", "bool": "%r_val"}[dtype]
    params = [f".param .u64 a{i}" for i in range(len(shapes))] + [".param .u64 output"]
    lines = [f".visible .entry {name}({','.join(params)}) {{",
             f".reg .b32 %r<14>; .reg .b64 %d<{len(shapes)+6}>; .reg .f32 %f; .reg .pred %p<2>;"]
    for i in range(len(shapes)):
        lines.append(f"ld.param.u64 %d{i},[a{i}];")
    output_reg = len(shapes)
    offset_reg, address_reg = output_reg+1, output_reg+2
    val_dreg = f"%d{output_reg+3}" if dtype == "i64" else val_reg
    val_rreg = "%r11" if dtype == "bool" else val_dreg
    lines += [f"ld.param.u64 %d{output_reg},[output];",
              "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
              f"mad.lo.u32 %r6,%r1,128,%r0; setp.ge.u32 %p0,%r6,{outer * width}; @%p0 bra done;",
              # Flat grid: outer group %r2 and offset %r3 within its row.
              f"div.u32 %r2,%r6,{width}; rem.u32 %r3,%r6,{width};"]
    off_expr = (lambda r: f"cvt.u64.u32 %d{offset_reg},{r};" if itemsize == 1
                else f"mul.wide.u32 %d{offset_reg},{r},{itemsize};")
    if op == "concat":
        begin = 0
        for i, shape in enumerate(shapes):
            span = shape[axis] * inner
            if i < len(shapes)-1:
                lines += [f"setp.lt.u32 %p1,%r3,{begin+span}; @!%p1 bra next_{i};"]
            lines += [f"sub.u32 %r4,%r3,{begin}; mad.lo.u32 %r5,%r2,{span},%r4;",
                      f"{off_expr('%r5')} add.u64 %d{address_reg},%d{i},%d{offset_reg};",
                      f"{ld_op} {val_rreg},[%d{address_reg}]; bra store;", f"next_{i}:"]
            begin += span
    else:
        lines += [f"add.u32 %r4,%r3,{attrs['start']*inner};",
                  f"mad.lo.u32 %r5,%r2,{shapes[0][axis]*inner},%r4;",
                  f"{off_expr('%r5')} add.u64 %d{address_reg},%d0,%d{offset_reg};",
                  f"{ld_op} {val_rreg},[%d{address_reg}];"]
    lines += ["store:", f"mad.lo.u32 %r6,%r2,{width},%r3;",
              f"{off_expr('%r6')} add.u64 %d{address_reg},%d{output_reg},%d{offset_reg};",
              f"{st_op} [%d{address_reg}],{val_rreg};", "done:", "ret;", "}", ""]
    return KernelSpec(name, op, shapes, out, attrs, ((outer*width+127)//128, 1, 1), 128, "\n".join(lines))
