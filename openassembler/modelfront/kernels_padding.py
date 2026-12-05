"""Padding, triangular masking, repeat, dtype cast, and stateless Philox dropout kernels."""
from __future__ import annotations

import hashlib
import math

PADDING_OPS = frozenset({
    "pad",
    "pad_backward",
    "tril",
    "triu",
    "repeat",
    "repeat_backward",
    "cast",
})

_DTYPES = ("f32", "i64", "bool")
_ITEMSIZE = {"f32": 4, "i64": 8, "bool": 1}


def _load_elem(lines, ptr_reg, idx_reg, dtype, f_dest="%f0", d_dest="%d6", r_dest="%r10", tmp_off="%d8", tmp_addr="%d9"):
    size = _ITEMSIZE[dtype]
    if size == 1:
        lines.append(f"cvt.u64.u32 {tmp_off},{idx_reg};")
    else:
        lines.append(f"mul.wide.u32 {tmp_off},{idx_reg},{size};")
    lines.append(f"add.u64 {tmp_addr},{ptr_reg},{tmp_off};")
    if dtype == "f32":
        lines.append(f"ld.global.f32 {f_dest},[{tmp_addr}];")
    elif dtype == "i64":
        lines.append(f"ld.global.s64 {d_dest},[{tmp_addr}];")
    else:
        lines.append(f"ld.global.u8 {r_dest},[{tmp_addr}];")


def _store_elem(lines, ptr_reg, idx_reg, dtype, f_src="%f0", d_src="%d6", r_src="%r10", tmp_off="%d8", tmp_addr="%d9"):
    size = _ITEMSIZE[dtype]
    if size == 1:
        lines.append(f"cvt.u64.u32 {tmp_off},{idx_reg};")
    else:
        lines.append(f"mul.wide.u32 {tmp_off},{idx_reg},{size};")
    lines.append(f"add.u64 {tmp_addr},{ptr_reg},{tmp_off};")
    if dtype == "f32":
        lines.append(f"st.global.f32 [{tmp_addr}],{f_src};")
    elif dtype == "i64":
        lines.append(f"st.global.s64 [{tmp_addr}],{d_src};")
    else:
        lines.append(f"st.global.u8 [{tmp_addr}],{r_src};")


def emit_padding_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of, _float

    if op not in PADDING_OPS:
        raise ValueError(f"unsupported padding/coverage operator: {op}")
    attrs = dict(attrs or {})

    if op in ("pad", "pad_backward"):
        shapes = tuple(shape_of(x) for x in inputs)
        out = shape_of(output)
        if len(shapes) != 1 or not 1 <= len(out) <= 5:
            raise ValueError(f"{op} requires one rank-1..5 FP32 tensor")
        padding = attrs.get("padding")
        expected_keys = {"padding", "value"} if op == "pad" else {"padding"}
        if set(attrs) != expected_keys or not isinstance(padding, list) or len(padding) != len(out):
            raise ValueError(f"{op} requires per-axis padding metadata")
        for pair in padding:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(type(v) is not int or v < 0 for v in pair):
                raise ValueError(f"{op} padding entries must be pairs of nonnegative integers")
        if op == "pad":
            _float(attrs["value"])
            expected = tuple(d + l + r for d, (l, r) in zip(shapes[0], padding))
            if out != expected:
                raise ValueError("pad output shape disagrees with input shape and padding")
        else:
            expected = tuple(d + l + r for d, (l, r) in zip(out, padding))
            if shapes[0] != expected:
                raise ValueError("pad_backward output shape disagrees with padded input shape")
        signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
        name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
        count = math.prod(out)
        in_shape, out_shape = shapes[0], out
        in_strides = [math.prod(in_shape[i + 1:]) for i in range(len(in_shape))]
        out_strides = [math.prod(out_shape[i + 1:]) for i in range(len(out_shape))]
        lines = [
            f".visible .entry {name}(.param .u64 a0,.param .u64 output) {{",
            ".reg .b32 %r<16>; .reg .b64 %d<12>; .reg .f32 %f<4>; .reg .pred %p<4>;",
            "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
            "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
            f"mad.lo.u32 %r2,%r1,128,%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
            "mov.u32 %r3,0;",
        ]
        if op == "pad":
            for a, (dim, (left, right)) in enumerate(zip(in_shape, padding)):
                lines.append(f"div.u32 %r4,%r2,{out_strides[a]}; rem.u32 %r4,%r4,{out_shape[a]};")
                if left > 0:
                    lines.append(f"setp.lt.u32 %p1,%r4,{left}; @%p1 bra fill_pad;")
                if right > 0:
                    lines.append(f"setp.ge.u32 %p1,%r4,{left + dim}; @%p1 bra fill_pad;")
                if left > 0:
                    lines.append(f"sub.u32 %r4,%r4,{left};")
                lines.append(f"mad.lo.u32 %r3,%r4,{in_strides[a]},%r3;")
            _load_elem(lines, "%d0", "%r3", "f32")
            lines += ["bra store_pad;", "fill_pad:", f"mov.f32 %f0,{_float(attrs['value'])};", "store_pad:"]
        else:
            for a, (left, _) in enumerate(padding):
                lines.append(f"div.u32 %r4,%r2,{out_strides[a]}; rem.u32 %r4,%r4,{out_shape[a]};")
                if left > 0:
                    lines.append(f"add.u32 %r4,%r4,{left};")
                lines.append(f"mad.lo.u32 %r3,%r4,{in_strides[a]},%r3;")
            _load_elem(lines, "%d0", "%r3", "f32")
        _store_elem(lines, "%d1", "%r2", "f32")
        lines += ["done:", "ret;", "}", ""]
        return KernelSpec(name, op, shapes, out, attrs, ((count + 127) // 128, 1, 1), 128, "\n".join(lines))

    if op in ("tril", "triu"):
        shapes = tuple(shape_of(x, dtypes=_DTYPES) for x in inputs)
        out = shape_of(output, dtypes=_DTYPES)
        dtype = inputs[0].get("dtype", "f32")
        diagonal = attrs.get("diagonal", 0)
        if (len(shapes) != 1 or shapes[0] != out or not 2 <= len(out) <= 5
                or output.get("dtype", "f32") != dtype
                or set(attrs) != {"diagonal"} or type(diagonal) is not int):
            raise ValueError(f"{op} requires one rank-2..5 tensor with matching output dtype/shape and integer diagonal")
        signature = {"op": op, "inputs": shapes, "output": out, "attrs": {"diagonal": diagonal}}
        if dtype != "f32":
            signature["dtype"] = dtype
        name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
        count = math.prod(out)
        rows, cols = out[-2], out[-1]
        d_clamped = max(-(rows + 1), min(cols + 1, diagonal))
        cmp_op = "ge" if op == "tril" else "le"
        lines = [
            f".visible .entry {name}(.param .u64 a0,.param .u64 output) {{",
            ".reg .b32 %r<16>; .reg .b64 %d<12>; .reg .f32 %f<4>; .reg .pred %p<4>;",
            "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
            "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
            f"mad.lo.u32 %r2,%r1,128,%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
            f"rem.u32 %r3,%r2,{cols}; div.u32 %r4,%r2,{cols}; rem.u32 %r4,%r4,{rows};",
            f"add.s32 %r5,%r4,{d_clamped}; setp.{cmp_op}.s32 %p1,%r5,%r3;",
        ]
        if dtype == "f32":
            lines.append("mov.f32 %f0,0f00000000;")
            _load_elem(lines, "%d0", "%r2", "f32", f_dest="%f1")
            lines.append("selp.f32 %f0,%f1,0f00000000,%p1;")
        elif dtype == "i64":
            _load_elem(lines, "%d0", "%r2", "i64", d_dest="%d6")
            lines.append("mov.u64 %d7,0; selp.s64 %d6,%d6,%d7,%p1;")
        else:
            _load_elem(lines, "%d0", "%r2", "bool", r_dest="%r10")
            lines.append("selp.u32 %r10,%r10,0,%p1;")
        _store_elem(lines, "%d1", "%r2", dtype)
        lines += ["done:", "ret;", "}", ""]
        return KernelSpec(name, op, shapes, out, attrs, ((count + 127) // 128, 1, 1), 128, "\n".join(lines))

    if op in ("repeat", "repeat_backward"):
        dtypes_allowed = _DTYPES if op == "repeat" else ("f32",)
        shapes = tuple(shape_of(x, dtypes=dtypes_allowed) for x in inputs)
        out = shape_of(output, dtypes=dtypes_allowed)
        dtype = inputs[0].get("dtype", "f32")
        repeats = attrs.get("repeats")
        if (len(shapes) != 1 or not 1 <= len(out) <= 5 or len(shapes[0]) != len(out)
                or output.get("dtype", "f32") != dtype
                or set(attrs) != {"repeats"} or not isinstance(repeats, (list, tuple))
                or len(repeats) != len(out) or any(type(r) is not int or r < 1 for r in repeats)):
            raise ValueError(f"{op} requires rank-1..5 matching dtype tensor and positive integer repeats")
        repeats = list(repeats)
        if op == "repeat":
            if tuple(d * r for d, r in zip(shapes[0], repeats)) != out:
                raise ValueError("repeat output shape disagrees with input shape and repeats")
        else:
            if tuple(d * r for d, r in zip(out, repeats)) != shapes[0]:
                raise ValueError("repeat_backward shape disagrees with input shape and repeats")
        signature = {"op": op, "inputs": shapes, "output": out, "attrs": {"repeats": repeats}}
        if dtype != "f32":
            signature["dtype"] = dtype
        name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
        count = math.prod(out)
        lines = [
            f".visible .entry {name}(.param .u64 a0,.param .u64 output) {{",
            ".reg .b32 %r<20>; .reg .b64 %d<12>; .reg .f32 %f<4>; .reg .pred %p<4>;",
            "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
            "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
            f"mad.lo.u32 %r2,%r1,128,%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
        ]
        if op == "repeat":
            in_shape = shapes[0]
            in_strides = [math.prod(in_shape[i + 1:]) for i in range(len(in_shape))]
            out_strides = [math.prod(out[i + 1:]) for i in range(len(out))]
            lines.append("mov.u32 %r3,0;")
            for a, dim in enumerate(in_shape):
                lines += [
                    f"div.u32 %r4,%r2,{out_strides[a]}; rem.u32 %r4,%r4,{out[a]};",
                    f"rem.u32 %r4,%r4,{dim}; mad.lo.u32 %r3,%r4,{in_strides[a]},%r3;",
                ]
            _load_elem(lines, "%d0", "%r3", dtype)
            _store_elem(lines, "%d1", "%r2", dtype)
        else:
            dy_shape = shapes[0]
            dy_strides = [math.prod(dy_shape[i + 1:]) for i in range(len(dy_shape))]
            out_strides = [math.prod(out[i + 1:]) for i in range(len(out))]
            total_repeats = math.prod(repeats)
            rep_strides = [math.prod(repeats[i + 1:]) for i in range(len(repeats))]
            lines.append("mov.u32 %r3,0;")
            for a, dim in enumerate(out):
                lines += [
                    f"div.u32 %r4,%r2,{out_strides[a]}; rem.u32 %r4,%r4,{dim};",
                    f"mad.lo.u32 %r3,%r4,{dy_strides[a]},%r3;",
                ]
            lines += ["mov.u32 %r5,0; mov.f32 %f0,0f00000000;", "rep_loop:", "mov.u32 %r6,%r3;"]
            for a, rep in enumerate(repeats):
                if rep > 1:
                    lines += [
                        f"div.u32 %r7,%r5,{rep_strides[a]}; rem.u32 %r7,%r7,{rep};",
                        f"mul.lo.u32 %r7,%r7,{out[a]};",
                        f"mad.lo.u32 %r6,%r7,{dy_strides[a]},%r6;",
                    ]
            _load_elem(lines, "%d0", "%r6", "f32", f_dest="%f1")
            lines += [
                "add.rn.f32 %f0,%f0,%f1;",
                f"add.u32 %r5,%r5,1; setp.lt.u32 %p1,%r5,{total_repeats}; @%p1 bra rep_loop;",
            ]
            _store_elem(lines, "%d1", "%r2", "f32")
        lines += ["done:", "ret;", "}", ""]
        return KernelSpec(name, op, shapes, out, attrs, ((count + 127) // 128, 1, 1), 128, "\n".join(lines))

    if op == "cast":
        shapes = tuple(shape_of(x, dtypes=_DTYPES) for x in inputs)
        out = shape_of(output, dtypes=_DTYPES)
        if len(shapes) != 1 or shapes[0] != out or attrs:
            raise ValueError("cast requires one tensor matching output shape and no attributes")
        in_dtype = inputs[0].get("dtype", "f32")
        out_dtype = output.get("dtype", "f32")
        signature = {"op": "cast", "inputs": shapes, "output": out, "attrs": {}, "dtypes": [in_dtype, out_dtype]}
        name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
        count = math.prod(out)
        lines = [
            f".visible .entry {name}(.param .u64 a0,.param .u64 output) {{",
            ".reg .b32 %r<12>; .reg .b64 %d<12>; .reg .f32 %f<4>; .reg .pred %p<4>;",
            "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
            "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
            f"mad.lo.u32 %r2,%r1,128,%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
        ]
        _load_elem(lines, "%d0", "%r2", in_dtype)
        if in_dtype == out_dtype:
            pass
        elif in_dtype == "f32" and out_dtype == "i64":
            lines += ["cvt.rzi.s32.f32 %r10,%f0;", "cvt.s64.s32 %d6,%r10;"]
        elif in_dtype == "f32" and out_dtype == "bool":
            lines += ["setp.neu.f32 %p1,%f0,0f00000000;", "selp.u32 %r10,1,0,%p1;"]
        elif in_dtype == "i64" and out_dtype == "f32":
            lines += ["cvt.rn.f32.s64 %f0,%d6;"]
        elif in_dtype == "i64" and out_dtype == "bool":
            lines += ["setp.ne.s64 %p1,%d6,0;", "selp.u32 %r10,1,0,%p1;"]
        elif in_dtype == "bool" and out_dtype == "f32":
            lines += ["setp.ne.u32 %p1,%r10,0;", "selp.f32 %f0,0f3F800000,0f00000000,%p1;"]
        elif in_dtype == "bool" and out_dtype == "i64":
            lines += ["setp.ne.u32 %p1,%r10,0;", "mov.u64 %d6,1; mov.u64 %d7,0;", "selp.s64 %d6,%d6,%d7,%p1;"]
        _store_elem(lines, "%d1", "%r2", out_dtype)
        lines += ["done:", "ret;", "}", ""]
        return KernelSpec(name, op, shapes, out, attrs, ((count + 127) // 128, 1, 1), 128, "\n".join(lines))

    raise ValueError(f"unsupported padding/coverage operator: {op}")
