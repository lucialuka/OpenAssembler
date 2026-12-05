"""FP32 batched products and contiguous permutations.

Batched products validate their contract here and are emitted by the general
register-tiled GEMM (``kernels_general``). Rank-four permutations decode the
batch with constant integer division.
"""
from __future__ import annotations

import hashlib
import math

BATCHED_OPS = frozenset({"bmm", "bmm_dx", "bmm_dw", "permute"})


def emit_batched_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of

    dtypes = ("f32", "i64", "bool") if op == "permute" else ("f32",)
    shapes, out, attrs = tuple(shape_of(x, dtypes=dtypes) for x in inputs), shape_of(output, dtypes=dtypes), dict(attrs or {})
    dtype = output.get("dtype", "f32")
    if op == "permute":
        if (len(shapes) != 1 or not 2 <= len(out) <= 5 or len(shapes[0]) != len(out)
                or inputs[0].get("dtype", "f32") != dtype):
            raise ValueError("native permutation requires one rank-two to rank-five tensor")
        axes = attrs.get("axes")
        if (set(attrs) != {"axes"} or not isinstance(axes, (list, tuple))
                or any(type(x) is not int for x in axes) or sorted(axes) != list(range(len(out)))
                or tuple(shapes[0][i] for i in axes) != out):
            raise ValueError("permutation axes must exactly match the output shape")
        attrs = {"axes": list(axes)}
    elif op in ("bmm", "bmm_dx", "bmm_dw"):
        if attrs or len(shapes) != 2 or any(len(s) != 3 for s in (*shapes, out)):
            raise ValueError("native batched products require two rank-three matrices and no attributes")
        if op == "bmm":
            batch, m, k = shapes[0]; br, kb, n = shapes[1]
            expected, length = (batch, m, n), k
            valid = br == batch and kb == k
        elif op == "bmm_dx":
            batch, m, n = shapes[0]; br, k, nb = shapes[1]
            expected, length = (batch, m, k), n
            valid = br == batch and nb == n
        else:
            batch, m, n = shapes[0]; br, mb, k = shapes[1]
            expected, length = (batch, k, n), m
            valid = br == batch and mb == m
        if not valid or out != expected:
            raise ValueError("batched product shapes disagree")
    else:
        raise ValueError("unsupported batched native operator")
    if op != "permute":
        from .kernels_general import gemm
        return gemm(KernelSpec("", op, shapes, out, attrs, (1, 1, 1), 1, ""))
    signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
    if dtype != "f32":
        signature["dtype"] = dtype
    name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    count = math.prod(out)
    itemsize = {"f32": 4, "i64": 8, "bool": 1}[dtype]
    # Flat 1-D grid: decompose the output index by constant divisors and
    # gather from the permuted input strides (no grid-y/z bounds).
    lines = [f".visible .entry {name}(.param .u64 a0,.param .u64 output) {{",
             ".reg .b32 %r<14>; .reg .b64 %d<8>; .reg .f32 %f<1>; .reg .pred %p<1>;",
             "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output]; mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
             f"mad.lo.u32 %r2,%r1,128,%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
             "mov.u32 %r3,%r2; mov.u32 %r6,0;"]
    strides = [math.prod(shapes[0][i+1:]) for i in range(len(out))]
    for output_axis in reversed(range(len(out))):
        input_axis = attrs["axes"][output_axis]
        if output_axis:
            lines.append(f"rem.u32 %r4,%r3,{out[output_axis]}; div.u32 %r3,%r3,{out[output_axis]};"
                         f" mad.lo.u32 %r6,%r4,{strides[input_axis]},%r6;")
        else:
            lines.append(f"mad.lo.u32 %r6,%r3,{strides[input_axis]},%r6;")
    off = lambda r: f"cvt.u64.u32 %d2,{r};" if itemsize == 1 else f"mul.wide.u32 %d2,{r},{itemsize};"
    if dtype == "f32":
        lines += [f"{off('%r6')} add.u64 %d3,%d0,%d2; ld.global.f32 %f0,[%d3];",
                  f"{off('%r2')} add.u64 %d3,%d1,%d2; st.global.f32 [%d3],%f0;"]
    elif dtype == "i64":
        lines += [f"{off('%r6')} add.u64 %d3,%d0,%d2; ld.global.s64 %d4,[%d3];",
                  f"{off('%r2')} add.u64 %d3,%d1,%d2; st.global.s64 [%d3],%d4;"]
    else:
        lines += [f"{off('%r6')} add.u64 %d3,%d0,%d2; ld.global.u8 %r7,[%d3];",
                  f"{off('%r2')} add.u64 %d3,%d1,%d2; st.global.u8 [%d3],%r7;"]
    lines += ["done:", "ret;", "}", ""]
    return KernelSpec(name, op, shapes, out, attrs, ((count+127)//128, 1, 1), 128, "\n".join(lines))
