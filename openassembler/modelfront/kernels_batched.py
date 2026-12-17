"""FP32 batched products and contiguous permutations.

Batched products use the general register-tiled GEMM or a short row-wise
projection. Contiguous permutations decode indices with constant division.
"""
from __future__ import annotations

import hashlib
import math

BATCHED_OPS = frozenset({"bmm", "bmm_dx", "bmm_dw", "bmm_tiny", "permute"})
MAX_PERMUTE_RANK = 8


def tiny_bmm_widths(n, k):
    return 1 <= n <= 8 and 1 <= k <= 8


def _emit_tiny_bmm(name, batch, rows, columns, depth):
    """Keep each short input vector in registers and read compact RHS rows directly."""
    fibers = batch * rows
    # Short, wide projections benefit from distributing their row blocks across the A100.
    threads = 64 if columns == depth == 8 and 4096 <= fibers < 16384 else 128
    acc = f"%f{2 * depth}"
    lines = [
        f".visible .entry {name}(.param .u64 left,.param .u64 right,.param .u64 output) {{",
        f".reg .f32 %f<{2 * depth + 1}>; .reg .b32 %r<5>; .reg .b64 %d<6>; .reg .pred %p<1>;",
        "ld.param.u64 %d0,[left]; ld.param.u64 %d1,[right]; ld.param.u64 %d2,[output];",
        "mov.u32 %r0,%ctaid.x; mov.u32 %r1,%tid.x;",
        f"mad.lo.u32 %r2,%r0,{threads},%r1; setp.ge.u32 %p0,%r2,{fibers}; @%p0 bra done;",
        f"mul.wide.u32 %d3,%r2,{4 * depth}; add.u64 %d3,%d0,%d3;",
        f"div.u32 %r3,%r2,{rows}; mul.wide.u32 %d4,%r3,{4 * columns * depth}; add.u64 %d4,%d1,%d4;",
        f"mul.wide.u32 %d5,%r2,{4 * columns}; add.u64 %d5,%d2,%d5;",
    ]
    for k in range(depth):
        lines.append(f"ld.global.f32 %f{k},[%d3+{4 * k}];")
    for n in range(columns):
        for k in range(depth):
            lines.append(f"ld.global.f32 %f{depth + k},[%d4+{4 * (n * depth + k)}];")
        lines.append(f"mul.rn.f32 {acc},%f0,%f{depth};")
        for k in range(1, depth):
            lines.append(f"fma.rn.f32 {acc},%f{k},%f{depth + k},{acc};")
        lines.append(f"st.global.f32 [%d5+{4 * n}],{acc};")
    lines += ["done: ret;", "}", ""]
    return (math.ceil(fibers / threads), 1, 1), threads, "\n".join(lines)


def emit_batched_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of

    dtypes = ("f32", "i64", "bool") if op == "permute" else ("f32",)
    shapes, out, attrs = tuple(shape_of(x, dtypes=dtypes) for x in inputs), shape_of(output, dtypes=dtypes), dict(attrs or {})
    dtype = output.get("dtype", "f32")
    if op == "bmm_tiny":
        if attrs or len(shapes) != 2 or any(len(s) != 3 for s in (*shapes, out)):
            raise ValueError("native tiny BMM requires two rank-three matrices and no attributes")
        batch, m, k = shapes[0]
        right_batch, n, right_k = shapes[1]
        if batch != right_batch or k != right_k or out != (batch, m, n) or not tiny_bmm_widths(n, k):
            raise ValueError("native tiny BMM requires equal batches and matching one-to-eight column widths")
        signature = {"op": op, "inputs": shapes, "output": out}
        name = "oa_bmm_tiny_" + hashlib.sha256(canonical(signature)).hexdigest()[:16]
        grid, threads, ptx = _emit_tiny_bmm(name, batch, m, n, k)
        return KernelSpec(name, op, shapes, out, attrs, grid, threads, ptx)
    if op == "permute":
        if (len(shapes) != 1 or not 2 <= len(out) <= MAX_PERMUTE_RANK or len(shapes[0]) != len(out)
                or inputs[0].get("dtype", "f32") != dtype):
            raise ValueError(f"native permutation requires one rank-two to rank-{MAX_PERMUTE_RANK} tensor")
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
