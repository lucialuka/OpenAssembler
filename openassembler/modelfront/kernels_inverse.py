"""Native batched inversion for small contiguous FP32 matrices."""
from __future__ import annotations

import hashlib
import math


SINGULAR_MATRIX = 2


def check_matrix_shape(shape):
    if not 2 <= len(shape) <= 8 or shape[-1] != shape[-2] or not 1 <= shape[-1] <= 4:
        raise ValueError("matrix inversion requires FP32 square matrices of size 1–4 and rank 2–8")


def emit_matrix_inverse(inputs, output, attrs):
    from .kernels import KernelSpec, canonical, shape_of

    shape = shape_of(output)
    check_matrix_shape(shape)
    if len(inputs) != 1 or shape_of(inputs[0]) != shape or attrs:
        raise ValueError("matrix inverse requires one FP32 input with the output shape")
    n = shape[-1]
    count = math.prod(shape[:-2])
    op = "matrix_inverse"
    name = "oa_model_" + hashlib.sha256(canonical({"op": op, "inputs": [shape], "output": shape})).hexdigest()[:20]
    threads = 32
    lines = [f".visible .entry {name}(.param .u64 input, .param .u64 output, .param .u64 status) {{",
             f".reg .f32 %a<{2 * n * n}>; .reg .f32 %best, %candidate, %temp, %pivot, %factor;",
             ".reg .b32 %t, %b, %matrix; .reg .b64 %src, %dst, %offset, %flag; .reg .pred %p;",
             "mov.u32 %t,%tid.x; mov.u32 %b,%ctaid.x;",
             f"mad.lo.u32 %matrix,%b,{threads},%t; setp.ge.u32 %p,%matrix,{count}; @%p bra done;",
             "ld.param.u64 %src,[input]; ld.param.u64 %dst,[output];",
             f"mul.wide.u32 %offset,%matrix,{4 * n * n}; add.u64 %src,%src,%offset; add.u64 %dst,%dst,%offset;"]
    rows = [[f"%a{2 * n * r + c}" for c in range(2 * n)] for r in range(n)]
    for r, row in enumerate(rows):
        for c in range(n):
            lines.append(f"ld.global.f32 {row[c]},[%src+{4 * (r * n + c)}];")
            bits = "0f3f800000" if r == c else "0f00000000"
            lines.append(f"mov.f32 {row[n + c]},{bits};")

    # Gauss–Jordan on the augmented matrix [A | I], with partial pivoting.
    for k, pivot_row in enumerate(rows):
        lines.append(f"abs.f32 %best,{pivot_row[k]};")
        for other in rows[k + 1:]:
            lines += [f"abs.f32 %candidate,{other[k]}; setp.gt.f32 %p,%candidate,%best;",
                      "selp.f32 %best,%candidate,%best,%p;"]
            for p, q in zip(pivot_row[k:], other[k:], strict=True):
                lines += [f"mov.f32 %temp,{p}; selp.f32 {p},{q},{p},%p; selp.f32 {q},%temp,{q},%p;"]
        lines += [f"mov.f32 %pivot,{pivot_row[k]}; setp.eq.f32 %p,%pivot,0f00000000; @%p bra singular;"]
        for reg in pivot_row[k + 1:]:
            lines.append(f"div.rn.f32 {reg},{reg},%pivot;")
        for r, row in enumerate(rows):
            if r != k:
                lines.append(f"neg.f32 %factor,{row[k]};")
                for dst, ptr in zip(row[k + 1:], pivot_row[k + 1:], strict=True):
                    lines.append(f"fma.rn.f32 {dst},%factor,{ptr},{dst};")

    lines += ["bra store;", "singular:",
              f"ld.param.u64 %flag,[status]; st.global.u32 [%flag],{SINGULAR_MATRIX};"]
    for row in rows:
        lines += [f"mov.f32 {reg},0f7fc00000;" for reg in row[n:]]
    lines += ["store:"]
    for r, row in enumerate(rows):
        lines += [f"st.global.f32 [%dst+{4 * (r * n + c)}],{reg};" for c, reg in enumerate(row[n:])]
    lines += ["done:", "ret;", "}"]
    return KernelSpec(name, op, (shape,), shape, {}, ((count + threads - 1) // threads, 1, 1), threads,
                      "\n".join(lines) + "\n")
