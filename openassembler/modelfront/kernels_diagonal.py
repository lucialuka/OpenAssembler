"""Materialize and extract diagonals of contiguous FP32 tensors."""
from __future__ import annotations

import hashlib
import math


def diagonal_shape(vector, offset, dim1, dim2):
    rank = len(vector) + 1
    if (not 2 <= rank <= 8 or any(type(value) is not int for value in (offset, dim1, dim2))
            or not -rank <= dim1 < rank or not -rank <= dim2 < rank or dim1 % rank == dim2 % rank):
        raise ValueError("diagonal embedding requires one vector axis and two distinct static output axes of rank 2–8")
    dims = list(vector[:-1])
    for axis in sorted((dim1 % rank, dim2 % rank)):
        dims.insert(axis, vector[-1] + abs(offset))
    return tuple(dims)


def emit_diagonal_kernel(op, inputs, output, attrs):
    from .kernels import KernelSpec, canonical, shape_of

    if len(inputs) != 1 or not attrs or set(attrs) != {"offset", "dim1", "dim2"}:
        raise ValueError("diagonal kernels require one input and explicit axes and offset")
    src, dst = shape_of(inputs[0]), shape_of(output)
    embed = op == "diagonal_embed"
    vector, matrix = (src, dst) if embed else (dst, src)
    offset, dim1, dim2 = (attrs[key] for key in ("offset", "dim1", "dim2"))
    if diagonal_shape(vector, offset, dim1, dim2) != matrix:
        raise ValueError("diagonal shapes disagree with the declared axes and offset")
    row, col = dim1 % len(matrix), dim2 % len(matrix)
    other_axes = [axis for axis in range(len(matrix)) if axis not in (row, col)]
    matrix_strides = [math.prod(matrix[axis + 1:]) for axis in range(len(matrix))]
    vector_strides = [math.prod(vector[axis + 1:]) for axis in range(len(vector))]
    signature = {"op": op, "inputs": [src], "output": dst, "attrs": attrs}
    name = "oa_model_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    threads, count = 128, math.prod(dst)
    lines = [f".visible .entry {name}(.param .u64 input, .param .u64 output) {{",
             ".reg .b32 %thread, %block, %flat, %src, %axis, %row, %col, %delta;",
             ".reg .b64 %in, %out, %byte; .reg .f32 %value; .reg .pred %p;",
             "mov.u32 %thread,%tid.x; mov.u32 %block,%ctaid.x;",
             f"mad.lo.u32 %flat,%block,{threads},%thread; setp.ge.u32 %p,%flat,{count}; @%p bra done;"]

    def coordinate(reg, dims, strides, axis):
        lines.append(f"div.u32 {reg},%flat,{strides[axis]}; rem.u32 {reg},{reg},{dims[axis]};")

    if embed:
        coordinate("%row", matrix, matrix_strides, row)
        coordinate("%col", matrix, matrix_strides, col)
        lines += ["mov.f32 %value,0f00000000;",
                  f"sub.s32 %delta,%col,%row; setp.ne.s32 %p,%delta,{offset}; @%p bra store;",
                  f"mov.u32 %src,{'%row' if offset >= 0 else '%col'};"]
        for i, axis in enumerate(other_axes):
            coordinate("%axis", matrix, matrix_strides, axis)
            lines.append(f"mad.lo.u32 %src,%axis,{vector_strides[i]},%src;")
    else:
        coordinate("%axis", vector, vector_strides, len(vector) - 1)
        lines += [f"add.u32 %row,%axis,{max(0,-offset)}; mul.lo.u32 %src,%row,{matrix_strides[row]};",
                  f"add.u32 %col,%axis,{max(0,offset)}; mad.lo.u32 %src,%col,{matrix_strides[col]},%src;"]
        for i, axis in enumerate(other_axes):
            coordinate("%axis", vector, vector_strides, i)
            lines.append(f"mad.lo.u32 %src,%axis,{matrix_strides[axis]},%src;")

    lines += ["ld.param.u64 %in,[input]; mul.wide.u32 %byte,%src,4; add.u64 %in,%in,%byte;",
              "ld.global.f32 %value,[%in];", "store:",
              "ld.param.u64 %out,[output]; mul.wide.u32 %byte,%flat,4; add.u64 %out,%out,%byte;",
              "st.global.f32 [%out],%value;", "done:", "ret;", "}"]
    return KernelSpec(name, op, (src,), dst, attrs, ((count + threads - 1) // threads, 1, 1), threads,
                      "\n".join(lines) + "\n")
