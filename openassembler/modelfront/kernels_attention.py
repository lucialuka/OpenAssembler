"""FP32 attention products over compact query, key and value tensors."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, _float, canonical, shape_of
from .kernels_general import Strided, tiled_gemm


ATTENTION_PRODUCTS = frozenset({"attention_scores", "attention_values"})
ATTENTION_TILES = frozenset({"32x32", "32x64", "64x32", "64x64"})


def emit_attention_product(op, inputs, output, attrs=None):
    attrs = dict(attrs or {})
    scores = op == "attention_scores"
    expected = {"repeat", "tile", "scale", "causal"} if scores else {"repeat", "tile"}
    if len(inputs) != 2 or set(attrs) != expected:
        raise ValueError(f"invalid {op} operands or attributes")
    left, right = (shape_of(spec) for spec in inputs)
    out = shape_of(output)
    repeat, tile = attrs["repeat"], attrs["tile"]
    if (len(left) != 3 or len(right) not in (3, 4) or type(repeat) is not int or repeat < 1
            or not isinstance(tile, str) or tile not in ATTENTION_TILES):
        raise ValueError("attention products require a query matrix batch and a valid key/value grouping")
    batch, rows, depth = left
    right_rows, right_depth = right[-2:]
    if batch != math.prod(right[:-2]) * repeat:
        raise ValueError("attention query batches must be a multiple of the key/value batches")
    if scores:
        columns = right_rows
        compatible = right_depth == depth
        b_operand = Strided("a1", depth, 1, columns * depth, columns, batch_repeat=repeat)
    else:
        columns = right_depth
        compatible = right_rows == depth
        b_operand = Strided("a1", 1, columns, depth * columns, columns, batch_repeat=repeat)
    if not compatible or out != (batch, rows, columns) or (scores and type(attrs["causal"]) is not bool):
        raise ValueError("attention product shapes or causal policy disagree")
    name = "oa_attention_" + hashlib.sha256(canonical([op, left, right, out, attrs])).hexdigest()[:20]
    ptx, grid, threads = tiled_gemm(
        name, batch, rows, columns, depth, Strided("a0", depth, 1, rows * depth, rows), b_operand,
        tile=tile, params=("a0", "a1", "output"), vector_loads=scores and depth % 16 == 0,
        scale=_float(attrs["scale"]) if scores else None, causal=attrs.get("causal", False),
    )
    return KernelSpec(name, op, (left, right), out, attrs, grid, threads, ptx)
