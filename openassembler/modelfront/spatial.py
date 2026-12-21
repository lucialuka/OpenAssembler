"""Decompose fixed-shape grid sampling into native tensor operations."""
from __future__ import annotations

from itertools import product
import math


def grid_sample(image, grid, output, align_corners, padding, buffers, emit, reshape, reserve, integer):
    """Bilinear or trilinear FP32 sampling with deterministic gather gradients."""
    source_shape = buffers[image]["shape"]
    windows = source_shape[2:]
    rank = len(windows)
    batch, channels = source_shape[:2]
    target_shape = buffers[output]["shape"]
    queries = math.prod(target_shape[2:])
    region = [batch, queries]
    grid = reshape([grid], reserve("sample_coordinates", [batch, queries, rank]))
    flat = reshape([image], reserve("sample_flat_image", [batch, channels, math.prod(windows)]))

    def unary(op, x, shape, attrs=None, dtype="f32"):
        return emit(op, [x], reserve("sample_" + op, shape, dtype=dtype), attrs)

    def combine(op, a, b, shape, dtype="f32"):
        return emit(op, [a, b], reserve("sample_" + op, shape, dtype=dtype))

    def fill(value):
        return emit("fill", [], reserve("sample_bound", region), {"value": float(value)})

    def difference(a, b):
        return combine("add", a, unary("mul", b, region, {"scalar": -1.0}), region)

    one = fill(1)
    zero = fill(0)
    axis_terms = []
    stride = 1
    for axis, width in enumerate(reversed(windows)):
        coordinate = unary("basic_slice", grid, region, {"index": [[0, 1, batch], [0, 1, queries], axis]})
        normalized = unary("add", coordinate, region, {"scalar": 1.0})
        if align_corners:
            pixel = unary("mul", normalized, region, {"scalar": 0.5 * (width - 1)})
        else:
            shifted = unary("mul", normalized, region, {"scalar": 0.5 * width})
            pixel = unary("add", shifted, region, {"scalar": -0.5})
        if padding == "border":
            # Inclusive comparisons give the border clip a zero derivative
            # exactly at each endpoint, matching PyTorch's coordinate gradient.
            edge = fill(width - 1)
            below = combine("le", pixel, zero, region)
            above = combine("ge", pixel, edge, region)
            pixel = emit("select", [below, zero, pixel], reserve("sample_low_edge", region))
            pixel = emit("select", [above, edge, pixel], reserve("sample_high_edge", region))
            lower = unary("cast", pixel, region, dtype="i64")
        else:
            # Bound even large finite inputs before converting for zero padding.
            pixel = unary("clamp", pixel, region, {"min": -1.0, "max": float(width)})
            truncated = unary("cast", pixel, region, dtype="i64")
            rounded = unary("cast", truncated, region)
            negative_fraction = combine("lt", pixel, rounded, region)
            correction = unary("cast", negative_fraction, region, dtype="i64")
            lower = combine("i64_sub", truncated, correction, region, "i64")
        upper = combine("i64_add", lower, integer(1), region, "i64")
        fraction = difference(pixel, unary("cast", lower, region))
        terms = []
        limit = fill(width) if padding == "zeros" else None
        for index, factor in ((lower, difference(one, fraction)), (upper, fraction)):
            weight = factor
            if limit is not None:
                position = unary("cast", index, region)
                valid = combine("mul", combine("ge", position, zero, region),
                                combine("lt", position, limit, region), region)
                weight = combine("mul", valid, factor, region)
            address = unary("i64_clamp", index, region, {"min": 0, "max": width - 1}, "i64")
            if stride != 1:
                address = combine("i64_mul", address, integer(stride), region, "i64")
            terms.append((address, weight))
        axis_terms.append(terms)
        stride *= width

    out_shape = [batch, channels, queries]
    total = None
    for selected in product(*reversed(axis_terms)):
        (address, weight), *others = reversed(selected)
        for next_address, factor in others:
            address = combine("i64_add", address, next_address, region, "i64")
            weight = combine("mul", weight, factor, region)
        address = reshape([address], reserve("sample_indices", [batch, 1, queries], dtype="i64"))
        address = emit("broadcast_to", [address], reserve("sample_broadcast", out_shape, dtype="i64"))
        values = emit("gather", [flat, address], reserve("sample_values", out_shape), {"dim": 2})
        weight = reshape([weight], reserve("sample_weights", [batch, 1, queries]))
        term = combine("broadcast_mul", values, weight, out_shape)
        total = term if total is None else combine("add", total, term, out_shape)
    reshape([total], output)
