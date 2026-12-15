"""Fixed-tile Triton TF32x3 projection control with an FP32 bias epilogue."""
import triton
import triton.language as tl


@triton.jit
def _projection(source, weight, bias, output, rows: tl.constexpr, cols: tl.constexpr, depth: tl.constexpr,
                tile_rows: tl.constexpr, tile_cols: tl.constexpr, tile_depth: tl.constexpr, has_bias: tl.constexpr):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    col = tl.program_id(1) * tile_cols + tl.arange(0, tile_cols)
    local_depth = tl.arange(0, tile_depth)
    accum = tl.full((tile_rows, tile_cols), 0, tl.float32)
    for begin in range(0, depth, tile_depth):
        k = begin + local_depth
        left = tl.load(source + row[:, None] * depth + k[None, :],
                       (row[:, None] < rows) & (k[None, :] < depth), other=0.)
        right = tl.load(weight + col[None, :] * depth + k[:, None],
                        (col[None, :] < cols) & (k[:, None] < depth), other=0.)
        accum = tl.dot(left, right, accum, input_precision='tf32x3')
    if has_bias:
        accum += tl.load(bias + col, col < cols, other=0.)[None, :]
    tl.store(output + row[:, None] * cols + col[None, :], accum, (row[:, None] < rows) & (col[None, :] < cols))


def projection(source, weight, bias, output, tile_rows):
    rows, depth = source.shape
    cols = weight.shape[0]
    grid = (triton.cdiv(rows, tile_rows), triton.cdiv(cols, 64))
    _projection[grid](source, weight, bias, output, rows, cols, depth, tile_rows, 64, 32, bias is not None, num_warps=4)
    return output
