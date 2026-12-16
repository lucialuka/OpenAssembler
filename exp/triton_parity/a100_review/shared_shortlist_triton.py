"""Direct Triton comparison for a shared FP32 shortlist."""
import triton
import triton.language as tl


@triton.jit
def _project(source, weight, bias, index, output, rows: tl.constexpr, depth: tl.constexpr,
             picks: tl.constexpr, has_bias: tl.constexpr, tile_rows: tl.constexpr, tile_picks: tl.constexpr):
    m = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    n = tl.program_id(1) * tile_picks + tl.arange(0, tile_picks)
    selected = tl.load(index + n, n < picks, other=0)
    k = tl.arange(0, 32)
    acc = tl.full((tile_rows, tile_picks), 0, tl.float32)
    for start in range(0, depth, 32):
        feature = start + k
        x = tl.load(source + m[:, None] * depth + feature[None, :],
                    (m[:, None] < rows) & (feature[None, :] < depth), other=0)
        w = tl.load(weight + selected[None, :] * depth + feature[:, None],
                    (n[None, :] < picks) & (feature[:, None] < depth), other=0)
        acc = tl.dot(x, w, acc, input_precision="ieee")
    if has_bias:
        acc += tl.load(bias + selected, n < picks, other=0)[None, :]
    tl.store(output + m[:, None] * picks + n[None, :], acc, (m[:, None] < rows) & (n[None, :] < picks))


def project(source, weight, bias, index, output, tile_rows):
    rows, depth = source.shape
    picks = index.numel()
    tile_picks = 16 if picks <= 16 else 32
    grid = (triton.cdiv(rows, tile_rows), triton.cdiv(picks, tile_picks))
    _project[grid](source, weight, bias, index, output, rows, depth, picks, bias is not None, tile_rows, tile_picks,
                   num_warps=4)
    return output
