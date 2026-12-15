"""IEEE FP32 Triton baseline for contiguous attention with grouped heads."""
import triton
import triton.language as tl


@triton.jit
def _attention(query, key, value, output, rows: tl.constexpr, cols: tl.constexpr,
               depth: tl.constexpr, repeat: tl.constexpr, causal: tl.constexpr,
               scale: tl.constexpr, tile_rows: tl.constexpr, tile_cols: tl.constexpr,
               tile_depth: tl.constexpr):
    head = tl.program_id(0)
    base_row = tl.program_id(1) * tile_rows
    queries = base_row + tl.arange(0, tile_rows)
    features = tl.arange(0, tile_depth)
    key_head = head // repeat
    q = tl.load(query + (head * rows + queries[:, None]) * depth + features[None, :],
                (queries[:, None] < rows) & (features[None, :] < depth), other=0.)
    maximum = tl.full((tile_rows,), float('-inf'), tl.float32)
    denominator = tl.full((tile_rows,), 0, tl.float32)
    numerator = tl.full((tile_rows, tile_depth), 0, tl.float32)

    limit = tl.minimum(cols, base_row + tile_rows) if causal else cols
    for begin in range(0, limit, tile_cols):
        keys = begin + tl.arange(0, tile_cols)
        offset = (key_head * cols + keys[:, None]) * depth + features[None, :]
        valid = (keys[:, None] < cols) & (features[None, :] < depth)
        k = tl.load(key + offset, valid, other=0.)
        v = tl.load(value + offset, valid, other=0.)
        scores = tl.dot(q, tl.trans(k), input_precision='ieee') * scale
        include = keys[None, :] < cols
        if causal:
            include = include & (queries[:, None] >= keys[None, :])
        scores = tl.where(include, scores, float('-inf'))
        updated = tl.maximum(maximum, tl.max(scores, axis=1))
        previous = tl.exp(maximum - updated)
        probabilities = tl.exp(scores - updated[:, None])
        numerator = tl.dot(probabilities, v, numerator * previous[:, None], input_precision='ieee')
        denominator = denominator * previous + tl.sum(probabilities, axis=1)
        maximum = updated

    out = numerator / denominator[:, None]
    tl.store(output + (head * rows + queries[:, None]) * depth + features[None, :], out,
             (queries[:, None] < rows) & (features[None, :] < depth))


def attention(query, key, value, output, *, causal, tile):
    q_heads, rows, depth = query.shape[-3:]
    kv_heads, cols, _ = key.shape[-3:]
    tile_rows, tile_cols = tile
    grid = (query.numel() // (rows * depth), triton.cdiv(rows, tile_rows))
    _attention[grid](query, key, value, output, rows, cols, depth, q_heads // kv_heads, causal,
                     depth ** -0.5, tile_rows, tile_cols, triton.next_power_of_2(depth), num_warps=4)
    return output
