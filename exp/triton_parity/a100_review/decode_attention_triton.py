"""Direct IEEE FP32 Triton comparator for split-key decode attention."""
import triton
import triton.language as tl


@triton.jit
def _tile(Q, K, V, Mask, Out, Partials, heads: tl.constexpr, queries: tl.constexpr,
          keys: tl.constexpr, depth: tl.constexpr, values: tl.constexpr, repeat: tl.constexpr,
          scale: tl.constexpr, mask_kind: tl.constexpr, sb: tl.constexpr, sh: tl.constexpr,
          sq: tl.constexpr, sk: tl.constexpr, causal: tl.constexpr, tile: tl.constexpr,
          tiles: tl.constexpr, block_d: tl.constexpr, block_v: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    query_head, query_index = row // queries, row % queries
    key_head = query_head // repeat
    j = part * tile + tl.arange(0, tile)
    d = tl.arange(0, block_d)
    e = tl.arange(0, block_v)
    q = tl.load(Q + row * depth + d, d < depth, other=0.0)
    k = tl.load(K + (key_head * keys + j[:, None]) * depth + d[None, :],
                (j[:, None] < keys) & (d[None, :] < depth), other=0.0)
    score = tl.sum(q[None, :] * k, axis=1) * scale
    valid = j < keys
    if causal:
        valid = valid & (j <= query_index)
    if mask_kind != 0:
        m = tl.load(Mask + query_head // heads * sb + query_head % heads * sh + query_index * sq + j * sk,
                    valid, other=0)
        if mask_kind == 1:
            valid = valid & m
        else:
            score += m
    score = tl.where(valid, score, float("-inf"))
    best = tl.max(score, 0)
    probability = tl.where(best == float("-inf"), 0.0, tl.exp(score - best))
    denom = tl.sum(probability, axis=0)
    v = tl.load(V + (key_head * keys + j[:, None]) * values + e[None, :],
                (j[:, None] < keys) & (e[None, :] < values), other=0.0)
    numer = tl.sum(probability[:, None] * v, axis=0)
    if tiles == 1:
        tl.store(Out + row * values + e, tl.where(denom > 0, numer / denom, 0.0), e < values)
    else:
        base = Partials + (row * tiles + part) * (values + 2)
        tl.store(base, best)
        tl.store(base + 1, denom)
        tl.store(base + 2 + e, numer, e < values)


@triton.jit
def _merge(Partials, Out, tiles: tl.constexpr, values: tl.constexpr,
           block_t: tl.constexpr, block_v: tl.constexpr):
    row = tl.program_id(0)
    t, e = tl.arange(0, block_t), tl.arange(0, block_v)
    base = Partials + (row * tiles + t) * (values + 2)
    best = tl.load(base, t < tiles, other=float("-inf"))
    maximum = tl.max(best, axis=0)
    weight = tl.where(maximum == float("-inf"), 0.0, tl.exp(best - maximum))
    denom = tl.sum(tl.load(base + 1, t < tiles, other=0.0) * weight, axis=0)
    num = tl.load(base[:, None] + 2 + e[None, :], (t[:, None] < tiles) & (e[None, :] < values), other=0.0)
    result = tl.where(denom > 0, tl.sum(num * weight[:, None], axis=0) / denom, 0.0)
    tl.store(Out + row * values + e, result, e < values)


def workspace(q, k, v, causal, tile):
    rows = q.numel() // q.shape[-1]
    keys = min(q.shape[-2], k.shape[-2]) if causal else k.shape[-2]
    tiles = triton.cdiv(keys, tile)
    return q.new_empty((rows, tiles, v.shape[-1] + 2)) if tiles > 1 else None


def attention(q, k, v, mask, out, work, *, causal, scale, tile):
    heads, queries, depth = q.shape[-3:]
    keys, values = k.shape[-2], v.shape[-1]
    rows = q.numel() // depth
    tiles = 1 if work is None else work.shape[1]
    strides = [0] * 4
    kind = 0
    if mask is not None:
        kind = 1 if str(mask.dtype) == "torch.bool" else 2
        strides[-mask.ndim:] = [stride if size > 1 else 0 for size, stride in zip(mask.shape, mask.stride())]
    _tile[(rows, tiles)](q, k, v, mask if mask is not None else q, out, work if work is not None else out,
                         heads, queries, keys, depth, values, heads // k.shape[-3], scale, kind, *strides,
                         causal, tile, tiles, triton.next_power_of_2(depth), triton.next_power_of_2(values),
                         num_warps=4)
    if work is not None:
        _merge[(rows,)](work, out, tiles, values, triton.next_power_of_2(tiles), triton.next_power_of_2(values))
    return out
