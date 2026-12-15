"""Independent Triton FP32-to-BF16 operand conversion and linear product."""
import triton
import triton.language as tl


@triton.jit
def linear(a, b, out, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
           bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    reduction = tl.arange(0, bk)
    accum = tl.full((bm, bn), 0, tl.float32)
    for tile in range(tl.cdiv(k, bk)):
        depth = tile * bk + reduction
        lhs = tl.load(a + rows[:, None] * k + depth[None, :], (rows[:, None] < m) & (depth[None, :] < k), 0)
        rhs = tl.load(b + cols[None, :] * k + depth[:, None], (cols[None, :] < n) & (depth[:, None] < k), 0)
        accum = tl.dot(lhs.to(tl.bfloat16), rhs.to(tl.bfloat16), accum)
    tl.store(out + rows[:, None] * n + cols[None, :], accum, (rows[:, None] < m) & (cols[None, :] < n))
