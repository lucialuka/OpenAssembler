"""Direct Triton comparator for a batched row-wise projection."""

import triton as tr
import triton.language as tl


@tr.jit
def _project(x, weight, y, num_rows: tl.constexpr, rows: tl.constexpr, n: tl.constexpr,
             k: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    batch = row // rows
    valid = row < num_rows
    for column in tl.static_range(n):
        x0 = tl.load(x + row * k, valid, 0)
        w0 = tl.load(weight + batch * n * k + column * k, valid, 0)
        acc = x0 * w0
        for feature in tl.static_range(1, k):
            point = tl.load(x + row * k + feature, valid, 0)
            coefficient = tl.load(weight + batch * n * k + column * k + feature, valid, 0)
            acc = tl.fma(point, coefficient, acc)
        tl.store(y + row * n + column, acc, valid)


def project(points, weights, output, block):
    rows, k = points.shape[-2:]
    n = weights.shape[-2]
    num_rows = points.numel() // k
    _project[(tr.cdiv(num_rows, block),)](points, weights, output, num_rows, rows, n, k,
                                         block, num_warps=4 if block >= 128 else 2)
    return output
