"""Block-wise reductions that use shared memory and ``syncthreads()``.

The launch contract is part of the kernel: ``mse_partial`` must be launched with exactly
256 threads per block, because the shared array and the reduction tree are sized for it.
"""
from openassembler.pyfront import Array, f32, i32, kernel
from openassembler.pyfront import ctaid_x, ntid_x, shared_array, syncthreads, tid_x


@kernel
def mse_partial(pred: Array(f32), target: Array(f32), partial: Array(f32), n: i32):
    """partial[block] = sum over this block's elements of (pred - target) ** 2.  Block size 256."""
    scratch = shared_array(f32, 256)
    t = tid_x()
    i = ctaid_x() * ntid_x() + t
    d = 0.0
    if i < n:
        d = pred[i] - target[i]
    scratch[t] = d * d
    syncthreads()
    for stride in (128, 64, 32, 16, 8, 4, 2, 1):
        if t < stride:
            scratch[t] = scratch[t] + scratch[t + stride]
        syncthreads()
    if t == 0:
        partial[ctaid_x()] = scratch[0]


@kernel
def sum_partials(partial: Array(f32), out: Array(f32), count: i32, scale: f32):
    """out[0] = scale * sum(partial[0:count]); launch with one block of one thread."""
    if tid_x() == 0:
        total = 0.0
        for k in range(0, count):
            total = total + partial[k]
        out[0] = total * scale
