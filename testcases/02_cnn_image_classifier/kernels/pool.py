"""Global average pooling with a shared-memory tree reduction."""
from openassembler.pyfront import Array, f32, i32, kernel
from openassembler.pyfront import ctaid_x, ntid_x, shared_array, syncthreads, tid_x


@kernel
def global_avg_pool(x: Array(f32), out: Array(f32), plane_size: i32):
    """out[p] = mean of the p-th H*W plane of an NCHW tensor.

    Launch one block per (image, channel) plane with exactly 64 threads per block.
    """
    scratch = shared_array(f32, 64)
    t = tid_x()
    base = ctaid_x() * plane_size
    acc = 0.0
    k = t
    while k < plane_size:                       # each thread strides over the plane
        acc = acc + x[base + k]
        k = k + 64
    scratch[t] = acc
    syncthreads()
    for stride in (32, 16, 8, 4, 2, 1):
        if t < stride:
            scratch[t] = scratch[t] + scratch[t + stride]
        syncthreads()
    if t == 0:
        out[ctaid_x()] = scratch[0] / float(plane_size)
