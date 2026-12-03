"""Attention-side custom kernels: rotary position embedding and a causal row softmax."""
from openassembler.pyfront import Array, f32, i32, kernel
from openassembler.pyfront import ctaid_x, exp, ntid_x, shared_array, syncthreads, tid_x


@kernel
def rope_apply(x: Array(f32), cos_table: Array(f32), sin_table: Array(f32), out: Array(f32),
               pairs: i32, seq: i32, heads: i32, half: i32):
    """Rotary embedding on x laid out [batch, seq, heads, 2 * half]; tables are [seq, half].

    One thread per (batch, position, head, frequency) pair: rotates element d and element d + half.
    """
    p = ctaid_x() * ntid_x() + tid_x()
    if p < pairs:
        d = p % half
        row = p // half                      # flattened (batch, position, head)
        pos = (row // heads) % seq
        lo = row * (2 * half) + d
        hi = lo + half
        c = cos_table[pos * half + d]
        s = sin_table[pos * half + d]
        a = x[lo]
        b = x[hi]
        out[lo] = a * c - b * s
        out[hi] = a * s + b * c


@kernel
def causal_softmax_rows(scores: Array(f32), out: Array(f32), seq: i32):
    """Softmax over the visible keys of each query row of [rows, seq] attention scores.

    Row r is query position r % seq, which may see keys 0..r % seq; later keys get probability 0.
    One block per row, exactly 32 threads per block.
    """
    scratch = shared_array(f32, 32)
    t = tid_x()
    row = ctaid_x()
    base = row * seq
    visible = row % seq + 1
    top = -3.0e38
    j = t
    while j < visible:
        top = max(top, scores[base + j])
        j = j + 32
    scratch[t] = top
    syncthreads()
    for stride in (16, 8, 4, 2, 1):
        if t < stride:
            scratch[t] = max(scratch[t], scratch[t + stride])
        syncthreads()
    top = scratch[0]
    syncthreads()                            # everyone has the maximum before scratch is reused
    total = 0.0
    j = t
    while j < visible:
        total = total + exp(scores[base + j] - top)
        j = j + 32
    scratch[t] = total
    syncthreads()
    for stride in (16, 8, 4, 2, 1):
        if t < stride:
            scratch[t] = scratch[t] + scratch[t + stride]
        syncthreads()
    denom = scratch[0]
    j = t
    while j < seq:
        if j < visible:
            out[base + j] = exp(scores[base + j] - top) / denom
        else:
            out[base + j] = 0.0
        j = j + 32
