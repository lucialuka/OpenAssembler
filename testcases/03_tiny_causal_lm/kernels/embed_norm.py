"""Token-embedding gather and RMSNorm (a LayerNorm variant many LLM repositories hand-write)."""
from openassembler.pyfront import Array, f32, i32, kernel
from openassembler.pyfront import ctaid_x, ntid_x, rsqrt, shared_array, syncthreads, tid_x


@kernel
def embedding_gather(table: Array(f32), tokens: Array(i32), out: Array(f32), n_tokens: i32, dim: i32):
    """out[t, :] = table[tokens[t], :]  (one thread per output element; token ids are i32)."""
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n_tokens * dim:
        out[i] = table[tokens[i // dim] * dim + i % dim]


@kernel
def rmsnorm_rows(x: Array(f32), weight: Array(f32), out: Array(f32), cols: i32, eps: f32):
    """out[r, k] = x[r, k] / sqrt(mean(x[r, :] ** 2) + eps) * weight[k].

    One block per row, exactly 64 threads per block (the shared array and tree are sized for it).
    """
    scratch = shared_array(f32, 64)
    t = tid_x()
    base = ctaid_x() * cols
    acc = 0.0
    k = t
    while k < cols:
        v = x[base + k]
        acc = acc + v * v
        k = k + 64
    scratch[t] = acc
    syncthreads()
    for stride in (32, 16, 8, 4, 2, 1):
        if t < stride:
            scratch[t] = scratch[t] + scratch[t + stride]
        syncthreads()
    inv = rsqrt(scratch[0] / float(cols) + eps)
    k = t
    while k < cols:
        out[base + k] = x[base + k] * inv * weight[k]
        k = k + 64
