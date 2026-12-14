"""Standalone third-party Triton / Numba GPU kernels."""
from types import SimpleNamespace

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = SimpleNamespace(jit=lambda fn: fn)
    tl = None

try:
    from numba import cuda
except ImportError:
    cuda = SimpleNamespace(jit=lambda fn: fn)


@triton.jit
def residual_scale_triton(x_ptr, y_ptr, out_ptr, n_elements, scale, BLOCK_SIZE: "tl.constexpr" = 256):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * scale + y, mask=mask)


@cuda.jit
def vector_mix_numba(x, y, out, alpha):
    idx = cuda.grid(1)
    if idx < out.size:
        out[idx] = alpha * x[idx] + (1.0 - alpha) * y[idx]
