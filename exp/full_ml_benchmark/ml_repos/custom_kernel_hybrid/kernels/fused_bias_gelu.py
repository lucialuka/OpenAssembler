from openassembler.pyfront import Array, f32, i32, kernel, ctaid_x, ntid_x, tid_x, tanh, atomic_add


@kernel
def fused_bias_gelu(x: Array(f32), bias: Array(f32), out: Array(f32), rows: i32, cols: i32):
    """out[r, c] = gelu_tanh(x[r, c] + bias[c])."""
    i = ctaid_x() * ntid_x() + tid_x()
    if i < rows * cols:
        v = x[i] + bias[i % cols]
        out[i] = 0.5 * v * (1.0 + tanh(0.7978846 * (v + 0.044715 * v * v * v)))


@kernel
def fused_bias_gelu_backward(
    grad: Array(f32),
    x: Array(f32),
    bias: Array(f32),
    gx: Array(f32),
    gb: Array(f32),
    rows: i32,
    cols: i32,
):
    """Backward pass for fused_bias_gelu (requires zero_outputs=True for atomic bias grad)."""
    i = ctaid_x() * ntid_x() + tid_x()
    if i < rows * cols:
        v = x[i] + bias[i % cols]
        t = tanh(0.7978846 * (v + 0.044715 * v * v * v))
        d = 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * 0.7978846 * (1.0 + 3.0 * 0.044715 * v * v)
        g = grad[i] * d
        gx[i] = g
        atomic_add(gb, i % cols, g)
