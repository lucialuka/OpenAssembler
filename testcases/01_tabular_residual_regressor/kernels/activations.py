"""Fused elementwise kernels for the tabular regressor.

Every function below is a *custom GPU kernel*: a top-level function decorated with
``@kernel``. OpenAssembler finds them by reading this file (it is never imported), turns
each one into PTX and then into A100 SASS. Rules these kernels follow:

* every parameter has a type annotation (``Array(f32)``, ``i32``, ``f32`` ...);
* indices are ``i32``; floating point values are ``f32``;
* ``int`` and ``float`` are never mixed without an explicit ``float(...)`` / ``int(...)``;
* only the supported subset is used (no classes, no library calls, no recursion).
"""
from openassembler.pyfront import Array, f32, i32, device, kernel
from openassembler.pyfront import ctaid_x, ntid_x, tanh, tid_x


@device
def gelu_tanh(v: f32) -> f32:
    # tanh approximation of GELU, the same formula as torch.nn.functional.gelu(approximate="tanh")
    return 0.5 * v * (1.0 + tanh(0.7978846 * (v + 0.044715 * v * v * v)))


@kernel
def bias_gelu(x: Array(f32), bias: Array(f32), out: Array(f32), rows: i32, cols: i32):
    """out[r, c] = gelu(x[r, c] + bias[c]) for a row-major [rows, cols] matrix."""
    i = ctaid_x() * ntid_x() + tid_x()
    if i < rows * cols:
        out[i] = gelu_tanh(x[i] + bias[i % cols])


@kernel
def residual_add_scale(x: Array(f32), residual: Array(f32), out: Array(f32), n: i32, alpha: f32):
    """out[i] = residual[i] + alpha * x[i]  (a scaled skip connection)."""
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        out[i] = residual[i] + alpha * x[i]
