"""Finite-width real Fourier transforms lowered through FP32 matrix operations."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ComplexValue:
    real: str
    imag: str


def physical_inputs(plan, inputs, torch):
    """Bind contiguous complex64 inputs to their interleaved FP32 storage views."""
    result = dict(inputs)
    for name, shape in plan.get("complex_inputs", {}).items():
        value = inputs[name]
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.complex64 or list(value.shape) != shape
                or not value.is_contiguous() or value.is_conj() or value.is_neg()):
            raise ValueError(f"{name} needs a contiguous complex64 tensor of shape {shape}")
        result[name] = torch.view_as_real(value).reshape(-1, 2)
    return result


def basis(torch, length, *, half=False, inverse=False, norm="backward"):
    """Rows are output positions and columns are input positions."""
    space = torch.arange(length, dtype=torch.float64)
    half_count = length // 2 + 1
    freq = space[:half_count] if half else space
    phase = space[:, None] * freq * (2 * math.pi / length)
    scale = (1 / math.sqrt(length) if norm == "ortho" else
             (1 / length if (norm == "backward") == inverse else 1))
    real = torch.cos(phase) * scale
    imag = torch.sin(phase) * (scale if inverse else -scale)
    if half and inverse:
        end = half_count - (length % 2 == 0)
        real[:, 1:end] *= 2
        imag[:, 1:end] *= 2
        imag[:, 0] = 0
        if length % 2 == 0:
            imag[:, -1] = 0
    elif half:
        real, imag = real.T, imag.T
    # Full complex transforms use the same symmetric Fourier matrix in
    # either orientation. The last inverse axis maps half the spectrum.
    return real.float().contiguous(), imag.float().contiguous()


def transform(torch, src, input_shape, target, axes, norm, *, inverse, emit, reshape,
              reserve, register):
    """Compose one real transform and up to two full complex transforms.

    The caller validates the FX arguments, dtype, rank and transform length.
    Every matrix multiply and its adjoint use the existing Linear lowering.
    """
    shape = list(input_shape)

    def project(tensor, weight, axis, count):
        to_last = [i for i in range(len(shape)) if i != axis] + [axis]
        order = [shape[i] for i in to_last]
        original_view = to_last == list(range(len(shape)))
        if not original_view:
            tensor = emit("permute", [tensor], reserve("fft_axis", order), {"axes": to_last})
        rows = math.prod(order[:-1])
        flat = reshape([tensor], reserve("fft_rows", [rows, order[-1]]))
        result = emit("linear", [flat, weight], reserve("fft_mm", [rows, count]),
                      {"m": rows, "n": count, "k": order[-1]})
        order[-1] = count
        result = reshape([result], reserve("fft_unflatten", order))
        if original_view:
            return result
        reorder = [to_last.index(i) for i in range(len(shape))]
        return emit("permute", [result], reserve("fft_restore", [order[i] for i in reorder]), {"axes": reorder})

    def coefficients(n, half):
        cosine, sine = basis(torch, n, half=half, inverse=inverse, norm=norm)
        name = f"fft_{n}_{int(half)}_{int(inverse)}_{norm}"
        return register(cosine, name + "_re"), register(sine, name + "_im")

    def signed_sum(a, b, result_shape, subtract=False):
        if subtract:
            b = emit("mul", [b], reserve("fft_neg", result_shape), {"scalar": -1.0})
        return emit("add", [a, b], reserve("fft_sum", result_shape))

    last = axes[-1]
    if inverse:
        pair = src
    else:
        count = shape[last] // 2 + 1
        cosine, sine = coefficients(shape[last], True)
        pair = ComplexValue(project(src, cosine, last, count), project(src, sine, last, count))
        shape[last] = count
    for axis in axes[:-1]:
        n = shape[axis]
        c, s = coefficients(n, False)
        rc, rs = project(pair.real, c, axis, n), project(pair.real, s, axis, n)
        ic, ims = project(pair.imag, c, axis, n), project(pair.imag, s, axis, n)
        pair = ComplexValue(signed_sum(rc, ims, shape, True), signed_sum(rs, ic, shape))
    if not inverse:
        return pair
    cosine, sine = coefficients(target[last], True)
    real = project(pair.real, cosine, last, target[last])
    imag = project(pair.imag, sine, last, target[last])
    return signed_sum(real, imag, target, True)
