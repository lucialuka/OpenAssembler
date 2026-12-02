"""FP32 NCHW convolution kernels: shape validation plus implicit GEMMs."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math

from .kernels_general import Gather, Strided, _both, _divmod, _in_range

CONV_OPS = frozenset({"conv2d", "conv2d_dx", "conv2d_dw"})


def emit_conv_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of

    shapes = tuple(shape_of(spec) for spec in inputs)
    out = shape_of(output)
    attrs = dict(attrs or {})
    splits = attrs.pop("splits", 1) if op == "conv2d_dw" else 1
    if op not in CONV_OPS or set(attrs) != {"stride", "padding", "dilation"}:
        raise ValueError("convolution requires a supported operator and static attributes")
    if type(splits) is not int or splits < 1:
        raise ValueError("conv2d_dw splits must be a positive integer")
    if any(not isinstance(attrs[key], (tuple, list)) for key in ("stride", "padding", "dilation")):
        raise ValueError("convolution attributes must be integer pairs")
    stride, padding, dilation = (tuple(attrs[key]) for key in ("stride", "padding", "dilation"))
    pairs = (stride, padding, dilation)
    if any(len(pair) != 2 or any(type(value) is not int for value in pair) for pair in pairs):
        raise ValueError("convolution attributes must be integer pairs")
    if any(value <= 0 for value in stride + dilation) or any(value < 0 for value in padding):
        raise ValueError("convolution stride and dilation must be positive and padding nonnegative")

    if op == "conv2d":
        if len(shapes) not in (2, 3) or len(shapes[0]) != 4 or len(shapes[1]) != 4 or len(out) != 4:
            raise ValueError("conv2d requires NCHW input and OIHW weights")
        batch, channels, height, width = shapes[0]
        output_channels, weight_channels, kh, kw = shapes[1]
        if channels != weight_channels:
            raise ValueError("conv2d input and weight channel counts disagree")
        oh = (height + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
        ow = (width + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
        if min(oh, ow) <= 0 or out != (batch, output_channels, oh, ow):
            raise ValueError("conv2d output shape disagrees with its static parameters")
        if len(shapes) == 3 and shapes[2] != (output_channels,):
            raise ValueError("conv2d bias must match the output-channel count")
    elif op == "conv2d_dx":
        if len(shapes) != 2 or len(shapes[0]) != 4 or len(shapes[1]) != 4 or len(out) != 4:
            raise ValueError("conv2d_dx requires rank-four gradient and weight tensors")
        batch, output_channels, oh, ow = shapes[0]
        weight_outputs, channels, kh, kw = shapes[1]
        height, width = out[-2:]
        if weight_outputs != output_channels or out[:2] != (batch, channels):
            raise ValueError("conv2d_dx tensor channels disagree")
        expected = ((height + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1,
                    (width + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1)
        if (oh, ow) != expected:
            raise ValueError("conv2d_dx spatial shapes disagree")
    else:
        partial = out[:1] == (splits,) and len(out) == 5 if splits > 1 else len(out) == 4
        if len(shapes) != 2 or len(shapes[0]) != 4 or len(shapes[1]) != 4 or not partial:
            raise ValueError("conv2d_dw requires rank-four gradient and input tensors")
        batch, output_channels, oh, ow = shapes[0]
        input_batch, channels, height, width = shapes[1]
        weight_outputs, weight_channels, kh, kw = out[-4:]
        expected = ((height + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1,
                    (width + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1)
        if (batch, output_channels, oh, ow) != (input_batch, weight_outputs, *expected) or channels != weight_channels:
            raise ValueError("conv2d_dw tensor shapes disagree")

    # Spatial arithmetic uses signed int32 coordinates before the bounds checks.
    # Bound intermediate products too, including coordinates in padded regions.
    for length, kernel_size, output_length, step, pad, spacing in zip(
            (height, width), (kh, kw), (oh, ow), stride, padding, dilation):
        if max(length + pad, (output_length - 1) * step + (kernel_size - 1) * spacing, pad) >= 2**31:
            raise ValueError("convolution spatial arithmetic exceeds the int32 coordinate domain")

    if splits > 1:
        attrs["splits"] = splits
    signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
    name = "oa_conv_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    kernel = KernelSpec(name, op, shapes, out, attrs, (1, 1, 1), 1, "")
    return implicit_gemm(kernel)


class _ConvInput(Gather):
    """conv2d B operand: row = output pixel p, k = (c, r, s); reads X[n, c, iy, ix]."""

    row_fast = True

    def __init__(self, param, geometry):
        self.param, self.g = param, geometry
        self.batch_stride = geometry["C"] * geometry["H"] * geometry["W"]
        self.extent = geometry["OH"] * geometry["OW"]

    def row_state(self, P, p):
        g = self.g
        y, x = _divmod(P, p, g["OW"])
        if x is None:
            x = "0"
        top, left = P.fresh("r"), P.fresh("r")
        P(f"mul.lo.u32 {top},{y},{g['sh']}; sub.s32 {top},{top},{g['ph']};" if g["ph"] else
          f"mul.lo.u32 {top},{y},{g['sh']};")
        P(f"mul.lo.u32 {left},{x},{g['sw']}; sub.s32 {left},{left},{g['pw']};" if g["pw"] else
          f"mul.lo.u32 {left},{x},{g['sw']};")
        return top, left

    def k_state(self, P, k):
        g = self.g
        c, t = _divmod(P, k, g["KH"] * g["KW"])
        r, s = _divmod(P, t if t is not None else "0", g["KW"]) if g["KH"] * g["KW"] > 1 else ("0", "0")
        return c, r, s

    def address(self, P, row, kstate):
        g = self.g
        (top, left), (c, r, s) = row, kstate
        iy, ix = P.fresh("r"), P.fresh("r")
        P(f"mad.lo.u32 {iy},{r or '0'},{g['dh']},{top};", f"mad.lo.u32 {ix},{s or '0'},{g['dw']},{left};")
        valid = _both(P, _in_range(P, iy, g["H"]), _in_range(P, ix, g["W"]))
        offset = P.fresh("r")
        P(f"mad.lo.u32 {offset},{c},{g['H']},{iy}; mad.lo.u32 {offset},{offset},{g['W']},{ix};")
        return offset, valid


class _ConvGradOutput(Gather):
    """conv2d_dx B operand: row = input pixel q, k = (o, r, s); reads dY[n, o, y, x]."""

    row_fast = True

    def __init__(self, param, geometry):
        self.param, self.g = param, geometry
        self.batch_stride = geometry["O"] * geometry["OH"] * geometry["OW"]
        self.extent = geometry["H"] * geometry["W"]

    def row_state(self, P, q):
        g = self.g
        iy, ix = _divmod(P, q, g["W"])
        top, left = P.fresh("r"), P.fresh("r")
        P(f"add.u32 {top},{iy},{g['ph']};", f"add.u32 {left},{ix or '0'},{g['pw']};")
        return top, left

    k_state = _ConvInput.k_state

    def address(self, P, row, kstate):
        g = self.g
        (top, left), (o, r, s) = row, kstate
        coordinates, valid = [], None
        for base, tap, dilation, stride, extent in ((top, r, g["dh"], g["sh"], g["OH"]),
                                                    (left, s, g["dw"], g["sw"], g["OW"])):
            # The output coordinate is (base - tap*dilation) / stride when exact.
            shifted = P.fresh("r")
            P(f"mul.lo.u32 {shifted},{tap or '0'},{dilation}; sub.u32 {shifted},{base},{shifted};")
            if stride > 1:
                quotient, remainder = _divmod(P, shifted, stride)
                exact = P.fresh("p")
                P(f"setp.eq.u32 {exact},{remainder},0;")
                valid = _both(P, valid, exact)
                shifted = quotient
            valid = _both(P, valid, _in_range(P, shifted, extent))
            coordinates.append(shifted)
        offset = P.fresh("r")
        P(f"mad.lo.u32 {offset},{o},{g['OH']},{coordinates[0]}; mad.lo.u32 {offset},{offset},{g['OW']},{coordinates[1]};")
        return offset, valid


class _ConvWeightT(Gather):
    """conv2d_dx A operand: row = input channel c, k = (o, r, s); reads W[o, c, r, s]."""

    row_fast = False
    batch_stride = 0

    def __init__(self, param, geometry):
        self.param, self.g = param, geometry
        self.extent = geometry["C"]

    def row_state(self, P, c):
        offset = P.fresh("r")
        P(f"mul.lo.u32 {offset},{c},{self.g['KH'] * self.g['KW']};")
        return offset

    def k_state(self, P, k):
        g = self.g
        o, t = _divmod(P, k, g["KH"] * g["KW"])
        offset = P.fresh("r")
        P(f"mad.lo.u32 {offset},{o},{g['C'] * g['KH'] * g['KW']},{t or '0'};")
        return offset

    def address(self, P, row, kstate):
        offset = P.fresh("r")
        P(f"add.u32 {offset},{row},{kstate};")
        return offset, None


class _GradOutputRows(Gather):
    """conv2d_dw A operand: row = output channel o, k = (n, p); reads dY[n, o, p]."""

    row_fast = False
    batch_stride = 0

    def __init__(self, param, geometry):
        self.param, self.g = param, geometry
        self.extent = geometry["O"]

    def row_state(self, P, o):
        offset = P.fresh("r")
        P(f"mul.lo.u32 {offset},{o},{self.g['OH'] * self.g['OW']};")
        return offset

    def k_state(self, P, k):
        g = self.g
        n, p = _divmod(P, k, g["OH"] * g["OW"])
        offset = P.fresh("r")
        P(f"mad.lo.u32 {offset},{n},{g['O'] * g['OH'] * g['OW']},{p or '0'};")
        return offset

    address = _ConvWeightT.address


class _InputColumns(Gather):
    """conv2d_dw B operand: row = j = (c, r, s), k = (n, p); reads X[n, c, iy, ix]."""

    row_fast = False
    batch_stride = 0

    def __init__(self, param, geometry):
        self.param, self.g = param, geometry
        self.extent = geometry["C"] * geometry["KH"] * geometry["KW"]

    def row_state(self, P, j):
        g = self.g
        c, r, s = _ConvInput.k_state(self, P, j)
        channel, top, left = P.fresh("r"), P.fresh("r"), P.fresh("r")
        P(f"mul.lo.u32 {channel},{c},{g['H'] * g['W']};",
          f"mul.lo.u32 {top},{r or '0'},{g['dh']}; sub.s32 {top},{top},{g['ph']};",
          f"mul.lo.u32 {left},{s or '0'},{g['dw']}; sub.s32 {left},{left},{g['pw']};")
        return channel, top, left

    def k_state(self, P, k):
        g = self.g
        n, p = _divmod(P, k, g["OH"] * g["OW"])
        y, x = _divmod(P, p if p is not None else "0", g["OW"]) if g["OH"] * g["OW"] > 1 else ("0", "0")
        image = P.fresh("r")
        P(f"mul.lo.u32 {image},{n},{g['C'] * g['H'] * g['W']};")
        return image, y, x or "0"

    def address(self, P, row, kstate):
        g = self.g
        (channel, top, left), (image, y, x) = row, kstate
        iy, ix = P.fresh("r"), P.fresh("r")
        P(f"mad.lo.u32 {iy},{y},{g['sh']},{top};", f"mad.lo.u32 {ix},{x},{g['sw']},{left};")
        valid = _both(P, _in_range(P, iy, g["H"]), _in_range(P, ix, g["W"]))
        offset = P.fresh("r")
        P(f"add.u32 {offset},{image},{channel}; mad.lo.u32 {offset},{iy},{g['W']},{offset};",
          f"add.u32 {offset},{offset},{ix};")
        return offset, valid


def weight_gradient_splits(gradient_shape, weight_shape):
    """Split-K factor that gives conv2d_dw about two CTAs per SM."""
    from .kernels_general import GEMM_TILES, SM_COUNT, choose_tile
    n, o, oh, ow = gradient_shape
    columns = math.prod(weight_shape[1:])
    bm, bn = GEMM_TILES[choose_tile(1, o, columns)][:2]
    tiles = math.ceil(o / bm) * math.ceil(columns / bn)
    terms = n * oh * ow
    return max(1, min(math.ceil(2 * SM_COUNT / tiles), terms // 256))


def geometry(kernel):
    if kernel.op == "conv2d":
        (n, c, h, w), (o, _, kh, kw) = kernel.inputs[:2]
        oh, ow = kernel.output[-2:]
    elif kernel.op == "conv2d_dx":
        (n, o, oh, ow), (_, c, kh, kw) = kernel.inputs
        h, w = kernel.output[-2:]
    else:
        (n, o, oh, ow), (_, c, h, w) = kernel.inputs
        kh, kw = kernel.output[-2:]
    a = kernel.attrs
    return {"N": n, "C": c, "H": h, "W": w, "O": o, "OH": oh, "OW": ow, "KH": kh, "KW": kw,
            "sh": a["stride"][0], "sw": a["stride"][1], "ph": a["padding"][0], "pw": a["padding"][1],
            "dh": a["dilation"][0], "dw": a["dilation"][1]}


def implicit_gemm(kernel, tile=None):
    """NCHW convolution and its gradients as register-tiled implicit GEMMs.

    conv2d:    Y[n] (O x OH*OW)    = W (O x C*KH*KW)  * im2col(X[n])
    conv2d_dx: dX[n] (C x H*W)     = W^T (C x O*KH*KW) * col(dY[n])
    conv2d_dw: dW (O x C*KH*KW)    = dY (O x N*OH*OW)  * im2col(X)^T
    Every output element accumulates its products in increasing K order with FMA.
    """
    from .kernels_general import choose_tile, tiled_gemm
    g = geometry(kernel)
    if kernel.op == "conv2d":
        batch, M, N, K = g["N"], g["O"], g["OH"] * g["OW"], g["C"] * g["KH"] * g["KW"]
        A, B = Strided("a1", K, 1, 0, M), _ConvInput("a0", g)
        bias = ("a2", "row") if len(kernel.inputs) == 3 else None
    elif kernel.op == "conv2d_dx":
        batch, M, N, K = g["N"], g["C"], g["H"] * g["W"], g["O"] * g["KH"] * g["KW"]
        A, B, bias = _ConvWeightT("a1", g), _ConvGradOutput("a0", g), None
    else:
        # Split-K: chunk z of the N*OH*OW reduction writes partial z of a
        # [splits, O, C, KH, KW] tensor; a following sum_to adds them in order.
        splits = kernel.attrs.get("splits", 1)
        total = g["N"] * g["OH"] * g["OW"]
        batch, M, N, K = splits, g["O"], g["C"] * g["KH"] * g["KW"], math.ceil(total / splits)
        A, B, bias = _GradOutputRows("a0", g), _InputColumns("a1", g), None
        if splits > 1:
            A.k_chunk = B.k_chunk = (K, total)
            tile = tile or choose_tile(1, M, N)
    for value in (batch * M * N, M * K, N * K, g["N"] * g["C"] * g["H"] * g["W"], g["N"] * g["O"] * g["OH"] * g["OW"]):
        if value >= 2**31:
            raise ValueError("convolution exceeds the 32-bit index domain of the implicit GEMM")
    params = [f"a{i}" for i in range(len(kernel.inputs))] + ["output"]
    ptx, grid, threads = tiled_gemm(kernel.name, batch, M, N, K, A, B, tile=tile, params=params, bias=bias)
    return replace(kernel, ptx=ptx, grid=grid, threads=threads)
