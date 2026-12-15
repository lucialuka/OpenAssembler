"""FP32 NCHW convolution kernels: shape validation plus implicit GEMMs."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math

from .kernels_general import Gather, Strided, _Ptx, _both, _divmod, _in_range

CONV_OPS = frozenset({"conv2d", "conv2d_dx", "conv2d_dw"})


def dense_forward_tile(batch, channels, pixels, reduction):
    """Measured tiles for dense convolution with enough spatial work."""
    if batch >= 8 and channels <= 192 and reduction <= 96 and pixels >= 256:
        return "64x64" if batch * pixels >= 9216 else "32x32"
    if batch >= 8 and 48 <= channels <= 128 and 256 <= reduction <= 1024 and pixels >= 1024:
        return "64x64"
    return None


def input_gradient_tile(weight_shape, image_shape, attrs):
    batch, channels, h, w = image_shape
    outputs, _, kh, kw = weight_shape
    groups = attrs.get("groups", 1)
    if (groups == channels == outputs and kh * kw <= 25 and attrs["stride"] == [1, 1]
            and h * w >= 256):
        return "depthwise"
    if batch < 7 or h * w < 1024:
        return None
    if groups > 1:
        return None
    if kh == kw == 3 and channels <= 8 and 48 <= outputs <= 128:
        return "32x64"
    if kh == kw == 3 and 32 <= channels <= 128 and 48 <= outputs <= 128:
        return "64x64"
    if kh == kw == 1 and 32 <= channels <= 64 and 64 <= outputs <= 128:
        return "64x32"
    return None


def weight_gradient_policy(gradient_shape, weight_shape, groups):
    batch, outputs, h, w = gradient_shape
    _, channels, kh, kw = weight_shape
    terms = batch * h * w
    if groups == outputs and channels == 1 and kh * kw <= 25 and terms >= 4096:
        return min(32, terms // 4096), "depthwise"
    if groups == 1 and batch >= 8 and terms >= 16384:
        split_target = math.ceil(terms / 1024)
        splits = min(64, 1 << (split_target - 1).bit_length())
        if kh == kw == 3 and 48 <= channels <= 96 and 64 <= outputs <= 128:
            return splits, "64x64"
        if kh == kw == 1 and 32 <= channels <= 64 and 64 <= outputs <= 128:
            return splits, "32x64"
    return weight_gradient_splits(gradient_shape, weight_shape, groups), None


def emit_conv_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of

    shapes = tuple(shape_of(spec) for spec in inputs)
    out = shape_of(output)
    attrs = dict(attrs or {})
    groups = attrs.pop("groups", 1)
    splits = attrs.pop("splits", 1) if op == "conv2d_dw" else 1
    tile_attr = "forward_tile" if op == "conv2d" else "gradient_tile"
    tile = attrs.pop(tile_attr, None)
    if op not in CONV_OPS or set(attrs) != {"stride", "padding", "dilation"}:
        raise ValueError("convolution requires a supported operator and static attributes")
    if type(splits) is not int or splits < 1:
        raise ValueError("conv2d_dw splits must be a positive integer")
    if type(groups) is not int or groups < 1:
        raise ValueError("convolution groups must be a positive integer")
    dense_tiles = ("32x32", "64x64") if op == "conv2d" else ("32x32", "32x64", "64x32", "64x64")
    if tile is not None and tile != "depthwise" and (groups != 1 or tile not in dense_tiles):
        raise ValueError(f"{tile_attr} requires a supported dense convolution tile")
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
        if channels != weight_channels * groups or output_channels % groups:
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
        weight_outputs, weight_channels, kh, kw = shapes[1]
        channels = weight_channels * groups
        height, width = out[-2:]
        if weight_outputs != output_channels or output_channels % groups or out[:2] != (batch, channels):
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
        if ((batch, output_channels, oh, ow) != (input_batch, weight_outputs, *expected)
                or channels != weight_channels * groups or output_channels % groups):
            raise ValueError("conv2d_dw tensor shapes disagree")

    # Spatial arithmetic uses signed int32 coordinates before the bounds checks.
    # Bound intermediate products too, including coordinates in padded regions.
    for length, kernel_size, output_length, step, pad, spacing in zip(
            (height, width), (kh, kw), (oh, ow), stride, padding, dilation):
        if max(length + pad, (output_length - 1) * step + (kernel_size - 1) * spacing, pad) >= 2**31:
            raise ValueError("convolution spatial arithmetic exceeds the int32 coordinate domain")

    if splits > 1:
        attrs["splits"] = splits
    if groups > 1:
        attrs["groups"] = groups
    if tile is not None:
        attrs[tile_attr] = tile
    signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
    name = "oa_conv_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    kernel = KernelSpec(name, op, shapes, out, attrs, (1, 1, 1), 1, "")
    if tile == "depthwise":
        if (op == "conv2d" or not groups == channels == output_channels or kh * kw > 25
                or (op == "conv2d_dx" and stride != (1, 1))):
            raise ValueError("direct depthwise gradients require one output per input channel and a small filter; "
                             "the input gradient also needs unit stride")
        return depthwise_weight_gradient(kernel, splits) if op == "conv2d_dw" else depthwise_forward(kernel, backward=True)
    if op == "conv2d" and groups > 1 and channels == groups and kh * kw <= 25:
        return depthwise_forward(kernel)
    return implicit_gemm(kernel, tile=tile)


def depthwise_forward(kernel, *, backward=False):
    """Map contiguous output pixels to lanes, with no shared-memory staging."""
    g = geometry(kernel)
    input_pixels = g["H"] * g["W"]
    output_pixels = g["OH"] * g["OW"]
    if backward:
        g = {**g, "H": g["OH"], "W": g["OW"], "OH": g["H"], "OW": g["W"],
             "ph": -g["ph"], "pw": -g["pw"], "dh": -g["dh"], "dw": -g["dw"]}
        input_pixels, output_pixels = output_pixels, input_pixels
    taps = g["KH"] * g["KW"]
    groups = g["groups"]
    multiplier = g["O"]
    channels = groups * multiplier
    elements = math.prod(kernel.output)
    threads = 128
    bias = len(kernel.inputs) == 3
    params = [f".param .u64 a{i}" for i in range(len(kernel.inputs))] + [".param .u64 output"]
    P = _Ptx()
    P(f".visible .entry {kernel.name}({','.join(params)}) {{",
      ".reg .b32 %r<256>; .reg .b64 %rd<256>; .reg .f32 %f<4>; .reg .pred %p<128>;",
      "ld.param.u64 %rd0,[a0]; ld.param.u64 %rd1,[a1]; ld.param.u64 %rd2,[output];",
      "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
      f"mad.lo.u32 %r2,%r1,{threads},%r0;",
      f"setp.ge.u32 %p0,%r2,{elements}; @%p0 bra done;")
    plane, pixel = _divmod(P, "%r2", output_pixels)
    _, channel = _divmod(P, plane, channels)
    input_plane = plane if multiplier == 1 else _divmod(P, plane, multiplier)[0]
    P(f"mul.lo.u32 %r3,{input_plane},{input_pixels}; mul.wide.u32 %rd3,%r3,4;",
      f"mul.wide.u32 %rd4,{channel},{taps*4}; add.u64 %rd4,%rd4,%rd1;",
      "add.u64 %rd3,%rd3,%rd0; mov.f32 %f0,0f00000000;")
    out_y, out_x = _divmod(P, pixel or "0", g["OW"])
    P(f"mul.lo.u32 %r4,{out_y},{g['sh']}; sub.s32 %r4,%r4,{g['ph']};",
      f"mul.lo.u32 %r5,{out_x or '0'},{g['sw']}; sub.s32 %r5,%r5,{g['pw']};")
    columns = []
    for tap_x in range(g["KW"]):
        coordinate = P.fresh("r")
        P(f"add.u32 {coordinate},%r5,{tap_x*g['dw']};")
        valid = _in_range(P, coordinate, g["W"]) if backward or g["pw"] else None
        columns.append((coordinate, valid))
    for tap_y in range(g["KH"]):
        y = P.fresh("r")
        P(f"add.u32 {y},%r4,{tap_y*g['dh']};")
        valid_y = _in_range(P, y, g["H"]) if backward or g["ph"] else None
        for tap_x, (x, valid_x) in enumerate(columns):
            P(f"mad.lo.u32 %r6,{y},{g['W']},{x}; mul.wide.u32 %rd5,%r6,4; add.u64 %rd5,%rd5,%rd3;",
              f"ld.global.f32 %f1,[%rd4+{(tap_y*g['KW']+tap_x)*4}];")
            predicate = _both(P, valid_y, valid_x) if valid_x is not None else valid_y
            if predicate is None:
                P("ld.global.f32 %f2,[%rd5];")
            else:
                P(f"mov.f32 %f2,0f00000000; @{predicate} ld.global.f32 %f2,[%rd5];")
            P("fma.rn.f32 %f0,%f2,%f1,%f0;")
    if bias:
        P(f"ld.param.u64 %rd6,[a2]; mul.wide.u32 %rd7,{channel},4; add.u64 %rd7,%rd7,%rd6;",
          "ld.global.f32 %f1,[%rd7]; add.rn.f32 %f0,%f0,%f1;")
    P("mul.wide.u32 %rd5,%r2,4; add.u64 %rd5,%rd5,%rd2; st.global.f32 [%rd5],%f0;",
      "done: ret;", "}")
    return replace(kernel, ptx="\n".join(P.lines) + "\n",
                   grid=(-(-elements // threads), 1, 1), threads=threads)


def depthwise_weight_gradient(kernel, splits):
    """Each CTA reduces one filter element over a contiguous part of N*OH*OW."""
    from .kernels_general import _warp_tree

    g = geometry(kernel)
    channels = g["groups"]
    taps = g["KH"] * g["KW"]
    output_pixels = g["OH"] * g["OW"]
    terms = g["N"] * output_pixels
    chunk = math.ceil(terms / splits)
    elements = channels * taps
    threads = 128
    if splits > 65535 or max(splits * chunk, splits * elements, *(math.prod(s) for s in kernel.inputs)) >= 2**31:
        raise ValueError("depthwise weight gradient exceeds its index domain")
    P = _Ptx()
    P(f".visible .entry {kernel.name}(.param .u64 a0,.param .u64 a1,.param .u64 output) {{",
      ".reg .b32 %r<256>; .reg .b64 %rd<256>; .reg .f32 %f<4>; .reg .pred %p<128>;",
      f".shared .align 4 .b8 partials[{threads // 32 * 4}];",
      "ld.param.u64 %rd0,[a0]; ld.param.u64 %rd1,[a1]; ld.param.u64 %rd2,[output];",
      "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ctaid.y;",
      f"mul.lo.u32 %r3,%r2,{chunk}; add.u32 %r4,%r3,{chunk}; min.u32 %r4,%r4,{terms};",
      "add.u32 %r5,%r3,%r0; mov.f32 %f0,0f00000000;")
    channel, tap = _divmod(P, "%r1", taps)
    ky, kx = _divmod(P, tap or "0", g["KW"])
    P(f"mad.lo.u32 %r6,{ky},{g['dh']},{-g['ph']};",
      f"mad.lo.u32 %r7,{kx or '0'},{g['dw']},{-g['pw']};",
      "accumulate:", "setp.ge.u32 %p0,%r5,%r4; @%p0 bra reduce;")
    image, pixel = _divmod(P, "%r5", output_pixels)
    y, x = _divmod(P, pixel or "0", g["OW"])
    P(f"mad.lo.u32 %r8,{y},{g['sh']},%r6; mad.lo.u32 %r9,{x or '0'},{g['sw']},%r7;",
      f"mad.lo.u32 %r10,{image},{channels},{channel};")
    valid = _both(P, _in_range(P, "%r8", g["H"]), _in_range(P, "%r9", g["W"]))
    P(f"@!{valid} bra next;",
      f"mad.lo.u32 %r11,%r10,{output_pixels},{pixel or '0'};",
      f"mad.lo.u32 %r12,%r10,{g['H']},%r8; mad.lo.u32 %r12,%r12,{g['W']},%r9;",
      "mul.wide.u32 %rd3,%r11,4; add.u64 %rd3,%rd3,%rd0; ld.global.f32 %f1,[%rd3];",
      "mul.wide.u32 %rd4,%r12,4; add.u64 %rd4,%rd4,%rd1; ld.global.f32 %f2,[%rd4];",
      "fma.rn.f32 %f0,%f1,%f2,%f0;",
      "next:", f"add.u32 %r5,%r5,{threads}; bra accumulate;", "reduce:")
    _warp_tree(P.lines, "%f0", "%f1")
    P("and.b32 %r13,%r0,31; shr.u32 %r14,%r0,5; mov.u32 %r15,partials;",
      "mad.lo.u32 %r16,%r14,4,%r15; setp.eq.u32 %p1,%r13,0; @%p1 st.shared.f32 [%r16],%f0; bar.sync 0;",
      "setp.ne.u32 %p1,%r14,0; @%p1 bra done;",
      f"setp.lt.u32 %p1,%r13,{threads // 32}; mad.lo.u32 %r16,%r13,4,%r15; mov.f32 %f0,0f00000000;",
      "@%p1 ld.shared.f32 %f0,[%r16];")
    _warp_tree(P.lines, "%f0", "%f1")
    P(f"mad.lo.u32 %r17,%r2,{elements},%r1; mul.wide.u32 %rd5,%r17,4; add.u64 %rd5,%rd5,%rd2;",
      "setp.eq.u32 %p1,%r0,0; @%p1 st.global.f32 [%rd5],%f0;", "done: ret;", "}")
    return replace(kernel, ptx="\n".join(P.lines) + "\n", grid=(elements, splits, 1), threads=threads)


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
        P(f"mad.lo.u32 {offset},{n},{g['groups'] * g['O'] * g['OH'] * g['OW']},{p or '0'};")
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
        P(f"mul.lo.u32 {image},{n},{g['groups'] * g['C'] * g['H'] * g['W']};")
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


def weight_gradient_splits(gradient_shape, weight_shape, groups=1):
    """Split-K factor that gives conv2d_dw about two CTAs per SM."""
    from .kernels_general import GEMM_TILES, SM_COUNT, choose_tile
    n, o, oh, ow = gradient_shape
    columns = math.prod(weight_shape[1:])
    outputs = o // groups
    bm, bn = GEMM_TILES[choose_tile(groups, outputs, columns)][:2]
    tiles = groups * math.ceil(outputs / bm) * math.ceil(columns / bn)
    terms = n * oh * ow
    return max(1, min(math.ceil(2 * SM_COUNT / tiles), terms // 256))


def geometry(kernel):
    if kernel.op == "conv2d":
        (n, c, h, w), (o, _, kh, kw) = kernel.inputs[:2]
        oh, ow = kernel.output[-2:]
    elif kernel.op == "conv2d_dx":
        (n, o, oh, ow), (_, _, kh, kw) = kernel.inputs
        _, c, h, w = kernel.output
    else:
        (n, o, oh, ow), (_, c, h, w) = kernel.inputs
        kh, kw = kernel.output[-2:]
    a = kernel.attrs
    groups = a.get("groups", 1)
    return {"N": n, "C": c // groups, "H": h, "W": w, "O": o // groups,
            "OH": oh, "OW": ow, "KH": kh, "KW": kw, "groups": groups,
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
    groups = g["groups"]
    weight_size = g["C"] * g["O"] * g["KH"] * g["KW"]
    pointwise = (g["KH"], g["KW"], g["sh"], g["sw"], g["ph"], g["pw"]) == (1, 1, 1, 1, 0, 0)
    if kernel.op == "conv2d":
        batch, M, N, K = g["N"] * groups, g["O"], g["OH"] * g["OW"], g["C"] * g["KH"] * g["KW"]
        A = Strided("a1", K, 1, weight_size if groups > 1 else 0, M)
        B = Strided("a0", 1, N, K*N, N) if pointwise else _ConvInput("a0", g)
        bias = ("a2", "row") if len(kernel.inputs) == 3 else None
    elif kernel.op == "conv2d_dx":
        batch, M, N, K = g["N"] * groups, g["C"], g["H"] * g["W"], g["O"] * g["KH"] * g["KW"]
        group_stride = weight_size if groups > 1 else 0
        if pointwise:
            A, B = Strided("a1", 1, M, group_stride, M), Strided("a0", 1, N, K*N, N)
        else:
            A, B = _ConvWeightT("a1", g), _ConvGradOutput("a0", g)
            A.batch_stride = group_stride
        bias = None
    else:
        # Split-K: chunk z of the N*OH*OW reduction writes partial z of a
        # [splits, O, C, KH, KW] tensor; a following sum_to adds them in order.
        splits = kernel.attrs.get("splits", 1)
        total = g["N"] * g["OH"] * g["OW"]
        batch, M, N, K = splits * groups, g["O"], g["C"] * g["KH"] * g["KW"], math.ceil(total / splits)
        A, B, bias = _GradOutputRows("a0", g), _InputColumns("a1", g), None
        if pointwise:
            B = _GradOutputRows("a1", {**g, "O": g["C"]})
        if groups > 1:
            A.batch_stride = g["O"] * g["OH"] * g["OW"]
            B.batch_stride = g["C"] * g["H"] * g["W"]
            B.batch_period = groups
        if splits > 1:
            A.k_chunk = B.k_chunk = (K, total, splits)
            tile = tile or choose_tile(groups, M, N)
    if groups > 1:
        A.batch_period = groups
    for value in (batch * M * N, M * K, N * K, g["N"] * g["C"] * g["H"] * g["W"], g["N"] * g["O"] * g["OH"] * g["OW"]):
        if value >= 2**31:
            raise ValueError("convolution exceeds the 32-bit index domain of the implicit GEMM")
    params = [f"a{i}" for i in range(len(kernel.inputs))] + ["output"]
    ptx, grid, threads = tiled_gemm(kernel.name, batch, M, N, K, A, B, tile=tile, params=params,
                                    bias=bias, bias_groups=groups)
    return replace(kernel, ptx=ptx, grid=grid, threads=threads)
