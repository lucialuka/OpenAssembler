"""Custom convolution-side kernels for an image classifier.

``depthwise_conv3x3`` is the kind of operator a model repository often hand-writes because
the framework route does not offer it (OpenAssembler's model compiler supports ``Conv2d``
with ``groups=1`` only).
"""
from openassembler.pyfront import Array, f32, i32, kernel
from openassembler.pyfront import ctaid_x, ntid_x, tid_x


@kernel
def depthwise_conv3x3(x: Array(f32), weight: Array(f32), bias: Array(f32), out: Array(f32),
                      batch: i32, channels: i32, height: i32, width: i32):
    """3x3 depthwise convolution, stride 1, zero padding 1. x/out are NCHW, weight is [C, 3, 3].

    One thread per output element; launch ceil(batch*channels*height*width / block) blocks.
    """
    i = ctaid_x() * ntid_x() + tid_x()
    plane_size = height * width
    if i < batch * channels * plane_size:
        px = i % width
        py = (i // width) % height
        plane = i // plane_size                 # which (image, channel) plane this element is in
        c = plane % channels
        acc = bias[c]
        for ky in range(0, 3):
            for kx in range(0, 3):
                yy = py + ky - 1
                xx = px + kx - 1
                if yy >= 0 and yy < height and xx >= 0 and xx < width:
                    acc = acc + x[plane * plane_size + yy * width + xx] * weight[c * 9 + ky * 3 + kx]
        out[i] = acc


@kernel
def channel_affine_relu(x: Array(f32), scale: Array(f32), shift: Array(f32), out: Array(f32),
                        total: i32, channels: i32, plane_size: i32):
    """out = relu(x * scale[c] + shift[c]) for NCHW data (a folded inference-time BatchNorm)."""
    i = ctaid_x() * ntid_x() + tid_x()
    if i < total:
        c = (i // plane_size) % channels
        v = x[i] * scale[c] + shift[c]
        if v < 0.0:
            v = 0.0
        out[i] = v
