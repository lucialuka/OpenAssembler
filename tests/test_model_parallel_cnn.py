"""Native arithmetic for implicit-GEMM convolutions and NCHW reductions.

Each kernel runs on the PTX interpreter, on OA-scheduled SASS and on SASS
with poisoned registers (all three must agree bit-for-bit), and is compared
with an independent float64 reference.
"""
import itertools
import math

import pytest

from openassembler.modelfront.kernels import emit_kernel
from tests.test_model_kernels import run


def attrs(stride=1, padding=1, dilation=1):
    return {'stride': [stride] * 2, 'padding': [padding] * 2, 'dilation': [dilation] * 2}


def output_size(shape_x, shape_w, a):
    (_, _, h, w), (_, _, kh, kw) = shape_x, shape_w
    (sh, sw), (ph, pw), (dh, dw) = a['stride'], a['padding'], a['dilation']
    return (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1, (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1


def taps(shape_x, shape_w, a):
    """Yield (n, o, y, x, c, r, s, iy, ix) for every in-bounds product."""
    n, c, h, w = shape_x
    o, _, kh, kw = shape_w
    (sh, sw), (ph, pw), (dh, dw) = a['stride'], a['padding'], a['dilation']
    oh, ow = output_size(shape_x, shape_w, a)
    for b, k, y, x, ci, r, s in itertools.product(range(n), range(o), range(oh), range(ow),
                                                   range(c), range(kh), range(kw)):
        iy, ix = y * sh - ph + r * dh, x * sw - pw + s * dw
        if 0 <= iy < h and 0 <= ix < w:
            yield b, k, y, x, ci, r, s, iy, ix


CASES = [
    ((2, 3, 9, 11), (4, 3, 3, 3), attrs()),
    ((2, 3, 9, 11), (4, 3, 3, 3), attrs(stride=2)),
    ((1, 2, 8, 9), (3, 2, 3, 3), attrs(padding=2, dilation=2)),
    ((2, 4, 7, 5), (5, 4, 1, 1), attrs(padding=0)),
    ((1, 5, 6, 6), (3, 5, 2, 3), attrs(stride=2, padding=0)),
]


@pytest.mark.parametrize('shape_x,shape_w,a', CASES)
def test_implicit_gemm_convolution_forward_dx_and_dw(shape_x, shape_w, a):
    n, c, h, w = shape_x
    o, _, kh, kw = shape_w
    oh, ow = output_size(shape_x, shape_w, a)
    shape_y = (n, o, oh, ow)
    x = [((i * 7) % 13 - 6) * .125 for i in range(math.prod(shape_x))]
    wt = [((i * 5) % 11 - 5) * .25 for i in range(math.prod(shape_w))]
    bias = [(i % 3 - 1) * .5 for i in range(o)]
    gy = [((i * 3) % 7 - 3) * .0625 for i in range(math.prod(shape_y))]
    y_ref, dx_ref, dw_ref = [0.0] * len(gy), [0.0] * len(x), [0.0] * len(wt)
    for b, k, oy, ox, ci, r, s, iy, ix in taps(shape_x, shape_w, a):
        yi = ((b * o + k) * oh + oy) * ow + ox
        xi = ((b * c + ci) * h + iy) * w + ix
        wi = ((k * c + ci) * kh + r) * kw + s
        y_ref[yi] += wt[wi] * x[xi]
        dx_ref[xi] += gy[yi] * wt[wi]
        dw_ref[wi] += gy[yi] * x[xi]
    y_ref = [value + bias[(i // (oh * ow)) % o] for i, value in enumerate(y_ref)]

    spec = lambda shape: {'shape': list(shape)}
    forward = emit_kernel('conv2d', [spec(shape_x), spec(shape_w), spec([o])], spec(shape_y), a)
    dx = emit_kernel('conv2d_dx', [spec(shape_y), spec(shape_w)], spec(shape_x), a)
    dw = emit_kernel('conv2d_dw', [spec(shape_y), spec(shape_x)], spec(shape_w), a)
    for kernel in (forward, dx, dw):
        assert kernel.name.startswith('oa_conv_') and kernel.threads == 256
        assert 'fma.rn.f32' in kernel.ptx
    assert run(forward, [x, wt, bias]) == pytest.approx(y_ref, rel=1e-5, abs=1e-5)
    assert run(dx, [gy, wt]) == pytest.approx(dx_ref, rel=1e-5, abs=1e-5)
    assert run(dw, [gy, x]) == pytest.approx(dw_ref, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize('splits', [2, 3, 7])
def test_split_k_weight_gradient_partials_sum_to_the_full_gradient(splits):
    shape_x, shape_w, a = (2, 3, 9, 11), (4, 3, 3, 3), attrs(stride=2)
    n, c, h, w = shape_x
    o, _, kh, kw = shape_w
    oh, ow = output_size(shape_x, shape_w, a)
    shape_y = (n, o, oh, ow)
    x = [((i * 7) % 13 - 6) * .125 for i in range(math.prod(shape_x))]
    gy = [((i * 3) % 7 - 3) * .0625 for i in range(math.prod(shape_y))]
    chunk = -(-(n * oh * ow) // splits)
    partials = [[0.0] * math.prod(shape_w) for _ in range(splits)]
    for b, k, oy, ox, ci, r, s, iy, ix in taps(shape_x, shape_w, a):
        term = (b * oh + oy) * ow + ox
        partials[term // chunk][((k * c + ci) * kh + r) * kw + s] += (
            gy[((b * o + k) * oh + oy) * ow + ox] * x[((b * c + ci) * h + iy) * w + ix])
    spec = lambda shape: {'shape': list(shape)}
    kernel = emit_kernel('conv2d_dw', [spec(shape_y), spec(shape_x)], spec((splits, *shape_w)),
                         {**a, 'splits': splits})
    assert kernel.grid[2] == splits
    expected = [value for partial in partials for value in partial]
    assert run(kernel, [gy, x]) == pytest.approx(expected, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize('shape,out', [([2, 12, 23, 29], [1, 12, 1, 1]), ([2, 12, 23, 29], [2, 12, 1, 1]),
                                       ([3, 12, 23, 29], [1, 12, 1, 1]), ([2, 12, 23, 29], [1, 1, 1, 1]),
                                       ([2, 12, 23, 29], [2, 12, 23, 1])])
def test_every_nchw_reduction_geometry_uses_a_parallel_reduction(shape, out):
    kernel = emit_kernel('sum_to', [{'shape': shape}], {'shape': out})
    assert kernel.name.split('_')[1] in ('column', 'warp', 'block')
    assert kernel.output == tuple(out) and kernel.attrs == {}


@pytest.mark.parametrize("channels,outputs,groups,taps,geometry", [
    (6, 8, 2, 3, attrs(stride=2)),
    (3, 6, 3, 3, attrs(padding=2, dilation=2)),
    (3, 3, 3, 3, attrs(padding=0)),
    (6, 8, 2, 1, attrs(padding=0)),
])
def test_grouped_convolution_launches_and_gradients(channels, outputs, groups, taps, geometry):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(17)
    x = torch.randint(-3, 4, (2, channels, 5, 8), generator=generator).double().requires_grad_()
    weight = torch.randint(-3, 4, (outputs, channels // groups, taps, taps),
                           generator=generator).double().requires_grad_()
    bias = torch.arange(outputs, dtype=torch.float64).requires_grad_()
    config = {**geometry, "groups": groups}
    y = torch.nn.functional.conv2d(x, weight, bias, **config)
    dy = torch.randint(-2, 3, y.shape, generator=generator).double()
    dx, dw = torch.autograd.grad(y, (x, weight), dy)
    phases = [
        ("conv2d", [x, weight, bias], y),
        ("conv2d_dx", [dy, weight], dx),
        ("conv2d_dw", [dy, x], dw),
    ]
    for op, inputs, expected in phases:
        kernel = emit_kernel(op, [{"shape": list(t.shape)} for t in inputs],
                             {"shape": list(expected.shape)}, config)
        assert run(kernel, [t.flatten().tolist() for t in inputs]) == expected.flatten().tolist(), op

    # A nondivisible split checks both the group index and the final K tail.
    kernel = emit_kernel("conv2d_dw", [{"shape": list(t.shape)} for t in (dy, x)],
                         {"shape": [3, *weight.shape]}, {**config, "splits": 3})
    partials = run(kernel, [t.flatten().tolist() for t in (dy, x)])
    assert torch.tensor(partials, dtype=torch.float64).reshape(3, *weight.shape).sum(0).equal(dw)


def test_grouped_grid_flattens_beyond_cuda_z_limit():
    kernel = emit_kernel("conv2d", [{"shape": [32768, 4, 1, 1]}, {"shape": [4, 2, 1, 1]}],
                         {"shape": [32768, 4, 1, 1]}, {**attrs(padding=0), "groups": 2})
    assert kernel.grid == (65536, 1, 1)
    assert "%ctaid.z" not in kernel.ptx
