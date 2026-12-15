"""Run with PYTHONPATH=. PYTORCH_NO_CUDA_MEMORY_CACHING=1 under compute-sanitizer."""
import ctypes
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

from openassembler.build import Options, compile_paths
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_ragged import _tiled_bag_gradient


def check(driver, directory, kernel, values, expected, *, tokens=None):
    source = directory / (kernel.name + '.ptx')
    source.write_text(kernel.ptx if kernel.ptx.startswith('.version') else
                      '.version 8.7\n.target sm_80\n.address_size 64\n' + kernel.ptx)
    output = directory / kernel.name
    if not output.is_dir():
        assert compile_paths(source, output, Options(no_sass=True)).rc == 0
    module = driver.load((output / 'cubin' / (kernel.name + '.cubin')).read_bytes())
    try:
        fn = driver.function(module, kernel.name)
        inputs = [value.cuda() for value in values]
        actual = torch.empty(kernel.output, dtype=expected.dtype, device='cuda')
        args = [ctypes.c_uint64(x.data_ptr()) for x in [*inputs, actual]]
        if tokens is not None:
            args.append(ctypes.c_uint32(tokens))
        poisons = (float('nan'), -123.5) if expected.is_floating_point() else (0x5a5a, -0x1111)
        for poison in poisons:
            actual.fill_(poison)
            torch.cuda.synchronize()
            driver.launch(fn, kernel.grid, (kernel.threads, 1, 1), args)
            torch.cuda.synchronize()
            # Inputs to this gate are binary fractions. Bag sizes in mean
            # mode can still require a rounded division.
            tolerance = {'atol': 2e-6, 'rtol': 1e-6} if expected.is_floating_point() else {'atol': 0, 'rtol': 0}
            torch.testing.assert_close(actual.cpu(), expected, **tolerance)
    finally:
        driver.unload(module)


def check_grouped_convolution(driver, root):
    cases = []
    for channels, outputs, groups, taps, stride, padding, dilation in (
            (6, 8, 2, 3, 2, 1, 1), (3, 6, 3, 3, 1, 2, 2), (48, 48, 48, 3, 1, 1, 1),
            (7, 7, 7, 3, 1, 0, 2), (9, 9, 9, 3, 2, 1, 1),
            (6, 8, 2, 1, 1, 0, 1)):
        x = torch.randint(-2, 3, (2, channels, 9, 17)).float().requires_grad_()
        weight = torch.randint(-2, 3, (outputs, channels // groups, taps, taps)).float().requires_grad_()
        bias = torch.arange(outputs, dtype=torch.float32)
        attrs = {"groups": groups, "stride": (stride, stride), "padding": (padding, padding),
                 "dilation": (dilation, dilation)}
        y = torch.nn.functional.conv2d(x, weight, bias, **attrs)
        dy = torch.randint(-2, 3, y.shape).float()
        dx, dw = torch.autograd.grad(y, (x, weight), dy)
        for op, inputs, expected in (("conv2d", (x, weight, bias), y), ("conv2d_dx", (dy, weight), dx),
                                     ("conv2d_dw", (dy, x), dw)):
            kernel = emit_kernel(op, [{"shape": list(t.shape)} for t in inputs],
                                 {"shape": list(expected.shape)}, attrs)
            check(driver, root, kernel, inputs, expected)
            cases.append([op, list(x.shape), list(weight.shape), attrs])
            if groups == channels == outputs and (op == 'conv2d_dw' or op == 'conv2d_dx' and stride == 1):
                direct_attrs = {**attrs, "gradient_tile": "depthwise"}
                direct = emit_kernel(op, [{"shape": list(t.shape)} for t in inputs],
                                     {"shape": list(expected.shape)}, direct_attrs)
                check(driver, root, direct, inputs, expected)
                cases.append([op, list(x.shape), list(weight.shape), direct_attrs])

        # Each split owns a contiguous part of the N*OH*OW reduction.
        splits = 3
        columns = torch.nn.functional.unfold(x, weight.shape[-2:], dilation=dilation,
                                              padding=padding, stride=stride)
        terms = x.shape[0] * columns.shape[-1]
        columns = columns.permute(1, 0, 2).reshape(groups, -1, terms)
        grad = dy.permute(1, 0, 2, 3).reshape(groups, -1, terms)
        partials = []
        for z in range(splits):
            chunk = -(-terms // splits)
            sub = slice(z * chunk, (z + 1) * chunk)
            partials.append((grad[..., sub] @ columns[..., sub].transpose(-2, -1)).reshape(weight.shape))
        expected = torch.stack(partials)
        kernel = emit_kernel("conv2d_dw", [{"shape": list(t.shape)} for t in (dy, x)],
                             {"shape": list(expected.shape)}, {**attrs, "splits": splits})
        check(driver, root, kernel, (dy, x), expected)
        cases.append(["conv2d_dw_split", list(x.shape), list(weight.shape), attrs])
        if groups == channels == outputs:
            direct_attrs = {**attrs, "gradient_tile": "depthwise", "splits": splits}
            direct = emit_kernel("conv2d_dw", [{"shape": list(t.shape)} for t in (dy, x)],
                                 {"shape": list(expected.shape)}, direct_attrs)
            check(driver, root, direct, (dy, x), expected)
            cases.append(["conv2d_dw_split", list(x.shape), list(weight.shape), direct_attrs])
    return cases


def main():
    torch.manual_seed(19)
    torch.cuda.init()
    torch.empty(1, device='cuda')
    driver = Driver()
    cases = []
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        cases.extend(check_grouped_convolution(driver, root))
        from openassembler.modelfront.kernels_tensor_bf16 import pack
        for transpose in (False, True):
            bits = [0, 0x80000000, 0x00008000, 0x00008001, 0x00018000, 0x3f808000,
                    0x3f818000, 0xbf808001, 0x7f7f7fff, 0x7f7f8000, 0x7fc12345,
                    0xff800001, 0x7f800000, 0xff800000, 0x00018001]
            x = torch.tensor(bits, dtype=torch.uint32).view(torch.float32).reshape(3, 5)
            values = torch.tensor([0, -32768, 0, 1, 2, 0x3f80, 0x3f82, -16511, 0x7f7f,
                                   0x7f80, 0x7fc0, -64, 0x7f80, -128, 2], dtype=torch.int16).reshape(3, 5)
            if transpose:
                values = values.T
            expected = torch.zeros((7, 8), dtype=torch.int16)
            expected[:values.shape[0], :values.shape[1]] = values
            stage = pack((3, 5), (7, 8), transpose, 'a0', 'output')
            kernel = SimpleNamespace(name=stage.name, ptx=stage.ptx, output=(7, 8),
                                     grid=stage.launch['grid'], threads=stage.launch['threads'])
            check(driver, root, kernel, (x,), expected)
            cases.append(['pack_bf16_rne', [3, 5], [7, 8], transpose])
        for rows, width in [(7, 4097), (64, 27648)]:
            x = torch.randint(-2, 3, (rows, width)).float()
            kernel = emit_kernel('sum_to', [{'shape': [rows, width]}], {'shape': [rows, 1]})
            check(driver, root, kernel, [x], x.sum(dim=1, keepdim=True))
            cases.append(['sum_to', rows, width])
        for shape in [(3, 7, 11, 131), (16, 48, 48, 48)]:
            x = torch.randint(-2, 3, shape).float()
            kernel = emit_kernel('sum_to', [{'shape': list(shape)}], {'shape': [1, shape[1], 1, 1]})
            check(driver, root, kernel, [x], x.sum(dim=(0, 2, 3), keepdim=True))
            cases.append(['sum_to_channels', *shape])
        for shape, channels, tile in [((8, 33, 16, 17), 37, '32x32'), ((16, 48, 23, 27), 96, '64x64')]:
            x = torch.randint(-2, 3, shape).float()
            w = torch.randint(-2, 3, (channels, shape[1], 1, 1)).float()
            y = torch.nn.functional.conv2d(x, w)
            attrs = {'stride': [1, 1], 'padding': [0, 0], 'dilation': [1, 1], 'forward_tile': tile}
            kernel = emit_kernel('conv2d', [{'shape': list(t.shape)} for t in (x, w)], {'shape': list(y.shape)}, attrs)
            check(driver, root, kernel, [x, w], y)
            cases.append(['conv2d_tuned_pointwise', list(shape), channels])
        rows, width = 3, 16385
        x = torch.randint(-2, 3, (rows, width)).float()
        spec = {'shape': [rows, width]}
        kernel = emit_kernel('layernorm', [spec], spec, {'wide_row_threads': 1024})
        check(driver, root, kernel, [x], torch.nn.functional.layer_norm(x, (width,)))
        cases.append(['layernorm_wide_tuned', rows, width])
        shape = (2, 5, 7, 9)
        x = torch.randint(-2, 3, shape).float()
        scale, bias, shift = [torch.randint(-2, 3, (1, shape[1], 1, 1)).float() for _ in range(3)]
        for op, inputs, expected in (
            ('broadcast_affine', [x, scale, bias], x*scale + bias),
            ('broadcast_center_affine', [x, scale, bias, shift], (x + shift)*scale + bias),
        ):
            kernel = emit_kernel(op, [{'shape': list(t.shape)} for t in inputs], {'shape': list(shape)})
            check(driver, root, kernel, inputs, expected)
            cases.append([op, list(shape)])
        for m, n, k in [(3, 5, 16), (33, 35, 32), (33, 35, 33), (2048, 2048, 2048)]:
            x, w = [torch.randint(-2, 3, (rows, k)).float() for rows in (m, n)]
            kernel = emit_kernel('linear', [{'shape': list(t.shape)} for t in (x, w)], {'shape': [m, n]})
            check(driver, root, kernel, [x, w], x @ w.T)
            cases.append(['linear', m, n, k])
        m, n, k = 65, 67, 48
        x, w = [torch.randint(-2, 3, (rows, k)).float() for rows in (m, n)]
        bias = torch.arange(n, dtype=torch.float32)
        kernel = emit_kernel('linear', [{'shape': list(t.shape)} for t in (x, w, bias)],
                             {'shape': [m, n]}, {'forward_tile': '64x64', 'vector_loads': True})
        for offset_a, offset_b in [(0, 0), (1, 0), (0, 3), (2, 1)]:
            values = []
            for value, offset in ((x, offset_a), (w, offset_b)):
                storage = torch.empty(value.numel() + offset, device='cuda')
                view = storage[offset:].view(value.shape)
                view.copy_(value)
                values.append(view)
            check(driver, root, kernel, [*values, bias], x @ w.T + bias)
            cases.append(['linear_vector_loads', m, n, k, offset_a, offset_b])
        for mode in ('sum', 'mean'):
            for last in (False, True):
                for count in (0, 4, 79):
                    vocab, width = 67, 65
                    ids = torch.randint(0, vocab, (count,))
                    ids[::3] = 1
                    starts = [0, 0, min(37, count), count]
                    offsets = torch.tensor(starts + ([count] if last else []))
                    dy = torch.randint(-7, 8, (len(starts), width)).float() / 8
                    expected = torch.zeros(vocab, width)
                    for bag, (a, b) in enumerate(zip(starts, starts[1:] + [count])):
                        for row in ids[a:b]:
                            expected[row] += dy[bag] / (b - a) if mode == 'mean' else dy[bag]
                    kernel = _tiled_bag_gradient(((17,), tuple(offsets.shape), tuple(dy.shape)),
                                                 (vocab, width), {'mode': mode, 'include_last_offset': last})
                    check(driver, root, kernel, [ids, offsets, dy], expected, tokens=count)
                    cases.append(['embedding_bag_grad', mode, last, count])
    print(json.dumps({'device': torch.cuda.get_device_name(), 'passed': cases}))


if __name__ == '__main__':
    main()
