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


def check(driver, directory, kernel, values, expected, *, tokens=None, cubin=None, index_status=None,
          equal_nan=False, check_zero_sign=False, rate=None, updated_parameter=None):
    if cubin is None:
        source = directory / (kernel.name + '.ptx')
        source.write_text(kernel.ptx if kernel.ptx.startswith('.version') else
                          '.version 8.7\n.target sm_80\n.address_size 64\n' + kernel.ptx)
        output = directory / kernel.name
        if not output.is_dir():
            assert compile_paths(source, output, Options(no_sass=True)).rc == 0
        cubin = output / 'cubin' / (kernel.name + '.cubin')
    module = driver.load(cubin.read_bytes())
    try:
        fn = driver.function(module, kernel.name)
        inputs = [value.cuda() for value in values]
        actual = torch.empty(kernel.output, dtype=expected.dtype, device='cuda')
        args = [ctypes.c_uint64(x.data_ptr()) for x in [*inputs, actual]]
        if tokens is not None:
            args.append(ctypes.c_uint32(tokens))
        if index_status is not None:
            status = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            args.append(ctypes.c_uint64(status.data_ptr()))
        if rate is not None:
            args.append(ctypes.c_float(rate))
        original = inputs[-1].clone() if updated_parameter is not None else None
        poisons = (float('nan'), -123.5) if expected.is_floating_point() else (0x5a5a, -0x1111)
        if expected.dtype == torch.bool:
            poisons = (True, False)
        for poison in poisons:
            actual.fill_(poison)
            if original is not None:
                inputs[-1].copy_(original)
            torch.cuda.synchronize()
            driver.launch(fn, kernel.grid, (kernel.threads, 1, 1), args, smem=getattr(kernel, 'smem', 0))
            torch.cuda.synchronize()
            # Inputs to this gate are binary fractions. Bag sizes in mean
            # mode can still require a rounded division.
            tolerance = {'atol': 2e-6, 'rtol': 1e-6} if expected.is_floating_point() else {'atol': 0, 'rtol': 0}
            if index_status is not None:
                assert status.item() == index_status
                status.zero_()
            result = actual.cpu()
            torch.testing.assert_close(result, expected, equal_nan=equal_nan or index_status == 1, **tolerance)
            if check_zero_sign:
                zeros = expected == 0
                torch.testing.assert_close(result[zeros].view(torch.int32), expected[zeros].view(torch.int32))
            if updated_parameter is not None:
                torch.testing.assert_close(inputs[-1].cpu().view(torch.int32), updated_parameter.view(torch.int32))
        return result
    finally:
        driver.unload(module)


def check_tiled_mse(driver, root):
    from openassembler.modelfront.kernels_mse import MSE_TILE, mse_partial_spec

    cases = []
    for count, offsets, nonfinite in [(16384, (0, 0), False), (16385, (0, 0), False),
                                       (65793, (1, 0), False), (65793, (0, 3), True)]:
        spec = {'shape': [count]}
        values = [torch.randint(-8, 9, (count,)).float() / 8 for _ in offsets]
        if nonfinite:
            values[0][0], values[1][-1] = float('inf'), float('nan')
        inputs = []
        for value, offset in zip(values, offsets):
            storage = torch.full((count + offset,), float('nan'), device='cuda')
            view = storage[offset:]
            view.copy_(value)
            inputs.append(view)
        sums = torch.stack([chunk.sum() for chunk in (values[0] - values[1]).square().split(MSE_TILE)])
        partials = mse_partial_spec(count)
        check(driver, root, emit_kernel('mse_partials', [spec] * 2, partials), inputs, sums, equal_nan=nonfinite)
        final = emit_kernel('mse_finish', [partials], {'shape': []}, {'count': count})
        check(driver, root, final, (sums,), (values[0] - values[1]).square().mean(), equal_nan=nonfinite)
        cases.extend([['mse_partials', count, offsets], ['mse_finish', count]])
    return cases


def check_tf32_mma(driver, root):
    from openassembler.emu.tensor import a_rc_k8_tf32, b_rc_k8_tf32, c_rc

    left = torch.randint(-5, 6, (16, 8)).float() / 8
    right = torch.randint(-5, 6, (8, 8)).float() / 8
    accum = torch.randint(-5, 6, (16, 8)).float() / 8

    def fragment(matrix, coordinates, width):
        return torch.stack([torch.stack([matrix[coordinates(lane, i)] for i in range(width)]) for lane in range(32)])

    expected = fragment(accum + 2 * (left @ right), c_rc, 4)
    kernel = SimpleNamespace(name='oa_check_tf32_mma', output=(32, 4), grid=(1, 1, 1), threads=32, ptx='''
.visible .entry oa_check_tf32_mma(.param .u64 A,.param .u64 B,.param .u64 C,.param .u64 output) {
 .reg .b32 %r<8>; .reg .b64 %d<10>; .reg .f32 %f<12>;
 ld.param.u64 %d0,[A]; ld.param.u64 %d1,[B]; ld.param.u64 %d2,[C]; ld.param.u64 %d3,[output];
 mov.u32 %r0,%tid.x; mul.wide.u32 %d4,%r0,16; mul.wide.u32 %d5,%r0,8;
 add.u64 %d6,%d0,%d4; add.u64 %d7,%d1,%d5; add.u64 %d8,%d2,%d4; add.u64 %d9,%d3,%d4;
 ld.global.v2.f32 {%f0,%f1},[%d6]; ld.global.v2.f32 {%f2,%f3},[%d6+8];
 ld.global.v2.f32 {%f4,%f5},[%d7];
 ld.global.v2.f32 {%f6,%f7},[%d8]; ld.global.v2.f32 {%f8,%f9},[%d8+8];
 mov.b32 %r1,%f0; mov.b32 %r2,%f1; mov.b32 %r3,%f2; mov.b32 %r4,%f3;
 mov.b32 %r5,%f4; mov.b32 %r6,%f5;
 mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
   {%f6,%f7,%f8,%f9},{%r1,%r2,%r3,%r4},{%r5,%r6},{%f6,%f7,%f8,%f9};
 mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
   {%f6,%f7,%f8,%f9},{%r1,%r2,%r3,%r4},{%r5,%r6},{%f6,%f7,%f8,%f9};
 st.global.v2.f32 [%d9],{%f6,%f7}; st.global.v2.f32 [%d9+8],{%f8,%f9}; ret;
}
''')
    check(driver, root, kernel, (fragment(left, a_rc_k8_tf32, 4), fragment(right, b_rc_k8_tf32, 2),
                                 fragment(accum, c_rc, 4)), expected)
    return [['mma', 'm16n8k8', 'tf32', 'dense']]


def check_tf32_projection(driver, root):
    from openassembler.modelfront.kernels_tensor_tf32 import pack_tf32_parts, tf32x3_product

    inputs, packed = [], []
    for rows in (61, 63):
        matrix = torch.randint(-5, 6, (rows, 127)).float() / 8
        padded = torch.nn.functional.pad(matrix, (0, 1, 0, 64 - rows))
        parts = torch.stack((padded, torch.zeros_like(padded)))
        check(driver, root, pack_tf32_parts(rows, 127, 64, 128), (matrix,), parts)
        packed.append(parts)
        inputs.append(padded)
    check(driver, root, tf32x3_product(64, 64, 128), packed, inputs[0] @ inputs[1].T)
    return [['pack_tf32_pair', [61, 127]], ['pack_tf32_pair', [63, 127]], ['tf32x3', [64, 64, 128]]]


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


def check_attention_products(driver, root):
    cases = []
    q = torch.randint(-4, 5, (6, 35, 40)).float() / 8
    k = torch.randint(-4, 5, (2, 1, 67, 40)).float() / 8
    v = torch.randint(-4, 5, (2, 1, 67, 23)).float() / 8
    scores = (q @ k.flatten(0, 1).repeat_interleave(3, dim=0).transpose(-2, -1)) / 4
    values = scores.tril() @ v.flatten(0, 1).repeat_interleave(3, dim=0)
    for causal in (False, True):
        expected = scores.tril() if causal else scores
        kernel = emit_kernel('attention_scores', [{'shape': list(t.shape)} for t in (q, k)],
                             {'shape': list(expected.shape)},
                             {'repeat': 3, 'tile': '32x32', 'scale': 0.25, 'causal': causal})
        check(driver, root, kernel, (q, k), expected)
        cases.append(['attention_scores', list(q.shape), list(k.shape), causal])
    kernel = emit_kernel('attention_values', [{'shape': list(t.shape)} for t in (scores, v)],
                         {'shape': list(values.shape)}, {'repeat': 3, 'tile': '64x64'})
    check(driver, root, kernel, (scores.tril(), v), values)
    cases.append(['attention_values', list(scores.shape), list(v.shape)])
    return cases


def check_bf16_tiles(driver, root):
    from openassembler.modelfront.kernels_tensor import TensorRecipe, build_tensor_kernels
    from openassembler.modelfront.kernels_tensor_batched import batched_stage
    from openassembler.modelfront.kernels_tensor_bf16 import emit_bf16_recipe, transpose_pack

    x = torch.randn(2, 65, 97)
    stage = transpose_pack((65, 97), (128, 128), 'a0', 'output')
    stage = batched_stage(stage, 2, [65 * 97 * 4, 128 * 128 * 2])
    expected = torch.zeros(2, 128, 128, dtype=torch.bfloat16)
    expected[:, :97, :65] = x.transpose(-1, -2)
    kernel = SimpleNamespace(name=stage.name, ptx=stage.ptx, output=tuple(expected.shape),
                             grid=stage.launch['grid'], threads=stage.launch['threads'])
    check(driver, root, kernel, (x,), expected.view(torch.int16))
    cases = [['pack_bf16_rne_batch', [2, 65, 97], [2, 128, 128]]]
    m, n, k = 512, 1024, 4096
    a = torch.randint(-4, 5, (m, k)).to(torch.bfloat16)
    b = torch.randint(-4, 5, (n, k)).to(torch.bfloat16)
    recipe = emit_bf16_recipe('linear', [{'shape': [m, k]}, {'shape': [n, k]}], {'shape': [m, n]},
                             tiled=True)
    stage, = (stage for stage in recipe.stages if stage.gemm_plan is not None)
    assert recipe.signature['policy'] == 'tile64_reuse_direct_early'
    record = build_tensor_kernels(root, [TensorRecipe(recipe.name, recipe.op, {}, {}, (stage,))],
                                  sass_listings=False)[stage.name]
    kernel = SimpleNamespace(name=stage.name, output=(m, n), grid=stage.launch['grid'],
                             threads=stage.launch['threads'], smem=stage.launch['smem'])
    check(driver, root, kernel, (a, b), a.float() @ b.float().T, cubin=root / record['module'])
    cases.append(['bf16_gemm', m, n, k, recipe.signature['policy']])
    return cases


def check_gather(driver, root):
    cases = []
    x = torch.randint(-8, 9, (4, 11, 17))
    index = torch.randint(11, (3, 5, 13))
    broken = index.clone()
    broken[0, 0, 0], broken[-1, -1, -1] = -1, 1 << 32
    for dtype, value in (('f32', x.float() / 8), ('i64', x * (1 << 33)), ('bool', x > 0)):
        output = {'shape': list(index.shape), 'dtype': dtype}
        specs = [{'shape': list(x.shape), 'dtype': dtype}, {'shape': list(index.shape), 'dtype': 'i64'}]
        kernel = emit_kernel('gather', specs, output, {'dim': 1})
        expected = value.gather(1, index)
        check(driver, root, kernel, (value, index), expected, index_status=0)
        expected[0, 0, 0] = expected[-1, -1, -1] = float('nan') if dtype == 'f32' else 0
        check(driver, root, kernel, (value, broken), expected, index_status=1)
        cases.extend([['gather', dtype, 'valid'], ['gather', dtype, 'invalid']])
    for shape, ids, axis, opts in (
            ((4, 11, 17), index, 1, {}),
            ((64, 257), torch.randint(257, (64, 137)), 1, {'shared_fiber': True}),
            ((13, 33, 35), torch.randint(33, (13, 17, 35)), 1, {'shared_columns': 8}),
            ((171, 1536), torch.randint(171, (29, 1536)), 0, {'shared_columns': 8, 'column_unroll': 4}),
            ((64, 197, 64), torch.randint(197, (64, 131, 64)), 1, {'shared_columns': 8, 'column_unroll': 4})):
        seed = torch.randint(-8, 9, ids.shape).float() / 8
        expected = torch.zeros(shape).scatter_add_(axis, ids, seed)
        kernel = emit_kernel('gather_backward', [{'shape': list(ids.shape)}, {'shape': list(ids.shape), 'dtype': 'i64'}],
                             {'shape': shape}, {'dim': axis, **opts})
        check(driver, root, kernel, (seed, ids), expected)
        cases.append(['gather_backward', list(shape), list(ids.shape), opts])
    return cases


def check_index_select(driver, root):
    shape, picks, axis = (4, 67, 129), 73, 1
    index = torch.arange(picks) % shape[axis]
    index[::2] -= shape[axis]
    broken = index.clone()
    broken[0], broken[-1] = -(1 << 63), 1 << 32
    selections = (shape[0], picks, shape[2])
    opts = {'dim': axis, 'wrap_negative': True}
    index_spec = {'shape': (picks,), 'dtype': 'i64'}
    samples = torch.randint(-8, 9, shape)
    cases = []
    for dtype, value in (('f32', samples.float() / 8), ('i64', samples * (1 << 33)), ('bool', samples > 0)):
        kernel = emit_kernel('index_select', [{'shape': shape, 'dtype': dtype}, index_spec],
                             {'shape': selections, 'dtype': dtype}, opts)
        expected = value[:, index, :]
        check(driver, root, kernel, (value, index), expected, index_status=0)
        expected[:, (0, -1), :] = float('nan') if dtype == 'f32' else 0
        check(driver, root, kernel, (value, broken), expected, index_status=1)
        cases.extend([['index_select', dtype, 'valid'], ['index_select', dtype, 'invalid']])
    words = (picks + 31) // 32
    mask_spec = {'shape': (shape[axis], words + 1), 'dtype': 'i64'}
    mask = torch.zeros(mask_spec['shape'], dtype=torch.int64)
    for position, value in enumerate(broken.tolist()):
        if -shape[axis] <= value < shape[axis]:
            mask[value % shape[axis], 0] |= 1 << (position // 32)
            mask[value % shape[axis], 1 + position // 32] |= 1 << (position % 32)
    kernel = emit_kernel('index_select_mask', [index_spec], mask_spec, {'wrap_negative': True})
    check(driver, root, kernel, (broken,), mask)
    cases.append(['index_select_mask', list(mask.shape)])
    seed = torch.randint(-8, 9, selections).float() / 8
    expected = torch.zeros(shape)
    expected.index_add_(axis, index[1:-1] % shape[axis], seed[:, 1:-1, :])
    for mapped in (False, True):
        specs, inputs = [{'shape': selections}, index_spec], (seed, broken)
        if mapped:
            specs.append(mask_spec)
            inputs = (*inputs, mask)
        kernel = emit_kernel('index_select_backward', specs, {'shape': shape}, opts)
        check(driver, root, kernel, inputs, expected)
        cases.append(['index_select_backward', list(shape), mapped])
    return cases


def check_wide_gather(driver, root):
    cases = []
    for width in (8192, 8193):
        shape = (4, 9, width)
        index = torch.randint(width, (4, 9, 13))
        seed = torch.randint(-8, 9, index.shape).float() / 8
        index[0, 0, :5] = torch.tensor([width - 1, 1 << 32, width - 1, -(1 << 32), width - 1])
        seed[0, 0, :5] = torch.tensor([1e20, 17, -1e20, 19, 1])
        valid = (index >= 0) & (index < width)
        expected = torch.zeros(shape).scatter_add_(-1, index.masked_fill(~valid, 0), seed.masked_fill(~valid, 0))
        kernel = emit_kernel('gather_backward', [{'shape': list(index.shape)},
                                                 {'shape': list(index.shape), 'dtype': 'i64'}],
                             {'shape': shape}, {'dim': -1, 'wide_fiber': True})
        check(driver, root, kernel, (seed, index), expected)
        cases.append(['gather_backward_wide', list(shape), list(index.shape)])
    return cases


def check_selected_input_gradient(driver, root):
    from openassembler.modelfront.kernels_selected_backward import nonfinite_tile_shape

    grad = torch.zeros(2, 1025)
    grad[:, [1, 3, 5]] = 1
    index = torch.tensor([[5, 3, 1, 1, 1 << 32], [3, 5, 1, -1, 5]])
    weight = torch.zeros(1025, 5)
    weight[[1, 3, 5], 0] = torch.tensor([1e20, -1e20, 1])
    flags = torch.tensor([False, False])
    flag_spec = {'shape': nonfinite_tile_shape(weight.shape), 'dtype': 'bool'}
    weight_spec = {'shape': list(weight.shape)}
    scan = emit_kernel('nonfinite_tiles', [weight_spec], flag_spec)
    derivative = emit_kernel('linear_dx_selected', [{'shape': list(grad.shape)}, weight_spec,
                                                     {'shape': list(index.shape), 'dtype': 'i64'}, flag_spec],
                             {'shape': [2, 5]})
    expected = torch.tensor([[1., 0., 0., 0., 0.]]).expand(2, 5).clone()
    check(driver, root, scan, (weight,), flags)
    check(driver, root, derivative, (grad, weight, index, flags), expected)
    compact = torch.tensor([-1020, 3, -1024, 1, 1 << 32])
    shared_dx = emit_kernel('linear_dx_selected', [{'shape': list(grad.shape)}, weight_spec,
                                                    {'shape': list(compact.shape), 'dtype': 'i64'}, flag_spec],
                            {'shape': [2, 5]}, {'wrap_negative': True})
    check(driver, root, shared_dx, (grad, weight, compact, flags), expected)
    weight[-1, -2:] = torch.tensor([float('inf'), float('nan')])
    flags[-1] = True
    expected[:, -2:] = float('nan')
    check(driver, root, scan, (weight,), flags)
    check(driver, root, derivative, (grad, weight, index, flags), expected, equal_nan=True)
    check(driver, root, shared_dx, (grad, weight, compact, flags), expected, equal_nan=True)
    return [['nonfinite_tiles', 'finite'], ['linear_dx_selected', 'sparse'],
            ['linear_dx_selected', 'shared signed vector'], ['nonfinite_tiles', 'nonfinite tile tail'],
            ['linear_dx_selected', 'dense fallback'], ['linear_dx_selected', 'shared vector dense fallback']]


def check_selected_weight_gradient(driver, root):
    from openassembler.modelfront.kernels_selected_backward import nonfinite_tile_shape, nonzero_row_shape

    grad = torch.zeros(35, 5)
    features = torch.zeros(35, 3)
    grad[[1, 31, 34], 0] = 1
    grad[34, 4] = 2
    features[[1, 31, 34], 0] = torch.tensor([1e20, -1e20, 1])
    flags = torch.tensor([False])
    mask = torch.tensor([[2 + (1 << 31), 0, 0, 0, 0], [4, 0, 0, 0, 4]])
    grad_spec, feature_spec = {'shape': list(grad.shape)}, {'shape': list(features.shape)}
    mask_spec = {'shape': nonzero_row_shape(grad.shape), 'dtype': 'i64'}
    flag_spec = {'shape': nonfinite_tile_shape(features.shape), 'dtype': 'bool'}
    scan = emit_kernel('nonfinite_tiles', [feature_spec], flag_spec)
    rows = emit_kernel('nonzero_rows', [grad_spec], mask_spec)
    derivative = emit_kernel('linear_dw_selected', [grad_spec, feature_spec, mask_spec, flag_spec], {'shape': [5, 3]})
    expected = torch.zeros(5, 3)
    expected[0, 0], expected[-1, 0] = 1., 2.
    check(driver, root, rows, (grad,), mask)
    check(driver, root, derivative, (grad, features, mask, flags), expected)
    features[33, -2:] = torch.tensor([float('inf'), float('nan')])
    flags[0] = True
    expected[:, -2:] = float('nan')
    check(driver, root, scan, (features,), flags)
    check(driver, root, derivative, (grad, features, mask, flags), expected, equal_nan=True)
    return [['nonzero_rows', 'partial group'], ['linear_dw_selected', 'sparse'],
            ['nonfinite_tiles', 'feature NaN and infinity'], ['linear_dw_selected', 'dense fallback']]


def check_expanded_weight_gradient(driver, root):
    features = torch.ones(37, 19)
    features[36, 0] = float('nan')
    features[11, -1] = float('inf')
    flags = (~features.isfinite()).any(0)
    flag_spec = {'shape': [19], 'dtype': 'bool'}
    kernel = emit_kernel('nonfinite_columns', [{'shape': list(features.shape)}], flag_spec)
    check(driver, root, kernel, (features,), flags)

    picks, width = 9, 23
    compact = torch.randint(-8, 9, (picks, 19)).float() / 8
    mask = torch.zeros(width, 1, dtype=torch.int64)
    mask[1, 0], mask[width - 1, 0] = (1 << 2) | (1 << 4), 1 << 8
    result = torch.zeros(width, 19)
    result[:, flags] = float('nan')
    result[1], result[-1] = compact[2], compact[-1]
    kernel = emit_kernel('linear_dw_expand', [{'shape': list(compact.shape)}, {'shape': [width, 1], 'dtype': 'i64'}, flag_spec],
                         {'shape': list(result.shape)})
    check(driver, root, kernel, (compact, mask, flags), result, equal_nan=True)
    return [['nonfinite_columns', list(features.shape)], ['linear_dw_expand', list(result.shape)]]


def check_fused_shortlist_sgd(driver, root):
    from openassembler.modelfront.kernels_selected_backward import emit_shortlist_sgd

    def spec(value, dtype='f32'):
        return {'shape': list(value.shape), 'dtype': dtype}

    cases = []
    for picks, width, depth in ((13, 1025, None), (129, 1031, 19)):
        name = 'linear_dw_expand' if depth else 'bias_grad_expand'
        tail = (depth,) if depth else ()
        packed = torch.randint(-8, 9, (picks, *tail)).float() / 8
        parameter = torch.randint(-8, 9, (width, *tail)).float() / 8
        parameter[0] = -0.0
        parameter[3] = float('nan')
        parameter[-1] = float('inf')
        words = (picks + 31) // 32
        header = int(words > 1)
        mask = torch.zeros(width, words + header, dtype=torch.int64)
        hits = {2: (1, picks - 1), width - 1: (picks - 2,)}
        for row, members in hits.items():
            for pick in members:
                word, position = divmod(pick, 32)
                mask[row, header + word] |= 1 << position
                if header:
                    mask[row, 0] |= 1 << word
        grads = torch.zeros_like(parameter)
        args = [packed, mask]
        specs = [spec(packed), spec(mask, 'i64')]
        if depth:
            flags = torch.zeros(depth, dtype=torch.bool)
            flags[-1] = True
            grads[:, flags] = float('nan')
            args.append(flags)
            specs.append(spec(flags, 'bool'))
        for row, members in hits.items():
            grads[row] = packed[min(members)]
        param_spec = spec(parameter)
        expansion = emit_kernel(name, specs, param_spec)
        expanded = check(driver, root, expansion, args, grads, equal_nan=True, check_zero_sign=True)
        dense_sgd = emit_kernel('sgd', [param_spec] * 2, param_spec)
        fused = emit_shortlist_sgd(name, specs, param_spec, param_spec)
        for rate in (0.03125, -0.0):
            updated = check(driver, root, dense_sgd, (parameter, expanded), parameter - rate * grads,
                            equal_nan=True, rate=rate)
            check(driver, root, fused, (*args, parameter), grads, rate=rate, equal_nan=True, check_zero_sign=True,
                  updated_parameter=updated)
            cases.append([fused.op, width, picks, rate, 'duplicate picks, signed zero and nonfinite values'])
    return cases


def check_compact_shortlist_gradient(driver, root):
    from openassembler.modelfront.kernels_selected_backward import nonfinite_tile_shape, shortlist_matrix_depth

    def spec(value, dtype='f32'):
        return {'shape': list(value.shape), 'dtype': dtype}

    cases = []
    rows, depth = 5, 19
    wrap = {'wrap_negative': True}
    for picks, width in ((129, 1472), (512, 1453)):
        index = torch.randint(7, width - 1, (picks,))
        index[[0, 32, picks - 1]] = torch.tensor([1, 1 - width, 1])
        index[63], index[64] = 1 << 32, -(1 << 63)
        normalized = torch.where(index < 0, index + width, index)
        valid = (normalized >= 0) & (normalized < width)
        classes = torch.where(valid, normalized, width)
        positions = torch.argsort(classes, stable=True)
        order = (classes[positions] << 32) | positions
        mask = torch.zeros(width, 1 + (picks + 31) // 32, dtype=torch.int64)
        for slot, cls in enumerate(classes.tolist()):
            if cls < width:
                word, bit = divmod(slot, 32)
                mask[cls, 0] |= 1 << word
                mask[cls, 1 + word] |= 1 << bit
        seeds = torch.randint(-8, 9, (rows, picks)).float() / 8
        seeds[1, [0, 32, picks - 1]] = torch.tensor([1e20, -1e20, 1.0])
        seeds[0] = 0
        seeds[0, 0] = -torch.finfo(torch.float32).tiny / 2
        dense = torch.zeros(rows, width)
        dense.index_add_(1, classes[valid], seeds[:, valid])
        compact = torch.zeros_like(seeds)
        compact[:, valid] = dense[:, classes[valid]]
        index_spec, mask_spec = spec(index, 'i64'), spec(mask, 'i64')
        for op, inputs, expected, attrs, result_spec in (
            ('index_select_mask', (index,), mask, wrap, mask_spec),
            ('shortlist_order', (index,), order, {'width': width, **wrap}, index_spec),
            ('shortlist_grad', (seeds, index, mask), compact, wrap, spec(compact)),
        ):
            specs = [index_spec] if len(inputs) == 1 else [spec(seeds), index_spec, mask_spec]
            check(driver, root, emit_kernel(op, specs, result_spec, attrs), inputs, expected)
            cases.append([op, picks, 'signed duplicates and invalid int64'])

        features = torch.randint(-8, 9, (rows, depth)).float() / 8
        features[3, -1] = float('inf')
        bad_columns = (~features.isfinite()).any(0)
        for op, packed, original, extra, extra_specs in (
            ('bias_grad_expand', compact.sum(0), dense.sum(0), (), []),
            ('linear_dw_expand', compact.T @ features, dense.T @ features,
             (bad_columns,), [spec(bad_columns, 'bool')]),
        ):
            kernel = emit_kernel(op, [spec(packed), mask_spec, *extra_specs], spec(original))
            check(driver, root, kernel, (packed, mask, *extra), original, equal_nan=True)
            cases.append([op, picks, 'class expansion'])

        weight = torch.randint(-8, 9, (width, depth)).float() / 8
        weight[:, 0] = 0
        weight[1, 0] = torch.finfo(torch.float32).tiny / 2
        flags_shape = nonfinite_tile_shape(weight.shape)
        flags = torch.zeros(flags_shape, dtype=torch.bool)
        kernel = emit_kernel('linear_dx_compact',
                             [spec(compact), spec(weight), index_spec, mask_spec, spec(flags, 'bool')],
                             {'shape': [rows, depth]})
        check(driver, root, kernel, (compact, weight, order, mask, flags), dense @ weight, check_zero_sign=True)
        cases.append(['linear_dx_compact', picks, 'finite and signed-zero tail'])

        # Keep dummy entries in the packed GEMM to exercise negative-zero
        # identity when sorted picks collide or the reduction has a tail.
        padded = shortlist_matrix_depth(picks)
        sorted_classes = classes[positions]
        unique = sorted_classes < width
        unique[1:] &= sorted_classes[1:] != sorted_classes[:-1]
        locations = torch.where(unique)[0]
        seed_matrix = torch.full((rows, padded), -0.0)
        seed_matrix[:, locations] = compact[:, positions[locations]]
        packed_seeds = check(driver, root, emit_kernel('shortlist_matrix_seeds', [spec(compact), index_spec],
                                                       spec(seed_matrix), {'width': width}),
                             (compact, order), seed_matrix, check_zero_sign=True)
        weight[:, :2] = -1
        weight[1, :2] = torch.finfo(torch.float32).tiny / 2
        weight[-1, 0] = 1
        weight_matrix = torch.zeros(padded, depth)
        weight_matrix[locations] = weight[sorted_classes[locations]]
        packed_weights = check(driver, root, emit_kernel('shortlist_matrix_weights', [spec(weight), index_spec],
                                                         spec(weight_matrix)), (weight, order), weight_matrix)
        result_spec = {'shape': [rows, depth]}
        partial = check(driver, root, emit_kernel('linear_dx', [spec(seed_matrix), spec(weight_matrix)], result_spec),
                        (packed_seeds, packed_weights), dense @ weight)
        assert partial[0, :2].signbit().all(), 'packing erased a negative zero before correction'
        checked = emit_kernel('linear_dx_checked',
                              [spec(compact), spec(weight), result_spec, mask_spec, spec(flags, 'bool')], result_spec)
        expected = dense @ weight
        if width % 16 == 0:
            expected[0, 1] = -0.0
        check(driver, root, checked, (compact, weight, partial, mask, flags), expected, check_zero_sign=True)
        cases.extend([['shortlist_matrix_seeds', picks], ['shortlist_matrix_weights', picks],
                      ['linear_dx_packed_product', picks], ['linear_dx_checked', picks, 'signed zero']])

        weight[-1, -2:] = torch.tensor([float('inf'), float('nan')])
        flags[-1] = True
        check(driver, root, kernel, (compact, weight, order, mask, flags), dense @ weight, equal_nan=True)
        check(driver, root, checked, (compact, weight, partial, mask, flags), dense @ weight, equal_nan=True)
        cases.append(['linear_dx_compact', picks, 'nonfinite unselected weights'])
        cases.append(['linear_dx_checked', picks, 'nonfinite unselected weights'])
    return cases


def check_packed_projection_tiles(driver, root):
    cases = []
    for rows, width, depth, tile, vector in [(35, 33, 513, '32x32x32', False),
                                             (35, 33, 512, '32x32x32', True),
                                             (37, 35, 512, '16x32', False)]:
        values = [torch.randint(-8, 9, shape).float() / 8 for shape in ((rows, depth), (width, depth), (width,))]
        inputs = []
        for value in values:
            shifted = torch.empty(value.numel() + 1, device='cuda')[1:].view(value.shape)
            shifted.copy_(value)
            inputs.append(shifted)
        kernel = emit_kernel('linear', [{'shape': list(value.shape)} for value in values],
                             {'shape': [rows, width]}, {'forward_tile': tile, 'vector_loads': vector})
        check(driver, root, kernel, inputs, torch.nn.functional.linear(*values), check_zero_sign=True)
        cases.append(['packed_projection_tile', rows, width, depth, tile, vector, 'shifted operands'])
    return cases


def check_selected_linear(driver, root):
    data = torch.randint(-8, 9, (5, 64)).float() / 8
    weight = torch.randint(-8, 9, (17, 64)).float() / 8
    picks = torch.randint(17, (2, 2, 13))
    invalid = picks.clone()
    invalid[0, 0, 0], invalid[-1, -1, -1] = -(1 << 32), 1 << 32
    cases = []
    for use_bias in (False, True):
        bias = torch.arange(17).float() / 16 if use_bias else None
        matrix = (data, weight, bias) if use_bias else (data, weight)
        specs = [{'shape': list(t.shape)} for t in matrix] + [{'shape': list(picks.shape), 'dtype': 'i64'}]
        dense = torch.nn.functional.linear(data, weight, bias)[:4].reshape(2, 2, 17)
        for attrs in ({'picks_per_block': 8}, {'picks_per_block': 4, 'whole_depth': True}):
            kernel = emit_kernel('linear_gather', specs, {'shape': list(picks.shape)}, attrs)
            expected = dense.gather(-1, picks)
            check(driver, root, kernel, (*matrix, picks), expected, index_status=0)
            expected[0, 0, 0] = expected[-1, -1, -1] = float('nan')
            check(driver, root, kernel, (*matrix, invalid), expected, index_status=1)
            cases.extend([['linear_gather', use_bias, 'valid', attrs], ['linear_gather', use_bias, 'invalid', attrs]])
        compact = picks[0, 0].clone()
        compact[::2] -= 17
        invalid_compact = compact.clone()
        invalid_compact[0], invalid_compact[-1] = -(1 << 63), 1 << 32
        matrix = (data[:4], *matrix[1:])
        specs = [{'shape': list(t.shape)} for t in matrix] + [{'shape': [13], 'dtype': 'i64'}]
        for attrs in ({'picks_per_block': 8}, {'picks_per_block': 4, 'whole_depth': True}):
            attrs = {**attrs, 'wrap_negative': True}
            kernel = emit_kernel('linear_gather', specs, {'shape': [2, 2, 13]}, attrs)
            expected = dense[..., compact]
            check(driver, root, kernel, (*matrix, compact), expected, index_status=0)
            expected[..., (0, -1)] = float('nan')
            check(driver, root, kernel, (*matrix, invalid_compact), expected, index_status=1)
            cases.extend([['linear_gather', use_bias, 'valid shared vector', attrs],
                          ['linear_gather', use_bias, 'invalid shared vector', attrs]])
    return cases


def main():
    torch.manual_seed(19)
    torch.cuda.init()
    torch.empty(1, device='cuda')
    driver = Driver()
    cases = []
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        cases.extend(check_tiled_mse(driver, root))
        cases.extend(check_tf32_mma(driver, root))
        cases.extend(check_tf32_projection(driver, root))
        cases.extend(check_grouped_convolution(driver, root))
        cases.extend(check_attention_products(driver, root))
        from openassembler.modelfront.kernels_tensor_bf16 import pack, transpose_pack
        for transpose, tiled in ((False, False), (True, False), (True, True)):
            bits = [0, 0x80000000, 0x00008000, 0x00008001, 0x00018000, 0x3f808000,
                    0x3f818000, 0xbf808001, 0x7f7f7fff, 0x7f7f8000, 0x7fc12345,
                    0xff800001, 0x7f800000, 0xff800000, 0x00018001]
            x = torch.tensor(bits, dtype=torch.uint32).view(torch.float32).reshape(3, 5)
            values = torch.tensor([0, -32768, 0, 1, 2, 0x3f80, 0x3f82, -16511, 0x7f7f,
                                   0x7f80, 0x7fc0, -64, 0x7f80, -128, 2], dtype=torch.int16).reshape(3, 5)
            if transpose:
                values = values.T
            padded = (32, 32) if tiled else (7, 8)
            expected = torch.zeros(padded, dtype=torch.int16)
            expected[:values.shape[0], :values.shape[1]] = values
            stage = (transpose_pack((3, 5), padded, 'a0', 'output') if tiled else
                     pack((3, 5), padded, transpose, 'a0', 'output'))
            kernel = SimpleNamespace(name=stage.name, ptx=stage.ptx, output=padded,
                                     grid=stage.launch['grid'], threads=stage.launch['threads'])
            check(driver, root, kernel, (x,), expected)
            cases.append(['pack_bf16_rne', [3, 5], list(padded), transpose, tiled])
        cases.extend(check_bf16_tiles(driver, root))
        cases.extend(check_gather(driver, root))
        cases.extend(check_index_select(driver, root))
        cases.extend(check_wide_gather(driver, root))
        cases.extend(check_selected_linear(driver, root))
        cases.extend(check_packed_projection_tiles(driver, root))
        cases.extend(check_selected_input_gradient(driver, root))
        cases.extend(check_selected_weight_gradient(driver, root))
        cases.extend(check_expanded_weight_gradient(driver, root))
        cases.extend(check_compact_shortlist_gradient(driver, root))
        cases.extend(check_fused_shortlist_sgd(driver, root))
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
