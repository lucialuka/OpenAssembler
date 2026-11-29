"""Admission boundaries and native arithmetic for measured CNN reductions."""
import pytest

from openassembler.build import generate
from openassembler.modelfront.kernels import emit_kernel
from openassembler.ptx.parse import parse_module


ATTRS = {'stride': [1, 1], 'padding': [1, 1], 'dilation': [1, 1]}


@pytest.mark.parametrize('batch,outputs,channels,height,width', [
    (2, 12, 3, 23, 29), (2, 12, 12, 23, 29), (8, 32, 3, 32, 32), (8, 32, 32, 32, 32)])
def test_weight_gradient_parallelism_keeps_full_warps_and_separate_fp32_operations(batch, outputs, channels, height, width):
    output = [outputs, channels, 3, 3]
    base = emit_kernel('conv2d_dw', [{'shape': [batch, outputs, height, width]},
                                    {'shape': [batch, channels, height, width]}], {'shape': output}, ATTRS)
    assert base.name.startswith('oa_conv_dw_')
    assert base.grid == ((outputs*channels*9+3)//4, 1, 1) and base.threads == 128
    code, _, _, _, registers = generate(parse_module(base.ptx).kernels[base.name], 'sm_80', 'opt')
    assert registers <= 64
    assert any(text.startswith('FMUL ') for text, _ in code)
    assert any(text.startswith('FADD ') for text, _ in code)
    assert not any(text.startswith(('FFMA ', 'ATOM', 'RED')) for text, _ in code)


@pytest.mark.parametrize('shape', [[2, 12, 23, 29], [8, 32, 32, 32]])
@pytest.mark.parametrize('reduce_batch', [False, True])
def test_nchw_sum_covers_spatial_and_bias_contracts(shape, reduce_batch):
    out = [1 if reduce_batch else shape[0], shape[1], 1, 1]
    base = emit_kernel('sum_to', [{'shape': shape}], {'shape': out})
    assert base.name.startswith('oa_nchw_sum_')
    assert base.grid == (((out[0]*out[1])+3)//4, 1, 1)
    assert base.ptx.count('shfl.sync.bfly.b32') == 5
    assert base.output == tuple(out) and base.attrs == {}


@pytest.mark.parametrize('shape,out', [([3, 12, 23, 29], [1, 12, 1, 1]),
                                    ([2, 12, 23, 29], [1, 1, 1, 1]),
                                    ([2, 12, 23, 29], [2, 12, 23, 1])])
def test_unmeasured_reduction_geometry_keeps_existing_route(shape, out):
    assert emit_kernel('sum_to', [{'shape': shape}], {'shape': out}).name.startswith('oa_model_')


def test_unmeasured_stride_and_weight_shape_keep_original_convolution():
    base = emit_kernel('conv2d_dw', [{'shape': [2, 12, 12, 15]}, {'shape': [2, 3, 23, 29]}],
                       {'shape': [12, 3, 3, 3]}, {**ATTRS, 'stride': [2, 2]})
    assert base.name.startswith('oa_model_')
    pointwise = emit_kernel('conv2d_dw', [{'shape': [2, 12, 23, 29]}, {'shape': [2, 3, 23, 29]}],
                            {'shape': [12, 3, 1, 1]}, {**ATTRS, 'padding': [0, 0]})
    assert pointwise.name.startswith('oa_model_')
