"""Register tiling preserves FP32 arithmetic and exact measured shape guards."""
import pytest

from openassembler.build import generate
from openassembler.modelfront.kernels import emit_kernel
from openassembler.ptx.parse import parse_module


@pytest.mark.parametrize('m,n,k', [(256, 768, 256), (128, 768, 128), (256, 256, 768)])
@pytest.mark.parametrize('bias', [False, True])
def test_measured_fp32_register_tile_uses_eight_outputs_per_thread(m, n, k, bias):
    specs = [{'shape': [m, k]}, {'shape': [n, k]}] + ([{'shape': [n]}] if bias else [])
    base = emit_kernel('linear', specs, {'shape': [m, n]})
    assert base.name.startswith('oa_register_mm_')
    assert base.grid == ((n+31)//32, (m+31)//32, 1) and base.threads == 128
    kernel = parse_module(base.ptx).kernels[base.name]
    assert len(kernel.params) == len(specs)+1
    code = generate(kernel, 'sm_80', 'opt')[0]
    assert sum(text.startswith('FMUL ') for text, _ in code) == 64
    assert sum(text.startswith('FADD ') for text, _ in code) == 64 + (8 if bias else 0)
    assert not any(text.startswith(('FFMA ', 'HMMA')) for text, _ in code)


@pytest.mark.parametrize('m,n,k', [(37, 192, 96), (37, 320, 64), (33, 65, 31), (256, 769, 256)])
def test_small_tail_and_neighbour_matrix_shapes_keep_existing_policy(m, n, k):
    base = emit_kernel('linear', [{'shape': [m, k]}, {'shape': [n, k]}], {'shape': [m, n]})
    assert not base.name.startswith('oa_register_mm_')
