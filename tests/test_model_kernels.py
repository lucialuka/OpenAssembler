"""Independent math checks on both PTX and OA scheduled SASS, including tails."""
import itertools
import math
import struct

import pytest

from openassembler.build import generate
from openassembler.emu.machine import Launch as SLaunch, Machine, Memory
from openassembler.emu.program import load_listing
from openassembler.modelfront.kernels import emit_kernel, prepare
from openassembler.ptx.interp import Launch as PLaunch, run_kernel
from openassembler.ptx.parse import parse_module
from tests.backend_harness import listing


def spec(*shape):
    return {"shape": list(shape), "dtype": "f32"}


class InitializedMemory(Memory):
    """Reject global reads outside the initialized buffers in either emulator."""

    def read(self, addr, n):
        assert all(addr + offset in self.data for offset in range(n)), f"uninitialized global read at {addr:#x}"
        return super().read(addr, n)


def run(specification, data, *, scalar_rate=0.125, statuses=None, input_offsets=None):
    text = ".version 8.7\n.target sm_80\n.address_size 64\n" + specification.ptx
    module = parse_module(text)
    code, labels, _, _, _ = generate(module.kernels[specification.name], "sm_80", "opt")
    prog = load_listing(listing(code, labels))
    offsets = input_offsets or {}
    addresses = {f"a{i}": 0x10000*(i+1) + offsets.get(i, 0) for i in range(len(data))}
    addresses["output"] = 0x80000
    if ".param .u64 status" in specification.ptx:
        addresses["status"] = 0xF0000
    params = b"".join(struct.pack("<Q", ptr) for ptr in addresses.values())
    if specification.op == "sgd":
        addresses["rate"] = struct.unpack("<I", struct.pack("<f", scalar_rate))[0]
        params += struct.pack("<f", scalar_rate)
    if specification.op in ("embedding_bag", "embedding_bag_grad"):
        # The helper represents buffers as 32-bit words, including i64 indices.
        addresses["tokens"] = len(data[0]) // 2
        params += struct.pack("<I", addresses["tokens"])
    n = math.prod(specification.output)
    results = []
    for mode in ("ptx", "sass", "poisoned"):
        memory = InitializedMemory()
        for i, values in enumerate(data):
            memory.write_bytes(addresses[f"a{i}"], struct.pack("<"+"f"*len(values), *values))
        memory.write_bytes(addresses["output"], b"\xa5"*(4*n+16))
        if "status" in addresses:
            memory.write_bytes(addresses["status"], bytes(4))
        for x, y, z in itertools.product(*(range(g) for g in specification.grid)):
            if mode == "ptx":
                run_kernel(module, specification.name, PLaunch(block=(specification.threads,1,1),
                           grid=specification.grid, ctaid=(x,y,z), params=addresses), memory)
            else:
                Machine(prog, SLaunch(block=(specification.threads,1,1), grid=specification.grid,
                        ctaid=(x,y,z), params=params, poison=0xDEADBEEF if mode=="poisoned" else None), memory).run()
        got = [struct.unpack("<f", struct.pack("<I", memory.read(addresses["output"]+4*i,4)))[0] for i in range(n)]
        assert bytes(memory.read(addresses["output"]+4*n+j,1) for j in range(16)) == b"\xa5"*16
        for i, values in enumerate(data):
            assert bytes(memory.read(addresses[f"a{i}"]+j,1) for j in range(4*len(values))) == struct.pack("<"+"f"*len(values), *values)
        results.append(got)
        if statuses is not None:
            statuses.append(memory.read(addresses["status"], 4))
    bits = [struct.pack(f"<{n}f", *values) for values in results]
    assert bits[1] == bits[0]
    assert bits[2] == bits[0]
    return results[0]


@pytest.mark.parametrize("op,attrs,expected", [
    ("relu", {}, lambda a,b:[max(x,0) for x in a]),
    ("relu_backward", {}, lambda a,b:[x if y>0 else 0 for x,y in zip(a,b)]),
    ("add", {}, lambda a,b:[x+y for x,y in zip(a,b)]),
    ("mul", {}, lambda a,b:[x*y for x,y in zip(a,b)]),
    ("add", {"scalar":0.25}, lambda a,b:[x+.25 for x in a]),
    ("mul", {"scalar":-.5}, lambda a,b:[x*-.5 for x in a]),
    ("copy", {}, lambda a,b:a),
    ("fill", {"value":-.25}, lambda a,b:[-.25]*len(a)),
    ("sgd", {}, lambda a,b:[x-.125*y for x,y in zip(a,b)]),
])
def test_elementwise_crosses_cta_tail_and_matches_independent_math(op,attrs,expected):
    a=[(i%13-6)*.25 for i in range(131)]
    b=[(i%9-4)*.5 for i in range(131)]
    data=[] if op=="fill" else [a] if op in ("relu","copy") or "scalar" in attrs else [a,b]
    k=emit_kernel(op,[spec(131)]*len(data),spec(131),attrs)
    assert run(k,data)==expected(a,b)


def test_linear_forward_dx_dw_and_bias_gradient():
    m,n,k=3,5,7
    x=[(i%7-3)*.25 for i in range(m*k)]
    w=[(i%9-4)*.5 for i in range(n*k)]
    bias=[i*.25 for i in range(n)]
    gy=[(i%5-2)*.25 for i in range(m*n)]
    forward=[sum(x[r*k+j]*w[c*k+j] for j in range(k))+bias[c] for r in range(m) for c in range(n)]
    dx=[sum(gy[r*n+j]*w[j*k+c] for j in range(n)) for r in range(m) for c in range(k)]
    dw=[sum(gy[j*n+r]*x[j*k+c] for j in range(m)) for r in range(n) for c in range(k)]
    db=[sum(gy[r*n+c] for r in range(m)) for c in range(n)]
    assert run(emit_kernel("linear",[spec(m,k),spec(n,k),spec(n)],spec(m,n)),[x,w,bias])==forward
    assert run(emit_kernel("linear_dx",[spec(m,n),spec(n,k)],spec(m,k)),[gy,w])==dx
    assert run(emit_kernel("linear_dw",[spec(m,n),spec(m,k)],spec(n,k)),[gy,x])==dw
    assert run(emit_kernel("bias_grad",[spec(m,n)],spec(n)),[gy])==db


@pytest.mark.parametrize("k", [16, 32, 33])
def test_linear_final_k_tile_reads_only_allocated_inputs(k):
    kernel = emit_kernel("linear", [spec(2, k), spec(3, k)], spec(2, 3))
    assert run(kernel, [[1.0] * (2*k), [2.0] * (3*k)]) == [2.0*k] * 6


@pytest.mark.parametrize("offsets", [{}, {0: 4}, {1: 12}])
def test_vector_linear_keeps_fma_order_and_accepts_unaligned_views(offsets):
    m, n, k = 5, 7, 32
    x = [(i % 7 - 3) * 0.25 for i in range(m*k)]
    w = [(i % 9 - 4) * 0.25 for i in range(n*k)]
    bias = [i * 0.125 for i in range(n)]
    kernel = emit_kernel("linear", [spec(m,k), spec(n,k), spec(n)], spec(m,n),
                         {"forward_tile": "64x64", "vector_loads": True})
    assert "ld.global.v4.f32" in kernel.ptx
    expected = [sum(x[r*k+j] * w[c*k+j] for j in range(k)) + bias[c] for r in range(m) for c in range(n)]
    assert run(kernel, [x, w, bias], input_offsets=offsets) == expected


@pytest.mark.parametrize('size', [1, 33, 112, 513, 4099])
def test_mse_is_one_deterministic_block_reduction_for_every_size(size):
    a = [(i % 19 - 9)*.125 for i in range(size)]
    b = [(i % 7 - 3)*.0625 for i in range(size)]
    kernel = emit_kernel('mse', [spec(size)]*2, spec())
    assert kernel.name.startswith('oa_block_sum_') and kernel.grid == (1, 1, 1)
    assert 32 <= kernel.threads <= 1024 and kernel.threads % 32 == 0
    expected = sum((x - y)**2 for x, y in zip(a, b)) / size
    assert run(kernel, [a, b])[0] == pytest.approx(expected, rel=2e-6)


@pytest.mark.parametrize('shape,out', [((96, 40), (40,)), ((3, 5, 7), (5, 1)), ((4, 6, 9), (4, 1, 1)),
                                       ((2, 3, 8, 5), (3, 1, 5)), ((300,), ())])
def test_sum_to_selects_a_parallel_reduction_for_every_layout(shape, out):
    data = [((i * 7) % 23 - 11) * .03125 for i in range(math.prod(shape))]
    kernel = emit_kernel('sum_to', [spec(*shape)], spec(*out))
    assert kernel.name.split('_')[1] in ('column', 'warp', 'block')
    padded = (1,) * (len(shape) - len(out)) + tuple(out)
    expected = [0.0] * math.prod(out)
    for flat, value in enumerate(data):
        index, rest = 0, flat
        coords = []
        for dim in reversed(shape):
            coords.append(rest % dim); rest //= dim
        for coord, dim in zip(reversed(coords), padded):
            index = index * dim + (coord if dim != 1 else 0)
        expected[index] += value
    assert run(kernel, [data]) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_wide_strided_sum_assigns_a_block_to_each_output():
    batch, channels, width = 3, 2, 1367
    values = [[[((i + 3*b + c) % 23 - 11) * .125 for i in range(width)]
               for c in range(channels)] for b in range(batch)]
    kernel = emit_kernel('sum_to', [spec(batch, channels, width)], spec(channels, 1))
    assert kernel.name.startswith('oa_block_sum_') and kernel.grid == (channels, 1, 1)
    expected = [sum(sum(sample[c]) for sample in values) for c in range(channels)]
    flat = list(itertools.chain.from_iterable(row for sample in values for row in sample))
    assert run(kernel, [flat]) == expected


@pytest.mark.parametrize("center", [False, True])
def test_broadcast_affine_preserves_separate_fp32_operations(center):
    shape, channel_shape = (2, 3, 2, 5), (1, 3, 1, 1)
    x = [(i - 23) * 0.125 for i in range(math.prod(shape))]
    scale, bias, shift = [0.25, 0.5, 2], [-1, 2, 0], [1, -2, 4]
    shapes = [spec(*shape), spec(*channel_shape), spec(*channel_shape)]
    data = [x, scale, bias]
    if center:
        shapes.append(spec(*channel_shape))
        data.append(shift)
    kernel = emit_kernel("broadcast_center_affine" if center else "broadcast_affine", shapes, spec(*shape))
    channels = [(i // 10) % 3 for i in range(len(x))]
    expected = [(value + (shift[c] if center else 0)) * scale[c] + bias[c] for value, c in zip(x, channels)]
    assert run(kernel, data) == expected


def test_wide_row_sum_uses_independent_blocks_and_reads_only_its_row():
    width = 4097
    kernel = emit_kernel("sum_to", [spec(2, width)], spec(2, 1))
    assert kernel.name.startswith("oa_block_sum_") and kernel.grid == (2, 1, 1)
    assert run(kernel, [[1.0] * width + [-2.0] * width]) == [4097.0, -8194.0]


@pytest.mark.parametrize('bad', [[], [3, 11]])
def test_embedding_checks_indices_on_device_without_out_of_bounds_reads(bad):
    tokens, vocab, width = 13, 9, 5
    indices = [(i * 4) % vocab for i in range(tokens)]
    for position in bad:
        indices[position] = vocab + position if position % 2 else -position
    table = [((i * 3) % 7 - 3) * .5 for i in range(vocab * width)]
    kernel = emit_kernel('embedding', [{'shape': [tokens], 'dtype': 'i64'}, spec(vocab, width)], spec(tokens, width))
    packed = [x for v in indices for x in struct.unpack('<ff', struct.pack('<q', v))]
    statuses = []
    got = run(kernel, [packed, table], statuses=statuses)
    for t, v in enumerate(indices):
        row = got[t * width:(t + 1) * width]
        if t in bad:
            assert all(math.isnan(x) for x in row)
        else:
            assert row == table[v * width:(v + 1) * width]
    assert statuses == [int(bool(bad))] * 3


def test_embedding_gradient_accumulates_each_row_in_token_order():
    tokens, vocab, width = 45, 7, 40
    indices = [(i * 5) % vocab for i in range(tokens)]
    grad = [((i * 3) % 17 - 8) * .0625 for i in range(tokens * width)]
    kernel = emit_kernel('embedding_grad', [{'shape': [tokens], 'dtype': 'i64'}, spec(tokens, width)],
                         spec(vocab, width))
    assert kernel.name.startswith('oa_embedding_grad_')
    expected = [0.0] * (vocab * width)
    for t, v in enumerate(indices):
        for c in range(width):
            expected[v * width + c] += grad[t * width + c]
    packed = [struct.unpack('<ff', struct.pack('<q', v)) for v in indices]
    assert run(kernel, [[x for pair in packed for x in pair], grad]) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize('m,n,k,bias,tile', [(17,16,8,True,'32x32'), (37,192,96,False,'32x32'),
                                              (512,768,256,True,'64x64'), (2048,2048,64,False,'128x128')])
def test_every_linear_shape_uses_the_general_register_tiled_gemm(m,n,k,bias,tile):
    from openassembler.modelfront.kernels_general import GEMM_TILES
    specs = [spec(m,k),spec(n,k)] + ([spec(n)] if bias else [])
    selected = emit_kernel('linear',specs,spec(m,n),{'m':m,'n':n,'k':k})
    bm, bn = GEMM_TILES[tile][:2]
    assert selected.name.startswith('oa_gemm_') and selected.threads == 256
    assert selected.grid == (-(-n//bn), -(-m//bm), 1)
    assert 'fma.rn.f32' in selected.ptx and 'div.' not in selected.ptx and 'rem.' not in selected.ptx


def test_model_cache_excludes_vendor_donor_binary_files():
    from openassembler.modelfront.model_cache import _cacheable
    assert _cacheable('native/cubin/native.cubin')
    assert _cacheable('native_tensor/stage/native.cubin')
    assert not _cacheable('native/.build/reference/native.cubin')
    assert not _cacheable('native/manifest.json')
    assert not _cacheable('native_tensor/stage/reference.cubin')
    assert not _cacheable('native_tensor/stage/.build/report.json')


def test_transpose_and_reshape_divide_only_by_constants():
    import re
    values=list(range(15))
    kernel=emit_kernel("transpose2d",[spec(3,5)],spec(5,3))
    assert all(re.fullmatch(r"\d+",operand) for operand in re.findall(r"(?:div|rem)\.u32 [^;]*,([^,;]+);",kernel.ptx))
    assert run(kernel,[values])==[values[r*5+c] for c in range(5) for r in range(3)]
    assert run(emit_kernel("copy",[spec(3,5)],spec(15)),[values])==values


def test_loss_and_gradient_include_tail_and_upstream():
    a=[i*.25-1 for i in range(13)]
    b=[.5]*13
    assert run(emit_kernel("mse",[spec(13)]*2,spec()),[a,b])[0] == pytest.approx(sum((x-y)**2 for x,y in zip(a,b))/13,rel=1e-6)
    assert run(emit_kernel("mse_grad",[spec(13),spec(13),spec()],spec(13)),[a,b,[.5]]) == pytest.approx([(x-y)/13 for x,y in zip(a,b)],rel=1e-6)


@pytest.mark.parametrize("op,ins,out,attrs",[
    ("linear",[spec(3,5),spec(7,4)],spec(3,7),{}),
    ("linear",[spec(3,5),spec(7,5)],spec(3,7),{"k":4}),
    ("add",[spec(3,5),spec(5)],spec(3,5),{}),
    ("mul",[spec(5)],spec(5),{}),
    ("transpose2d",[spec(3,5)],spec(3,5),{}),
    ("copy",[spec(3,5)],spec(14),{}),
    ("fill",[],spec(5),{"value":float("nan")}),
])
def test_unsupported_contracts_reject(op,ins,out,attrs):
    with pytest.raises(ValueError):
        emit_kernel(op,ins,out,attrs)


def test_matrix_kernels_have_no_grid_row_limit():
    rows=1<<17
    linear=emit_kernel("linear",[spec(rows,8),spec(4,8)],spec(rows,4))
    assert linear.name.startswith("oa_gemm_") and max(linear.grid)*128>=rows
    transpose=emit_kernel("transpose2d",[spec(4,rows)],spec(rows,4))
    assert transpose.grid[1:]==(1,1) and transpose.grid[0]*transpose.threads>=4*rows


def test_invalid_plan_use_def_rejects():
    with pytest.raises(ValueError,match="undefined"):
        prepare({"schema":1,"inputs":[],"parameters":[],"buffers":{"z":spec(3)},
                 "steps":[{"kernel":"relu","inputs":["missing"],"output":"z"}],"outputs":["z"]})


@pytest.mark.parametrize("width",[1,3,33,513])
def test_cooperative_softmax_and_backward_row_column_tails(width):
    rows=5
    x=[(i%17-8)*.125 for i in range(rows*width)]
    gy=[(i%11-5)*.125 for i in range(rows*width)]
    expected=[]
    for row in range(rows):
        values=x[row*width:(row+1)*width];nums=[math.exp(v-max(values)) for v in values]
        expected.extend(n/sum(nums) for n in nums)
    y=run(emit_kernel("softmax",[spec(rows,width)],spec(rows,width)),[x])
    assert y==pytest.approx(expected,rel=2e-6,abs=2e-7)
    expected_grad=[]
    for row in range(rows):
        yy=y[row*width:(row+1)*width];g=gy[row*width:(row+1)*width]
        total=sum(a*b for a,b in zip(yy,g));expected_grad.extend(a*(b-total) for a,b in zip(yy,g))
    assert run(emit_kernel("softmax_backward",[spec(rows,width)]*2,spec(rows,width)),[gy,y])==pytest.approx(expected_grad,rel=2e-5,abs=2e-7)


def test_tanh_gelu_stable_backward_including_saturation_and_tail():
    x=[-12,-8,-4,-3,-2,-.752,-.75,-.748,-1e-6,0,1e-6,.75,2,3,4,8,12]*9
    gy=[(-1 if i%2 else 1)*(1+(i%3)*.5) for i in range(len(x))]
    expected=[];dx=[]
    for v,g in zip(x,gy):
        u=math.sqrt(2/math.pi)*(v+.044715*v**3);t=math.tanh(u)
        expected.append(.5*v*(1+t))
        dx.append(g*(.5*(1+t)+.5*v*(1-t*t)*math.sqrt(2/math.pi)*(1+3*.044715*v*v)))
    assert run(emit_kernel("gelu",[spec(len(x))],spec(len(x))),[x])==pytest.approx(expected,rel=1e-4,abs=2e-6)
    assert run(emit_kernel("gelu_backward",[spec(len(x))]*2,spec(len(x))),[gy,x])==pytest.approx(dx,rel=1e-4,abs=2e-6)


@pytest.mark.parametrize("width",[1,3,33,513])
def test_layernorm_full_affine_derivatives_with_tails(width):
    rows=5
    x=[1000+(i%13-6)*.125 for i in range(rows*width)]
    gy=[(i%11-5)*.125 for i in range(rows*width)]
    weight=[.5+(i%5)*.125 for i in range(width)]
    bias=[(i%7-3)*.125 for i in range(width)]
    expected=[];inverse=[]
    for row in range(rows):
        values=x[row*width:(row+1)*width];mean=sum(values)/width;var=sum((v-mean)**2 for v in values)/width
        inv=1/math.sqrt(var+1e-5);inverse.append(inv);expected.extend((v-mean)*inv for v in values)
    y=run(emit_kernel("layernorm",[spec(rows,width)],spec(rows,width),{"epsilon":1e-5}),[x])
    assert y==pytest.approx(expected,rel=2e-5,abs=1e-5)
    affine=run(emit_kernel("channel_affine",[spec(rows,width),spec(width),spec(width)],spec(rows,width)),[y,weight,bias])
    assert affine==pytest.approx([v*weight[i%width]+bias[i%width] for i,v in enumerate(y)],rel=2e-6,abs=1e-6)
    dn=run(emit_kernel("channel_mul",[spec(rows,width),spec(width)],spec(rows,width)),[gy,weight])
    assert dn==pytest.approx([v*weight[i%width] for i,v in enumerate(gy)],rel=2e-6,abs=1e-6)
    dx=[]
    for row in range(rows):
        yy=y[row*width:(row+1)*width];gg=dn[row*width:(row+1)*width]
        a=sum(gg)/width;b=sum(g*v for g,v in zip(gg,yy))/width
        dx.extend(inverse[row]*(g-a-v*b) for g,v in zip(gg,yy))
    assert run(emit_kernel("layernorm_backward",[spec(rows,width)]*2,spec(rows,width),{"epsilon":1e-5}),[dn,x])==pytest.approx(dx,rel=2e-4,abs=2e-5)
    assert run(emit_kernel("channel_grad",[spec(rows,width)]*2,spec(width)),[gy,y])==pytest.approx([sum(gy[r*width+c]*y[r*width+c] for r in range(rows)) for c in range(width)],rel=2e-5,abs=2e-6)
    assert run(emit_kernel("channel_sum",[spec(rows,width)],spec(width)),[gy])==pytest.approx([sum(gy[r*width+c] for r in range(rows)) for c in range(width)],rel=2e-6,abs=1e-6)
