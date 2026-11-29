"""Whole-stack IEEE-FP32 anchors with matched PTX and independent products."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from exp.ml_suite.common import guarded, guards, launch, paired
from exp.model_perf.campaign import environment
from exp.model_perf.register_matmul import register_tile
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_tensor import TensorRecipe, TensorStage, build_tensor_kernels


def run(phase):
    sys.path.insert(0, str(Path('tests/whole_stack_tests').resolve()))
    from triton_kernels import linear_anchor
    import triton
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    torch.cuda.set_stream(stream)
    driver = Driver()
    records = []
    cases = [(m,n,k,False) for m,n,k in ((37,192,96),(256,768,256),(37,320,64),(128,768,128),
                                        (37,96,192),(256,256,768),(33,65,31))]
    cases += [(256,768,256,True), (128,768,128,True), (256,256,768,True)]
    for m, n, k, bias in cases:
        folder = Path('results')/(f'{m}-{n}-{k}' + ('-bias' if bias else ''))
        input_specs = [{'shape': [m,k]}, {'shape': [n,k]}] + ([{'shape': [n]}] if bias else [])
        from openassembler.modelfront import kernels_register_matmul
        with patch.object(kernels_register_matmul, 'select', lambda base: base):
            base = emit_kernel('linear', input_specs, {'shape': [m,n]})
        candidate = (emit_kernel('linear', input_specs, {'shape': [m,n]})
                     if phase == 'matrix-integrated' else register_tile(base))
        stages = [TensorStage(obj.name, 'linear', ('a', 'b'), 'out',
                              '.version 8.7\n.target sm_80\n.address_size 64\n'+obj.ptx,
                              obj.launch, obj.signature) for obj in (base, candidate)]
        inventory = build_tensor_kernels(folder, [TensorRecipe('probe', 'linear', {}, {}, tuple(stages))])
        backings, tensors = [], []
        for shape in ([m, k], [n, k], *[[m, n]]*6):
            backing, tensor = guarded(driver, shape)
            backings.append(backing);tensors.append(tensor)
        a, b = tensors[:2]
        addition = None
        if bias:
            backing, addition = guarded(driver, [n])
            backings.append(backing)
            addition.zero_()
        a.zero_();b.zero_()
        outputs = dict(zip(('incumbent', 'candidate', 'incumbent_ptxas', 'candidate_ptxas', 'triton', 'cublas'), tensors[2:]))
        modules, functions = [], {}
        for arm, obj, suffix in (('incumbent', base, 'native'), ('candidate', candidate, 'native'),
                                 ('incumbent_ptxas', base, 'reference'), ('candidate_ptxas', candidate, 'reference')):
            entry = inventory[obj.name]
            binary = (folder/entry['module']).with_name(suffix+'.cubin').read_bytes()
            module = driver.load(binary);modules.append(module)
            fn = driver.function(module, obj.name)
            functions[arm] = lambda fn=fn, obj=obj, arm=arm: launch(driver, fn, obj.launch, [a,b,*([addition] if bias else []),outputs[arm]])
        functions['triton'] = lambda: linear_anchor[(triton.cdiv(m,32),triton.cdiv(n,64))](a,b,outputs['triton'],m,n,k,num_warps=4,enable_fp_fusion=False)
        functions['cublas'] = lambda: torch.mm(a, b.T, out=outputs['cublas'])
        if bias:
            for arm in ('triton','cublas'):
                product = functions[arm]
                def with_bias(product=product, arm=arm):
                    product()
                    outputs[arm].add_(addition)
                functions[arm] = with_bias
        checks = []
        graphs = {}
        for arm, fn in functions.items():
            fn();stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):fn()
            graphs[arm] = graph
        for pattern in ('normal', 'zero', 'integer', 'cancellation', 'offset'):
            for replay in range(2):
                generator = torch.Generator().manual_seed(8871+replay)
                left = torch.randn(m, k, generator=generator)*.25
                right = torch.randn(n, k, generator=generator)*.25
                if pattern == 'zero':left.zero_();right.zero_()
                elif pattern == 'integer':
                    left = torch.randint(-2,3,(m,k),generator=generator).float()
                    right = torch.randint(-2,3,(n,k),generator=generator).float()
                elif pattern == 'cancellation':
                    left[:,1::2] = -left[:,:2*(k//2):2]
                    right[:,1::2] = right[:,:2*(k//2):2]
                elif pattern == 'offset':
                    left = (left*8).round()/8+4;right = (right*8).round()/8+4
                a.copy_(left);b.copy_(right)
                expected = left.double()@right.double().T
                if bias:
                    cpu_bias = torch.randn(n,generator=generator)*.2
                    addition.copy_(cpu_bias)
                    expected = expected + cpu_bias.double()
                for arm, fn in functions.items():
                    out = outputs[arm]
                    driver.memset_async(out.data_ptr(), 255, out.numel()*4, stream.cuda_stream)
                    if replay:graphs[arm].replay()
                    else:fn()
                    actual = out.cpu()
                    close = torch.isclose(actual.double(), expected, rtol=1e-4, atol=1e-5)
                    row = {'arm': arm, 'pattern': pattern, 'replay': replay, 'elements': out.numel(),
                           'mismatches': int((~close).sum()), 'max_abs': float((actual.double()-expected).abs().max()),
                           'actual_sha256': sha256(actual.numpy().tobytes()).hexdigest(),
                           'expected_sha256': sha256(expected.numpy().tobytes()).hexdigest()}
                    checks.append(row)
                    assert bool(close.all()), (m,n,k,row)
                assert torch.equal(a.cpu(),left) and torch.equal(b.cpu(),right)
                if bias:assert torch.equal(addition.cpu(),cpu_bias)
                guards(driver, backings)
        # Restore nontrivial timed operands after exact integer stress.
        a.copy_(torch.randn(m,k)*.25);b.copy_(torch.randn(n,k)*.25)
        samples = paired(functions, repeats=16, samples=15, rounds=3)
        records.append({'shape': [m,n,k], 'bias': bias, 'checks': checks, 'samples': samples, 'inventory': inventory})
        Path('results/result.json').write_text(json.dumps({'passed': False, 'environment': environment(), 'records': records}, indent=2))
        stream.synchronize()
        for module in modules:driver.unload(module)
    Path('results/result.json').write_text(json.dumps({'passed': True, 'environment': environment(), 'records': records}, indent=2))
