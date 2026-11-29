"""Complete FP64 controls for parallel CNN reductions, with guarded replay."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import torch

from exp.ml_suite.common import guarded, guards, launch, paired
from exp.model_perf.campaign import environment
from exp.model_perf.cnn_reductions import enable
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_tensor import TensorStage, TensorRecipe, build_tensor_kernels


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    torch.cuda.set_stream(stream)
    driver = Driver()
    cases = []
    for batch, channels, outputs, h, w in ((2, 3, 12, 23, 29), (2, 12, 12, 23, 29),
                                         (8, 3, 32, 32, 32), (8, 32, 32, 32, 32),
                                         (1, 2, 5, 7, 9)):
        shape = [batch, outputs, h, w]
        cases.append(('conv2d_dw', [shape, [batch, channels, h, w]], [outputs, channels, 3, 3],
                      {'stride': [1, 1], 'padding': [1, 1], 'dilation': [1, 1]}))
    for shape in ([2, 12, 23, 29], [8, 32, 32, 32], [1, 5, 7, 9]):
        for reduce_batch in (False, True):
            cases.append(('sum_to', [shape], [1 if reduce_batch else shape[0], shape[1], 1, 1], {}))
    records = []
    for i, (op, shapes, output_shape, attrs) in enumerate(cases):
        with ExitStack() as stack:
            enable(stack)
            kernel = emit_kernel(op, [{'shape': x} for x in shapes], {'shape': output_shape}, attrs)
        directory = Path('results')/str(i)
        stage = TensorStage(kernel.name, op, tuple('a'+str(j) for j in range(len(shapes))), 'out',
                            '.version 8.7\n.target sm_80\n.address_size 64\n'+kernel.ptx,
                            kernel.launch, kernel.signature)
        inventory = build_tensor_kernels(directory, [TensorRecipe('probe', op, {}, {}, (stage,))])
        entry = inventory[kernel.name]
        module = driver.load((directory/entry['module']).read_bytes())
        fn = driver.function(module, kernel.name)
        controls = []
        for shape in [*shapes, output_shape]:
            backing, view = guarded(driver, shape)
            controls.append((backing, view))
        inputs = [pair[1] for pair in controls[:-1]]
        output = controls[-1][1]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch(driver, fn, kernel.launch, [*inputs, output])
        checks = []
        for pattern in ('normal', 'zero', 'integer', 'cancellation', 'offset'):
            for replay in range(2):
                gen = torch.Generator().manual_seed(8171 + replay)
                cpu = [torch.randn(shape, generator=gen)*.25 for shape in shapes]
                if pattern == 'zero':
                    for value in cpu:value.zero_()
                elif pattern == 'integer':
                    cpu = [torch.randint(-2, 3, shape, generator=gen).float() for shape in shapes]
                elif pattern == 'cancellation':
                    for value in cpu:
                        value.view(-1)[1::2] = -value.view(-1)[::2][:value.numel()//2]
                elif pattern == 'offset':
                    cpu = [(value*8).round()/8+4 for value in cpu]
                for destination, value in zip(inputs, cpu):destination.copy_(value)
                if op == 'conv2d_dw':
                    expected = torch.nn.grad.conv2d_weight(cpu[1].double(), output_shape, cpu[0].double(), **attrs)
                else:
                    expected = cpu[0].double().sum_to_size(output_shape)
                driver.memset_async(output.data_ptr(), 255, output.numel()*4, stream.cuda_stream)
                if replay:graph.replay()
                else:launch(driver, fn, kernel.launch, [*inputs, output])
                actual = output.cpu()
                close = torch.isclose(actual.double(), expected, rtol=1e-4, atol=1e-5)
                row = {'pattern': pattern, 'replay': replay, 'elements': actual.numel(),
                       'mismatches': int((~close).sum()), 'max_abs': float((actual.double()-expected).abs().max()),
                       'actual_sha256': sha256(actual.numpy().tobytes()).hexdigest()}
                checks.append(row)
                assert bool(close.all()), (i, row)
                for value, truth in zip(inputs, cpu):assert torch.equal(value.cpu(), truth)
                guards(driver, [pair[0] for pair in controls])
        records.append({'op': op, 'inputs': shapes, 'output': output_shape, 'attrs': attrs,
                        'checks': checks, 'kernel': entry})
        stream.synchronize()
        driver.unload(module)
    Path('results/result.json').write_text(json.dumps({'passed': True, 'environment': environment(), 'records': records}, indent=2))
