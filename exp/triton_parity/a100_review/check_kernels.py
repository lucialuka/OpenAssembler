"""Run with PYTHONPATH=. PYTORCH_NO_CUDA_MEMORY_CACHING=1 under compute-sanitizer."""
import ctypes
import json
from pathlib import Path
import tempfile

import torch

from openassembler.build import Options, compile_paths
from openassembler.gpu.cuda_driver import Driver
from openassembler.modelfront.kernels import emit_kernel
from openassembler.modelfront.kernels_ragged import _tiled_bag_gradient


def check(driver, directory, kernel, cpu_inputs, expected, *, tokens=None):
    source = directory / (kernel.name + '.ptx')
    source.write_text('.version 8.7\n.target sm_80\n.address_size 64\n' + kernel.ptx)
    output = directory / kernel.name
    if not output.is_dir():
        assert compile_paths(source, output, Options(no_sass=True)).rc == 0
    module = driver.load((output / 'cubin' / (kernel.name + '.cubin')).read_bytes())
    try:
        fn = driver.function(module, kernel.name)
        inputs = [value.cuda() for value in cpu_inputs]
        actual = torch.empty(kernel.output, device='cuda')
        args = [ctypes.c_uint64(x.data_ptr()) for x in [*inputs, actual]]
        if tokens is not None:
            args.append(ctypes.c_uint32(tokens))
        for poison in (float('nan'), -123.5):
            actual.fill_(poison)
            torch.cuda.synchronize()
            driver.launch(fn, kernel.grid, (kernel.threads, 1, 1), args)
            torch.cuda.synchronize()
            # Inputs to this gate are binary fractions. Bag sizes in mean
            # mode can still require a rounded division.
            torch.testing.assert_close(actual.cpu(), expected, atol=2e-6, rtol=1e-6)
    finally:
        driver.unload(module)


def main():
    torch.manual_seed(19)
    torch.cuda.init()
    torch.empty(1, device='cuda')
    driver = Driver()
    cases = []
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for m, n, k in [(3, 5, 16), (33, 35, 32), (33, 35, 33), (2048, 2048, 2048)]:
            x, w = [torch.randint(-2, 3, (rows, k)).float() for rows in (m, n)]
            kernel = emit_kernel('linear', [{'shape': list(t.shape)} for t in (x, w)], {'shape': [m, n]})
            check(driver, root, kernel, [x, w], x @ w.T)
            cases.append(['linear', m, n, k])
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
