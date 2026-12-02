"""PTX and encoded native execution with full buffers, poisoned registers and guards."""
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
if '--candidate' in sys.argv:
    from install_candidate import install
    install()
import torch
from openassembler import build
from openassembler.modelfront.kernels import emit_kernel
from openassembler.ptx.parse import parse_module
from openassembler.ptx.interp import Interp, Launch as PLaunch
from openassembler.emu.machine import Machine, Memory, Launch
from openassembler.emu.program import load_listing
from tests.backend_harness import listing


def payload(t):
    return struct.pack('<'+('q' if t.dtype == torch.int64 else 'f')*t.numel(), *t.flatten().tolist())


def cases():
    torch.manual_seed(42)
    for mode in ('sum', 'mean'):
        for last in (False, True):
            for single in (False, True):
                indices = torch.tensor([1] if single else [1, 1, 6, 1, 6])
                offsets = torch.tensor(([0, 1] if last else [0]) if single else
                                       ([0, 0, 2, 2, 5, 5] if last else [0, 0, 2, 2, 5]))
                weight = torch.randn(7, 3, requires_grad=True)
                attrs = dict(mode=mode, include_last_offset=last)
                expected = torch.nn.functional.embedding_bag(indices, weight, offsets, **attrs)
                seed = torch.randn_like(expected); expected.backward(seed)
                yield 'embedding_bag', [indices, offsets, weight.detach()], expected.detach(), attrs
                yield 'embedding_bag_grad', [indices, offsets, seed], weight.grad, attrs


def main():
    torch.set_num_threads(1)
    rows, guard = [], b'\xa5'*64
    for case, (op, tensors, expected, attrs) in enumerate(cases()):
        specs = [dict(shape=list(t.shape), dtype='i64' if t.dtype == torch.int64 else 'f32') for t in tensors]
        kernel = emit_kernel(op, specs, dict(shape=list(expected.shape)), attrs)
        module = parse_module(kernel.ptx)
        pointers = [0x100000000+i*0x100000 for i in range(4)]
        params = dict(zip(['a0', 'a1', 'a2', 'output'], pointers))
        before = [payload(t) for t in tensors] + [bytes([0xd3])*expected.numel()*4]
        for level in ('safe', 'opt'):
            code, labels, _, _, registers = build.generate(module.kernels[kernel.name], 'sm_80', level)
            program = load_listing(listing(code, labels))
            for engine in ('ptx', 'normal', 'poisoned'):
                memory = Memory()
                for address, data in zip(pointers, before): memory.write_bytes(address-64, guard+data+guard)
                for cx in range(kernel.grid[0]):
                    if engine == 'ptx':
                        Interp(module, kernel.name, PLaunch(grid=kernel.grid, block=(128, 1, 1), ctaid=(cx, 0, 0), params=params), memory).run()
                    else:
                        Machine(program, Launch(grid=kernel.grid, block=(128, 1, 1), ctaid=(cx, 0, 0), params=struct.pack('<4Q', *pointers), poison=0xdeadbeef if engine=='poisoned' else None), memory).run()
                for address, data in zip(pointers[:-1], before[:-1]):
                    assert bytes(memory.read(address-64+i, 1) for i in range(len(data)+128)) == guard+data+guard
                data = bytes(memory.read(pointers[-1]+i, 1) for i in range(expected.numel()*4))
                actual = torch.tensor(struct.unpack('<'+'f'*expected.numel(), data)).reshape(expected.shape)
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
                for off in (-64, expected.numel()*4): assert bytes(memory.read(pointers[-1]+off+i, 1) for i in range(64)) == guard
                rows.append(dict(case=case, op=op, attrs=attrs, engine=engine, level=level, passed=True, registers=registers, elements=expected.numel()))
        print(case, op, attrs, 'passed', flush=True)
    path = HERE / ('candidate-offline.json' if '--candidate' in sys.argv else 'production-offline.json')
    path.write_text(json.dumps(dict(passed=True, checks=rows, source_sha256=hashlib.sha256((HERE/'kernels_ragged.py').read_bytes()).hexdigest()), indent=2)+'\n')
    print('Passed', len(rows), 'full native/PTX checks')


if __name__ == '__main__': main()
