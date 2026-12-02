"""Recheck full retained tensors, regenerated original plans and exact native code."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]


def sha(data): return hashlib.sha256(data).hexdigest()


def run(report_path, output, candidate):
    if candidate:
        from install_candidate import install
        install()
    import torch
    from openassembler import build
    from openassembler.container.cubin import text_words, regcount
    from openassembler.modelfront.graph import capture_model
    from openassembler.modelfront.kernels import prepare, canonical
    from openassembler.modelfront.optimization import optimize_plan
    from openassembler.ptx.parse import parse_module
    result = json.loads(report_path.read_text()); report = result['report']
    assert result['returncode'] == 0 and report['passed'] and report['error'] is None
    assert len(report['checks']) == 140 and len(report['runs']) == 12
    assert {(r['scale'], r['iteration']) for r in report['runs'] if 'iteration' in r} == {(s, i) for s in ('small', 'standard') for i in range(3)}
    assert sum('profiler' in row for row in report['runs']) == 2
    assert all(row.get('guards', row.get('profiler'))['passed'] for row in report['runs'])
    archive_path = HERE/result['archive']['path']
    assert sha(archive_path.read_bytes()) == result['archive']['sha256']
    rows, elements = [], 0
    with zipfile.ZipFile(archive_path) as archive:
        for name, digest in result['source_hashes'].items():
            if name.endswith('.py') or name.endswith('suite.json'):
                assert sha(archive.read(name)) == digest, name
                if name.startswith('tests/whole_stack_tests/'):
                    assert sha((ROOT/name).read_bytes()) == digest
        # Sources changed after the first run only when independently recorded.
        # The graph must reproduce identical original plans; all native outputs
        # are regenerated from the candidate selected for promotion below.
        tensors = torch.load(io.BytesIO(archive.read('work/tensors.pt')), map_location='cpu', weights_only=True)
        assert set(tensors) == {row['name'] for row in report['checks']}
        for check in report['checks']:
            pair = tensors[check['name']]; a, b = pair['actual'], pair['expected']
            assert a.shape == b.shape and a.numel() == check['elements'] and check['passed']
            torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)
            elements += a.numel()
        for name in sorted(name for name in archive.namelist() if name.startswith('work/') and name.endswith('/native-ledger.json')):
            prefix = name.removesuffix('native-ledger.json')
            ledger = json.loads(archive.read(name)); plan = json.loads(archive.read(prefix+'plan.json'))
            assert sha(canonical(plan)) == ledger['plan_sha256']
            if prefix in ('work/small/', 'work/standard/'):
                sys.path.insert(0, str(ROOT/'tests/whole_stack_tests'))
                from cases import case_config, model_case
                scale = prefix.split('/')[1]
                _, model, inputs, _ = model_case(case_config('ragged_recommender', scale))
                regenerated = optimize_plan(capture_model(model, inputs), storage_views=True, reuse_storage=False)
                regenerated['optimizer'] = {'name': 'adamw', 'weight_decay': .01}
                assert regenerated == plan, ('original graph changed', scale)
            _, steps, kernels = prepare(plan)
            assert steps == ledger['steps'] and set(kernels) == set(ledger['kernels'])
            source = '.version 8.7\n.target sm_80\n.address_size 64\n'+'\n'.join(kernels[key].ptx for key in sorted(kernels))
            assert source.encode() == archive.read(prefix+'sources/native.ptx')
            binary = archive.read(prefix+ledger['cubin'])
            assert sha(binary) == ledger['cubin_sha256']
            module = parse_module(source)
            for key, kernel in kernels.items():
                _, _, words, _, registers = build.generate(module.kernels[key], 'sm_80', 'opt')
                assert words == text_words(binary, key)
                assert registers == regcount(binary, key) == ledger['kernels'][key]['registers']
                rows.append(dict(bundle=prefix, entry=key, op=kernel.op, registers=registers, words_sha256=sha(b''.join(word.to_bytes(16, 'little') for word in words)), passed=True))
    mapping = {f'openassembler/modelfront/{name}.py': HERE/('candidate-'+name+'.py') for name in ('graph', 'kernels', 'reference', 'runtime')}
    mapping['openassembler/modelfront/kernels_ragged.py'] = HERE/'kernels_ragged.py'
    source_hashes = {name: sha((path if candidate else ROOT/name).read_bytes()) for name, path in mapping.items()}
    for name, digest in source_hashes.items():
        assert digest == result['source_hashes'][name], ('source differs from hardware', name)
    proof = dict(passed=True, backend='candidate' if candidate else 'production', checks=140, elements=elements,
                 report=report_path.name, report_sha256=sha(report_path.read_bytes()), archive_sha256=result['archive']['sha256'],
                 source_hashes=source_hashes, native_comparisons=rows, script_sha256=sha(Path(__file__).read_bytes()))
    output.write_text(json.dumps(proof, indent=2)+'\n')
    print('Passed 140 complete tensor/state checks and', len(rows), 'exact native comparisons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('report', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--candidate', action='store_true'); args = parser.parse_args()
    run(args.report, args.output, args.candidate)
