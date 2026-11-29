"""Recheck full states, binary/source identities and whole-stack timing records."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import sys
from unittest.mock import patch
import zipfile

import torch

from openassembler.container.cubin import regcount, text_words
from openassembler.modelfront import kernels_register_matmul
from openassembler.modelfront.kernels import emit_kernel


ARMS = {'incumbent', 'candidate', 'incumbent_ptxas', 'candidate_ptxas'}


def digest(data):
    return sha256(data).hexdigest()


def binary_check(binary, name, record):
    words = b''.join(word.to_bytes(16, 'little') for word in text_words(binary, name))
    assert digest(words) == record['text_sha256']
    assert regcount(binary, name) == record['registers']


def timing_round(row, arms):
    assert set(row['samples_ms']) == arms
    assert len(row['orders']) == 15
    assert all(len(order) == len(arms) and set(order) == arms for order in row['orders'])
    for arm, samples in row['samples_ms'].items():
        assert len(samples) == 15 and all(math.isfinite(x) and x > 0 for x in samples)
        assert statistics.median(samples) == row['medians_ms'][arm]


def timings(rounds, arms):
    assert len(rounds) == 3
    for row in rounds:timing_round(row, arms)
    return {arm: statistics.median(row['medians_ms'][arm] for row in rounds) for arm in sorted(arms)}


def envelope(directory):
    data = (directory/'result.json').read_bytes()
    obj = json.loads(data)
    assert obj['returncode'] == 0 and obj['result']['passed'] is True
    sources = {name: value for name, value in obj['source_sha256'].items()
               if name.startswith('openassembler/') and name.endswith('.py')}
    assert sources and all(digest(Path(name).read_bytes()) == value for name, value in sources.items())
    frozen = Path(__file__).parent/'whole_stack_source'
    for name, value in json.loads((frozen/'manifest.json').read_text())['files'].items():
        assert digest((frozen/name).read_bytes()) == value
        # The protocol is retained for readers; the earlier runner transported Python/JSON only.
        if name != 'PROTOCOL.md':assert obj['source_sha256']['tests/whole_stack_tests/'+name] == value
    return obj['result'], {'run': directory.name, 'result_sha256': digest(data),
                           'archive_sha256': digest((directory/'artifacts.zip').read_bytes()),
                           'production_sources': sources}


def model_audit(directory):
    result, report = envelope(directory)
    report['models'] = []
    assert {row['config']['scale'] for row in result['rows']} == {'small', 'standard'}
    with zipfile.ZipFile(directory/'artifacts.zip') as archive:
        for model in result['rows']:
            assert model['passed']
            scale = model['config']['scale']
            if model['config']['repo'] == 'residual_regression' and scale == 'small':
                assert model['ledgers']['incumbent'] == model['ledgers']['candidate']
            root = f'results/{scale}/'
            checks = {(row['iteration'], row['arm'], row['field']): row for row in model['checks']}
            assert len(checks) == len(model['checks']) == 480
            assert {i for i, _, _ in checks} == set(range(8))
            assert {arm for _, arm, _ in checks} == ARMS
            assert set(Counter((i, arm) for i, arm, _ in checks).values()) == {15}
            for row in checks.values():
                assert row['mismatches'] == 0 and row['elements'] > 0
                assert math.isfinite(row['max_abs']) and row['max_abs'] >= 0
                assert len(row['actual_sha256']) == len(row['expected_sha256']) == 64
                assert bool(row.get('graph_replay')) == (row['iteration'] >= 4)
            snapshot_elements = 0
            for i, suffix in ((0, '-state.pt'), (4, '-replay-state.pt')):
                for arm in sorted(ARMS):
                    state = torch.load(BytesIO(archive.read(root+arm+suffix)), weights_only=True, map_location='cpu')
                    assert state['actual'].keys() == state['expected'].keys()
                    for field, actual in state['actual'].items():
                        expected = state['expected'][field]
                        row = checks[i, arm, field]
                        assert digest(actual.numpy().tobytes()) == row['actual_sha256']
                        assert digest(expected.numpy().tobytes()) == row['expected_sha256']
                        assert actual.numel() == row['elements']
                        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
                        snapshot_elements += actual.numel()
            for arm in ('incumbent', 'candidate'):
                ledger = model['ledgers'][arm]
                native = archive.read(root+arm+'/'+ledger['cubin'])
                ptx = archive.read(root+arm+'/sources/native.ptx')
                assert digest(native) == ledger['cubin_sha256']
                assert digest(ptx) == ledger['source_sha256']
                for name, record in ledger['kernels'].items():
                    assert record['compiled_by'] == 'openassembler'
                    binary_check(native, name, record)
                    if arm == 'candidate':
                        sig = record['signature']
                        kernel = emit_kernel(sig['op'], [{'shape': x} for x in sig['inputs']],
                                             {'shape': sig['output']}, sig['attrs'])
                        assert kernel.name == name and kernel.ptx.encode() in ptx
                control = model['ptxas_controls'][arm+'_ptxas']
                binary = archive.read(root+arm+'-ptxas-control.cubin')
                assert digest(binary) == control['cubin_sha256']
                assert control['kernels'].keys() == ledger['kernels'].keys()
                for name, record in control['kernels'].items():binary_check(binary, name, record)
                audit = model['audits'][arm]
                assert audit['passed'] and not audit['unknown_compute_kernels']
                assert audit['kernel_counts'] == model['audits'][arm+'_ptxas']['kernel_counts']
                assert model['audits'][arm+'_ptxas']['passed']
                expected_launches = 32 if model['config']['repo'] == 'cnn_energy' else 26
                assert sum(audit['kernel_counts'].values()) == audit['observed_compute_launches'] == expected_launches
            timing_round({'samples_ms': model['direct_ms'], 'orders': model['direct_orders'],
                          'medians_ms': model['direct_median_ms']}, ARMS | {'eager', 'inductor'})
            graph = timings(model['resident_graph'], ARMS | {'eager', 'inductor'})
            report['models'].append({'config': model['config'], 'environment': model['environment'],
                                     'complete_field_checks': len(checks), 'snapshot_fields': 120,
                                     'snapshot_elements': snapshot_elements,
                                     'direct_median_ms': model['direct_median_ms'], 'graph_median_ms': graph})
    report['passed'] = True
    return report


def matrix_audit(directory):
    result, report = envelope(directory)
    report.update(environment=result['environment'], cases=[])
    assert len(result['records']) == 10
    with zipfile.ZipFile(directory/'artifacts.zip') as archive:
        for case in result['records']:
            m, n, k = case['shape']
            assert len(case['inventory']) == (2 if tuple(case['shape']) in kernels_register_matmul.REGISTER_TILE_SHAPES else 1)
            root = f'results/{m}-{n}-{k}' + ('-bias/' if case['bias'] else '/')
            arms = ARMS | {'triton', 'cublas'}
            keys = {(row['arm'], row['pattern'], row['replay']) for row in case['checks']}
            assert len(keys) == len(case['checks']) == 60
            assert keys == {(arm, pattern, replay) for arm in arms for pattern in
                            ('normal', 'zero', 'integer', 'cancellation', 'offset') for replay in (0, 1)}
            assert all(row['mismatches'] == 0 and math.isfinite(row['max_abs']) for row in case['checks'])
            resources = {}
            for name, record in case['inventory'].items():
                path = Path(record['module'])
                binary = archive.read(root+path.as_posix())
                assert record['compiled_by'] == 'openassembler'
                assert digest(binary) == record['cubin_sha256']
                binary_check(binary, name, record)
                ptx = archive.read(root+path.with_name('kernel.ptx').as_posix())
                assert digest(ptx) == record['source_sha256']
                sig = record['signature']
                # Reproduce both the frozen incumbent and ordinary production selection.
                if name.startswith('oa_register_mm_'):
                    kernel = emit_kernel(sig['op'], [{'shape': x} for x in sig['inputs']], {'shape': sig['output']})
                else:
                    with patch.object(kernels_register_matmul, 'select', lambda base: base):
                        kernel = emit_kernel(sig['op'], [{'shape': x} for x in sig['inputs']], {'shape': sig['output']})
                assert kernel.name == name and kernel.ptx.encode() in ptx
                reference = archive.read(root+path.with_name('reference.cubin').as_posix())
                resources[name] = {'native_registers': record['registers'],
                                   'native_cubin_sha256': record['cubin_sha256'],
                                   'ptxas_registers': regcount(reference, name),
                                   'ptxas_cubin_sha256': digest(reference),
                                   'ptxas_text_sha256': digest(b''.join(word.to_bytes(16, 'little') for word in text_words(reference, name))),
                                   'source_sha256': record['source_sha256']}
            report['cases'].append({'shape': case['shape'], 'bias': case['bias'], 'checks': len(keys),
                                    'resources': resources,
                                    'median_us': {arm: value*1000 for arm, value in timings(case['samples'], arms).items()}})
    report['passed'] = True
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cnn', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {'schema': 1, 'passed': False, 'auditor_python': sys.version, 'auditor_torch': torch.__version__,
              'auditor_sha256': digest(Path(__file__).read_bytes()),
              'cnn': model_audit(args.cnn), 'residual': model_audit(args.model), 'matrix': matrix_audit(args.matrix)}
    result['passed'] = True
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'passed': True, 'field_checks': 1920, 'kernel_checks': 600,
                      'snapshot_elements': sum(row['snapshot_elements'] for group in ('cnn', 'residual') for row in result[group]['models'])}))
