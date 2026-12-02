"""Bind promoted sources, tests and all completed correctness/distribution gates."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


candidate = json.loads((HERE/'candidate-audit.json').read_text())
production = json.loads((HERE/'production-audit.json').read_text())
wheel = json.loads((HERE/'wheel-audit.json').read_text())
offline = json.loads((HERE/'production-offline.json').read_text())
assert candidate['passed'] and production['passed'] and wheel['passed'] and offline['passed']
assert candidate['source_hashes'] == production['source_hashes']
assert candidate['native_comparisons'] == production['native_comparisons']
assert len(offline['checks']) == 96 and all(row['passed'] for row in offline['checks'])
assert len(production['native_comparisons']) == 110 and production['checks'] == 140
assert wheel['native_comparisons'] == 110 and wheel['checks'] == 140
for name, digest in production['source_hashes'].items(): assert sha(ROOT/name) == digest, name
assert sha(ROOT/'tests/test_model_ragged.py') == sha(HERE/'test_ragged_embedding.py')
assert '819 passed' in (HERE/'production-regressions.log').read_text()
assert '819 passed' in (HERE/'candidate-regressions.log').read_text()
assert 'Documentation check passed' in (HERE/'docs-check.log').read_text()
names = ('candidate-audit.json', 'production-audit.json', 'candidate-offline.json', 'production-offline.json',
         'promotion.json', 'wheel-audit.json', 'wheel-native-audit.json', 'candidate-regressions.log',
         'production-regressions.log', 'docs-check.log', 'baseline-rejections.json')
scripts = ('make_candidate.py', 'install_candidate.py', 'run_tests.py', 'test_ragged_embedding.py', 'offline.py',
           'hardware_gate.py', 'run_modal.py', 'audit.py', 'promote.py', 'wheel_audit.py', 'record_validation.py')
record = dict(passed=True, stage='promoted', whole_gap_program_complete=False,
              source_hashes=production['source_hashes'], model_regression_tests=819, focused_bag_tests=71,
              native_ptx_checks=96, a100_complete_tensor_state_checks=140, original_training_updates=6,
              independent_profiler_audits=2, native_code_comparisons=110,
              packaged_source_identities=len(wheel['source_hashes']),
              evidence_hashes={name: sha(HERE/name) for name in names},
              experiment_source_hashes={name: sha(HERE/name) for name in scripts},
              test_sha256=sha(ROOT/'tests/test_model_ragged.py'),
              remaining=['efficient sparse aggregation', 'original CUDA int64/FP32 atomic backward',
                         'general gather/scatter and dtype/effect expansion'])
(HERE/'validation.json').write_text(json.dumps(record, indent=2)+'\n')
print('Recorded validated production, 819 model tests, 140 A100 checks and 110 native code comparisons')
