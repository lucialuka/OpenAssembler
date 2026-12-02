"""Bind production sources, independent numerical gates and package evidence."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


candidate=json.loads((HERE/'candidate-audit.json').read_text())
production=json.loads((HERE/'production-audit.json').read_text())
wheel=json.loads((HERE/'wheel-audit.json').read_text())
offline=json.loads((HERE/'production-offline.json').read_text())
model_path=ROOT/'compiler_exp/ragged_embedding/backend-continuity.json'
model=json.loads(model_path.read_text())
assert all(row['passed']for row in (candidate,production,wheel,offline,model))
assert candidate['source_hashes']==production['source_hashes']
assert candidate['native_comparisons']==production['native_comparisons']
assert production['hardware_checks']==414 and production['original_region_checks']==24
assert len(production['native_comparisons'])==wheel['native_comparisons']==40
assert offline['checks']==312 and all(row['passed']for row in offline['results'])
assert len(model['native_comparisons'])==110 and model['checks']==140
assert '917 passed' in (HERE/'production-regressions.log').read_text()
assert '122 passed' in (HERE/'candidate-tests-final.log').read_text()
assert '1802 passed' in (HERE/'candidate-regressions.log').read_text()
assert 'KeyboardInterrupt' in (HERE/'candidate-regressions.log').read_text()
assert 'Documentation check passed' in (HERE/'docs-check.log').read_text()
for name,digest in production['source_hashes'].items():assert sha(ROOT/name)==digest,name
assert sha(ROOT/'tests/test_ragged_scalars.py')==sha(HERE/'test_ragged_scalars.py')
assert sha(ROOT/'tests/ragged_scalar_helpers.py')==sha(HERE/'fixtures.py')
names=('candidate-audit.json','production-audit.json','candidate-offline.json','production-offline.json',
       'promotion.json','wheel-audit.json','wheel-native-audit.json','candidate-tests-final.log',
       'production-regressions.log','candidate-regressions.log','docs-check.log','ptx-reference.json',
       'baseline-rejections.json','recovered-encodings.json')
scripts=('make_candidate.py','install_candidate.py','fixtures.py','test_ragged_scalars.py','run_tests.py',
         'offline.py','hardware_gate.py','run_modal.py','audit.py','promote.py','wheel_audit.py','record_validation.py')
record=dict(passed=True,stage='promoted',whole_gap_program_complete=False,
            source_hashes=production['source_hashes'],production_regression_tests=917,new_regression_tests=122,
            native_ptx_checks=312,a100_launches=414,original_backward_regions=24,
            exact_native_comparisons=40,previous_model_native_comparisons=110,
            packaged_source_identities=len(wheel['source_hashes']),
            exhaustive_sweep=dict(status='interrupted deliberately after relevant gates passed',passed_before_interruption=1802,complete=False),
            evidence_hashes={name:sha(HERE/name)for name in names},
            experiment_source_hashes={name:sha(HERE/name)for name in scripts},
            previous_model_continuity_sha256=sha(model_path),
            remaining=['general ordered/shared floating atomics','automatic custom-op graph integration',
                       'efficient sparse aggregation','remaining original 51-gap gates'])
(HERE/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
print('Recorded 917 production tests, 414 A100 launches and 40 exact native binaries')
