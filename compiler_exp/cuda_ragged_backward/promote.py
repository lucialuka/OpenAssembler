"""Promote only candidate bytes bound to independent hardware/native evidence."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
proof=json.loads((HERE/'candidate-audit.json').read_text())
assert proof['passed']and proof['hardware_checks']==414 and len(proof['native_comparisons'])==40
assert json.loads((HERE/'candidate-offline.json').read_text())['checks']==312
mapping={'openassembler/backend/ra.py':'ra.py','openassembler/backend/contracts.py':'contracts.py',
         'openassembler/backend/compile.py':'compile.py','openassembler/ptx/semantics.py':'semantics.py'}
for target,short in mapping.items():
    assert (ROOT/target).read_bytes()==(HERE/'baseline'/short).read_bytes(),target
    assert hashlib.sha256((HERE/('candidate-'+short)).read_bytes()).hexdigest()==proof['source_hashes'][target]
test=ROOT/'tests/test_backend_atomics.py';old=test.read_text()
new=old.replace('atom.global.add.f32 %old,[%address],%value;', 'atom.global.add.noftz.f32 %old,[%address],%value;')
assert new!=old and new==(HERE/'updated-test_backend_atomics.py').read_text()
assert not (ROOT/'tests/test_ragged_scalars.py').exists()
assert not (ROOT/'tests/ragged_scalar_helpers.py').exists()
for target,short in mapping.items():shutil.copyfile(HERE/('candidate-'+short),ROOT/target)
test.write_text(new)
shutil.copyfile(HERE/'test_ragged_scalars.py',ROOT/'tests/test_ragged_scalars.py')
shutil.copyfile(HERE/'fixtures.py',ROOT/'tests/ragged_scalar_helpers.py')
(HERE/'promotion.json').write_text(json.dumps(dict(passed=True,source_hashes=proof['source_hashes'],
    proof_sha256=hashlib.sha256((HERE/'candidate-audit.json').read_bytes()).hexdigest(),
    stale_rejection_before_sha256=hashlib.sha256(old.encode()).hexdigest(),
    stale_rejection_after_sha256=hashlib.sha256(new.encode()).hexdigest()),indent=2)+'\n')
print('Promoted four validated compiler/reference modules and 122 regression cases')
