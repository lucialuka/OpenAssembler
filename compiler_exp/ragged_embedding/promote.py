"""Promote exact validated source bytes while preserving unrelated production work."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
proof = json.loads((HERE/'candidate-audit.json').read_text())
assert proof['passed'] and proof['checks'] == 140
assert json.loads((HERE/'candidate-offline.json').read_text())['passed']
mapping = {f'openassembler/modelfront/{name}.py': HERE/('candidate-'+name+'.py') for name in ('graph', 'kernels', 'reference', 'runtime')}
mapping['openassembler/modelfront/kernels_ragged.py'] = HERE/'kernels_ragged.py'
for target, source in mapping.items():
    assert hashlib.sha256(source.read_bytes()).hexdigest() == proof['source_hashes'][target]
    if source.name.startswith('candidate-'):
        assert (ROOT/target).read_bytes() == (HERE/'baseline'/Path(target).name).read_bytes(), 'production changed: '+target
    else: assert not (ROOT/target).exists()
assert not (ROOT/'tests/test_model_ragged.py').exists()
for target, source in mapping.items(): shutil.copyfile(source, ROOT/target)
shutil.copyfile(HERE/'test_ragged_embedding.py', ROOT/'tests/test_model_ragged.py')
(HERE/'promotion.json').write_text(json.dumps(dict(passed=True, source_hashes=proof['source_hashes'], proof_sha256=hashlib.sha256((HERE/'candidate-audit.json').read_bytes()).hexdigest()), indent=2)+'\n')
print('Promoted four validated modules, ragged emitter and regression tests')
