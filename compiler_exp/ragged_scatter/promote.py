"""Promote only measured, independently validated scatter region sources."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
proof=json.loads((HERE/'candidate-audit.json').read_text())
assert proof['passed']and proof['checks']==276
assert next(row for row in proof['timings']if row['scale']=='standard')['speedup']>1, 'do not promote a measured regression'
assert json.loads((HERE/'candidate-offline.json').read_text())['checks']==120
assert '837 passed'in(HERE/'candidate-regressions.log').read_text()
for name in('graph.py','kernels.py','kernels_ragged.py'):
    path=ROOT/'openassembler/modelfront'/name;source=HERE/('candidate-'+name)
    assert path.read_bytes()==(HERE/'baseline'/name).read_bytes(),name
    assert hashlib.sha256(source.read_bytes()).hexdigest()==proof['source_hashes']['openassembler/modelfront/'+name]
assert not(ROOT/'tests/test_model_ragged_scatter.py').exists()
for name in('graph.py','kernels.py','kernels_ragged.py'):
    shutil.copyfile(HERE/('candidate-'+name),ROOT/'openassembler/modelfront'/name)
shutil.copyfile(HERE/'test_ragged_scatter.py',ROOT/'tests/test_model_ragged_scatter.py')
(HERE/'promotion.json').write_text(json.dumps(dict(passed=True,source_hashes=proof['source_hashes'],
    proof_sha256=hashlib.sha256((HERE/'candidate-audit.json').read_bytes()).hexdigest()),indent=2)+'\n')
print('Promoted three validated modules and 18 region/policy regression cases')
