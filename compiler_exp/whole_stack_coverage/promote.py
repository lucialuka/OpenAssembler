"""Promote only independently checked algebra/indexing/CE sources and regressions."""
import hashlib,json,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':
    proofs=[json.loads((HERE/('candidate-audit-'+name+'.json')).read_text())for name in ('main','primitives','current')]
    assert all(proof['passed']for proof in proofs)
    assert [proof['checks']for proof in proofs]==[318,30,57]
    assert sum(len(proof['native_comparisons'])for proof in proofs)==415
    mapping={f'openassembler/modelfront/{name}.py':f'candidate-{name}.py'for name in ('graph','kernels','reference')}
    mapping['openassembler/modelfront/kernels_coverage.py']='kernels_coverage.py'
    for name,source in mapping.items():
        if not name.endswith('kernels_coverage.py'):
            assert (ROOT/name).read_bytes()==(HERE/'baseline'/Path(name).name).read_bytes(),name
        else:assert not(ROOT/name).exists()
        assert all(proof['source_hashes'][name]==sha(HERE/source)for proof in proofs)
    updates=json.loads((HERE/'test-updates.json').read_text());assert updates['passed']
    for row in updates['files']:assert sha(ROOT/row['path'])==row['before_sha256']
    assert not(ROOT/'tests/test_model_coverage.py').exists()
    for name,source in mapping.items():shutil.copyfile(HERE/source,ROOT/name)
    for row in updates['files']:shutil.copyfile(HERE/('updated-'+Path(row['path']).name),ROOT/row['path'])
    shutil.copyfile(HERE/'test_model_coverage.py',ROOT/'tests/test_model_coverage.py')
    (HERE/'promotion.json').write_text(json.dumps(dict(passed=True,source_hashes={name:sha(ROOT/name)for name in mapping},test_updates=updates['files'],proof_hashes={name:sha(HERE/name)for name in ('candidate-audit-main.json','candidate-audit-primitives.json','candidate-audit-current.json')}),indent=2)+'\n')
    print('Promoted three validated modules, new primitive emitter and 65 focused regressions')
