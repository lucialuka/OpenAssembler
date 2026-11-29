"""Bind the completed coverage improvement to original sources and validated code."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    proofs={}
    for name,count,native in (('main',318,271),('primitives',30,103),('current',57,41)):
        path=HERE/('production-audit-'+name+'.json')
        proof=json.loads(path.read_text())
        assert proof['passed'] and proof['backend']=='production'
        assert proof['checks']==count and len(proof['native_comparisons'])==native
        assert proof['script_sha256']==sha(HERE/'audit.py')
        assert proof['report_sha256']==sha(HERE/proof['report'])
        assert all(sha(ROOT/source)==digest for source,digest in proof['source_hashes'].items())
        report=json.loads((HERE/proof['report']).read_text())
        assert sha(HERE/report['archive']['path'])==report['archive']['sha256']
        proofs[name]=proof
    wheel=json.loads((HERE/'wheel-audit.json').read_text())
    assert wheel['passed']and wheel['native_outputs']==415
    assert wheel['script_sha256']==sha(HERE/'wheel_audit.py')and wheel['wheel_sha256']==sha(HERE/'wheel'/wheel['wheel'])
    assert all(sha(ROOT/name)==digest for name,digest in wheel['installed_sources'].items())
    assert re.search(r'748 passed in ',(HERE/'production-model-regressions.log').read_text())
    assert re.search(r'65 passed in ',(HERE/'candidate-tests.log').read_text())
    assert 'Documentation check passed:'in(HERE/'docs-check.log').read_text()
    baseline=json.loads((HERE/'baseline.json').read_text())
    assert len(baseline['results'])==8 and all(row['error']for row in baseline['results'])
    assert baseline['report_sha256']==sha(ROOT/'tests/whole_stack_tests/report.md')
    for repo in ('gated_forecaster','geometric_attention','causal_decoder'):
        assert (HERE/'corpus/repos'/repo/'model.py').read_bytes()==(ROOT/'tests/whole_stack_tests/repos'/repo/'model.py').read_bytes()
    for name in ('candidate-cpu.json','offline.json'):
        data=json.loads((HERE/name).read_text())
        assert data['passed']and all(sha(HERE/source)==digest for source,digest in data['source_hashes'].items())
    assert len(json.loads((HERE/'offline.json').read_text())['results'])==102
    promoted=json.loads((HERE/'promotion.json').read_text())
    assert promoted['passed']and all(sha(ROOT/name)==digest for name,digest in promoted['source_hashes'].items())
    for row in promoted['test_updates']:
        assert sha(ROOT/row['path'])==row['after_sha256']
    evidence=['baseline.json','candidate-cpu.json','offline.json','promotion.json','test-updates.json',
              'production-audit-main.json','production-audit-primitives.json','production-audit-current.json',
              'wheel-audit.json','candidate-tests.log','production-model-regressions.log','docs-check.log']
    result=dict(schema=1,date='2026-11-28',created_utc=datetime.now(timezone.utc).isoformat(),passed=True,
                all_gaps_closed=False,scope='Whole-stack report algebra/basic-indexing/wide-CE coverage for unchanged forecasting, geometric attention and decoder models on SM80/A100',
                model_tests=748,new_focused_tests=65,offline_executions=102,original_model_cases=6,steps_per_case=3,
                model_state_checks=318,additional_current_model_checks=57,supplementary_primitive_checks=30,
                native_outputs=415,installed_source_identities=len(wheel['installed_sources']),
                source_hashes=promoted['source_hashes'],test_source_hashes={name:sha(ROOT/name)for name in ('tests/test_model_coverage.py','tests/test_model_graph.py','tests/test_model_semantics.py')},
                evidence_sha256={name:sha(HERE/name)for name in evidence},experiment_source_hashes={p.relative_to(HERE).as_posix():sha(p)for p in sorted(HERE.rglob('*.py'))if'__pycache__'not in p.parts and'wheel'not in p.parts},
                remaining_report_coverage=['EmbeddingBag/ragged training','CUDA int64 conversion/FP32-atomic backward','custom-op integration','dynamic shapes and broader dtype/RNG/storage semantics'],
                performance_measured=False,script_sha256=sha(Path(__file__)))
    (HERE/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Passed whole-stack coverage integration: 748 model tests, six original A100 model cases and 415 exact native outputs')
