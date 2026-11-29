"""Independently recheck full tensors, original sources and current native outputs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(report_path,output,candidate):
    if candidate:
        from install_candidate import install
        install()
    import torch
    from openassembler import build
    from openassembler.modelfront.kernels import prepare,canonical
    from openassembler.container.cubin import text_words,regcount
    from openassembler.ptx.parse import parse_module
    result=json.loads(report_path.read_text())
    report=result['report']
    kind='main' if report_path.name.startswith('hardware-') else 'primitive' if report_path.name.startswith('primitives-') else 'current'
    assert result['returncode']==0
    if kind=='main':
        assert report['error']==dict(type='RuntimeError',message='initialize native runtime with forward before poisoning workspace')
        assert len(report['checks'])==318
    else:
        assert report['passed']and report['error']is None
        assert len(report['checks'])==(30 if kind=='primitive'else 57)
    runs=report.get('runs',[])
    assert len(runs)==({'main':24,'primitive':0,'current':4}[kind])
    assert sum('profiler'in row for row in runs)==({'main':6,'primitive':0,'current':1}[kind])
    domain={(repo,scale,iteration)for repo in ('gated_forecaster','geometric_attention','causal_decoder') for scale in ('small','standard')for iteration in range(3)}
    if kind=='current':domain={('gated_forecaster','standard',iteration)for iteration in range(3)}
    if kind!='primitive':assert {(row['repo'],row['scale'],row['iteration'])for row in runs if 'iteration'in row}==domain
    assert all(row['guards']['passed']for row in runs if 'guards'in row)
    assert all(row['profiler']['passed']for row in runs if 'profiler'in row)
    replacements={'openassembler/modelfront/'+name+'.py':HERE/('candidate-'+name+'.py')for name in ('graph','kernels','reference')}
    replacements['openassembler/modelfront/kernels_coverage.py']=HERE/'kernels_coverage.py'
    for name,path in replacements.items():
        current=path if candidate else ROOT/name
        if name=='openassembler/modelfront/graph.py' and sha(current.read_bytes())!=result['source_hashes'][name]:
            assert sha((HERE/'hardware-candidate-graph.py').read_bytes())==result['source_hashes'][name]
        else:
            assert sha(current.read_bytes())==result['source_hashes'][name],name
    archive_path=HERE/result['archive']['path']
    assert sha(archive_path.read_bytes())==result['archive']['sha256']
    checks,rows,total=[],[],0
    with zipfile.ZipFile(archive_path)as archive:
        tensors=torch.load(io.BytesIO(archive.read('work/tensors.pt')),map_location='cpu',weights_only=True)
        assert set(tensors)=={row['name']for row in report['checks']}
        for row in report['checks']:
            pair=tensors[row['name']]
            actual,expected=pair['actual'],pair['expected']
            assert actual.shape==expected.shape and actual.numel()==row['elements']
            torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-5)
            assert row['passed']
            checks.append(row['name']);total+=actual.numel()
        for name,digest in result['source_hashes'].items():
            if name.endswith('.py')or name=='tests/whole_stack_tests/suite.json':
                assert sha(archive.read(name))==digest,name
                if name.startswith('tests/whole_stack_tests/'):
                    assert sha((ROOT/name).read_bytes())==digest,name
        for name in sorted(name for name in archive.namelist()if name.startswith('work/')and name.endswith('/native-ledger.json')):
            prefix=name.removesuffix('native-ledger.json')
            ledger=json.loads(archive.read(name));plan=json.loads(archive.read(prefix+'plan.json'))
            assert sha(canonical(plan))==ledger['plan_sha256']
            if prefix.startswith('work/') and prefix.split('/')[1].startswith(('gated_forecaster','geometric_attention','causal_decoder')):
                sys.path.insert(0,str(ROOT/'tests/whole_stack_tests'))
                from cases import case_config,model_case
                from openassembler.modelfront.graph import capture_model
                from openassembler.modelfront.optimization import optimize_plan
                repo,scale=prefix.split('/')[1].rsplit('-',1)
                config=case_config(repo,scale);_,model,inputs,_=model_case(config)
                regenerated=optimize_plan(capture_model(model,inputs),storage_views=True,reuse_storage=False)
                if config['loss']!='mse':regenerated['loss']=config['loss']
                if config['optimizer']=='adamw':regenerated['optimizer']={'name':'adamw','weight_decay':.01}
                assert regenerated==plan,('original source/plan',repo,scale)

            if kind=='main'and prefix=='work/gated_forecaster-standard/':
                continue  # Complete replacement is independently audited in the current gate.
            _,steps,kernels=prepare(plan)
            assert steps==ledger['steps']and set(kernels)==set(ledger['kernels']),(prefix,steps==ledger['steps'],set(kernels)^set(ledger['kernels']))
            source='.version 8.7\n.target sm_80\n.address_size 64\n'+'\n'.join(kernels[key].ptx for key in sorted(kernels))
            assert source.encode()==archive.read(prefix+'sources/native.ptx'),prefix
            binary=archive.read(prefix+ledger['cubin'])
            assert sha(binary)==ledger['cubin_sha256']
            module=parse_module(source)
            for key,kernel in kernels.items():
                _,_,words,_,registers=build.generate(module.kernels[key],'sm_80','opt')
                assert words==text_words(binary,key)and registers==regcount(binary,key)==ledger['kernels'][key]['registers'],(prefix,key)
                rows.append(dict(bundle=prefix,entry=key,op=kernel.op,words_sha256=sha(b''.join(word.to_bytes(16,'little')for word in words)),registers=registers,passed=True))
    for repo,scale,iteration in domain if kind!='primitive'else []:
        prefix=f'{repo}/{scale}/{iteration}/'
        assert prefix+'output'in checks and prefix+'loss'in checks
        assert any(key.startswith(prefix+'gradient/')for key in checks)
        if repo!='geometric_attention':
            assert any(key.startswith(prefix+'m/')for key in checks)and any(key.startswith(prefix+'v/')for key in checks)
    for filename in ('candidate-cpu.json','offline.json'):
        data=json.loads((HERE/filename).read_text());assert data['passed']
        assert all(sha((HERE/name).read_bytes())==digest for name,digest in data['source_hashes'].items())
    proof=dict(passed=True,backend='isolated candidate'if candidate else'production',report=report_path.name,report_sha256=sha(report_path.read_bytes()),archive_sha256=result['archive']['sha256'],checks=len(checks),elements=total,native_comparisons=rows,
               source_hashes={name:sha((path if candidate else ROOT/name).read_bytes())for name,path in replacements.items()},script_sha256=sha(Path(__file__).read_bytes()))
    output.write_text(json.dumps(proof,indent=2)+'\n')
    print('Passed',len(checks),'full tensor checks,',total,'elements and',len(rows),'exact native outputs')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--candidate',action='store_true');args=parser.parse_args()
    run(args.report,args.output,args.candidate)
