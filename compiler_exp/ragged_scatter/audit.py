"""Audit full tensor/state evidence, exact original plans and native binaries."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import zipfile

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE)]


def sha(data):return hashlib.sha256(data).hexdigest()


def run(report_path,output,candidate):
    if candidate:
        from install_candidate import install
        install()
    import torch
    from openassembler import build
    from openassembler.modelfront.graph import capture_model
    from openassembler.modelfront.kernels import prepare,canonical
    from openassembler.modelfront.optimization import optimize_plan
    from openassembler.ptx.parse import parse_module
    from openassembler.container.cubin import text_words,regcount
    result=json.loads(report_path.read_text());report=result['report']
    assert result['returncode']==0 and report['passed']and report['error']is None
    assert len(report['checks'])==276 and len(report['runs'])==24
    assert {(row['scale'],row['variant'],row['iteration'])for row in report['runs']if'scale'in row and'iteration'in row}=={
        (scale,variant,iteration)for scale in('small','standard')for variant in('deterministic','scatter_cas')for iteration in range(3)}
    assert sum('profiler'in row for row in report['runs'])==4
    assert all(row.get('guards',row.get('profiler'))['passed']for row in report['runs'])
    mapping={f'openassembler/modelfront/{name}.py':'candidate-'+name+'.py'for name in('graph','kernels','kernels_ragged')}
    for name,source in mapping.items():assert sha((HERE/source if candidate else ROOT/name).read_bytes())==result['source_hashes'][name],name
    archive_path=HERE/result['archive']['path'];assert sha(archive_path.read_bytes())==result['archive']['sha256']
    rows=[];elements=0
    with zipfile.ZipFile(archive_path)as archive:
        for name,digest in result['source_hashes'].items():
            if name.endswith('.py')or name.endswith('suite.json'):assert sha(archive.read(name))==digest,name
        tensors=torch.load(io.BytesIO(archive.read('work/tensors.pt')),map_location='cpu',weights_only=True)
        assert set(tensors)=={row['name']for row in report['checks']}
        for row in report['checks']:
            a,b=tensors[row['name']]['actual'],tensors[row['name']]['expected']
            assert a.shape==b.shape and a.numel()==row['elements']and row['passed']
            torch.testing.assert_close(a,b,rtol=0 if row['exact']else 2e-4,atol=0 if row['exact']else 2e-5)
            elements+=a.numel()
        for name in sorted(name for name in archive.namelist()if name.startswith('work/')and name.endswith('/native-ledger.json')):
            prefix=name.removesuffix('native-ledger.json');ledger=json.loads(archive.read(name));plan=json.loads(archive.read(prefix+'plan.json'))
            assert sha(canonical(plan))==ledger['plan_sha256']
            label=prefix.split('/')[1]
            if label.startswith(('small-','standard-')):
                sys.path.insert(0,str(ROOT/'compiler_exp/ragged_embedding/corpus'))
                from cases import case_config,model_case
                scale,variant=label.split('-',1)
                _,model,inputs,_=model_case(case_config('ragged_recommender',scale));captured=capture_model(model,inputs)
                if variant=='deterministic':captured.pop('ragged_gradient',None)
                else:captured['ragged_gradient']='scatter_cas'
                expected=optimize_plan(captured,storage_views=True,reuse_storage=False);expected['optimizer']={'name':'adamw','weight_decay':.01}
                assert expected==plan,label
                # Automatic selection must reproduce an already measured
                # complete region at both original scales, including zeroing.
                selected=optimize_plan(capture_model(model,inputs),storage_views=True,reuse_storage=False)
                selected['optimizer']={'name':'adamw','weight_decay':.01}
                _,selected_steps,selected_kernels=prepare(selected)
                expected_variant='deterministic'if scale=='small'else'scatter_cas'
                if variant==expected_variant:
                    _,expected_steps,expected_kernels=prepare(plan)
                    assert selected_steps==expected_steps and selected_kernels==expected_kernels
            _,steps,kernels=prepare(plan)
            assert steps==ledger['steps']and set(kernels)==set(ledger['kernels'])
            if plan.get('ragged_gradient')=='scatter_cas':
                region=[step for step in steps if step.get('region')=='embedding_bag_grad']
                assert len(region)==2 and region[0]['output']==region[1]['output']
                assert region[0]['kernel']=='fill'and region[0]['attrs']=={'value':0.0}
                assert kernels[region[1]['entry']].op=='embedding_bag_scatter_cas'
            source='.version 8.7\n.target sm_80\n.address_size 64\n'+'\n'.join(kernels[key].ptx for key in sorted(kernels))
            assert source.encode()==archive.read(prefix+'sources/native.ptx')
            binary=archive.read(prefix+ledger['cubin']);assert sha(binary)==ledger['cubin_sha256']
            module=parse_module(source)
            for key,kernel in kernels.items():
                _,_,words,_,registers=build.generate(module.kernels[key],'sm_80','opt')
                assert words==text_words(binary,key)and registers==regcount(binary,key)==ledger['kernels'][key]['registers'],(prefix,key)
                rows.append(dict(bundle=prefix,entry=key,op=kernel.op,registers=registers,words_sha256=sha(b''.join(word.to_bytes(16,'little')for word in words)),passed=True))
    timing=[]
    for row in report['timings']:
        assert row['warmup']==3 and row['samples']==9
        for key in('deterministic','scatter_cas'):
            data=row['variants'][key];assert len(data['samples_ms'])==9
            assert statistics.median(data['samples_ms'])==data['median_ms']
        ratio=row['variants']['deterministic']['median_ms']/row['variants']['scatter_cas']['median_ms']
        assert ratio==row['speedup']
        timing.append(dict(scale=row['scale'],speedup=ratio))
    assert {row['scale']for row in timing}=={'small','standard'}
    proof=dict(passed=True,backend='candidate'if candidate else'production',report=report_path.name,
               report_sha256=sha(report_path.read_bytes()),archive_sha256=result['archive']['sha256'],checks=276,elements=elements,
               source_hashes={name:sha((HERE/source if candidate else ROOT/name).read_bytes())for name,source in mapping.items()},
               native_comparisons=rows,timings=timing,script_sha256=sha(Path(__file__).read_bytes()))
    output.write_text(json.dumps(proof,indent=2)+'\n')
    print('Passed 276 complete tensor/state checks and',len(rows),'exact native outputs; timings',timing)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--candidate',action='store_true')
    args=parser.parse_args();run(args.report,args.output,args.candidate)
