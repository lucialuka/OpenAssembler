"""Transport exact candidate and original report workloads for paired A100 validation."""
from datetime import datetime,timezone
import base64
import hashlib
import json
from pathlib import Path
import modal

ROOT=Path.cwd();HERE=Path(__file__).resolve().parent
app=modal.App('oa-ragged-scatter')
image=modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04',add_python='3.12').pip_install('torch==2.7.1')


@app.function(image=image,gpu='A100-40GB',timeout=1800,retries=0,max_containers=1)
def execute(payload):
    import io,os,subprocess,sys,tempfile,zipfile
    with tempfile.TemporaryDirectory(prefix='oa-ragged-scatter-')as temporary:
        root=Path(temporary)
        for name,data in payload.items():
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        (root/'env/cuda.sh').chmod(0o700)
        done=subprocess.run([sys.executable,'-c',"from hardware_gate import run;run('work')"],cwd=root,
                            env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True,timeout=1700)
        result=dict(returncode=done.returncode,stdout=done.stdout,stderr=done.stderr,
                    report=json.loads((root/'work/report.json').read_text())if(root/'work/report.json').exists()else None)
        blob=io.BytesIO()
        with zipfile.ZipFile(blob,'w',zipfile.ZIP_DEFLATED)as archive:
            for path in root.rglob('*'):
                if path.is_file()and path.suffix in('.py','.json','.ptx','.cubin','.pt'):archive.write(path,path.relative_to(root))
        return result,base64.b64encode(blob.getvalue()).decode()


@app.local_entrypoint()
def main():
    import sys
    sys.path.insert(0,str(ROOT))
    from openassembler.transport import runtime_files
    payload=runtime_files(native=True)
    for name in ('graph','kernels','kernels_ragged'):payload['openassembler/modelfront/'+name+'.py']=(HERE/('candidate-'+name+'.py')).read_bytes()
    payload['hardware_gate.py']=(HERE/'hardware_gate.py').read_bytes()
    corpus=ROOT/'compiler_exp/ragged_embedding/corpus'
    for path in corpus.rglob('*'):
        if path.is_file()and path.suffix in('.py','.json'):payload['tests/whole_stack_tests/'+path.relative_to(corpus).as_posix()]=path.read_bytes()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');result,encoded=execute.remote(payload)
    archive=HERE/('hardware-'+stamp+'.zip');archive.write_bytes(base64.b64decode(encoded))
    result.update(source_hashes={name:hashlib.sha256(data).hexdigest()for name,data in payload.items()},
                  archive=dict(path=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest()),
                  harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=HERE/('hardware-'+stamp+'.json');path.write_text(json.dumps(result,indent=2)+'\n')
    print(path,result['stdout'],result['stderr']);report=result.get('report')or{}
    print('Passed',report.get('passed'),'checks',len(report.get('checks',[])),report.get('error'));print(report.get('timings'))
    if result['returncode']or not report.get('passed'):raise RuntimeError('Ragged scatter hardware gate failed')
