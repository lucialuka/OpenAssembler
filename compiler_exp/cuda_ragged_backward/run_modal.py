"""Transport exact experimental sources and original CUDA/PTX to A100."""
from datetime import datetime,timezone
import base64
import hashlib
import json
from pathlib import Path
import modal

ROOT=Path.cwd();HERE=Path(__file__).resolve().parent
app=modal.App('oa-cuda-ragged-backward')
image=modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04',add_python='3.12').pip_install('torch==2.7.1')


@app.function(image=image,gpu='A100-40GB',timeout=1800,retries=0,max_containers=1)
def execute(payload):
    import io,os,subprocess,sys,tempfile,zipfile
    with tempfile.TemporaryDirectory(prefix='oa-cuda-ragged-')as temporary:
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
                if path.is_file() and not any(p in ('__pycache__',)for p in path.parts):archive.write(path,path.relative_to(root))
        return result,base64.b64encode(blob.getvalue()).decode()


@app.local_entrypoint()
def main():
    import sys
    sys.path.insert(0,str(ROOT))
    from openassembler.transport import runtime_files
    payload=runtime_files(native=True)
    mapping={'openassembler/backend/ra.py':'candidate-ra.py','openassembler/backend/contracts.py':'candidate-contracts.py',
             'openassembler/backend/compile.py':'candidate-compile.py',
             'openassembler/ptx/semantics.py':'candidate-semantics.py','hardware_gate.py':'hardware_gate.py','fixtures.py':'fixtures.py'}
    for name,source in mapping.items():payload[name]=(HERE/source).read_bytes()
    for path in (HERE/'corpus').glob('*'):payload['corpus/'+path.name]=path.read_bytes()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');result,encoded=execute.remote(payload)
    archive=HERE/('hardware-'+stamp+'.zip');archive.write_bytes(base64.b64decode(encoded))
    result.update(source_hashes={name:hashlib.sha256(data).hexdigest()for name,data in payload.items()},
                  archive=dict(path=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest()),
                  harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=HERE/('hardware-'+stamp+'.json');path.write_text(json.dumps(result,indent=2)+'\n')
    print(path,result['stdout'],result['stderr']);report=result.get('report')or{}
    print('Passed',report.get('passed'),'rows',len(report.get('results',[])),report.get('error'))
    if result['returncode']or not report.get('passed'):raise RuntimeError('CUDA ragged hardware gate failed')
