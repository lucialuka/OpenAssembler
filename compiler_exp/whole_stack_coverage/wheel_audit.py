"""Check installed sources and regenerate all audited native contracts from a wheel."""
import hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(data):return hashlib.sha256(data).hexdigest()
if __name__=='__main__':
    wheel,=(HERE/'wheel').glob('*.whl');requests=[];identities={}
    for suffix in ('main','primitives','current'):
        proof=json.loads((HERE/('production-audit-'+suffix+'.json')).read_text());assert proof['passed']
        report=json.loads((HERE/proof['report']).read_text());assert sha((HERE/proof['report']).read_bytes())==proof['report_sha256']
        with zipfile.ZipFile(HERE/report['archive']['path'])as archive:
            prefixes=sorted({row['bundle']for row in proof['native_comparisons']})
            for prefix in prefixes:
                requests.append(dict(plan=json.loads(archive.read(prefix+'plan.json')),source=archive.read(prefix+'sources/native.ptx').decode(),rows=[row for row in proof['native_comparisons']if row['bundle']==prefix]))
    with zipfile.ZipFile(wheel)as package:
        for name in package.namelist():
            if name.startswith('openassembler/')and name.endswith(('.py','.json')):
                data=package.read(name);assert data==(ROOT/name).read_bytes(),name;identities[name]=sha(data)
        with tempfile.TemporaryDirectory(prefix='oa-coverage-wheel-')as temporary:
            root=Path(temporary);package.extractall(root);(root/'requests.json').write_text(json.dumps(requests))
            code='''import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);sys.path.insert(0,str(root))
from openassembler import build
from openassembler.modelfront.kernels import prepare
from openassembler.ptx.parse import parse_module
count=0
for request in json.loads((root/'requests.json').read_text()):
 _,_,kernels=prepare(request['plan'])
 source='.version 8.7\\n.target sm_80\\n.address_size 64\\n'+'\\n'.join(kernels[key].ptx for key in sorted(kernels))
 assert source==request['source']
 module=parse_module(source)
 for row in request['rows']:
  _,_,words,_,regs=build.generate(module.kernels[row['entry']],'sm_80','opt')
  assert hashlib.sha256(b''.join(word.to_bytes(16,'little')for word in words)).hexdigest()==row['words_sha256']
  assert regs==row['registers'];count+=1
print(count)
'''
            result=subprocess.run([sys.executable,'-I','-c',code,str(root)],cwd=root,capture_output=True,text=True);assert result.returncode==0,result.stderr
            assert int(result.stdout.strip())==415
    (HERE/'wheel-audit.json').write_text(json.dumps(dict(passed=True,wheel=wheel.name,wheel_sha256=sha(wheel.read_bytes()),installed_sources=identities,native_outputs=415,script_sha256=sha(Path(__file__).read_bytes())),indent=2)+'\n')
    print('Passed',len(identities),'installed source identities and 415 exact native outputs')
