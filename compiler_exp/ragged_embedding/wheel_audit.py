"""Validate packaged identities and regenerate hardware binaries from an extracted wheel."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
wheel = Path(sys.argv[1]).resolve()
sources = {}
with zipfile.ZipFile(wheel) as archive:
    for path in (ROOT/'openassembler').rglob('*.py'):
        name = path.relative_to(ROOT).as_posix()
        assert archive.read(name) == path.read_bytes(), name
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='oa-ragged-wheel-') as temporary:
        archive.extractall(temporary)
        code = '''import sys,importlib
sys.path.insert(0,sys.argv[1])
import openassembler
from pathlib import Path
assert Path(openassembler.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
sys.path.insert(0,sys.argv[2])
from audit import run
p=Path(sys.argv[2])
run(sorted(p.glob("hardware-*.json"))[-1],p/"wheel-native-audit.json",False)
for name in ("graph","kernels","reference","runtime","kernels_ragged"):
    module=importlib.import_module("openassembler.modelfront."+name)
    assert Path(module.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()),module.__file__
'''
        subprocess.run([sys.executable, '-c', code, temporary, str(HERE)], check=True)
proof = json.loads((HERE/'wheel-native-audit.json').read_text())
assert proof['passed']
(HERE/'wheel-audit.json').write_text(json.dumps(dict(passed=True, wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
    source_hashes=sources, native_comparisons=len(proof['native_comparisons']), checks=proof['checks'],
    native_audit_sha256=hashlib.sha256((HERE/'wheel-native-audit.json').read_bytes()).hexdigest()), indent=2)+'\n')
print('Passed', len(sources), 'packaged source identities and', len(proof['native_comparisons']), 'exact native outputs')
