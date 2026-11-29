from pathlib import Path
import hashlib,json,sys,tempfile
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT),str(HERE),str(ROOT/'tests')]
from install_candidate import install
install()
import pytest
with tempfile.TemporaryDirectory(prefix='oa-model-contracts-')as temporary:
 paths=[]
 for name in ('test_model_graph.py','test_model_semantics.py'):
  path=Path(temporary)/name;path.write_bytes((HERE/('updated-'+name)).read_bytes());paths.append(str(path))
 rc=pytest.main(['-q',*paths])
 assert rc==0,rc
rows=[]
for name in ('test_model_graph.py','test_model_semantics.py'):
 rows.append(dict(path='tests/'+name,before_sha256=hashlib.sha256((HERE/'baseline'/name).read_bytes()).hexdigest(),after_sha256=hashlib.sha256((HERE/('updated-'+name)).read_bytes()).hexdigest()))
(HERE/'test-updates.json').write_text(json.dumps(dict(passed=True,files=rows,scope='Replace three stale capability rejections with ELU, advanced indexing and CE label-shape mismatch. Positive coverage has independent numerical/native/A100 gates; reference values and tolerances unchanged.'),indent=2)+'\n')
