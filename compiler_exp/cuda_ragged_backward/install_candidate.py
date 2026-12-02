"""Install exact experimental source snapshots in an isolated interpreter."""
import importlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def install():
    for name, short in [('openassembler.backend.contracts','contracts.py'),
                        ('openassembler.backend.compile','compile.py'),
                        ('openassembler.backend.ra','ra.py'), ('openassembler.ptx.semantics','semantics.py')]:
        module = importlib.import_module(name); path = HERE/('candidate-'+short)
        exec(compile(path.read_bytes(),str(path),'exec'),module.__dict__)
    import openassembler.backend.contracts as contracts
    contracts.scalar_forms.cache_clear()
