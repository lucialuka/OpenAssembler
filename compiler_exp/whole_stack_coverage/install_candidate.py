"""Load exact experimental graph/kernel modules without production edits."""
import builtins,importlib,importlib.util,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def install():
    name='openassembler.modelfront.kernels_coverage'
    spec=importlib.util.spec_from_file_location(name,HERE/'kernels_coverage.py')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    for suffix in ('graph','kernels','reference'):
        module=importlib.import_module('openassembler.modelfront.'+suffix)
        path=HERE/('candidate-'+suffix+'.py')
        exec(builtins.compile(path.read_bytes(),str(path),'exec'),module.__dict__)
    package=importlib.import_module('openassembler.modelfront')
    graph=importlib.import_module('openassembler.modelfront.graph')
    for key in ('ModelGraphError','append_training','capture_model','extract_weights','flatten_outputs'):
        setattr(package,key,getattr(graph,key))
