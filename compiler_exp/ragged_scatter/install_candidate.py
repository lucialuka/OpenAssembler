"""Install exact staged candidate modules in an isolated process."""
import importlib
from pathlib import Path

HERE=Path(__file__).resolve().parent


def install():
    for suffix in ('kernels_ragged','graph','kernels'):
        module=importlib.import_module('openassembler.modelfront.'+suffix)
        path=HERE/('candidate-'+suffix+'.py')
        exec(compile(path.read_bytes(),str(path),'exec'),module.__dict__)
    graph=importlib.import_module('openassembler.modelfront.graph')
    package=importlib.import_module('openassembler.modelfront')
    for key in ('ModelGraphError','append_training','capture_model','extract_weights','flatten_outputs'):
        setattr(package,key,getattr(graph,key))
