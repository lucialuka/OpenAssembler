"""Reload exact experimental modules without editing production sources."""
import importlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def install():
    name = 'openassembler.modelfront.kernels_ragged'
    spec = importlib.util.spec_from_file_location(name, HERE / 'kernels_ragged.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for suffix in ('graph', 'kernels', 'reference', 'runtime'):
        module = importlib.import_module('openassembler.modelfront.' + suffix)
        path = HERE / ('candidate-' + suffix + '.py')
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    package = importlib.import_module('openassembler.modelfront')
    graph = importlib.import_module('openassembler.modelfront.graph')
    for name in ('ModelGraphError', 'append_training', 'capture_model', 'extract_weights', 'flatten_outputs'):
        setattr(package, name, getattr(graph, name))
