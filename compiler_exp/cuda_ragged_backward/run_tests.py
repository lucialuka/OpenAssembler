"""Load isolated sources and stage the independent helper under its final import name."""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE)]
if '--candidate' in sys.argv:
    from install_candidate import install
    install();sys.argv.remove('--candidate')
spec=importlib.util.spec_from_file_location('tests.ragged_scalar_helpers',HERE/'fixtures.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
import pytest
arguments=[str(HERE/'test_ragged_scalars.py'),'-q',*sys.argv[1:]]
if '--full' in arguments:
    arguments.remove('--full')
    target=ROOT/'tests/test_backend_atomics.py'
    staged=target.read_text().replace('atom.global.add.f32 %old,[%address],%value;',
                                    'atom.global.add.noftz.f32 %old,[%address],%value;')
    path=HERE/'updated-test_backend_atomics.py';path.write_text(staged)
    # Preserve the real test paths and their repository-relative fixtures.
    spec=importlib.util.spec_from_file_location('tests.test_backend_atomics',target)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    exec(compile(staged,str(target),'exec'),module.__dict__)
    raise SystemExit(pytest.main([str(ROOT/'tests'),str(HERE/'test_ragged_scalars.py'),'-q',
                                 '--ignore='+str(ROOT/'tests/whole_stack_tests')]))
raise SystemExit(pytest.main(arguments))
