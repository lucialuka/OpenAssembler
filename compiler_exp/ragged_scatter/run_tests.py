"""Run candidate regressions in a fresh interpreter with the exact production exports."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE)]
if '--candidate'in sys.argv:
    from install_candidate import install
    install();sys.argv.remove('--candidate')
import pytest
raise SystemExit(pytest.main([str(HERE/'test_ragged_scatter.py'),'-q',*sys.argv[1:]]))
