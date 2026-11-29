from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT),str(HERE)]
from install_candidate import install
install()
import pytest
raise SystemExit(pytest.main(['-q',str(HERE/'test_model_coverage.py')]))
