"""Run the isolated candidate in one fresh pytest process."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
if '--candidate' in sys.argv:
    from install_candidate import install
    install()
    sys.argv.remove('--candidate')
import pytest
raise SystemExit(pytest.main([str(HERE / 'test_ragged_embedding.py'), '-q', *sys.argv[1:]]))
