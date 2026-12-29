"""Homebrew source-tree installation keeps the CLI relocatable."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

from openassembler import __version__


ROOT = Path(__file__).resolve().parent.parent
FORMULA = ROOT / "Formula" / "openassembler.rb"


def test_formula_declares_runtime_and_complete_source_layout():
    formula = FORMULA.read_text()
    assert 'class Openassembler < Formula' in formula
    assert 'depends_on "python@3.12"' in formula
    assert 'depends_on "modal"' in formula
    for path in ("openassembler", "tools", "specs", "corpus", "examples", "docs", "env", "third_party"):
        assert f'"{path}"' in formula
    for command in ("openassembler", "openassembler-cuda", "openassembler-fetch-cuda"):
        assert f'bin / "{command}"' in formula
    import re
    assert re.search(r'archive/[0-9a-f]{40}\.tar\.gz', formula)
    assert re.search(r'sha256 "[0-9a-f]{64}"', formula)
    assert f'version "{__version__}"' in formula
    assert "sm80-encoder-data" not in formula
    assert "731ec36620f5451797ddbcc6d48fa9934c87f1bf" not in formula
    assert (ROOT / "corpus/sm_80/pairs.jsonl").is_file()
    if (ROOT / ".git").exists():
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "corpus/sm_80/pairs.jsonl"],
                                 cwd=ROOT, capture_output=True, text=True, check=True)
        assert tracked.stdout.strip() == "corpus/sm_80/pairs.jsonl"
        archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"],
                                 cwd=ROOT, capture_output=True, check=True)
        listing = subprocess.run(["tar", "-t"], input=archive.stdout, capture_output=True, check=True)
        names = listing.stdout.decode().splitlines()
        assert "corpus/sm_80/pairs.jsonl" in names
        assert not any(name == "exp" or name.startswith("exp/") for name in names)
        assert not any(name == "compiler_exp" or name.startswith("compiler_exp/") for name in names)
        assert not any(name == "visualizations" or name.startswith("visualizations/") for name in names)
    # brew test may install helper wrappers, but must not download NVIDIA CUDA.
    test_block = formula.split("test do", 1)[1]
    assert "fetch_cuda" not in test_block
    assert "openassembler-fetch-cuda" in test_block  # path existence only
    import tomllib
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    assert pyproject['project']['version'] == __version__
    for target in ('wheel', 'sdist'):
        for source in pyproject['tool']['hatch']['build']['targets'][target]['force-include']:
            assert (ROOT / source).exists(), source
    assert 'def post_install' not in formula and '"welcome"' not in formula
    if shutil.which("ruby"):
        assert subprocess.run(["ruby", "-c", str(FORMULA)], capture_output=True,
                              text=True, check=True).stdout.strip() == "Syntax OK"


def test_relocated_source_tree_runs_without_editable_install(tmp_path):
    # Mirror the formula's layout without copying generated corpus output.
    for directory in ("openassembler", "tools", "specs", "examples", "docs", "env", "third_party"):
        shutil.copytree(ROOT / directory, tmp_path / directory)
    (tmp_path / "corpus/sm_80").mkdir(parents=True)
    for name in ("pairs.jsonl", "machine_model.json"):
        shutil.copy2(ROOT / "corpus/sm_80" / name, tmp_path / "corpus/sm_80" / name)
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    version = subprocess.run([sys.executable, "-m", "openassembler", "--version"],
                             cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert version.stdout.strip() == f"openassembler {__version__}"
    help_text = subprocess.run([sys.executable, "-m", "openassembler", "--help"],
                               cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout
    assert all(command in help_text for command in ("compile", "run", "cnr", "gemm", "rowwise"))
    status = subprocess.run([sys.executable, "-m", "openassembler", "status"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert "| Area | Current state | Evidence |" in status.stdout
    encoder = subprocess.run([sys.executable, '-s', '-P', '-c',
                              "from openassembler.isa.encode import Encoder; assert Encoder('sm_80').encode('NOP')"],
                             cwd=tmp_path, env=env, capture_output=True, text=True)
    assert encoder.returncode == 0, encoder.stderr

    # Execute the formula's actual launcher from a different working directory,
    # including a conflicting package and inherited PYTHONPATH, as after brew install.
    import re
    launcher = re.search(r'\(bin / "openassembler"\).write <<~EOS\n(.*?)    EOS',
                         FORMULA.read_text(), re.S)[1]
    import textwrap
    launcher = textwrap.dedent(launcher).replace('#{libexec}', str(tmp_path))
    launcher = launcher.replace('#{formula_opt_bin("python@3.12")}/python3.12', sys.executable)
    launcher = launcher.replace('#{formula_opt_bin("modal")}', '/usr/bin')
    script = tmp_path / 'openassembler-launcher'
    script.write_text(launcher)
    script.chmod(0o755)
    hostile = tmp_path / 'working-directory'
    hostile.mkdir()
    (hostile / 'openassembler.py').write_text('raise RuntimeError("wrong package")')
    env['PYTHONPATH'] = str(hostile)
    env['PYTHONHOME'] = str(hostile / 'unrelated-python')
    env['PYTHONUSERBASE'] = str(hostile / 'unrelated-packages')
    env['VIRTUAL_ENV'] = str(hostile / '.venv')
    launched = subprocess.run([str(script)], input='help compiler\ninspect ../examples/native_model --json\nexit\n',
                              cwd=hostile, env=env, capture_output=True, text=True, check=True)
    assert '--backend' in launched.stdout
    assert '"frontend": "model"' in launched.stdout
    assert 'OpenAssembler v' not in launched.stdout
    assert not launched.stderr

    # A fresh ML repository requires no OpenAssembler checkout or importable
    # local Python environment. Bare inspect/compile operate on its cwd.
    ml_repo = tmp_path / 'my ML project'
    (ml_repo / 'kernels').mkdir(parents=True)
    (ml_repo / 'kernels/probe.ptx').write_text(
        '.version 8.0\n.target sm_80\n.address_size 64\n.visible .entry probe() { ret; }\n')
    import json
    report = subprocess.run([str(script)], input='inspect --json\nexit\n',
                            cwd=ml_repo, env=env, capture_output=True, text=True, check=True)
    inventory = json.loads(report.stdout)
    assert inventory['source'] == str(ml_repo)
    assert inventory['kernel_candidates'][0]['path'] == 'kernels/probe.ptx'
    plan = subprocess.run([str(script)], input='compile --backend modal --dry-run\nexit\n',
                          cwd=ml_repo, env=env, capture_output=True, text=True, check=True)
    assert str(ml_repo / 'output') in plan.stdout
    assert 'nothing was compiled or uploaded' in plan.stdout
    assert not (ml_repo / 'output').exists()
