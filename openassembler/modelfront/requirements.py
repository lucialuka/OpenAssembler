"""Third-party packages a model file needs on the Modal worker.

The worker image has CUDA 12.8, Python 3.12, PyTorch 2.7.1, NumPy and einops. The
model entry file and the repository modules it imports are scanned statically (never
executed) for other top-level imports; each becomes a pip requirement, pinned the way
requirements.txt / pyproject.toml pin it when they do. `[model] requirements = [...]`
adds or overrides packages explicitly. PyTorch itself and CUDA packages are never
reinstalled (the worker's versions are fixed).
"""
from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

BASE = ("numpy", "einops")
_PIP_NAMES = {"sklearn": "scikit-learn", "PIL": "pillow", "yaml": "pyyaml", "cv2": "opencv-python-headless",
              "hydra": "hydra-core", "skimage": "scikit-image", "Bio": "biopython", "attr": "attrs",
              "google": None, "torch": None, "torchvision": None, "torchaudio": None, "triton": None,
              "numba": None, "pybind11": None, "setuptools": None, "wheel": None, "Cython": None,
              "bitsandbytes": None, "flash_attn": None, "xformers": None,
              "openassembler": None, "nvidia": None, "cuda": None, "pycuda": None, "cupy": None, "modal": None}


def _catches_import_error(node: ast.Try) -> bool:
    for h in node.handlers:
        if h.type is None:
            return True
        if isinstance(h.type, ast.Name) and h.type.id in ("ImportError", "ModuleNotFoundError", "Exception"):
            return True
        if isinstance(h.type, ast.Tuple) and any(
            isinstance(e, ast.Name) and e.id in ("ImportError", "ModuleNotFoundError", "Exception")
            for e in h.type.elts
        ):
            return True
    return False


def _imports(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(errors="replace"))
    except (SyntaxError, ValueError, OSError):
        return set()
    names = set()

    def visit(node: ast.AST, optional: bool = False):
        if isinstance(node, ast.Try) and _catches_import_error(node):
            for child in node.body:
                visit(child, optional=True)
            for child in (*node.handlers, *node.orelse, *node.finalbody):
                visit(child, optional=optional)
            return
        if not optional:
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.split(".")[0])
        for child in ast.iter_child_nodes(node):
            visit(child, optional=optional)

    visit(tree)
    return names


def _local(root: Path, name: str, entry: Path) -> Path | None:
    for base in (root, entry.parent, root / "src"):
        if (base / f"{name}.py").is_file():
            return base / f"{name}.py"
        if (base / name).is_dir():            # a package: scan all of it
            return base / name
    return None


def _pins(root: Path) -> dict[str, str]:
    pins = {}
    requirements = root / "requirements.txt"
    if requirements.is_file():
        for line in requirements.read_text(errors="replace").splitlines():
            line = line.split("#")[0].strip()
            match = re.match(r"([A-Za-z0-9_.\-]+)", line)
            if match and not line.startswith("-"):
                pins[match[1].lower().replace("_", "-")] = line
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            for line in tomllib.loads(pyproject.read_text()).get("project", {}).get("dependencies", []):
                match = re.match(r"([A-Za-z0-9_.\-]+)", line)
                if match:
                    pins.setdefault(match[1].lower().replace("_", "-"), line)
        except (ValueError, OSError):
            pass
    return pins


def model_requirements(root: Path, entrypoint: str, explicit=()) -> list[str]:
    root = Path(root).resolve()
    entry = root / entrypoint
    seen, queue, external = set(), [entry], set()
    while queue:
        path = queue.pop()
        files = [path] if path.is_file() else sorted(path.rglob("*.py"))[:200]
        for file in files:
            if file in seen:
                continue
            seen.add(file)
            for name in _imports(file):
                if name in sys.stdlib_module_names or name == "__future__":
                    continue
                local = _local(root, name, entry)
                if local is not None:
                    if local not in seen:
                        queue.append(local)
                    continue
                external.add(name)
    pins = _pins(root)
    packages = {}
    for name in sorted(external):
        pip = _PIP_NAMES.get(name, name)
        if pip is None or pip in BASE:
            continue
        packages[pip.lower()] = pins.get(pip.lower().replace("_", "-"), pip)
    for item in explicit:
        match = re.match(r"([A-Za-z0-9_.\-]+)", item)
        if match:
            packages[match[1].lower()] = item
    return sorted(packages.values())
