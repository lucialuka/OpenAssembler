"""Turns any supported source file into PTX for the backend, so
openassembler.backend.ra always starts from PTX text regardless of whether the
source was already PTX, a Python kernel (openassembler.pyfront), or CUDA C/C++
(openassembler.cppfront, which shells out to nvcc once -- see its docstring for
why that's not "cheating" the same way ptxas's code generation would be).

to_ptx_module() is what `openassembler compile` uses: one source file -> one PTX
module holding ALL of its kernels (they end up in one cubin).
"""

from __future__ import annotations

from pathlib import Path

from openassembler.project import CPP_EXTS, CU_EXTS, PTX_EXTS, PY_EXTS


class FrontendError(Exception):
    pass


def _python_module(path: Path, arch: str, source_root=None) -> tuple[str, list[str], list[str]]:
    """Statically compile all supported @kernel definitions; never import user code."""
    from openassembler.pyfront.compile import compile_file
    ptx, names = compile_file(path, arch, source_root=source_root)
    return ptx, list(names), []


def to_ptx_module(path: Path, *, arch: str, include_dirs: list[Path] | None = None,
                  nvcc_flags: list[str] | None = None, working_directory: Path | None = None,
                  source_argument: str | None = None, python_source_root: Path | None = None) -> tuple[str, list[str], list[str]]:
    """(ptx_text, kernel names in source order, notes). Raises FrontendError for an
    unsupported extension; the frontends' own errors (pyfront.NotSupported,
    cppfront.CppFrontendError) propagate unchanged for the caller to report."""
    suf = path.suffix.lower()
    if suf in PTX_EXTS:
        from openassembler.cppfront import _kernel_names

        text = path.read_text()
        return text, _kernel_names(text), []
    if suf in PY_EXTS:
        return _python_module(path, arch, python_source_root)
    if suf in CU_EXTS or suf in CPP_EXTS:
        from openassembler.cppfront import compile_to_ptx_module

        kwargs = {'working_directory':working_directory} if working_directory is not None else {}
        if source_argument is not None:kwargs['source_argument']=source_argument
        ptx, names = compile_to_ptx_module(path, arch=arch, include_dirs=include_dirs, extra_flags=nvcc_flags, **kwargs)
        return ptx, names, []
    raise FrontendError(f"don't know how to compile {path.suffix or 'extension-less'!r} files "
                        f"(supported: {' '.join(PTX_EXTS + PY_EXTS + CU_EXTS + CPP_EXTS)})")
