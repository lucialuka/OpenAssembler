"""CUDA C/C++ -> PTX, via nvcc's own frontend and NVVM optimizer (--ptx).

Unlike the SASS side of this project, we don't reverse-engineer C++ parsing
or NVVM's optimizer -- nvcc is already vendored as a black-box *oracle*
(env/cuda.sh, used everywhere else in this repo to check our own work), and
turning C++ into PTX is squarely what it's for. What we replace is
everything downstream of PTX: our own backend (openassembler.backend.ra) takes
nvcc's PTX and generates the SASS itself, same as for hand-written PTX or
openassembler.pyfront's output. See README.md "How it works" -- this is the same
"reuse the container, replace the code generator" split, just one level
earlier in the pipeline.

Kernel selection accepts exact PTX entries and unique ordinary C++ function
names, including functions in namespaces. An exact entry also selects an
overload or a template instantiation.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
import re
import shutil
import tempfile

from openassembler import oracle, project

ROOT = oracle.ROOT


class CppFrontendError(Exception):
    pass


PYTORCH_STUB_HEADERS: dict[str, str] = {
    "torch/extension.h": """#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _oa_torch_ext
#endif
namespace c10 {
enum class ScalarType : int {
    Byte = 0, Char = 1, Short = 2, Int = 3, Long = 4,
    Half = 5, Float = 6, Double = 7, Bool = 11, BFloat16 = 15
};
struct Device {
    int type() const { return 0; }
    int index() const { return 0; }
};
namespace cuda {
struct CUDAStream { void* stream() const { return nullptr; } };
inline CUDAStream getCurrentCUDAStream(int = -1) { return {}; }
struct CUDAGuard {
    explicit CUDAGuard(int = 0) {}
    explicit CUDAGuard(Device) {}
};
}  // namespace cuda
}  // namespace c10
namespace at {
using c10::ScalarType;
struct Tensor {
    template <typename T = float> T* data_ptr() const { return nullptr; }
    void* data_ptr() const { return nullptr; }
    int64_t numel() const { return 0; }
    int64_t size(int64_t) const { return 0; }
    int64_t stride(int64_t) const { return 0; }
    int64_t dim() const { return 0; }
    bool is_cuda() const { return true; }
    bool is_contiguous() const { return true; }
    Tensor contiguous() const { return *this; }
    ScalarType scalar_type() const { return ScalarType::Float; }
    c10::Device device() const { return {}; }
};
inline Tensor empty_like(const Tensor&) { return {}; }
inline Tensor zeros_like(const Tensor&) { return {}; }
inline Tensor empty(std::vector<int64_t>) { return {}; }
namespace cuda {
inline c10::cuda::CUDAStream getCurrentCUDAStream(int = -1) { return {}; }
}  // namespace cuda
}  // namespace at
namespace torch {
using Tensor = at::Tensor;
using ScalarType = at::ScalarType;
inline Tensor empty_like(const Tensor&) { return {}; }
inline Tensor zeros_like(const Tensor&) { return {}; }
inline Tensor empty(std::vector<int64_t>) { return {}; }
}  // namespace torch
#ifndef TORCH_CHECK
#define TORCH_CHECK(...) ((void)0)
#endif
#ifndef TORCH_INTERNAL_ASSERT
#define TORCH_INTERNAL_ASSERT(...) ((void)0)
#endif
#ifndef AT_DISPATCH_FLOATING_TYPES
#define AT_DISPATCH_FLOATING_TYPES(...) ((void)0)
#endif
#ifndef AT_DISPATCH_FLOATING_TYPES_AND_HALF
#define AT_DISPATCH_FLOATING_TYPES_AND_HALF(...) ((void)0)
#endif
#ifndef AT_DISPATCH_ALL_TYPES
#define AT_DISPATCH_ALL_TYPES(...) ((void)0)
#endif
#ifndef AT_DISPATCH_ALL_TYPES_AND
#define AT_DISPATCH_ALL_TYPES_AND(...) ((void)0)
#endif
#ifndef C10_CUDA_CHECK
#define C10_CUDA_CHECK(...) ((void)0)
#endif
#ifndef C10_CUDA_KERNEL_LAUNCH_CHECK
#define C10_CUDA_KERNEL_LAUNCH_CHECK() ((void)0)
#endif
#ifndef AT_CUDA_CHECK
#define AT_CUDA_CHECK(...) ((void)0)
#endif
#ifndef PYBIND11_MODULE
#define PYBIND11_MODULE(name, m) static void _oa_unused_pybind_##name()
#endif
""",
    "torch/torch.h": '#pragma once\n#include "torch/extension.h"\n',
    "torch/types.h": '#pragma once\n#include "torch/extension.h"\n',
    "torch/script.h": '#pragma once\n#include "torch/extension.h"\n',
    "ATen/ATen.h": '#pragma once\n#include "torch/extension.h"\n',
    "ATen/Dispatch.h": '#pragma once\n#include "torch/extension.h"\n',
    "ATen/cuda/CUDAContext.h": '#pragma once\n#include "torch/extension.h"\n',
    "c10/cuda/CUDAStream.h": '#pragma once\n#include "torch/extension.h"\n',
    "c10/cuda/CUDAGuard.h": '#pragma once\n#include "torch/extension.h"\n',
    "c10/util/Exception.h": '#pragma once\n#include "torch/extension.h"\n',
    "c10/util/Half.h": '#pragma once\n#include "torch/extension.h"\n',
    "c10/util/BFloat16.h": '#pragma once\n#include "torch/extension.h"\n',
    "pybind11/pybind11.h": '#pragma once\n#include "torch/extension.h"\n',
    "pybind11/stl.h": '#pragma once\n#include "torch/extension.h"\n',
}

_LEX_RE = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.S,
)
_HOST_ONLY_RE = re.compile(
    r"\b(?:torch::|at::|c10::|py::|pybind11::|AT_DISPATCH_[A-Z0-9_]+|TORCH_CHECK|TORCH_INTERNAL_ASSERT|"
    r"C10_CUDA_CHECK|C10_CUDA_KERNEL_LAUNCH_CHECK|AT_CUDA_CHECK|PYBIND11_MODULE|TORCH_LIBRARY|"
    r"TORCH_EXTENSION_NAME)\b|<<<"
)
_DEVICE_QUAL_RE = re.compile(r"\b(?:__global__|__device__)\b")
_TYPE_OR_CONTAINER_RE = re.compile(r"^\s*(?:struct|class|enum|union)\b")
_CONTAINER_RE = re.compile(r'^\s*(?:namespace\b[^{;]*|extern\s+""\s*)$')


def _strip_comments_and_strings(text: str) -> str:
    def repl(m: re.Match) -> str:
        s = m.group(0)
        newlines = "\n" * s.count("\n")
        if s.startswith(("/", "'")):
            return newlines or " "
        return '""' + newlines

    return _LEX_RE.sub(repl, text)


def isolate_host_blocks(source_text: str, orig_filename: str) -> tuple[str, list[dict]]:
    """Wrap host-only PyTorch/pybind11 function blocks in #if 0 ... #endif with #line preservation.

    Never masks __global__ or __device__ functions, and never breaks original line numbers.
    """
    lines = source_text.splitlines(keepends=True)
    clean_lines = _strip_comments_and_strings(source_text).splitlines(keepends=True)
    if len(clean_lines) < len(lines):
        clean_lines.extend([""] * (len(lines) - len(clean_lines)))
    n = len(lines)
    blocks_to_mask: list[tuple[int, int, str]] = []

    depth = 0
    container_depths = [0]
    stmt_start = 0
    i = 0
    while i < n:
        cl = clean_lines[i]
        stripped = cl.lstrip()
        if depth == container_depths[-1] and stripped.startswith("#"):
            while i + 1 < n and lines[i].rstrip("\r\n").endswith("\\"):
                i += 1
            stmt_start = i + 1
            i += 1
            continue
        for ch in cl:
            if ch == "{":
                if depth == container_depths[-1]:
                    header_clean = "".join(clean_lines[stmt_start : i + 1]).split("{", 1)[0]
                    if _CONTAINER_RE.match(header_clean):
                        container_depths.append(depth + 1)
                        stmt_start = i + 1
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                if len(container_depths) > 1 and depth < container_depths[-1]:
                    container_depths.pop()
                    stmt_start = i + 1
                elif depth == container_depths[-1]:
                    block_clean = "".join(clean_lines[stmt_start : i + 1])
                    header_clean = block_clean.split("{", 1)[0]
                    is_device = bool(_DEVICE_QUAL_RE.search(header_clean))
                    is_type = bool(_TYPE_OR_CONTAINER_RE.match(header_clean))
                    if not is_device and not is_type and _HOST_ONLY_RE.search(block_clean):
                        blocks_to_mask.append((stmt_start, i, header_clean.strip()[:80]))
                    stmt_start = i + 1
            elif ch == ";" and depth == container_depths[-1]:
                stmt_start = i + 1
        i += 1

    escaped_orig = orig_filename.replace("\\", "\\\\").replace('"', '\\"')
    if not blocks_to_mask:
        return f'#line 1 "{escaped_orig}"\n' + source_text, []

    out_parts = [f'#line 1 "{escaped_orig}"\n']
    cur = 0
    masked_info = []
    for start, end, summary in blocks_to_mask:
        if start < cur:
            continue
        if cur < start:
            out_parts.extend(lines[cur:start])
        out_parts.append("#if 0 /* openassembler: host PyTorch/pybind block isolated */\n")
        out_parts.extend(lines[start : end + 1])
        if not (lines[end].endswith("\n") or lines[end].endswith("\r\n")):
            out_parts.append("\n")
        out_parts.append(f'#endif\n#line {end + 2} "{escaped_orig}"\n')
        masked_info.append({"start_line": start + 1, "end_line": end + 1, "header": summary})
        cur = end + 1
    if cur < n:
        out_parts.extend(lines[cur:])
    return "".join(out_parts), masked_info


def _kernel_names(ptx: str) -> list[str]:
    from openassembler.ptx.parse import entry_names
    return entry_names(ptx)


def _needs_ext_isolation(path: Path, source_text: str) -> tuple[bool, bool]:
    """Return (needs_stubs, needs_isolation)."""
    if not source_text:
        return False, False
    needs_stubs = project.has_pytorch_extension(source_text)
    if not needs_stubs:
        for inc in re.findall(r'(?m)^\s*#\s*include\s*"([^"\n]+)"', source_text):
            hdr = path.parent / inc
            if hdr.is_file():
                try:
                    if project.has_pytorch_extension(hdr.read_text(errors="replace")):
                        needs_stubs = True
                        break
                except OSError:
                    pass
    cleaned = _strip_comments_and_strings(source_text)
    needs_isolation = needs_stubs or "<<<" in cleaned or bool(_HOST_ONLY_RE.search(cleaned))
    return needs_stubs, needs_isolation


def compile_to_ptx_module(path: Path, *, arch: str = "sm_80", include_dirs: list[Path] | None = None,
                          extra_flags: list[str] | None = None, working_directory: Path | None = None,
                          source_argument: str | None = None, allow_device_library: bool = False) -> tuple[str, list[str]]:
    """Run `nvcc --ptx` on a .cu/.cuh/.cpp/.cc/.cxx file; return (ptx_text, every
    __global__ entry in it). The file is compiled as CUDA (`-x cu`) whatever its
    extension: nvcc treats .cpp as host-only C++ (where __global__ is undefined)
    and refuses .cuh outright, but a repo's kernels live in all of these.
    include_dirs become -I flags (the file's own directory is always first, so
    `#include "local.h"` works even when the source is staged, see below);
    extra_flags are passed to nvcc verbatim (-D..., -std=c++17, ...).
    On macOS nvcc runs in the colima VM, which only mounts $HOME; a source outside
    it is compiled from a scratch copy, and its #includes must then be reachable
    from under $HOME too. Raises CppFrontendError with nvcc's own message on a
    compile error, or if nvcc produced no kernels. The intermediate .ptx goes to
    a scratch file and is removed -- nothing is written next to your source."""
    import os
    import uuid

    scratch = oracle.SCRATCH
    scratch.mkdir(parents=True, exist_ok=True)
    tag = f"cppfront_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    out_path = scratch / f"{tag}.ptx"
    staged = None
    ext_scratch = None
    source_text = path.read_text(errors="replace") if path.is_file() else ""
    needs_stubs, needs_ext_isolation = _needs_ext_isolation(path, source_text)
    incs = []
    for d in ([path.resolve().parent] if working_directory is None else []) + list(include_dirs or []):
        try:
            flag = f"-I{oracle.tool_path(d)}"
        except oracle.OracleError:
            continue          # macOS, outside $HOME: the VM can't see it anyway
        if flag not in incs:
            incs.append(flag)
    try:
        if needs_ext_isolation:
            ext_scratch = Path(tempfile.mkdtemp(prefix=f"{tag}_ext_", dir=scratch))
            if needs_stubs:
                stub_dir = ext_scratch / "stubs"
                for rel, content in PYTORCH_STUB_HEADERS.items():
                    hdr = stub_dir / rel
                    hdr.parent.mkdir(parents=True, exist_ok=True)
                    hdr.write_text(content)
            else:
                stub_dir = None
            try:
                orig_name = oracle.tool_path(path)
            except oracle.OracleError:
                orig_name = path.name
            isolated_text, masked_blocks = isolate_host_blocks(source_text, orig_name)
            if masked_blocks or needs_stubs:
                staged = ext_scratch / f"{tag}{path.suffix}"
                staged.write_text(isolated_text)
                if working_directory is not None:
                    oracle.tool_path(working_directory)
                    src_arg = str(staged.resolve())
                    parent_flag = f"-I{path.resolve().parent}"
                    if parent_flag not in incs:
                        incs.insert(0, parent_flag)
                else:
                    src_arg = oracle.tool_path(staged)
            else:
                try:
                    src_arg = oracle.tool_path(path)
                    if working_directory is not None:
                        oracle.tool_path(working_directory)
                        src_arg = str(source_argument or path.resolve())
                except oracle.OracleError:
                    staged = ext_scratch / f"{tag}{path.suffix}"
                    staged.write_bytes(path.read_bytes())
                    src_arg = oracle.tool_path(staged)
            if stub_dir is not None:
                stub_inc = str(stub_dir.resolve()) if working_directory is not None else oracle.tool_path(stub_dir)
                incs.append(f"-I{stub_inc}")
        else:
            try:
                src_arg = oracle.tool_path(path)
                if working_directory is not None:
                    oracle.tool_path(working_directory)
                    src_arg = str(source_argument or path.resolve())
            except oracle.OracleError:
                staged = scratch / f"{tag}{path.suffix}"
                staged.write_bytes(path.read_bytes())
                src_arg = oracle.tool_path(staged)
        output_arg = str(out_path.resolve()) if working_directory is not None else oracle.tool_path(out_path)
        kwargs = {'cwd':working_directory} if working_directory is not None else {}
        # -DOPENASSEMBLER=1 lets sources keep host-only or debugging code (printf) out of OA builds.
        defines = [] if any(f.startswith("-DOPENASSEMBLER") for f in (extra_flags or [])) else ["-DOPENASSEMBLER=1"]
        r = oracle.run_tool("nvcc", "--ptx", "-x", "cu", f"-arch={arch}", *incs, *defines, *(extra_flags or []),
                            "-o", output_arg, src_arg, check=False, **kwargs)
        if r.returncode != 0:
            msg = "\n".join(l for l in (r.stderr or r.stdout).splitlines()
                            if not l.startswith("time=")).strip()      # drop colima's own exit-status noise
            hint = ""
            if staged is not None and not needs_ext_isolation and "No such file" in msg:
                hint = ("\n  (this source is outside $HOME, so nvcc -- which runs in the colima VM on "
                        "macOS -- compiled a copy and can't see its #includes; move it under $HOME)")
            raise CppFrontendError(f"nvcc failed on {path}:\n{msg}{hint}")
        ptx = out_path.read_text()
    finally:
        out_path.unlink(missing_ok=True)
        if staged is not None:
            staged.unlink(missing_ok=True)
        if ext_scratch is not None:
            shutil.rmtree(ext_scratch, ignore_errors=True)
    names = _kernel_names(ptx)
    if "vprintf" in ptx:
        raise CppFrontendError(f"{path}: printf inside a kernel is not supported by OpenAssembler (it needs the "
                               "CUDA runtime's device printf). Remove it, or guard it with "
                               "#ifndef OPENASSEMBLER ... #endif (OpenAssembler defines OPENASSEMBLER=1)")
    if not names and not allow_device_library:
        raise CppFrontendError(f"nvcc produced no __global__ kernels from {path} -- "
                                "is the kernel only a template that's never instantiated?")
    return ptx, names


def _cpp_basename(symbol: str) -> str | None:
    """Read source-name components of an ordinary Itanium function symbol."""
    if not symbol.startswith("_Z"):
        return None
    nested = symbol.startswith("_ZN")
    rest = symbol[3 if nested else 2:]
    last = None
    while length := re.match(r"[1-9][0-9]{0,5}", rest):
        size = int(length[0])
        start = length.end()
        last = rest[start:start + size]
        if len(last) != size or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", last):
            return None
        rest = rest[start + size:]
        if not nested:
            return last if rest else None
    return last if len(rest) > 1 and rest.startswith("E") else None


def select_kernel_entry(names: Collection[str], requested: str) -> str:
    if requested in names:
        return requested
    matches = sorted(name for name in names if _cpp_basename(name) == requested)
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise CppFrontendError(f"ambiguous C++ kernel {requested!r}; use one exact PTX entry from {matches}")
    raise CppFrontendError(f"no kernel {requested!r}; compiled PTX entries: {sorted(names)}")


def compile_to_ptx(path: Path, *, entry: str | None, arch: str = "sm_80") -> tuple[str, str]:
    """Single-kernel form of compile_to_ptx_module: (ptx_text, kernel_name), where
    `entry` picks the kernel when the file has several."""
    ptx, names = compile_to_ptx_module(path, arch=arch)
    if entry:
        try:
            return ptx, select_kernel_entry(names, entry)
        except CppFrontendError as exc:
            raise CppFrontendError(f"{path}: {exc}") from None
    if len(names) != 1:
        raise CppFrontendError(f"{path} has {len(names)} kernels, pass --kernel NAME; have {names}")
    return ptx, names[0]
