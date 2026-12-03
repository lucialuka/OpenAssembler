"""`openassembler spec`: write a starting launch spec from a kernel's signature.

    openassembler spec REPO --kernel bias_gelu --set rows=32 cols=128 > launch/bias_gelu.json

Array parameters become buffers named after the parameter, with the element type read
from the source (Python annotations, CUDA C pointer types) and as many elements as
the product of the integer sizes given with --set (or n/size/count). Arrays named like
outputs (out, output, result, dst, y, *_out) start at zero and are compared; the others
start random. One launch covers the elements with blocks of 256 threads. Review the
counts, grid and block before relying on the result.
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

_PY_TYPES = {"f32": "f32", "i32": "i32", "u32": "u32", "i64": "i64", "u64": "u64", "f16": "f16",
             "bf16": "bf16", "i8": "i8", "u8": "u8", "i16": "i16", "u16": "u16", "bool": "bool"}
_C_TYPES = [(r"__nv_bfloat16|nv_bfloat16", "bf16"), (r"__half|\bhalf\b", "f16"), (r"\bfloat\b", "f32"),
            (r"unsigned\s+char|uint8_t", "u8"), (r"signed\s+char|\bchar\b|int8_t", "i8"),
            (r"unsigned\s+short|uint16_t", "u16"), (r"\bshort\b|int16_t", "i16"),
            (r"unsigned\s+long\s+long|uint64_t|size_t", "u64"), (r"long\s+long|int64_t", "i64"),
            (r"unsigned|uint32_t", "u32"), (r"\bint\b|int32_t", "i32"), (r"\bbool\b", "bool")]
_OUTPUT = re.compile(r"^(out|output|outputs|result|results|dst|y|o)\d*$|_out$|^out_", re.I)
_SIZE = {"n", "size", "count", "numel", "total", "length", "num", "n_elements", "num_elements", "elements"}


class SpecError(ValueError):
    pass


def _python_types(path: Path, kernel: str) -> dict[str, str]:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == kernel:
            types = {}
            for arg in node.args.args:
                annotation = arg.annotation
                text = ast.unparse(annotation) if annotation is not None else ""
                match = re.search(r"(?:Array|Buffer)\(\s*(?:\w+\.)?(\w+)", text)
                types[arg.arg] = _PY_TYPES.get(match[1] if match else text.split(".")[-1], "f32")
            return types
    return {}


def _cuda_types(path: Path, kernel: str) -> dict[str, str]:
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", path.read_text(errors="replace"), flags=re.S)
    match = re.search(rf"__global__[^(]*\b{re.escape(kernel)}\s*\(([^)]*)\)", text)
    types = {}
    for part in (match[1].split(",") if match else []):
        names = re.findall(r"[A-Za-z_]\w*", part)
        if not names:
            continue
        dtype = next((d for pattern, d in _C_TYPES if re.search(pattern, part)), "f32")
        types[names[-1]] = dtype
    return types


def generate(manifest_dir: Path, kernel: str | None, sizes: dict[str, float]) -> dict:
    manifest_path = Path(manifest_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise SpecError(f"{manifest_path} not found: compile the repository first")
    manifest = json.loads(manifest_path.read_text())
    root = Path(manifest.get("root") or ".")
    found = [(entry, k) for entry in manifest.get("entries", []) for k in entry.get("kernels", [])
             if kernel is None or k["name"] == kernel]
    if not found:
        names = sorted(k["name"] for e in manifest.get("entries", []) for k in e.get("kernels", []))
        raise SpecError(f"no kernel {kernel!r}; compiled kernels: {', '.join(names)}")
    if len(found) > 1 and kernel is None:
        names = ", ".join(k["name"] for _, k in found)
        raise SpecError(f"several kernels ({names}); choose one with --kernel")
    entry, record = found[0]
    source = (root / entry["source"]) if not Path(entry["source"]).is_absolute() else Path(entry["source"])
    types = {}
    if source.is_file():
        if source.suffix == ".py":
            types = _python_types(source, record["name"])
        elif source.suffix in (".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c"):
            types = _cuda_types(source, record["name"])
    params = record["params"]
    integers = {name: int(v) for name, v in sizes.items() if float(v).is_integer()}
    named_size = next((integers[n] for n in integers if n.lower() in _SIZE), None)
    count = named_size or (math.prod(integers.values()) if integers else 1 << 20)
    buffers, args, compare, missing = {}, [], [], []
    for ptype, name in params:
        if ptype in ("u64", "b64") and (name not in sizes):
            dtype = types.get(name, "f32")
            output = bool(_OUTPUT.search(name))
            buffers[name] = {"dtype": dtype, "count": count, "init": "zeros" if output else "random"}
            if output:
                compare.append(name)
            args.append({"buf": name})
            continue
        if name in sizes:
            value = sizes[name]
        elif name.lower() in _SIZE:
            value = count
        else:
            value = 1.0 if ptype == "f32" else 1
            missing.append(name)
        kind = {"f32": "f32", "s32": "i32", "u32": "u32", "b32": "u32", "s64": "i64", "u64": "u64",
                "b64": "u64"}.get(ptype, "i32")
        args.append({kind: float(value) if kind == "f32" else int(value)})
    spec = {"buffers": buffers,
            "steps": [{"source": entry["source"], "kernel": record["name"],
                       "grid": max(1, -(-count // 256)), "block": 256, "args": args}],
            "compare": compare or list(buffers)[-1:], "reps": 5}
    if missing:
        spec["_todo"] = f"set {', '.join(missing)} (placeholder 1 used) and check counts, grid and block"
    return spec
