"""Build, validate and launch custom kernel steps of a native model plan.

Each custom kernel's PTX (recorded in the plan) is compiled by the ordinary OA kernel
pipeline into its own cubin under ``native_custom/<entry>/`` with no vendor fallback;
the ledger binds the cubin, its text and its PTX source to the plan.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

from .custom import MAX_DYNAMIC_SMEM

_POINTER = ("u64", "b64", "s64")


def validate_custom_step(plan, step, specs):
    attrs = step.get("attrs", {})
    entry = attrs.get("entry")
    record = plan.get("custom_kernels", {}).get(entry)
    if record is None or not isinstance(record.get("ptx"), str):
        raise ValueError(f"custom step names an unknown kernel {entry!r}")
    params = record.get("params", [])
    words = attrs.get("args", [])
    if len(words) != len(params):
        raise ValueError(f"custom kernel {entry}: {len(words)} arguments for {len(params)} parameters")
    inputs, output = step["inputs"], step["output"]
    out_bytes = math.prod(specs[output]["shape"]) * 4
    for word, (ptype, _) in zip(words, params):
        if "in" in word:
            if not 0 <= word["in"] < len(inputs) or ptype not in _POINTER:
                raise ValueError(f"custom kernel {entry}: invalid input argument")
        elif "out" in word:
            if ptype not in _POINTER or not 0 <= word["out"] < out_bytes or word["out"] % 4:
                raise ValueError(f"custom kernel {entry}: invalid output argument")
        elif "f32" in word:
            if ptype != "f32" or not isinstance(word["f32"], (int, float)) or not math.isfinite(word["f32"]):
                raise ValueError(f"custom kernel {entry}: invalid float argument")
        elif "int" in word:
            if type(word["int"]) is not int or word.get("type") != ptype:
                raise ValueError(f"custom kernel {entry}: invalid integer argument")
        else:
            raise ValueError(f"custom kernel {entry}: unknown argument kind")
    for key, limit in (("grid", (2 ** 31 - 1, 65535, 65535)), ("block", (1024, 1024, 64))):
        dims = attrs.get(key)
        if (not isinstance(dims, list) or len(dims) != 3 or any(type(d) is not int or not 1 <= d <= m
                                                                 for d, m in zip(dims, limit))):
            raise ValueError(f"custom kernel {entry}: invalid {key}")
    if math.prod(attrs["block"]) > 1024 or type(attrs.get("smem")) is not int or not 0 <= attrs["smem"] <= MAX_DYNAMIC_SMEM:
        raise ValueError(f"custom kernel {entry}: invalid block size or shared memory")
    if type(attrs.get("zero_outputs", False)) is not bool:
        raise ValueError(f"custom kernel {entry}: zero_outputs must be true or false")
    if specs[output].get("dtype", "f32") != "f32":
        raise ValueError(f"custom kernel {entry}: outputs must be FP32")


def build_custom_kernels(root, plan, *, sass_listings=True):
    from openassembler import build
    root = Path(root).resolve()
    records = {}
    for entry, record in sorted(plan.get("custom_kernels", {}).items()):
        directory = root / "native_custom" / entry
        directory.mkdir(parents=True, exist_ok=True)
        source = directory / "kernel.ptx"
        source.write_text(record["ptx"])
        result = build.compile_paths(source, directory / "build", build.Options(
            arch="sm_80", opt_level="opt", fallback=None, no_sass=not sass_listings))
        manifest = directory / "build" / "manifest.json"
        if result.rc or not manifest.is_file():
            raise RuntimeError(f"OpenAssembler could not compile custom kernel {record['kernel']} "
                               f"from {record['source']}; no fallback is allowed")
        data = json.loads(manifest.read_text())
        entries = data.get("sources") or data.get("entries") or []
        if len(entries) != 1 or entries[0].get("failed"):
            raise RuntimeError(f"custom kernel {record['kernel']} build is incomplete")
        kernels = entries[0]["kernels"]
        if [k["name"] for k in kernels] != [entry] or kernels[0].get("compiled_by") != "openassembler":
            raise RuntimeError(f"custom kernel {record['kernel']} was not compiled by OpenAssembler")
        cubin = directory / "build" / entries[0]["cubin"]
        binary = cubin.read_bytes()
        records[entry] = {"entry": entry, "kernel": record["kernel"], "source": record["source"],
                          "module": cubin.relative_to(root).as_posix(),
                          "cubin_sha256": hashlib.sha256(binary).hexdigest(),
                          "text_sha256": _text_sha(binary, entry),
                          "source_sha256": hashlib.sha256(record["ptx"].encode()).hexdigest(),
                          "compiled_by": "openassembler", "registers": kernels[0]["registers"]}
    return records


def _text_sha(binary, entry):
    from openassembler.container.elf import Elf
    texts = {s.name[6:]: s.data for s in Elf.parse(binary).sections if s.name.startswith(".text.") and s.data}
    if set(texts) != {entry}:
        raise ValueError("custom kernel cubin has unaccounted executable text")
    return hashlib.sha256(texts[entry]).hexdigest()


def validate_custom_ledger(root, plan, ledger, resolve):
    from openassembler.container.elf import EM_CUDA, Elf
    expected = plan.get("custom_kernels", {})
    records = ledger.get("custom_kernels", {})
    if set(records) != set(expected):
        raise ValueError("custom kernel modules do not match the model plan")
    for entry, record in records.items():
        path = record.get("module")
        if (not isinstance(path, str) or not path.startswith(f"native_custom/{entry}/build/cubin/")
                or not path.endswith(".cubin") or record.get("compiled_by") != "openassembler"
                or record.get("entry") != entry
                or record.get("source_sha256") != hashlib.sha256(expected[entry]["ptx"].encode()).hexdigest()
                or type(record.get("registers")) is not int or not 1 <= record["registers"] <= 255):
            raise ValueError(f"custom kernel ownership/contract mismatch: {entry}")
        binary = resolve(root, path).read_bytes()
        if hashlib.sha256(binary).hexdigest() != record.get("cubin_sha256"):
            raise ValueError("custom kernel cubin integrity check failed")
        elf = Elf.parse(binary)
        if elf.machine != EM_CUDA or elf.flags & 255 != 80 or _text_sha(binary, entry) != record.get("text_sha256"):
            raise ValueError("custom kernel cubin has the wrong architecture or changed text")


def words(step, values, output):
    """Kernel parameter words (each in the low bytes of a u64) for one custom step."""
    result = []
    for word in step["attrs"]["args"]:
        if "in" in word:
            result.append(values[step["inputs"][word["in"]]].data_ptr() + word.get("offset", 0))
        elif "out" in word:
            result.append(output.data_ptr() + word["out"])
        elif "f32" in word:
            result.append(struct.unpack("<I", struct.pack("<f", word["f32"]))[0])
        else:
            result.append(word["int"] & 0xFFFFFFFFFFFFFFFF)
    return result
