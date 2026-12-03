"""Type annotations the pyfront subset understands. These are markers read
off a function's type hints at compile time, not runtime wrapper types --
calling a @kernel function in plain Python (no GPU) is intentionally not
supported, the same way you can't call PTX text as a Python function.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scalar:
    ptx: str   # "s32" | "u32" | "s64" | "u64" | "f32"


@dataclass(frozen=True)
class ArrayType:
    elem: Scalar


i32 = Scalar("s32")
u32 = Scalar("u32")
i64 = Scalar("s64")
u64 = Scalar("u64")
f32 = Scalar("f32")
# Storage-only element types (Array(...) / shared_array(...)): values load as f32 / i32.
f16 = Scalar("f16")
bf16 = Scalar("bf16")
i8 = Scalar("s8")
u8 = Scalar("u8")
i16 = Scalar("s16")
u16 = Scalar("u16")


def Array(elem: Scalar) -> ArrayType:
    return ArrayType(Scalar("pred") if elem is bool else elem)


def element_bytes(kind: str) -> int:
    """Physical element width for an admitted logical scalar register kind."""
    return {"pred": 1, "f32": 4, "s32": 4, "u32": 4, "s64": 8, "u64": 8,
            "f16": 2, "bf16": 2, "s8": 1, "u8": 1, "s16": 2, "u16": 2}[kind]


def logical_dtype(kind: str) -> str:
    return {"pred": "bool", "s8": "i8", "s16": "i16"}.get(kind, kind)
