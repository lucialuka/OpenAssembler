"""Python-kernel language extensions (openassembler/pyfront/extras.py): math library,
storage dtypes, conditional expressions, tuple assignment, **, warp shuffles, the grid
size, float atomics and multi-dimensional shared arrays.

Every kernel runs on the PTX reference interpreter (checked against Python / math /
an independent rounding model) and as OA-generated SASS on the emulator, which must
be bit-identical to the interpreter."""
from __future__ import annotations

import math
import struct
import textwrap

import pytest

from openassembler.backend import ra
from openassembler.emu.machine import Launch as SassLaunch
from openassembler.emu.machine import Machine, Memory
from openassembler.emu.program import load_listing
from openassembler.isa.encode import Encoder
from openassembler.ptx.interp import Launch as InterpLaunch
from openassembler.ptx.interp import run_kernel
from openassembler.ptx.parse import parse_module
from openassembler.pyfront import NotSupported, compile_file

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from bench_build import listing  # noqa: E402

HEADER = """
import math
from openassembler.pyfront import *
"""
_ENCODER = []
_FORMATS = {"f32": "f", "i32": "i", "u32": "I", "f16": "H", "bf16": "H", "i8": "b", "u8": "B"}


def f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def run(tmp_path, source, kernel, arrays, scalars=(), block=32, grid=1, sass=True):
    """arrays: name -> (dtype, values); scalars: [(ptx type, value)] in parameter order
    after the arrays' positions are resolved by name. Returns name -> values (interp)."""
    path = tmp_path / "k.py"
    path.write_text(HEADER + textwrap.dedent(source))
    ptx, _ = compile_file(path)
    module = parse_module(ptx)
    k = module.kernels[kernel]
    scalars = dict(scalars)
    addresses, base = {}, 0x10000
    for name, (dtype, values) in arrays.items():
        addresses[name] = base
        base += (len(values) * 4 + 0xFFF) // 0x1000 * 0x1000 + 0x1000

    def fresh():
        memory = Memory()
        for name, (dtype, values) in arrays.items():
            memory.write_bytes(addresses[name], struct.pack(f"<{len(values)}{_FORMATS[dtype]}", *values))
        return memory

    def raw(memory):
        return {name: bytes(memory.read(addresses[name] + i, 1)
                            for i in range(struct.calcsize(_FORMATS[dtype]) * len(values)))
                for name, (dtype, values) in arrays.items()}

    def read(memory):
        return {name: list(struct.unpack(f"<{len(arrays[name][1])}{_FORMATS[arrays[name][0]]}", data))
                for name, data in raw(memory).items()}

    params = {}
    for ptx_type, name in k.params:
        if name in addresses:
            params[name] = addresses[name]
        elif ptx_type == "f32":
            params[name] = struct.unpack("<I", struct.pack("<f", scalars[name]))[0]
        else:
            params[name] = scalars[name] & 0xFFFFFFFF
    interp = fresh()
    for c in range(grid):
        run_kernel(module, kernel, InterpLaunch(block=(block, 1, 1), grid=(grid, 1, 1), ctaid=(c, 0, 0),
                                                params=params), interp)
    result = read(interp)
    if sass:
        code, state = ra.compile_kernel(k)
        if not _ENCODER:
            _ENCODER.append(Encoder("sm_80"))
        ra.encode_code(_ENCODER[0], code, state["labels"])
        program = load_listing(listing(code, state["labels"]))
        blob = b""
        for ptx_type, name in k.params:
            if ptx_type == "u64":
                blob += b"\0" * ((-len(blob)) % 8) + struct.pack("<Q", addresses[name])
            else:
                blob += b"\0" * ((-len(blob)) % 4) + struct.pack("<I", params[name])
        machine_memory = fresh()
        for c in range(grid):
            Machine(program, SassLaunch(block=(block, 1, 1), grid=(grid, 1, 1), ctaid=(c, 0, 0), params=blob,
                                        param_base=0x160), machine_memory).run()
        assert raw(machine_memory) == raw(interp), "OA SASS differs from the PTX reference interpreter"
    return result


def ulps(got, want):
    if math.isnan(want):
        return 0 if math.isnan(got) else math.inf
    if math.isinf(want) or math.isinf(got):
        return 0 if got == want else math.inf
    return abs(got - want) / _f32_ulp(want)


def _f32_ulp(x):
    x = abs(f32(x))
    if x < 2.0 ** -126:
        return 2.0 ** -149
    return 2.0 ** (math.frexp(x)[1] - 24)


INPUTS = [f32(v) for v in (
    [i / 8 - 16 for i in range(256)] + [0.0, -0.0, 1e-30, -1e-6, 0.3, 0.5, 0.84375, 0.99999, 1.0, 1.00001,
                                         2.5, 3.9, 4.5, 9.0, 100.0, 1000.5, 12345.678, -98765.4])]


@pytest.mark.parametrize("name,tolerance", [("sin", 2), ("cos", 2), ("erf", 3)])
def test_math_functions_are_within_documented_ulps(tmp_path, name, tolerance):
    n = len(INPUTS)
    source = f"""
    @kernel
    def f(x: Array(f32), out: Array(f32), n: i32):
        i = ctaid_x() * ntid_x() + tid_x()
        if i < n:
            out[i] = math.{name}(x[i])
    """
    block = 64
    out = run(tmp_path, source, "f", {"x": ("f32", INPUTS), "out": ("f32", [0.0] * n)},
              {"n": n}, block=block, grid=(n + block - 1) // block)["out"]
    reference = getattr(math, name)
    worst = 0.0
    for x, got in zip(INPUTS, out):
        want = reference(x)
        # Near a zero of sin/cos the result is tiny; there the error is bounded in
        # absolute terms by the reduced argument's rounding (2**-24 scale).
        error = ulps(got, want) if abs(want) > 2.0 ** -12 or name.startswith("erf") else abs(got - want) / 2.0 ** -24
        worst = max(worst, error)
    assert worst <= tolerance, (name, worst)


def test_tan_exp2_log2_log10_and_classification(tmp_path):
    xs = [0.1, 0.7, -1.2, 2.0, 5.5, 0.0]
    source = """
    @kernel
    def f(x: Array(f32), t: Array(f32), e: Array(f32), l: Array(f32), d: Array(f32), flags: Array(i32)):
        i = tid_x()
        t[i] = math.tan(x[i])
        e[i] = math.exp2(x[i])
        l[i] = log2(abs(x[i]) + 1.0)
        d[i] = math.log10(abs(x[i]) + 1.0)
        v = x[i] / x[i]
        flags[i] = int(math.isnan(v)) * 4 + int(math.isinf(1.0 / x[i])) * 2 + int(math.isfinite(x[i]))
    """
    n = len(xs)
    out = run(tmp_path, source, "f", {"x": ("f32", xs), "t": ("f32", [0.0] * n), "e": ("f32", [0.0] * n),
                                      "l": ("f32", [0.0] * n), "d": ("f32", [0.0] * n),
                                      "flags": ("i32", [0] * n)}, block=n)
    for x, t, e, l, d, flags in zip(xs, out["t"], out["e"], out["l"], out["d"], out["flags"]):
        assert t == pytest.approx(math.tan(x), rel=1e-6, abs=1e-7)
        assert e == pytest.approx(2.0 ** x, rel=2e-6)
        assert l == pytest.approx(math.log2(abs(x) + 1), rel=2e-6, abs=1e-6)
        assert d == pytest.approx(math.log10(abs(x) + 1), rel=2e-6, abs=1e-6)
        assert flags == (4 + 2 + 1 if x == 0.0 else 1)


def test_rounding_functions_follow_python(tmp_path):
    xs = [2.5, 3.5, -2.5, -0.5, 0.49999997, -7.25, 7.75, 1e6 + 0.5, 0.0, -1.5]
    source = """
    @kernel
    def f(x: Array(f32), lo: Array(i32), hi: Array(i32), tr: Array(i32), rn: Array(i32)):
        i = tid_x()
        lo[i] = math.floor(x[i])
        hi[i] = math.ceil(x[i])
        tr[i] = math.trunc(x[i])
        rn[i] = round(x[i])
    """
    n = len(xs)
    out = run(tmp_path, source, "f", {"x": ("f32", xs), **{k: ("i32", [0] * n) for k in ("lo", "hi", "tr", "rn")}},
              block=n)
    assert out["lo"] == [math.floor(x) for x in xs]
    assert out["hi"] == [math.ceil(x) for x in xs]
    assert out["tr"] == [math.trunc(x) for x in xs]
    assert out["rn"] == [round(x) for x in xs]


def _half_bits(x):
    """IEEE binary16, round to nearest even, overflow to inf (independent model)."""
    if math.isnan(x):
        return 0x7E00 | (0x8000 if math.copysign(1, x) < 0 else 0)
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0]
    except OverflowError:
        return 0xFC00 if x < 0 else 0x7C00


def _bf16_bits(x):
    if math.isnan(x):
        return 0x7FC0
    word = struct.unpack("<I", struct.pack("<f", x))[0]
    return ((word + 0x7FFF + ((word >> 16) & 1)) >> 16) & 0xFFFF


HALF_EDGES = [f32(v) for v in (0.0, -0.0, 1.0, -1.0, 65504.0, 65519.99, 65520.0, -70000.0, 1e-8, 2.9802322e-8,
                               5.9604645e-8, 8.940697e-8, 6.1035156e-5, 6.1e-5, 1.0009765625, 1.00048828125,
                               1.00146484375, 3.14159, -123.456, 1e30, 2.0 ** -25, 2.0 ** -24 * 1.5,
                               math.inf, -math.inf, math.nan, 0.1, 0.2, 0.3)]


def test_f16_and_bf16_storage_round_to_nearest_even(tmp_path):
    xs = HALF_EDGES
    n = len(xs)
    source = """
    @kernel
    def f(x: Array(f32), h: Array(f16), b: Array(bf16), back_h: Array(f32), back_b: Array(f32), n: i32):
        i = tid_x()
        if i < n:
            h[i] = x[i]
            b[i] = x[i]
            back_h[i] = h[i]
            back_b[i] = b[i]
    """
    out = run(tmp_path, source, "f", {"x": ("f32", xs), "h": ("f16", [0] * n), "b": ("bf16", [0] * n),
                                      "back_h": ("f32", [0.0] * n), "back_b": ("f32", [0.0] * n)},
              {"n": n}, block=32)
    assert out["h"] == [_half_bits(x) for x in xs]
    assert out["b"] == [_bf16_bits(x) for x in xs]
    for bits, back in zip(out["h"], out["back_h"]):
        want = struct.unpack("<e", struct.pack("<H", bits))[0]
        assert (math.isnan(want) and math.isnan(back)) or struct.pack("<f", want) == struct.pack("<f", back)
    for bits, back in zip(out["b"], out["back_b"]):
        assert struct.unpack("<I", struct.pack("<f", back))[0] == bits << 16


def test_f16_load_is_exact_for_every_exponent(tmp_path):
    patterns = sorted({sign | exponent << 10 | mantissa for sign in (0, 0x8000) for exponent in range(32)
                       for mantissa in (0, 1, 0x155, 0x200, 0x3FF)})
    n = len(patterns)
    source = """
    @kernel
    def f(h: Array(f16), out: Array(f32), n: i32):
        i = ctaid_x() * ntid_x() + tid_x()
        if i < n:
            out[i] = h[i]
    """
    out = run(tmp_path, source, "f", {"h": ("f16", patterns), "out": ("f32", [0.0] * n)}, {"n": n},
              block=64, grid=(n + 63) // 64)["out"]
    for bits, got in zip(patterns, out):
        want = struct.unpack("<e", struct.pack("<H", bits))[0]
        if math.isnan(want):
            assert math.isnan(got)
        else:
            assert struct.pack("<f", got) == struct.pack("<f", want), hex(bits)


def test_int8_and_uint8_storage_wrap_like_numpy(tmp_path):
    source = """
    @kernel
    def f(a: Array(i8), b: Array(u8), s: Array(i8), u: Array(u8)):
        i = tid_x()
        s[i] = a[i] + b[i]
        u[i] = a[i] * 3
    """
    a = [-128, -1, 0, 1, 127, 100, -100, 50]
    b = [0, 255, 1, 128, 1, 200, 3, 77]
    out = run(tmp_path, source, "f", {"a": ("i8", a), "b": ("u8", b), "s": ("i8", [0] * 8), "u": ("u8", [0] * 8)},
              block=8)
    wrap8 = lambda v: (v + 128) % 256 - 128  # noqa: E731
    assert out["s"] == [wrap8(x + y) for x, y in zip(a, b)]
    assert out["u"] == [(x * 3) % 256 for x in a]


def test_conditional_expressions_tuple_assignment_and_power(tmp_path):
    source = """
    @kernel
    def f(x: Array(f32), out: Array(f32), ints: Array(i32), n: i32):
        i = tid_x()
        v = x[i]
        a, b = v, 2.0 * v
        a, b = b, a
        nxt = x[i + 1] if i + 1 < n else -1.0
        sign = 1.0 if v >= 0.0 else -1.0
        out[i] = a - b * 0.5 + nxt + sign + v ** 3 + v ** -2 + abs(v) ** 0.5 + 2.0 ** v
        k = i if i % 2 == 0 else -i
        ints[i] = k ** 3 + 2 ** 10
    """
    xs = [0.5, -1.25, 2.0, 3.0, -0.75]
    n = len(xs)
    out = run(tmp_path, source, "f", {"x": ("f32", xs), "out": ("f32", [0.0] * n), "ints": ("i32", [0] * n)},
              {"n": n}, block=n)
    for i, v in enumerate(xs):
        nxt = xs[i + 1] if i + 1 < n else -1.0
        want = 2 * v - v * 0.5 + nxt + (1.0 if v >= 0 else -1.0) + v ** 3 + v ** -2 + abs(v) ** 0.5 + 2.0 ** v
        assert out["out"][i] == pytest.approx(want, rel=1e-5)
        k = i if i % 2 == 0 else -i
        assert out["ints"][i] == k ** 3 + 1024


def test_warp_shuffles_grid_size_and_float_atomics(tmp_path):
    source = """
    @kernel
    def f(x: Array(f32), total: Array(f32), lanes: Array(i32), grid: Array(i32), n: i32):
        i = ctaid_x() * ntid_x() + tid_x()
        v = x[i] if i < n else 0.0
        for offset in (16, 8, 4, 2, 1):
            v += shfl_down(v, offset)
        b = shfl_xor(i, 1)
        if laneid() == 0:
            atomic_add(total, 0, v)
        if i < n:
            lanes[i] = b + shfl_idx(i, 0) * 0 + shfl_up(laneid(), 1) * 1000
        if i == 0:
            grid[0] = nctaid_x()
    """
    n = 128
    xs = [float(i % 7) for i in range(n)]
    out = run(tmp_path, source, "f", {"x": ("f32", xs), "total": ("f32", [0.0]), "lanes": ("i32", [0] * n),
                                      "grid": ("i32", [0])}, {"n": n}, block=64, grid=2)
    assert out["total"] == [sum(xs)]
    assert out["grid"] == [2]
    assert out["lanes"] == [(i ^ 1) + max(i % 32 - 1, 0) * 1000 for i in range(n)]


def test_two_dimensional_shared_arrays(tmp_path):
    source = """
    @kernel
    def transpose(x: Array(f32), out: Array(f32)):
        tile = shared_array(f32, (8, 9))
        r = tid_x() // 8
        c = tid_x() % 8
        tile[r, c] = x[tid_x()]
        syncthreads()
        out[tid_x()] = tile[c, r] + tile[0, 0] * 0.0
    """
    xs = [float(i) for i in range(64)]
    out = run(tmp_path, source, "transpose", {"x": ("f32", xs), "out": ("f32", [0.0] * 64)}, block=64)
    assert out["out"] == [xs[(i % 8) * 8 + i // 8] for i in range(64)]


@pytest.mark.parametrize("body,message", [
    ("out[0] = math.gamma(x[0])", "math.gamma() is not available in kernels (supported:"),
    ("out[0] = math.foo", "math.foo is not available in kernels"),
    ("a, b = x[0]\n    out[0] = a", "tuple assignment needs a tuple of the same length"),
    ("v = [1.0, 2.0]\n    out[0] = 1.0", "lists are not available in kernels"),
    ("out[0] = (1.0, 2.0)[0]", "lists and tuples are not available in kernels"),
])
def test_unsupported_constructs_name_the_problem(tmp_path, body, message):
    path = tmp_path / "k.py"
    path.write_text(HEADER + f"""
@kernel
def f(x: Array(f32), out: Array(f32)):
    {body}
""")
    with pytest.raises(NotSupported, match=message.replace("(", r"\(").replace(")", r"\)").replace(".", r"\.")):
        compile_file(path)


def test_half_scalars_are_rejected_with_advice(tmp_path):
    path = tmp_path / "k.py"
    path.write_text(HEADER + """
@kernel
def f(x: Array(f32), s: f16):
    x[0] = 1.0
""")
    with pytest.raises(NotSupported, match="exists only as an Array element type"):
        compile_file(path)
