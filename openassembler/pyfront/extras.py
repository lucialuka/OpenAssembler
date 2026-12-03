"""Python-kernel language extensions, kept apart from compile.py (which calls in here).

* storage element types: Array/shared_array of f16, bf16, i8, u8, i16, u16. Values are
  loaded into the usual compute types (f16/bf16 -> f32, the integers -> i32) and
  converted back on store: f32 -> f16/bf16 rounds to nearest even exactly like
  PyTorch's .half()/.bfloat16() (overflow -> inf, NaN -> quiet NaN), and integer stores
  keep the low 8/16 bits (NumPy/PyTorch wrap-around). The conversions are short
  integer sequences, so they are exact and need no half-precision hardware path.
* math library: sin, cos, tan, erf, exp2, log2, log10, pow, floor, ceil, trunc,
  round, fabs, isnan, isinf, isfinite and the constants pi, e, tau, inf, nan. sin/cos
  use a three-constant Cody-Waite reduction and minimax polynomials (within 2 ulp of
  the correctly rounded result for |x| <= 1e5, error grows beyond); erf uses a
  polynomial below 1 and 1 - exp2(polynomial) above (within 3 ulp). exp2/log2/pow use
  the hardware approximations, like CUDA's __powf.
* warp shuffles (shfl_down/up/xor/idx, full warp), laneid(), the grid size
  nctaid_x/y/z(), and conditional expressions.
"""
from __future__ import annotations

import ast
import math
import struct

# Element types that exist only in memory; the value type they load as.
NARROW = {"f16": "f32", "bf16": "f32", "s8": "s32", "u8": "s32", "s16": "s32", "u16": "s32"}
NARROW_BYTES = {"f16": 2, "bf16": 2, "s8": 1, "u8": 1, "s16": 2, "u16": 2}
NARROW_TYPES = {"pf.f16": "f16", "pf.bf16": "bf16", "pf.i8": "s8", "pf.u8": "u8",
                "pf.i16": "s16", "pf.u16": "u16"}

# math.<name> -> what the kernel language provides. Values: number of arguments.
MATH_FUNCTIONS = {"sqrt": 1, "exp": 1, "log": 1, "tanh": 1, "sin": 1, "cos": 1, "tan": 1,
                  "erf": 1, "exp2": 1, "log2": 1, "log10": 1, "pow": 2,
                  "floor": 1, "ceil": 1, "trunc": 1, "fabs": 1,
                  "isnan": 1, "isinf": 1, "isfinite": 1}
MATH_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf, "nan": math.nan}
# Bare pyfront intrinsics (f32 -> f32), usable without `math.` and inside @device helpers.
PF_MATH = {"sin", "cos", "tan", "erf", "exp2", "log2", "log10"}
SHUFFLES = {"shfl_down": "down", "shfl_up": "up", "shfl_xor": "bfly", "shfl_idx": "idx"}
GRID_SREGS = {"nctaid_x": "%nctaid.x", "nctaid_y": "%nctaid.y", "nctaid_z": "%nctaid.z",
              "laneid": "%laneid"}


def bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0x7F800000 if value > 0 else 0xFF800000


def f32(value: float) -> str:
    if math.isnan(value):
        return "0f7FC00000"
    return f"0f{bits(value):08X}"


def value_kind(elem: str) -> str:
    return NARROW.get(elem, elem)


def math_supported() -> str:
    return ", ".join(sorted(MATH_FUNCTIONS)) + "; constants " + ", ".join(sorted(MATH_CONSTANTS))


class _Asm:
    """Tiny helper: scratch registers + emit for one emitter."""

    def __init__(self, emitter):
        self.s = emitter.s

    def r(self, kind="u32"):
        return self.s.new_reg(kind)

    def __call__(self, text):
        self.s.emit(" " + text)


# ---- storage conversions ----------------------------------------------------------------------

def load(emitter, elem: str, space: str, address: str):
    a = _Asm(emitter)
    if elem in ("s8", "u8", "s16", "u16"):
        dst = a.r("s32")
        a(f"ld.{space}.{elem} {dst.name}, {address};")   # sign/zero-extended to 32 bits
        return dst
    raw = a.r("u32")
    a(f"ld.{space}.u16 {raw.name}, {address};")
    return f16_to_f32(emitter, raw) if elem == "f16" else bf16_to_f32(emitter, raw)


def store(emitter, elem: str, space: str, address: str, value) -> None:
    a = _Asm(emitter)
    if elem in ("s8", "u8"):
        a(f"st.{space}.u8 {address}, {value.name};")
        return
    if elem in ("s16", "u16"):
        a(f"st.{space}.u16 {address}, {value.name};")
        return
    raw = f32_to_f16(emitter, value) if elem == "f16" else f32_to_bf16(emitter, value)
    a(f"st.{space}.u16 {address}, {raw.name};")


def bf16_to_f32(emitter, raw):
    a = _Asm(emitter)
    shifted, out = a.r(), a.r("f32")
    a(f"shl.b32 {shifted.name}, {raw.name}, 16;")
    a(f"mov.b32 {out.name}, {shifted.name};")
    return out


def f16_to_f32(emitter, raw):
    """Exact: (magnitude << 13) is the value scaled by 2**-112 (normal and subnormal
    halves alike), so one exact multiply by 2**112 restores it; exponent 31 is inf/NaN."""
    a = _Asm(emitter)
    magnitude, shifted, special, sign, word = a.r(), a.r(), a.r(), a.r(), a.r()
    scaled, finite, chosen, out = a.r("f32"), a.r("f32"), a.r("f32"), a.r("f32")
    infinite, p = a.r("f32"), a.r("pred")
    a(f"and.b32 {magnitude.name}, {raw.name}, 32767;")
    a(f"shl.b32 {shifted.name}, {magnitude.name}, 13;")
    a(f"mov.b32 {scaled.name}, {shifted.name};")
    a(f"mul.rn.f32 {finite.name}, {scaled.name}, 0f77800000;")
    a(f"or.b32 {special.name}, {shifted.name}, 2139095040;")       # 0x7F800000
    a(f"mov.b32 {infinite.name}, {special.name};")
    a(f"setp.ge.u32 {p.name}, {magnitude.name}, 31744;")            # 0x7C00
    a(f"selp.f32 {chosen.name}, {infinite.name}, {finite.name}, {p.name};")
    a(f"and.b32 {sign.name}, {raw.name}, 32768;")
    a(f"shl.b32 {sign.name}, {sign.name}, 16;")
    a(f"mov.b32 {word.name}, {chosen.name};")
    a(f"or.b32 {word.name}, {word.name}, {sign.name};")
    a(f"mov.b32 {out.name}, {word.name};")
    return out


def f32_to_f16(emitter, value):
    """Round to nearest even, branch-free (F. Giesen's float_to_half_fast3_rtne): NaN ->
    0x7E00 with the sign kept, overflow -> inf, subnormal results rounded by one f32 add."""
    a = _Asm(emitter)
    word, sign, magnitude, special, odd, normal, sub, out = (a.r() for _ in range(8))
    as_float, rounded = a.r("f32"), a.r("f32")
    nan, small, big = a.r("pred"), a.r("pred"), a.r("pred")
    a(f"mov.b32 {word.name}, {value.name};")
    a(f"and.b32 {sign.name}, {word.name}, -2147483648;")
    a(f"xor.b32 {magnitude.name}, {word.name}, {sign.name};")
    a(f"setp.gt.u32 {nan.name}, {magnitude.name}, 2139095040;")      # > 0x7F800000
    a(f"selp.u32 {special.name}, 32256, 31744, {nan.name};")         # 0x7E00 : 0x7C00
    a(f"mov.b32 {as_float.name}, {magnitude.name};")
    a(f"add.rn.f32 {rounded.name}, {as_float.name}, 0f3F000000;")
    a(f"mov.b32 {sub.name}, {rounded.name};")
    a(f"sub.s32 {sub.name}, {sub.name}, 1056964608;")                 # 0x3F000000
    a(f"shr.u32 {odd.name}, {magnitude.name}, 13;")
    a(f"and.b32 {odd.name}, {odd.name}, 1;")
    a(f"sub.u32 {normal.name}, {magnitude.name}, 939520001;")        # += (15-127)<<23 + 0xFFF
    a(f"add.u32 {normal.name}, {normal.name}, {odd.name};")
    a(f"shr.u32 {normal.name}, {normal.name}, 13;")
    a(f"setp.lt.u32 {small.name}, {magnitude.name}, 947912704;")     # 0x38800000
    a(f"selp.u32 {out.name}, {sub.name}, {normal.name}, {small.name};")
    a(f"setp.ge.u32 {big.name}, {magnitude.name}, 1199570944;")      # 0x47800000
    a(f"selp.u32 {out.name}, {special.name}, {out.name}, {big.name};")
    a(f"shr.u32 {sign.name}, {sign.name}, 16;")
    a(f"or.b32 {out.name}, {out.name}, {sign.name};")
    return out


def f32_to_bf16(emitter, value):
    """Round to nearest even like c10::BFloat16 (NaN -> 0x7FC0)."""
    a = _Asm(emitter)
    word, odd, out = a.r(), a.r(), a.r()
    nan = a.r("pred")
    a(f"mov.b32 {word.name}, {value.name};")
    a(f"shr.u32 {odd.name}, {word.name}, 16;")
    a(f"and.b32 {odd.name}, {odd.name}, 1;")
    a(f"add.u32 {out.name}, {word.name}, 32767;")
    a(f"add.u32 {out.name}, {out.name}, {odd.name};")
    a(f"shr.u32 {out.name}, {out.name}, 16;")
    a(f"setp.nan.f32 {nan.name}, {value.name}, {value.name};")
    a(f"selp.u32 {out.name}, 32704, {out.name}, {nan.name};")
    return out


# ---- math library -----------------------------------------------------------------------------

_PIO2 = (0x3FC90FDB, 0xB33BBD2E, 0xA7000000)            # pi/2 = hi + mid + lo (f32 words)
_SIN = (-1.6666654611e-1, 8.3321608736e-3, -1.9515295891e-4)
_COS = (4.166664568298827e-2, -1.388731625493765e-3, 2.443315711809948e-5)
_ERF_SMALL = (1.128379225730896, -0.37612631916999817, 0.11283659934997559, -0.026857318356633186,
              0.005195664241909981, -0.0008080253610387444, 8.1024227256421e-05)
# log2(erfc(t)) on [1, 4]
_ERFC_TAIL = (0.0002775362227112055, -1.6296664476394653, -0.9134858846664429, -0.15647602081298828,
              0.03640597686171532, -0.0060798488557338715, 0.0006394749507308006, -3.1515650334768e-05)


def _horner(a, x, coefficients):
    acc = a.r("f32")
    a(f"mov.f32 {acc.name}, {f32(coefficients[-1])};")
    for c in reversed(coefficients[:-1]):
        nxt = a.r("f32")
        a(f"fma.rn.f32 {nxt.name}, {acc.name}, {x.name}, {f32(c)};")
        acc = nxt
    return acc


def _sincos(a, x):
    """-> (sin, cos, quadrant) pieces: sin(r), cos(r) on the reduced argument and q."""
    t, j, r1, r2, r, z = (a.r("f32") for _ in range(6))
    q = a.r("s32")
    a(f"mul.rn.f32 {t.name}, {x.name}, 0f3F22F983;")                  # 2/pi
    a(f"cvt.rni.f32.f32 {j.name}, {t.name};")
    a(f"fma.rn.f32 {r1.name}, {j.name}, 0f{_PIO2[0] ^ 0x80000000:08X}, {x.name};")
    a(f"fma.rn.f32 {r2.name}, {j.name}, 0f{_PIO2[1] ^ 0x80000000:08X}, {r1.name};")
    a(f"fma.rn.f32 {r.name}, {j.name}, 0f{_PIO2[2] ^ 0x80000000:08X}, {r2.name};")
    a(f"cvt.rzi.s32.f32 {q.name}, {j.name};")
    a(f"mul.rn.f32 {z.name}, {r.name}, {r.name};")
    ps = _horner(a, z, _SIN)
    rz, sin = a.r("f32"), a.r("f32")
    a(f"mul.rn.f32 {rz.name}, {r.name}, {z.name};")
    a(f"fma.rn.f32 {sin.name}, {rz.name}, {ps.name}, {r.name};")
    pc = _horner(a, z, _COS)
    zz, half, cos = a.r("f32"), a.r("f32"), a.r("f32")
    a(f"mul.rn.f32 {zz.name}, {z.name}, {z.name};")
    a(f"fma.rn.f32 {half.name}, {z.name}, 0fBF000000, 0f3F800000;")
    a(f"fma.rn.f32 {cos.name}, {zz.name}, {pc.name}, {half.name};")
    return sin, cos, q


def _quadrant(a, sin, cos, q, offset):
    """sin(x) for offset 0, cos(x) for offset 1: quadrant (q+offset)&1 picks cos, &2 negates."""
    k, low, high = a.r("s32"), a.r("s32"), a.r("s32")
    use_cos, negate = a.r("pred"), a.r("pred")
    chosen, negated, out = a.r("f32"), a.r("f32"), a.r("f32")
    a(f"add.s32 {k.name}, {q.name}, {offset};")
    a(f"and.b32 {low.name}, {k.name}, 1;")
    a(f"and.b32 {high.name}, {k.name}, 2;")
    a(f"setp.ne.s32 {use_cos.name}, {low.name}, 0;")
    a(f"setp.ne.s32 {negate.name}, {high.name}, 0;")
    a(f"selp.f32 {chosen.name}, {cos.name}, {sin.name}, {use_cos.name};")
    a(f"neg.f32 {negated.name}, {chosen.name};")
    a(f"selp.f32 {out.name}, {negated.name}, {chosen.name}, {negate.name};")
    return out


def _copysign(a, magnitude, signed):
    word, sign, out = a.r(), a.r(), a.r("f32")
    a(f"mov.b32 {sign.name}, {signed.name};")
    a(f"and.b32 {sign.name}, {sign.name}, -2147483648;")
    a(f"mov.b32 {word.name}, {magnitude.name};")
    a(f"and.b32 {word.name}, {word.name}, 2147483647;")
    a(f"or.b32 {word.name}, {word.name}, {sign.name};")
    a(f"mov.b32 {out.name}, {word.name};")
    return out


def _erfc_tail(a, t):
    """2**poly(min(t, 4)) ~ erfc(t) for t >= 1 (below half an ulp of 1 past 4)."""
    clamped, scaled = a.r("f32"), a.r("f32")
    a(f"min.f32 {clamped.name}, {t.name}, 0f40800000;")
    poly = _horner(a, clamped, _ERFC_TAIL)
    a(f"ex2.approx.f32 {scaled.name}, {poly.name};")
    return scaled


def _erf_parts(a, x):
    t, z, small, one_minus = a.r("f32"), a.r("f32"), a.r("f32"), a.r("f32")
    a(f"abs.f32 {t.name}, {x.name};")
    a(f"mul.rn.f32 {z.name}, {t.name}, {t.name};")
    poly = _horner(a, z, _ERF_SMALL)
    a(f"mul.rn.f32 {small.name}, {t.name}, {poly.name};")
    tail = _erfc_tail(a, t)
    a(f"sub.rn.f32 {one_minus.name}, 0f3F800000, {tail.name};")
    below = a.r("pred")
    a(f"setp.lt.f32 {below.name}, {t.name}, 0f3F800000;")
    return t, small, tail, one_minus, below


def unary(emitter, name: str, x):
    """f32 -> f32 math functions (x is an f32 register)."""
    a = _Asm(emitter)
    if name in ("sin", "cos", "tan"):
        sin, cos, q = _sincos(a, x)
        if name == "tan":
            s, c, out = _quadrant(a, sin, cos, q, 0), _quadrant(a, sin, cos, q, 1), a.r("f32")
            a(f"div.rn.f32 {out.name}, {s.name}, {c.name};")
            return out
        return _quadrant(a, sin, cos, q, 0 if name == "sin" else 1)
    if name == "erf":
        t, small, tail, one_minus, below = _erf_parts(a, x)
        magnitude, out = a.r("f32"), a.r("f32")
        a(f"selp.f32 {magnitude.name}, {small.name}, {one_minus.name}, {below.name};")
        signed = _copysign(a, magnitude, x)
        nan = a.r("pred")
        a(f"setp.nan.f32 {nan.name}, {x.name}, {x.name};")
        a(f"selp.f32 {out.name}, {x.name}, {signed.name}, {nan.name};")
        return out
    out = a.r("f32")
    if name == "exp2":
        a(f"ex2.approx.f32 {out.name}, {x.name};")
    elif name == "log2":
        a(f"lg2.approx.f32 {out.name}, {x.name};")
    elif name == "log10":
        t = a.r("f32")
        a(f"lg2.approx.f32 {t.name}, {x.name};")
        a(f"mul.rn.f32 {out.name}, {t.name}, {f32(math.log10(2))};")
    elif name == "fabs":
        a(f"abs.f32 {out.name}, {x.name};")
    else:
        raise ValueError(name)
    return out


def power(emitter, base, exponent):
    """Approximate base ** exponent (both f32 registers): 2**(e * log2(b)), with
    x**0 == 1 as in Python. Negative bases give NaN (Python: complex or real)."""
    a = _Asm(emitter)
    log, product, out = a.r("f32"), a.r("f32"), a.r("f32")
    zero = a.r("pred")
    a(f"lg2.approx.f32 {log.name}, {base.name};")
    a(f"mul.rn.f32 {product.name}, {exponent.name}, {log.name};")
    a(f"ex2.approx.f32 {out.name}, {product.name};")
    a(f"setp.eq.f32 {zero.name}, {exponent.name}, 0f00000000;")
    a(f"selp.f32 {out.name}, 0f3F800000, {out.name}, {zero.name};")
    return out


def integer_power(emitter, base, kind: str, n: int):
    """base ** n for a constant n >= 0 by binary powering (each multiply rounds/wraps)."""
    a = _Asm(emitter)
    one = a.r(kind)
    a(f"mov.{'f32' if kind == 'f32' else kind} {one.name}, {f32(1.0) if kind == 'f32' else 1};")
    result, square = one, base
    mul = "mul.rn.f32" if kind == "f32" else f"mul.lo.{kind}"
    first = True
    while n:
        if n & 1:
            if first:
                result, first = square, False
            else:
                nxt = a.r(kind)
                a(f"{mul} {nxt.name}, {result.name}, {square.name};")
                result = nxt
        n >>= 1
        if n:
            nxt = a.r(kind)
            a(f"{mul} {nxt.name}, {square.name}, {square.name};")
            square = nxt
    return result


def rounding(emitter, name: str, x):
    """math.floor/ceil/trunc and round(): f32 -> int (Python returns an int)."""
    a = _Asm(emitter)
    out = a.r("s32")
    mode = {"floor": "rmi", "ceil": "rpi", "trunc": "rzi", "round": "rni"}[name]
    a(f"cvt.{mode}.s32.f32 {out.name}, {x.name};")
    return out


def classify(emitter, name: str, x):
    a = _Asm(emitter)
    out = a.r("pred")
    if name == "isnan":
        a(f"setp.nan.f32 {out.name}, {x.name}, {x.name};")
        return out
    magnitude = a.r("f32")
    a(f"abs.f32 {magnitude.name}, {x.name};")
    if name == "isinf":
        a(f"setp.eq.f32 {out.name}, {magnitude.name}, 0f7F800000;")
    else:                                   # isfinite: ordered and below infinity
        a(f"setp.lt.f32 {out.name}, {magnitude.name}, 0f7F800000;")
    return out


# ---- warp shuffles ----------------------------------------------------------------------------

def shuffle(emitter, name: str, value, kind: str, lane):
    """Full-warp shfl.sync on a 32-bit value; every lane of the warp must execute it."""
    a = _Asm(emitter)
    mode = SHUFFLES[name]
    clamp = 0 if mode == "up" else 31
    if kind == "f32":
        word, moved, out = a.r(), a.r(), a.r("f32")
        a(f"mov.b32 {word.name}, {value.name};")
        a(f"shfl.sync.{mode}.b32 {moved.name}, {word.name}, {lane.name}, {clamp}, 0xffffffff;")
        a(f"mov.b32 {out.name}, {moved.name};")
        return out
    out = a.r(kind)
    a(f"shfl.sync.{mode}.b32 {out.name}, {value.name}, {lane.name}, {clamp}, 0xffffffff;")
    return out


def has_side_effect_or_load(names, node) -> bool:
    """True when evaluating `node` may fault or change memory (array loads, atomics)."""
    for n in ast.walk(node):
        if isinstance(n, ast.Subscript):
            return True
        if isinstance(n, ast.Call):
            target = names.resolve(n.func) or ""
            if target.startswith("pf.atomic") or target.startswith("pf.shfl"):
                return True
    return False
