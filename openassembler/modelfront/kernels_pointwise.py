"""Elementwise FP32 math for the native graph route.

One table entry per operator gives its arity, attributes, PTX body and CPU
reference, so forward/backward kernels, the CPU interpreter and the tests stay
in one place. Transcendentals use MUFU ``ex2``/``lg2``/``rcp`` approximations
with argument splitting where it matters; results are within a few FP32 ulps
(or ~2e-7 absolute near cancellation), which the kernel tests check against
float64 references. Backward operators take ``(upstream, saved)`` where
``saved`` is the forward input, except ``tanh_backward`` which takes the
forward output.
"""
from __future__ import annotations

import hashlib
import math
import struct

LOG2E = 1.4426950408889634
LOG2E_LO = LOG2E - struct.unpack("<f", struct.pack("<f", LOG2E))[0]
LN2 = 0.6931471805599453
INV_SQRT2 = 0.7071067811865476
INV_SQRT_2PI = 0.3989422804014327
_TANH_SERIES = (-1 / 3, 2 / 15, -17 / 315, 62 / 2835, -1382 / 155925, 21844 / 6081075)
# Abramowitz & Stegun 7.1.26: erfc(a) ~ t*poly(t)*exp(-a^2), |error| < 1.5e-7.
_ERFC_P = 0.3275911
_ERFC_SERIES = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


def _f(value):
    from .kernels import _float
    return _float(value)


class _Body:
    """Straight-line PTX with fresh FP32/predicate registers."""

    def __init__(self):
        self.lines, self.regs, self.preds = [], 1, 0

    def __call__(self, *lines):
        self.lines += lines

    def f(self):
        self.regs += 1
        return f"%f{self.regs}"

    def p(self):
        self.preds += 1
        return f"%p{self.preds}"

    def op(self, text, *args):
        out = self.f()
        self(f"{text} {out},{','.join(args)};")
        return out

    def exp(self, x):
        """e**x with the rounding error of x*log2(e) compensated."""
        t = self.op("mul.rn.f32", x, _f(LOG2E))
        n = self.op("neg.f32", t)
        e = self.op("fma.rn.f32", x, _f(LOG2E), n)
        e = self.op("fma.rn.f32", x, _f(LOG2E_LO), e)
        y = self.op("ex2.approx.ftz.f32", t)
        e = self.op("mul.rn.f32", e, _f(LN2))
        z = self.op("fma.rn.f32", y, e, y)
        finite = self.p()
        self(f"setp.lt.f32 {finite},{y},0f7f800000;")
        return self.op("selp.f32", z, y, finite)

    def log(self, x):
        return self.op("mul.rn.f32", self.op("lg2.approx.ftz.f32", x), _f(LN2))

    def select(self, predicate, if_true, if_false):
        return self.op("selp.f32", if_true, if_false, predicate)

    def horner(self, x, coefficients):
        acc = _f(coefficients[-1])
        acc = self.op("mov.f32", acc)
        for c in reversed(coefficients[:-1]):
            acc = self.op("fma.rn.f32", acc, x, _f(c))
        return acc

    def erfc_parts(self, x):
        """Return (s, e): s = 1 + erf(x/sqrt2) and e = exp(-x*x/2), cancellation-free."""
        a = self.op("mul.rn.f32", self.op("abs.f32", x), _f(INV_SQRT2))
        t = self.op("rcp.approx.ftz.f32", self.op("fma.rn.f32", a, _f(_ERFC_P), _f(1.0)))
        poly = self.op("mul.rn.f32", self.horner(t, _ERFC_SERIES), t)
        square = self.op("mul.rn.f32", x, x)
        e = self.exp(self.op("mul.rn.f32", square, _f(-0.5)))
        c = self.op("mul.rn.f32", poly, e)
        negative = self.p()
        self(f"setp.lt.f32 {negative},{x},0f00000000;")
        return self.select(negative, c, self.op("sub.rn.f32", _f(2.0), c)), e

    def pow(self, x, exponent):
        if exponent == 0:
            return self.op("mov.f32", _f(1.0))
        if exponent == 0.5:
            return self.op("sqrt.rn.f32", x)
        if exponent == int(exponent) and abs(exponent) <= 64:
            n, base, result = abs(int(exponent)), x, None
            while n:
                if n & 1:
                    result = base if result is None else self.op("mul.rn.f32", result, base)
                n >>= 1
                if n:
                    base = self.op("mul.rn.f32", base, base)
            return self.op("div.rn.f32", _f(1.0), result) if exponent < 0 else result
        # Non-integer exponent: NaN for negative bases, as in PyTorch.
        return self.op("ex2.approx.ftz.f32", self.op("mul.rn.f32", self.op("lg2.approx.ftz.f32", x),
                                                      _f(exponent)))


def _log1p(B, x):
    u = B.op("add.rn.f32", _f(1.0), x)
    diff = B.op("sub.rn.f32", u, _f(1.0))
    logarithm = B.log(u)
    small, large = B.p(), B.p()
    B(f"setp.eq.f32 {small},{diff},{_f(0.0)};",
      f"setp.gt.f32 {large},{x},{_f(2**24)};")
    corrected = B.op("mul.rn.f32", logarithm, B.op("div.rn.f32", x, diff))
    return B.select(large, logarithm, B.select(small, x, corrected))


def _hyperbolic(B, x, *, odd):
    absolute = B.op("abs.f32", x)
    exp_pos = B.exp(absolute)
    exp_neg = B.exp(B.op("neg.f32", absolute))
    operation = "sub" if odd else "add"
    middle = B.op("mul.rn.f32", B.op(f"{operation}.rn.f32", exp_pos, exp_neg), _f(0.5))
    # (exp(|x|/2)/2)*exp(|x|/2) keeps a finite intermediate near FP32 overflow.
    half_exp = B.exp(B.op("mul.rn.f32", absolute, _f(0.5)))
    far = B.op("mul.rn.f32", B.op("mul.rn.f32", half_exp, _f(0.5)), half_exp)
    big = B.p()
    B(f"setp.gt.f32 {big},{absolute},{_f(80.0)};")
    result = B.select(big, far, middle)
    if odd:
        negative, small = B.p(), B.p()
        B(f"setp.lt.f32 {negative},{x},{_f(0.0)};",
          f"setp.lt.f32 {small},{absolute},{_f(0.5)};")
        result = B.select(negative, B.op("neg.f32", result), result)
        square = B.op("mul.rn.f32", x, x)
        factor = B.horner(square, (1 / 6, 1 / 120, 1 / 5040, 1 / 362880, 1 / 39916800))
        series = B.op("fma.rn.f32", B.op("mul.rn.f32", x, square), factor, x)
        result = B.select(small, series, result)
    return result


def _acosh(B, x):
    below = B.op("sub.rn.f32", x, _f(1.0))
    above = B.op("add.rn.f32", x, _f(1.0))
    part = B.op("sqrt.rn.f32", B.op("mul.rn.f32", below, above))
    middle = _log1p(B, B.op("add.rn.f32", below, part))
    big = B.p()
    B(f"setp.gt.f32 {big},{x},{_f(2**24)};")
    return B.select(big, B.op("add.rn.f32", B.log(x), _f(LN2)), middle)


def _acosh_backward(B, dy, x, attrs):
    below = B.op("sqrt.rn.f32", B.op("sub.rn.f32", x, _f(1.0)))
    above = B.op("sqrt.rn.f32", B.op("add.rn.f32", x, _f(1.0)))
    return B.op("div.rn.f32", B.op("div.rn.f32", dy, above), below)


def _tanh(B, x):
    a = B.op("abs.f32", x)
    r = B.op("rcp.approx.ftz.f32", B.op("add.rn.f32", B.exp(B.op("add.rn.f32", a, a)), _f(1.0)))
    big = B.op("fma.rn.f32", r, _f(-2.0), _f(1.0))
    negative = B.p()
    B(f"setp.lt.f32 {negative},{x},0f00000000;")
    big = B.select(negative, B.op("neg.f32", big), big)
    s = B.op("mul.rn.f32", x, x)
    small = B.op("fma.rn.f32", B.op("mul.rn.f32", x, s), B.horner(s, _TANH_SERIES), x)
    near = B.p()
    B(f"setp.lt.f32 {near},{a},{_f(0.4)};")
    return B.select(near, small, big)


def _softplus_parts(B, x, attrs):
    v = B.op("mul.rn.f32", x, _f(attrs.get("beta", 1.0)))
    linear = B.p()
    B(f"setp.gt.f32 {linear},{v},{_f(attrs.get('threshold', 20.0))};")
    return v, B.exp(v), linear


def _softplus(B, x, attrs):
    v, z, linear = _softplus_parts(B, x, attrs)
    u = B.op("add.rn.f32", z, _f(1.0))
    d = B.op("sub.rn.f32", u, _f(1.0))
    # log1p(z) = log(u) * z / (u - 1) (Goldberg); exact z when u rounds to 1.
    scaled = B.op("mul.rn.f32", B.log(u), B.op("div.rn.f32", z, d))
    tiny = B.p()
    B(f"setp.eq.f32 {tiny},{d},0f00000000;")
    r = B.op("div.rn.f32", B.select(tiny, z, scaled), _f(attrs.get("beta", 1.0)))
    return B.select(linear, x, r)


def _softplus_backward(B, dy, x, attrs):
    v, z, linear = _softplus_parts(B, x, attrs)
    s = B.op("div.rn.f32", z, B.op("add.rn.f32", z, _f(1.0)))
    return B.select(linear, dy, B.op("mul.rn.f32", dy, s))


def _leaky(B, x, attrs, value=None):
    positive = B.p()
    B(f"setp.gt.f32 {positive},{x},0f00000000;")
    v = x if value is None else value
    return B.select(positive, v, B.op("mul.rn.f32", v, _f(attrs["slope"])))


def _clamp(B, x, attrs):
    if attrs.get("min") is not None:
        x = B.op("max.f32", x, _f(attrs["min"]))
    if attrs.get("max") is not None:
        x = B.op("min.f32", x, _f(attrs["max"]))
    return x


def _clamp_backward(B, dy, x, attrs):
    zero = B.op("mov.f32", _f(0.0))
    result = dy
    for key, compare in (("min", "lt"), ("max", "gt")):
        if attrs.get(key) is not None:
            outside = B.p()
            B(f"setp.{compare}.f32 {outside},{x},{_f(attrs[key])};")
            result = B.select(outside, zero, result)
    return result


def _abs_backward(B, dy, x):
    positive, negative = B.p(), B.p()
    B(f"setp.gt.f32 {positive},{x},0f00000000;", f"setp.lt.f32 {negative},{x},0f00000000;")
    sign = B.select(negative, _f(-1.0), B.select(positive, _f(1.0), _f(0.0)))
    return B.op("mul.rn.f32", dy, sign)


def _gelu(B, x):
    s, _ = B.erfc_parts(x)
    return B.op("mul.rn.f32", B.op("mul.rn.f32", x, s), _f(0.5))


def _gelu_backward(B, dy, x):
    s, e = B.erfc_parts(x)
    pdf = B.op("mul.rn.f32", e, _f(INV_SQRT_2PI))
    g = B.op("fma.rn.f32", x, pdf, B.op("mul.rn.f32", s, _f(0.5)))
    return B.op("mul.rn.f32", dy, g)


def _pow_backward(B, dy, x, attrs):
    exponent = attrs["exponent"]
    if exponent == 0:
        return B.op("mov.f32", _f(0.0))
    scaled = B.op("mul.rn.f32", dy, _f(exponent))
    return B.op("mul.rn.f32", scaled, B.pow(x, exponent - 1))


def _reference(op, xs, attrs):
    import torch
    F = torch.nn.functional
    if op == "tanh": return torch.tanh(xs[0])
    if op == "tanh_backward": return xs[0] * (1 - xs[1] * xs[1])
    if op == "exp": return torch.exp(xs[0])
    if op == "log": return torch.log(xs[0])
    if op in ("cosh", "sinh", "acosh", "log1p", "log10"): return getattr(torch, op)(xs[0])
    if op == "acosh_backward": return xs[0] / (xs[1] + 1).sqrt() / (xs[1] - 1).sqrt()
    if op == "abs": return torch.abs(xs[0])
    if op == "floor": return torch.floor(xs[0])
    if op == "abs_backward": return xs[0] * torch.sign(xs[1])
    if op == "clamp": return torch.clamp(xs[0], attrs.get("min"), attrs.get("max"))
    if op == "clamp_backward":
        keep = torch.ones_like(xs[1], dtype=torch.bool)
        if attrs.get("min") is not None: keep &= xs[1] >= attrs["min"]
        if attrs.get("max") is not None: keep &= xs[1] <= attrs["max"]
        return torch.where(keep, xs[0], torch.zeros_like(xs[0]))
    if op == "leaky_relu": return F.leaky_relu(xs[0], attrs["slope"])
    if op == "leaky_relu_backward": return torch.where(xs[1] > 0, xs[0], xs[0] * attrs["slope"])
    beta, threshold = attrs.get("beta", 1.0), attrs.get("threshold", 20.0)
    if op == "softplus": return F.softplus(xs[0], beta, threshold)
    if op == "softplus_backward":
        return torch.where(xs[1] * beta > threshold, xs[0], xs[0] * torch.sigmoid(xs[1] * beta))
    if op == "gelu_erf": return F.gelu(xs[0])
    if op == "gelu_erf_backward":
        x = xs[1]
        return xs[0] * (0.5 * (1 + torch.erf(x * INV_SQRT2)) + x * torch.exp(-0.5 * x * x) * INV_SQRT_2PI)
    if op == "pow": return xs[0].pow(attrs["exponent"])
    if op == "pow_backward":
        e = attrs["exponent"]
        return torch.zeros_like(xs[0]) if e == 0 else xs[0] * e * xs[1].pow(e - 1)
    if op in COMPARISONS:
        return getattr(torch, op)(xs[0], xs[1]).to(xs[0].dtype)
    if op == "select": return torch.where(xs[0] != 0, xs[1], xs[2])
    if op == "select_true_grad": return torch.where(xs[1] != 0, xs[0], torch.zeros_like(xs[0]))
    if op == "select_false_grad": return torch.where(xs[1] != 0, torch.zeros_like(xs[0]), xs[0])
    if op == "logical_not": return (xs[0] == 0).to(xs[0].dtype)
    if op == "from_bool": return xs[0].to(torch.float32)
    if op == "sin": return torch.sin(xs[0])
    if op == "cos": return torch.cos(xs[0])
    raise ValueError(op)


def _compare(B, a, b, comparison):
    """1.0 where `a comparison b` holds (NaN compares false except for ne), else 0.0."""
    holds = B.p()
    ptx = {"lt": "lt", "le": "le", "gt": "gt", "ge": "ge", "eq": "eq", "ne": "neu"}[comparison]
    B(f"setp.{ptx}.f32 {holds},{a},{b};")
    return B.select(holds, _f(1.0), _f(0.0))


def _nonzero(B, c):
    chosen = B.p()
    B(f"setp.ne.f32 {chosen},{c},0f00000000;")
    return chosen


class _Ptx:
    """Adapter so the pyfront math sequences (sin/cos) can emit into a _Body."""

    def __init__(self, body):
        self.body = body
        self.lines = body.lines

    def new_reg(self, kind):
        from types import SimpleNamespace
        if kind == "pred":
            return SimpleNamespace(name=self.body.p())
        if kind == "f32":
            return SimpleNamespace(name=self.body.f())
        self.body.ints = getattr(self.body, "ints", 0) + 1
        return SimpleNamespace(name=f"%ri{self.body.ints}")

    def emit(self, text):
        self.lines.append(text.strip())


def _trig(B, x, name):
    from types import SimpleNamespace
    from openassembler.pyfront import extras
    emitter = SimpleNamespace(s=_Ptx(B))
    return extras.unary(emitter, name, SimpleNamespace(name=x)).name


COMPARISONS = ("lt", "le", "gt", "ge", "eq", "ne")


# op -> (arity, required attributes, optional attributes, body(B, *inputs, attrs))
TABLE = {
    "tanh": (1, (), (), lambda B, x, a: _tanh(B, x)),
    "tanh_backward": (2, (), (), lambda B, dy, y, a: B.op("mul.rn.f32", dy, B.op(
        "fma.rn.f32", B.op("neg.f32", y), y, _f(1.0)))),
    "exp": (1, (), (), lambda B, x, a: B.exp(x)),
    "log": (1, (), (), lambda B, x, a: B.log(x)),
    "log1p": (1, (), (), lambda B, x, a: _log1p(B, x)),
    "log10": (1, (), (), lambda B, x, a: B.op("mul.rn.f32", B.op("lg2.approx.ftz.f32", x),
                                              _f(math.log10(2.0)))),
    "cosh": (1, (), (), lambda B, x, a: _hyperbolic(B, x, odd=False)),
    "sinh": (1, (), (), lambda B, x, a: _hyperbolic(B, x, odd=True)),
    "acosh": (1, (), (), lambda B, x, a: _acosh(B, x)),
    "acosh_backward": (2, (), (), _acosh_backward),
    "abs": (1, (), (), lambda B, x, a: B.op("abs.f32", x)),
    "floor": (1, (), (), lambda B, x, a: B.op("cvt.rmi.f32.f32", x)),
    "abs_backward": (2, (), (), lambda B, dy, x, a: _abs_backward(B, dy, x)),
    "clamp": (1, (), ("min", "max"), _clamp),
    "clamp_backward": (2, (), ("min", "max"), _clamp_backward),
    "leaky_relu": (1, ("slope",), (), lambda B, x, a: _leaky(B, x, a)),
    "leaky_relu_backward": (2, ("slope",), (), lambda B, dy, x, a: _leaky(B, x, a, dy)),
    "softplus": (1, (), ("beta", "threshold"), _softplus),
    "softplus_backward": (2, (), ("beta", "threshold"), _softplus_backward),
    "gelu_erf": (1, (), (), lambda B, x, a: _gelu(B, x)),
    "gelu_erf_backward": (2, (), (), lambda B, dy, x, a: _gelu_backward(B, dy, x)),
    "pow": (1, ("exponent",), (), lambda B, x, a: B.pow(x, a["exponent"])),
    "pow_backward": (2, ("exponent",), (), _pow_backward),
    **{c: (2, (), (), (lambda c: lambda B, a, b, attrs: _compare(B, a, b, c))(c)) for c in COMPARISONS},
    "select": (3, (), (), lambda B, c, a, b, attrs: B.select(_nonzero(B, c), a, b)),
    "select_true_grad": (2, (), (), lambda B, dy, c, attrs: B.select(_nonzero(B, c), dy, _f(0.0))),
    "select_false_grad": (2, (), (), lambda B, dy, c, attrs: B.select(_nonzero(B, c), _f(0.0), dy)),
    "logical_not": (1, (), (), lambda B, c, attrs: B.select(_nonzero(B, c), _f(0.0), _f(1.0))),
    "from_bool": (1, (), (), lambda B, c, attrs: B.op("mov.f32", c)),
    "sin": (1, (), (), lambda B, x, attrs: _trig(B, x, "sin")),
    "cos": (1, (), (), lambda B, x, attrs: _trig(B, x, "cos")),
}
POINTWISE_OPS = frozenset(TABLE)
THREADS = 256


def emit_pointwise_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, canonical, shape_of
    arity, required, optional, body = TABLE[op]
    attrs = {k: v for k, v in dict(attrs or {}).items() if v is not None}
    shapes = tuple(shape_of(x, dtypes=("bool",) if op == "from_bool" else ("f32", "float32")) for x in inputs)
    out = shape_of(output)
    if len(shapes) != arity or any(shape != out for shape in shapes):
        raise ValueError(f"{op} requires {arity} input(s) with the output shape")
    if set(required) - set(attrs) or set(attrs) - set(required) - set(optional):
        raise ValueError(f"{op} attributes must be {sorted(required)} plus optional {sorted(optional)}")
    for key, value in attrs.items():
        _f(value)
    if op == "clamp" and not attrs:
        raise ValueError("clamp needs min or max")
    if "min" in attrs and "max" in attrs and attrs["min"] > attrs["max"]:
        raise ValueError("clamp min exceeds max")
    if op.startswith("softplus") and attrs.get("beta", 1.0) <= 0:
        raise ValueError("softplus beta must be positive")
    signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
    name = "oa_pointwise_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    count = math.prod(out)
    B = _Body()
    values = [f"%f{i}" for i in range(arity)]
    result = body(B, *values, attrs)
    params = [f".param .u64 a{i}" for i in range(arity)] + [".param .u64 output"]
    integers = getattr(B, "ints", 0)
    if op == "from_bool":
        B.preds += 1
    lines = [f".visible .entry {name}({','.join(params)}) {{",
             f".reg .b32 %r<4>; .reg .b64 %d<8>; .reg .f32 %f<{B.regs + 1}>; .reg .pred %p<{B.preds + 1}>;"
             + (f" .reg .b32 %ri<{integers + 1}>;" if integers else ""),
             "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
             f"mad.lo.u32 %r2,%r1,{THREADS},%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
             "mul.wide.u32 %d0,%r2,4; ld.param.u64 %d1,[output]; add.u64 %d1,%d1,%d0;"]
    for i in range(arity):
        if op == "from_bool":
            lines += ["cvt.u64.u32 %d7,%r2;", f"ld.param.u64 %d{2 + i},[a{i}]; add.u64 %d{2 + i},%d{2 + i},%d7;",
                      f"ld.global.u8 %r3,[%d{2 + i}]; setp.ne.u32 %p{B.preds},%r3,0; "
                      f"selp.f32 %f{i},0f3F800000,0f00000000,%p{B.preds};"]
            continue
        lines += [f"ld.param.u64 %d{2 + i},[a{i}]; add.u64 %d{2 + i},%d{2 + i},%d0; ld.global.f32 %f{i},[%d{2 + i}];"]
    lines += B.lines + [f"st.global.f32 [%d1],{result};", "done:", "ret;", "}"]
    return KernelSpec(name, op, shapes, out, attrs, ((count + THREADS - 1) // THREADS, 1, 1), THREADS,
                      "\n".join(lines) + "\n")


def reference(op, xs, attrs):
    """CPU reference for the CPU interpreter and tests (FP32 or FP64 tensors)."""
    return _reference(op, xs, attrs or {})
