"""2-D max/average pooling (NCHW, FP32) and their gradients.

Forward kernels run one thread per output element. Backward kernels gather
instead of scatter: one thread per input element visits the windows that
contain it in increasing output order (the order PyTorch accumulates in), so
overlapping windows need no atomics and results are deterministic. Max
pooling keeps the first maximum of each window, as PyTorch does.
"""
from __future__ import annotations

import hashlib
import math

POOL_OPS = frozenset({"max_pool2d", "max_pool2d_backward", "avg_pool2d", "avg_pool2d_backward"})
THREADS = 256


def pool_output(shape, attrs):
    (kh, kw), (sh, sw), (ph, pw) = attrs["kernel"], attrs["stride"], attrs["padding"]
    return (*shape[:-2], (shape[-2] + 2 * ph - kh) // sh + 1, (shape[-1] + 2 * pw - kw) // sw + 1)


def emit_pool_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, _float, canonical, shape_of
    attrs = dict(attrs or {})
    shapes = tuple(shape_of(x) for x in inputs)
    out = shape_of(output)
    keys = {"kernel", "stride", "padding"} | ({"count_include_pad"} if op.startswith("avg") else set())
    if set(attrs) != keys or any(len(attrs[k]) != 2 or any(type(v) is not int for v in attrs[k])
                                 for k in ("kernel", "stride", "padding")):
        raise ValueError(f"{op} needs integer pairs kernel/stride/padding" +
                         (" and count_include_pad" if op.startswith("avg") else ""))
    (kh, kw), (sh, sw), (ph, pw) = attrs["kernel"], attrs["stride"], attrs["padding"]
    if min(kh, kw, sh, sw) < 1 or min(ph, pw) < 0 or ph > kh // 2 or pw > kw // 2:
        raise ValueError("pooling needs positive kernel/stride and padding at most half the kernel")
    forward = not op.endswith("_backward")
    x_shape = shapes[0] if forward else (out if op.startswith("avg") else shapes[1])
    y_shape = out if forward else shapes[0]
    if len(x_shape) not in (3, 4) or pool_output(x_shape, attrs) != y_shape or min(y_shape[-2:]) < 1:
        raise ValueError(f"{op} shapes disagree with the pooling geometry")
    if len(shapes) != (2 if op == "max_pool2d_backward" else 1) or (not forward and out != x_shape):
        raise ValueError(f"{op} has the wrong inputs")
    H, W = x_shape[-2:]
    OH, OW = y_shape[-2:]
    signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
    name = "oa_pool_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    params = [f".param .u64 a{i}" for i in range(len(shapes))] + [".param .u64 output"]
    count = math.prod(out)
    L = [f".visible .entry {name}({','.join(params)}) {{",
         ".reg .b32 %r<48>; .reg .b64 %rd<16>; .reg .f32 %f<16>; .reg .pred %p<8>;",
         "ld.param.u64 %rd0,[a0]; ld.param.u64 %rd2,[output];",
         *(["ld.param.u64 %rd1,[a1];"] if len(shapes) == 2 else []),
         "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
         f"mad.lo.u32 %r2,%r1,{THREADS},%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;"]
    x_base, labels = ("%rd0" if forward else "%rd1"), iter(range(10000))

    def window(oy, ox, plane, visit):
        """Visit in-bounds taps of window (oy, ox): visit(x_address, iy, ix)."""
        for r in range(kh):
            for s in range(kw):
                L.append(f"mad.lo.u32 %r20,{oy},{sh},{r - ph}; mad.lo.u32 %r21,{ox},{sw},{s - pw};"
                         f" setp.lt.u32 %p2,%r20,{H}; setp.lt.u32 %p3,%r21,{W}; and.pred %p2,%p2,%p3;")
                skip = f"tap{next(labels)}"
                L.append(f"@!%p2 bra {skip};")
                L.append(f"mad.lo.u32 %r22,{plane},{H},%r20; mad.lo.u32 %r22,%r22,{W},%r21;"
                         f" mul.wide.u32 %rd4,%r22,4; add.u64 %rd5,{x_base},%rd4;")
                visit("%rd5", "%r20", "%r21")
                L.append(f"{skip}:")

    def window_max(oy, ox, plane, best, where):
        L.append(f"mov.f32 {best},0fff800000; mov.u32 {where},0xffffffff;")

        def visit(address, iy, ix):
            L.append(f"ld.global.f32 %f1,[{address}]; setp.gt.f32 %p4,%f1,{best};"
                     f" @%p4 mov.f32 {best},%f1; mad.lo.u32 %r23,{iy},{W},{ix}; @%p4 mov.u32 {where},%r23;")
        window(oy, ox, plane, visit)

    def divisor(oy, ox, target):
        if attrs.get("count_include_pad", True):
            L.append(f"mov.f32 {target},{_float(float(kh * kw))};")
            return
        # In-bounds tap count: clamp the window to the image on each axis.
        for axis, (o, stride, pad, k, size) in enumerate(((oy, sh, ph, kh, H), (ox, sw, pw, kw, W))):
            lo, hi, n = f"%r{30 + 3 * axis}", f"%r{31 + 3 * axis}", f"%r{32 + 3 * axis}"
            L.append(f"mul.lo.u32 {lo},{o},{stride}; add.u32 {hi},{lo},{k};"
                     f" max.u32 {lo},{lo},{pad}; min.u32 {hi},{hi},{size + pad}; sub.u32 {n},{hi},{lo};")
        L.append(f"mul.lo.u32 %r36,%r32,%r35; cvt.rn.f32.u32 {target},%r36;")

    if forward:
        L.append(f"rem.u32 %r3,%r2,{OW}; div.u32 %r4,%r2,{OW}; rem.u32 %r5,%r4,{OH}; div.u32 %r6,%r4,{OH};")
        if op == "max_pool2d":
            window_max("%r5", "%r3", "%r6", "%f0", "%r7")
        else:
            L.append("mov.f32 %f0,0f00000000;")
            window("%r5", "%r3", "%r6", lambda a, iy, ix: L.append(f"ld.global.f32 %f1,[{a}]; add.rn.f32 %f0,%f0,%f1;"))
            divisor("%r5", "%r3", "%f2")
            L.append("div.rn.f32 %f0,%f0,%f2;")
    else:
        # Input element (plane, iy, ix); windows oy in [ceil((iy+ph-kh+1)/sh), floor((iy+ph)/sh)].
        L.append(f"rem.u32 %r3,%r2,{W}; div.u32 %r4,%r2,{W}; rem.u32 %r5,%r4,{H}; div.u32 %r6,%r4,{H};"
                 f" add.u32 %r8,%r5,{ph}; div.u32 %r8,%r8,{sh}; add.u32 %r9,%r3,{pw}; div.u32 %r9,%r9,{sw};"
                 f" mad.lo.u32 %r10,%r6,{H},%r5; mad.lo.u32 %r10,%r10,{W},%r3; mov.f32 %f0,0f00000000;")
        for ty in reversed(range(-(-kh // sh))):
            for tx in reversed(range(-(-kw // sw))):
                skip = f"window{next(labels)}"
                # oy = floor((iy+ph)/sh) - ty must be a window that still covers iy.
                L.append(f"sub.u32 %r11,%r8,{ty}; sub.u32 %r12,%r9,{tx};"
                         f" setp.lt.u32 %p5,%r11,{OH}; setp.lt.u32 %p6,%r12,{OW}; and.pred %p5,%p5,%p6;"
                         f" mul.lo.u32 %r13,%r11,{sh}; add.u32 %r14,%r5,{ph}; sub.u32 %r13,%r14,%r13;"
                         f" setp.lt.u32 %p6,%r13,{kh}; and.pred %p5,%p5,%p6;"
                         f" mul.lo.u32 %r13,%r12,{sw}; add.u32 %r14,%r3,{pw}; sub.u32 %r13,%r14,%r13;"
                         f" setp.lt.u32 %p6,%r13,{kw}; and.pred %p5,%p5,%p6; @!%p5 bra {skip};"
                         f" mad.lo.u32 %r15,%r6,{OH},%r11; mad.lo.u32 %r15,%r15,{OW},%r12;"
                         " mul.wide.u32 %rd6,%r15,4; add.u64 %rd7,%rd0,%rd6; ld.global.f32 %f3,[%rd7];")
                if op == "max_pool2d_backward":
                    window_max("%r11", "%r12", "%r6", "%f4", "%r16")
                    L.append(f"mad.lo.u32 %r17,%r5,{W},%r3; setp.eq.u32 %p7,%r16,%r17;"
                             " @%p7 add.rn.f32 %f0,%f0,%f3;")
                else:
                    divisor("%r11", "%r12", "%f5")
                    L.append("div.rn.f32 %f3,%f3,%f5; add.rn.f32 %f0,%f0,%f3;")
                L.append(f"{skip}:")
    L += ["mul.wide.u32 %rd8,%r2,4; add.u64 %rd9,%rd2,%rd8; st.global.f32 [%rd9],%f0;", "done:", "ret;", "}"]
    return KernelSpec(name, op, shapes, out, attrs, ((count + THREADS - 1) // THREADS, 1, 1), THREADS,
                      "\n".join(L) + "\n")


def reference(op, xs, attrs, output_shape):
    """CPU reference (any float dtype); ``output_shape`` sizes avg_pool2d_backward."""
    import torch
    F = torch.nn.functional
    k, s, p = attrs["kernel"], attrs["stride"], attrs["padding"]
    if op == "max_pool2d":
        return F.max_pool2d(xs[0], k, s, p)
    if op == "avg_pool2d":
        return F.avg_pool2d(xs[0], k, s, p, count_include_pad=attrs["count_include_pad"])
    x = (xs[1] if op == "max_pool2d_backward" else torch.zeros(output_shape, dtype=xs[0].dtype)).detach()
    x.requires_grad_()
    with torch.enable_grad():
        if op == "max_pool2d_backward":
            F.max_pool2d(x, k, s, p).backward(xs[0])
        else:
            F.avg_pool2d(x, k, s, p, count_include_pad=attrs["count_include_pad"]).backward(xs[0])
    return x.grad
