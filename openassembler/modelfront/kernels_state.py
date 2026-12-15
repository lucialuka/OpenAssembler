"""Native operations for BatchNorm running state and guarded state commits."""
import hashlib
import math


STATE_OPS = frozenset({"batch_norm_counter", "batch_norm_running", "state_commit_checked"})


def emit_state_kernel(op, inputs, output, attrs=None):
    from .kernels import KernelSpec, _float, canonical, shape_of

    attrs = dict(attrs or {})
    shapes = tuple(shape_of(spec, dtypes=("f32", "i64")) for spec in inputs)
    out = shape_of(output, dtypes=("f32", "i64"))
    dtype = output.get("dtype", "f32")
    types = tuple(spec.get("dtype", "f32") for spec in inputs)
    count = math.prod(out)
    if op == "batch_norm_counter":
        if shapes != ((),) or out or types != ("i64",) or dtype != "i64" or attrs:
            raise ValueError("BatchNorm count needs an int64 scalar")
    elif op == "batch_norm_running":
        factor, correction = attrs.get("momentum"), attrs.get("correction")
        cumulative = factor is None
        if (set(attrs) != {"momentum", "correction"} or len(out) != 1 or dtype != "f32"
                or shapes != (out, out) + (((),) if cumulative else ())
                or types != ("f32", "f32") + (("i64",) if cumulative else ())
                or not (type(correction) in (int, float) and math.isfinite(correction) and 1 <= correction <= 2)
                or not (cumulative or type(factor) in (int, float) and math.isfinite(factor))):
            raise ValueError("BatchNorm running update needs matching FP32 vectors and a static momentum or int64 count")
    elif op == "state_commit_checked":
        if shapes != (out,) or types != (dtype,) or attrs:
            raise ValueError("state commit requires matching tensors")
        attrs = {"dtype": dtype}
    else:
        raise ValueError(f"unsupported state operation {op!r}")

    signature = {"op": op, "inputs": shapes, "output": out, "attrs": attrs}
    name = "oa_state_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    params = [f".param .u64 a{i}" for i in range(len(inputs))] + [".param .u64 output"]
    if op == "state_commit_checked":
        params.append(".param .u64 status")
    lines = [f".visible .entry {name}({','.join(params)}) {{",
             ".reg .b32 %r<8>; .reg .b64 %rd<10>; .reg .f32 %f<8>; .reg .pred %p<2>;",
             "ld.param.u64 %rd0,[a0]; ld.param.u64 %rd1,[output];"]
    if op == "batch_norm_counter":
        threads = 1
        lines += ["ld.global.u64 %rd2,[%rd0]; add.u64 %rd2,%rd2,1; st.global.u64 [%rd1],%rd2;"]
    else:
        threads = 128
        size = 4 if dtype == "f32" else 8
        lines += ["mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
                  f"mad.lo.u32 %r2,%r1,{threads},%r0; setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
                  f"mul.wide.u32 %rd2,%r2,{size}; add.u64 %rd3,%rd0,%rd2; add.u64 %rd4,%rd1,%rd2;"]
        if op == "state_commit_checked":
            kind, reg = ("b32", "%r4") if size == 4 else ("b64", "%rd6")
            lines += ["ld.param.u64 %rd5,[status]; ld.global.u32 %r3,[%rd5];",
                      "setp.ne.u32 %p1,%r3,0; @%p1 bra done;",
                      f"ld.global.{kind} {reg},[%rd3]; st.global.{kind} [%rd4],{reg};"]
        else:
            lines += ["ld.param.u64 %rd5,[a1]; add.u64 %rd6,%rd5,%rd2;",
                      "ld.global.f32 %f0,[%rd3]; ld.global.f32 %f1,[%rd6];"]
            if cumulative:
                lines += ["ld.param.u64 %rd7,[a2]; ld.global.s64 %rd8,[%rd7];",
                          "cvt.rn.f32.s64 %f2,%rd8; div.rn.f32 %f2,0f3f800000,%f2;",
                          "sub.rn.f32 %f3,0f3f800000,%f2;"]
            else:
                lines += [f"mov.f32 %f2,{_float(factor)}; mov.f32 %f3,{_float(1.0 - factor)};"]
            if correction != 1:
                lines.append(f"mul.rn.f32 %f1,%f1,{_float(correction)};")
            lines += ["mul.rn.f32 %f0,%f0,%f3; mul.rn.f32 %f1,%f1,%f2;",
                      "add.rn.f32 %f0,%f0,%f1; st.global.f32 [%rd4],%f0;"]
    lines += ["done: ret;", "}"]
    return KernelSpec(name, op, shapes, out, attrs, (-(-count // threads), 1, 1), threads, "\n".join(lines) + "\n")
