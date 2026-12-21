"""Inclusive mask counts and bounds-checked conversion to ordered indices."""
from __future__ import annotations

import hashlib

from .kernels import KernelSpec, canonical, shape_of

MASK_LENGTH_MISMATCH = 3
BRANCH_CONDITION_MISMATCH = 5


def emit_boolean_guard(inputs, output, attrs):
    expected = (attrs or {}).get("expected")
    if (len(inputs) != 1 or shape_of(inputs[0], dtypes=("bool",)) != ()
            or shape_of(output, dtypes=("bool",)) != () or type(expected) is not bool
            or set(attrs) != {"expected"}):
        raise ValueError("Boolean branch guard requires one scalar Boolean and one fixed condition")
    name = "oa_model_" + hashlib.sha256(canonical(["boolean_guard", expected])).hexdigest()[:20]
    ptx = f"""
.visible .entry {name}(.param .u64 a0,.param .u64 output,.param .u64 status) {{
.reg .u32 %r<4>; .reg .u64 %d<4>; .reg .pred %p;
mov.u32 %r0,%tid.x; setp.ne.u32 %p,%r0,0; @%p bra done;
ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];
ld.global.u8 %r1,[%d0]; st.global.u8 [%d1],%r1;
setp.eq.u32 %p,%r1,{int(expected)}; @%p bra done;
ld.param.u64 %d2,[status]; mov.u32 %r2,{BRANCH_CONDITION_MISMATCH};
atom.global.cas.b32 %r3,[%d2],0,%r2;
done: ret;
}}
"""
    return KernelSpec(name, "boolean_guard", ((),), (), {"expected": expected}, (1, 1, 1), 32, ptx)


def emit_mask_kernel(op, inputs, output, attrs):
    if len(inputs) != 1:
        raise ValueError(f"{op} requires one int64 count vector")
    source = shape_of(inputs[0], dtypes=("i64",))
    out = shape_of(output, dtypes=("i64",))
    if len(source) != 1 or len(out) != 1 or out[0] > source[0]:
        raise ValueError(f"{op} requires a bounded one-dimensional output")
    length, count = source[0], out[0]
    attrs = dict(attrs or {})
    compact = op == "masked_indices"
    if compact:
        if attrs:
            raise ValueError("masked_indices uses the exact output count from its tensor shape")
    else:
        stride = attrs.get("stride")
        if (out != source or set(attrs) != {"stride"} or type(stride) is not int
                or not 1 <= stride < length or stride & (stride - 1)):
            raise ValueError("mask prefix steps need a positive power-of-two stride below the input length")
    name = "oa_model_" + hashlib.sha256(canonical([op, source, out, attrs])).hexdigest()[:20]
    params = ".param .u64 a0,.param .u64 output" + (",.param .u64 status" if compact else "")
    lines = [
        f".visible .entry {name}({params}) {{",
        ".reg .b32 %r<12>; .reg .b64 %d<12>; .reg .pred %p<6>;",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
        f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[output];",
    ]
    if compact:
        # Look up the first prefix strictly larger than the output index.
        # Each destination is written even if the specialization failed.
        lines += [
            f"ld.global.u64 %d4,[%d0+{8 * (length - 1)}]; setp.ne.u64 %p1,%d4,{count}; @%p1 bra wrong_size;",
            f"mov.u32 %r3,0; mov.u32 %r4,{length}; cvt.u64.u32 %d5,%r2;",
            "search: add.u32 %r5,%r3,%r4; shr.u32 %r5,%r5,1;",
            "mul.wide.u32 %d6,%r5,8; add.u64 %d6,%d0,%d6; ld.global.u64 %d7,[%d6];",
            "setp.le.u64 %p2,%d7,%d5; add.u32 %r6,%r5,1; selp.u32 %r3,%r6,%r3,%p2;",
            "selp.u32 %r4,%r4,%r5,%p2; setp.lt.u32 %p3,%r3,%r4; @%p3 bra search;",
            "cvt.u64.u32 %d9,%r3; bra write;",
            "wrong_size: setp.eq.u32 %p4,%r2,0; @%p4 ld.param.u64 %d10,[status];",
            f"mov.u32 %r10,{MASK_LENGTH_MISMATCH}; @%p4 atom.global.cas.b32 %r11,[%d10],0,%r10; mov.u64 %d9,0;",
        ]
    else:
        lines += [
            "mul.wide.u32 %d3,%r2,8; add.u64 %d4,%d0,%d3; ld.global.u64 %d9,[%d4];",
            f"setp.ge.u32 %p1,%r2,{stride}; sub.u64 %d5,%d4,{8 * stride};",
            "@%p1 ld.global.u64 %d6,[%d5]; @%p1 add.u64 %d9,%d9,%d6;",
        ]
    lines += ["write: mul.wide.u32 %d2,%r2,8; add.u64 %d2,%d1,%d2; st.global.u64 [%d2],%d9;",
              "done: ret;", "}"]
    return KernelSpec(name, op, (source,), out, attrs, ((count + 127) // 128, 1, 1), 128,
                      "\n".join(lines) + "\n")
