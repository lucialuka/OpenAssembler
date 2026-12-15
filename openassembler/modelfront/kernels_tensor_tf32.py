"""Native high-plus-residual TF32 products for FP32 model projections.

The packed operands keep both TF32 parts in FP32-sized words. Three tensor
products accumulate the leading term and the correction separately.
"""
from __future__ import annotations

import hashlib

from .kernels import KernelSpec, MAX_ELEMENTS, canonical, shape_of
from .kernels_tensor import TensorRecipe, TensorStage
from .kernels_tensor_dual import crop
from .precision import TF32X3_MATH


def _rn_tf32(src, dst):
    """Round a finite FP32 bit pattern, retaining the largest finite TF32 value."""
    return [
        f"and.b32 %r15,{src},0x7fffffff; and.b32 %r16,{src},0x80000000;",
        "shr.u32 %r17,%r15,13; and.b32 %r17,%r17,1;",
        f"add.u32 {dst},%r15,4095; add.u32 {dst},{dst},%r17; and.b32 {dst},{dst},0xffffe000;",
        f"min.u32 {dst},{dst},0x7f7fe000; or.b32 {dst},{dst},%r16;",
    ]


def pack_tf32_parts(rows, cols, padded_rows, padded_cols):
    if not 0 < rows <= padded_rows or not 0 < cols <= padded_cols:
        raise ValueError("TF32 packing requires positive dimensions and enough padding for the input")
    name = f"oa_tf32_pair_{rows}_{cols}_{padded_rows}_{padded_cols}"
    count = padded_rows * padded_cols
    body = [
        f".visible .entry {name}(.param .u64 input,.param .u64 output) {{",
        ".reg .b32 %r<26>; .reg .b64 %d<8>; .reg .pred %p<4>; .reg .f32 %f<8>;",
        "ld.param.u64 %d0,[input]; ld.param.u64 %d1,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
        f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;",
        f"div.u32 %r3,%r2,{padded_cols}; rem.u32 %r4,%r2,{padded_cols};",
        f"setp.lt.u32 %p1,%r3,{rows}; setp.lt.u32 %p2,%r4,{cols}; and.pred %p1,%p1,%p2;",
        f"mad.lo.u32 %r5,%r3,{cols},%r4; mul.wide.u32 %d2,%r5,4; add.u64 %d3,%d0,%d2;",
        "mov.u32 %r6,0; @%p1 ld.global.u32 %r6,[%d3];",
        *_rn_tf32("%r6", "%r20"),
        "mov.b32 %f0,%r6; mov.b32 %f1,%r20; sub.rn.f32 %f2,%f0,%f1; mov.b32 %r7,%f2;",
        *_rn_tf32("%r7", "%r21"),
        "mul.wide.u32 %d2,%r2,4; add.u64 %d4,%d1,%d2;",
        f"add.u64 %d5,%d4,{count*4}; st.global.u32 [%d4],%r20; st.global.u32 [%d5],%r21;",
        "done: ret;", "}",
    ]
    return KernelSpec(name, "pack_tf32_pair", ((rows, cols),), (2, padded_rows, padded_cols), {},
                      ((count + 127) // 128, 1, 1), 128, "\n".join(body) + "\n")


def tf32x3_product(m, n, k):
    """Multiply packed high and residual parts with a separate correction sum."""
    bm = bn = 64
    bk = 16
    wm = wn = 32
    if any(type(value) is not int or value <= 0 for value in (m, n, k)) or m % bm or n % bn or k % (2 * bk):
        raise ValueError("TF32x3 product requires complete 64×64 output and 32-value reduction tiles")
    pitch=bk+4
    plane_a=bm*pitch*4
    plane_b=bn*pitch*4
    stage=2*(plane_a+plane_b)
    accumulators = wm * wn // 32
    name = f"oa_tf32x3_{m}_{n}_{k}"
    lines = [
        f".visible .entry {name}(.param .u64 A,.param .u64 B,.param .u64 output) {{",
        ".reg .b32 %r<1800>; .reg .b64 %d<140>; .reg .pred %p; .reg .f32 %h<64>, %l<64>, %f<4>;",
        f".shared .align 16 .b8 workspace[{2 * stage}];",
        "ld.param.u64 %d0,[A]; ld.param.u64 %d1,[B]; ld.param.u64 %d2,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ctaid.y;",
        "and.b32 %r3,%r0,31; shr.u32 %r4,%r0,5;",
        f"shr.u32 %r5,%r4,1; mul.lo.u32 %r5,%r5,{wm};",
        f"and.b32 %r6,%r4,1; mul.lo.u32 %r6,%r6,{wn};",
        f"mul.lo.u32 %r1,%r1,{bm}; mul.lo.u32 %r2,%r2,{bn}; mov.u32 %r7,workspace;",
        "mov.u32 %r8,%r7;",
        f"add.u32 %r9,%r7,{stage}; mov.u32 %r10,0;",
    ]
    for i in range(accumulators):
        lines.append(f"mov.f32 %h{i},0f00000000;")
        lines.append(f"mov.f32 %l{i},0f00000000;")
    copies = []
    for dim, cta, param, plane, base in ((bm, 1, 0, plane_a, 0), (bn, 2, 1, plane_b, plane_a * 2)):
        for chunk in range(dim * bk // 512):
            i = len(copies)
            lines += [
                f"add.u32 %r20,%r0,{chunk*128}; div.u32 %r21,%r20,{bk//4}; rem.u32 %r22,%r20,{bk//4};",
                f"mul.lo.u32 %r22,%r22,4; add.u32 %r23,%r21,%r{cta}; mad.lo.u32 %r24,%r23,{k},%r22;",
                f"mul.wide.u32 %d3,%r24,4; add.u64 %d{10+2*i},%d{param},%d3;",
                f"add.u64 %d{11+2*i},%d{10+2*i},{(m if param==0 else n)*k*4};",
                f"mad.lo.u32 %r24,%r21,{pitch},%r22; mad.lo.u32 %r{100+i},%r24,4,{base};",
            ]
            copies.append((i, plane))
    for kk in range(0, bk, 8):
        step = kk // 8
        lines += [
            "and.b32 %r20,%r3,15; add.u32 %r20,%r20,%r5;",
            "shr.u32 %r21,%r3,4; mul.lo.u32 %r21,%r21,4;",
            f"add.u32 %r22,%r21,{kk}; mad.lo.u32 %r20,%r20,{pitch},%r22;",
            f"mul.lo.u32 %r{300+step},%r20,4;",
            "and.b32 %r20,%r3,7; add.u32 %r20,%r20,%r6;",
            "shr.u32 %r21,%r3,4; mad.lo.u32 %r20,%r21,8,%r20;",
            "shr.u32 %r21,%r3,3; and.b32 %r21,%r21,1; mul.lo.u32 %r21,%r21,4;",
            f"add.u32 %r22,%r21,{kk}; mad.lo.u32 %r20,%r20,{pitch},%r22;",
            f"mad.lo.u32 %r{310+step},%r20,4,{2*plane_a};",
        ]

    def stage_copy(dst):
        body = []
        for i, plane in copies:
            body += [
                f"add.u32 %r40,%r{100+i},{dst}; cp.async.cg.shared.global [%r40],[%d{10+2*i}],16;",
                f"cp.async.cg.shared.global [%r40+{plane}],[%d{11+2*i}],16;",
            ]
        body += ["cp.async.commit_group;"]
        return body

    def advance():
        return [f"add.u64 %d{j},%d{j},{bk * 4};" for j in range(10, 10 + len(copies) * 2)]

    def fragment(reg, size):
        return "{" + ",".join(f"%r{reg+i}" for i in range(size)) + "}"

    def acc(prefix, index):
        return "{" + ",".join(f"%{prefix}{index+i}" for i in range(4)) + "}"

    def calculate(src):
        body = []
        for step in range(bk // 8):
            body += [f"add.u32 %r41,%r{300+step},{src}; add.u32 %r42,%r{310+step},{src};"]
            for i in range(wm // 16):
                row = i * 16 * pitch * 4
                body += [
                    f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {fragment(400+8*i,4)},[%r41+{row}];",
                    f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {fragment(404+8*i,4)},[%r41+{row+plane_a}];",
                ]
            for j in range(0, wn // 8, 2):
                row = j * 8 * pitch * 4
                body += [
                    f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {fragment(500+4*j,4)},[%r42+{row}];",
                    f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {fragment(504+4*j,4)},[%r42+{row+plane_b}];",
                ]
            for j in range(wn // 8):
                pair, sub = divmod(j, 2)
                hi = fragment(500 + 8 * pair + 2 * sub, 2)
                lo = fragment(504 + 8 * pair + 2 * sub, 2)
                for i in range(wm // 16):
                    cc = (i * (wn // 8) + j) * 4
                    a_hi, a_lo = fragment(400 + 8 * i, 4), fragment(404 + 8 * i, 4)
                    head = acc("h", cc)
                    low = acc("l", cc)
                    op = "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"
                    body.extend((f"{op} {low},{a_lo},{hi},{low};", f"{op} {low},{a_hi},{lo},{low};",
                                 f"{op} {head},{a_hi},{hi},{head};"))
        return body

    lines.extend(stage_copy("%r8"))
    lines += ["cp.async.wait_group 0; bar.sync 0;", *advance()]
    # Copy the next stage while computing the current one. Both stages
    # complete before the same shared storage is reused across warps.
    lines += ["loop:", *stage_copy("%r9"), *calculate("%r8"), "cp.async.wait_group 0; bar.sync 0;", *advance(),
              "mov.u32 %r47,%r8; mov.u32 %r8,%r9; mov.u32 %r9,%r47;",
              f"add.u32 %r10,%r10,{bk}; setp.lt.u32 %p,%r10,{k-bk}; @%p bra loop;"]
    lines.extend(calculate("%r8"))
    lines += [
        "shr.u32 %r20,%r3,2; and.b32 %r21,%r3,3; mul.lo.u32 %r21,%r21,2;",
        "add.u32 %r20,%r20,%r5; add.u32 %r20,%r20,%r1;",
        "add.u32 %r21,%r21,%r6; add.u32 %r21,%r21,%r2;",
        f"mad.lo.u32 %r22,%r20,{n},%r21; mul.wide.u32 %d3,%r22,4; add.u64 %d4,%d2,%d3;",
    ]
    for i in range(wm // 16):
        for j in range(wn // 8):
            for half in range(2):
                offset = ((i * 16 + half * 8) * n + j * 8) * 4
                slot = (i * (wn // 8) + j) * 4 + 2 * half
                lines += [f"add.rn.f32 %f0,%h{slot},%l{slot}; add.rn.f32 %f1,%h{slot+1},%l{slot+1};"]
                lines.append(f"st.global.v2.f32 [%d4+{offset}],{{%f0,%f1}};")
    lines += ["ret;", "}"]
    return KernelSpec(name, "tf32x3", ((2, m, k), (2, n, k)), (m, n), {},
                      (m // bm, n // bn, 1), 128, "\n".join(lines) + "\n")


def emit_tf32x3_projection(op, inputs, output):
    """Return the measured forward-linear recipe, or keep the ordinary operation."""
    if op != "linear":
        return None
    shapes = tuple(shape_of(spec) for spec in inputs)
    out = shape_of(output)
    if len(shapes) not in (2, 3) or any(len(shape) != 2 for shape in (*shapes[:2], out)):
        raise ValueError("TF32x3 projection requires two matrices and optional bias")
    (m, k), (n, depth) = shapes[:2]
    bias = len(shapes) == 3
    if k != depth or out != (m, n) or (bias and shapes[2] != (n,)):
        raise ValueError("TF32x3 projection operands and output shapes disagree")
    if m < 512 or n < 512 or m * n < 524288 or not 512 <= k <= 1536:
        return None
    pm, pn, pk = ((size + tile - 1) // tile * tile for size, tile in ((m, 64), (n, 64), (k, 32)))
    # At aligned expansion shapes, the FP32 kernel fuses the bias directly
    # into the store. A separate pass over the expanded result costs too much.
    if bias and n > k and (m, n, k) == (pm, pn, pk):
        return None
    if max(2 * pm * pk, 2 * pn * pk, pm * pn) > MAX_ELEMENTS:
        return None
    sig = {"op": op, "inputs": [list(shape) for shape in shapes], "output": list(out),
           "math_mode": TF32X3_MATH, "tile": [64, 64, 16]}
    name = "oa_tf32_projection_" + hashlib.sha256(canonical(sig)).hexdigest()[:20]
    prefix = ".version 8.7\n.target sm_80\n.address_size 64\n"
    work, stages = {}, []
    operands = (name + "_a", name + "_b")
    for i, (rows, padded, destination) in enumerate(zip((m, n), (pm, pn), operands)):
        pack = pack_tf32_parts(rows, k, padded, pk)
        work[destination] = {"shape": list(pack.output), "dtype": "f32", "alignment": 16}
        stages.append(TensorStage(pack.name, pack.op, (f"a{i}",), destination, prefix + pack.ptx, pack.launch,
                                  pack.signature))
    epilogue = bias or (m, n) != (pm, pn)
    kernel = tf32x3_product(pm, pn, pk)
    destination = name + "_result" if epilogue else "output"
    stages.append(TensorStage(kernel.name, op, operands, destination, prefix + kernel.ptx, kernel.launch, kernel.signature))
    if epilogue:
        work[destination] = {"shape": [pm, pn], "dtype": "f32", "alignment": 16}
        stages.append(crop((m, n), (pm, pn), bias, destination))
    return TensorRecipe(name, op, sig, work, tuple(stages))
