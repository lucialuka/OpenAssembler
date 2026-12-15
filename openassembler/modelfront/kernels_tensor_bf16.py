"""BF16-rounded linear and batched matrix products in FP32 model plans."""

from dataclasses import asdict
import hashlib
import math

from openassembler.gemm_dispatch import select_plan
from openassembler.kernels.gemm import GemmPlan, generate

from .kernels import MAX_ELEMENTS, canonical, emit_kernel, shape_of
from .kernels_tensor import TensorRecipe, TensorStage
from .kernels_tensor_batched import batched_stage
from .kernels_tensor_dual import crop
from .precision import BF16_MATH


# Each native product uses RCR storage (left @ right.T). The two entries
# identify the source tensor and whether its last two axes need transposing.
OPERANDS = {
    "linear": ((0, False), (1, False)),
    "linear_dx": ((0, False), (1, True)),
    "linear_dw": ((0, True), (1, True)),
    "bmm": ((0, False), (1, True)),
    "bmm_dx": ((0, False), (1, False)),
    "bmm_dw": ((1, True), (0, True)),
}


def _rne_bits(source, dest):
    # Add half an ulp minus one, then the retained low bit for ties-to-even.
    # Canonicalize NaNs before discarding the FP32 payload bits.
    return [f"shr.u32 %r15,{source},16; and.b32 %r15,%r15,1;",
            f"add.u32 {dest},{source},32767; add.u32 {dest},{dest},%r15;",
            f"and.b32 %r16,{source},0x7fffffff; setp.gt.u32 %p3,%r16,0x7f800000;",
            f"and.b32 %r17,{source},0x80000000; or.b32 %r17,%r17,0x7fc00000;",
            f"selp.b32 {dest},%r17,{dest},%p3; and.b32 {dest},{dest},0xffff0000;"]


def _conversion_stage(signature, op, inp, out, count, body):
    name = "oa_bf16_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    lines = [".version 8.7\n.target sm_80\n.address_size 64",
             f".visible .entry {name}(.param .u64 input,.param .u64 output) {{",
             ".reg .b32 %r<24>; .reg .b64 %d<12>; .reg .pred %p<5>;",
             "ld.param.u64 %d0,[input]; ld.param.u64 %d1,[output];",
             "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x; mad.lo.u32 %r2,%r1,128,%r0;",
             f"setp.ge.u32 %p0,%r2,{count}; @%p0 bra done;", *body,
             "done: ret;", "}"]
    return TensorStage(name, op, (inp,), out, "\n".join(lines) + "\n",
                       {"grid": [-(-count // 128), 1, 1], "threads": 128, "smem": 0}, signature)


def pack(shape, padded, transpose, inp, out):
    rows, cols = shape
    nr, nc = (cols, rows) if transpose else shape
    pr, pc = padded
    if pr < nr or pc < nc or pc % 2:
        raise ValueError("BF16 packing needs an even padded width and enough room for the operand")
    pairs = pc // 2
    signature = {"op": "pack_bf16_rne", "shape": list(shape), "padded": list(padded),
                 "transpose": transpose, "input_dtype": "f32", "output_dtype": "bf16"}
    lines = [f"div.u32 %r3,%r2,{pairs}; rem.u32 %r4,%r2,{pairs}; shl.b32 %r4,%r4,1;"]
    for lane in range(2):
        row, col = ("%r5", "%r3") if transpose else ("%r3", "%r5")
        lines += [f"add.u32 %r5,%r4,{lane}; mad.lo.u32 %r6,{row},{cols},{col};",
                  f"setp.lt.u32 %p1,%r3,{nr}; setp.lt.u32 %p2,%r5,{nc}; and.pred %p1,%p1,%p2;",
                  "mul.wide.u32 %d2,%r6,4; add.u64 %d3,%d0,%d2;",
                  "mov.u32 %r7,0; @%p1 ld.global.b32 %r7,[%d3];", *_rne_bits("%r7", f"%r{20+lane}")]
    lines += ["shr.u32 %r20,%r20,16; or.b32 %r22,%r20,%r21;",
              "mul.wide.u32 %d4,%r2,4; add.u64 %d5,%d1,%d4; st.global.b32 [%d5],%r22;"]
    return _conversion_stage(signature, "pack_bf16_rne", inp, out, pr * pairs, lines)


def _rounded(shape, inp, out):
    signature = {"op": "round_bf16_f32", "shape": list(shape), "math_mode": BF16_MATH}
    lines = ["mul.wide.u32 %d2,%r2,4; add.u64 %d3,%d0,%d2; ld.global.b32 %r7,[%d3];",
             *_rne_bits("%r7", "%r20"), "add.u64 %d4,%d1,%d2; st.global.b32 [%d4],%r20;"]
    return _conversion_stage(signature, "round_bf16_f32", inp, out, math.prod(shape), lines)


def _scalar_recipe(name, signature, op, inputs, output, shapes):
    # Rounding before scalar FMA preserves the same precision contract for
    # small matrices, where padding to a whole Tensor Core tile costs more.
    rounded = [name + suffix for suffix in ("_a", "_b")]
    work = {dest: {"shape": list(shape), "dtype": "f32", "alignment": 16}
            for dest, shape in zip(rounded, shapes[:2])}
    stages = [_rounded(shape, f"a{i}", dest) for i, (shape, dest) in enumerate(zip(shapes[:2], rounded))]
    kernel = emit_kernel(op, inputs, output)
    operands = (*rounded, "a2") if len(inputs) == 3 else tuple(rounded)
    stages.append(TensorStage(kernel.name, op, operands, "output",
                              ".version 8.7\n.target sm_80\n.address_size 64\n" + kernel.ptx,
                              kernel.launch, kernel.signature))
    return TensorRecipe(name, op, {**signature, "implementation": "rounded_scalar"}, work, tuple(stages))


def emit_bf16_recipe(op, inputs, output):
    batched = op in ("bmm", "bmm_dx", "bmm_dw")
    rank = 3 if batched else 2
    arity = (2, 3) if op == "linear" else (2,)
    if op not in OPERANDS or len(inputs) not in arity:
        raise ValueError("BF16 matrix recipes require a linear or batched matrix product")
    shapes = [shape_of(s) for s in inputs]
    out = shape_of(output)
    if any(len(shape) != rank for shape in (*shapes[:2], out)):
        raise ValueError(f"BF16 matrix products require rank-{rank} matrices")
    if batched and (shapes[0][0] != out[0] or shapes[1][0] != out[0] or out[0] > 65535):
        raise ValueError("BF16 batched products require a matching batch count within CUDA grid-z limits")
    pairs = OPERANDS[op]
    (m, k), (n, kr) = (shapes[index][-2:][::-1] if trans else shapes[index][-2:] for index, trans in pairs)
    if k != kr or out[-2:] != (m, n) or (len(inputs) == 3 and shapes[2] != (n,)):
        raise ValueError("BF16 matrix product, bias and output shapes disagree")
    batch = out[0] if batched else 1
    signature = {"op": op, "inputs": [list(s) for s in shapes], "output": list(out), "math_mode": BF16_MATH}
    name = "oa_bf16_product_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    pm, pn, pk = (math.ceil(m / 64) * 64, math.ceil(n / 64) * 64, math.ceil(k / 128) * 128)
    if (m * n * k <= 64**3 or max(pm * pk, pn * pk, pm * pn) * batch > MAX_ELEMENTS):
        return _scalar_recipe(name, signature, op, inputs, output, shapes)

    plan, decision = select_plan(GemmPlan(pm, pn, pk, "bf16", tile="64x64"))
    signature.update(plan=asdict(plan), policy=decision["policy"])
    # Keep GEMM entry and packed bindings keyed to the chosen CUDA geometry.
    name = "oa_bf16_product_" + hashlib.sha256(canonical(signature)).hexdigest()[:20]
    work, stages, packed = {}, [], []
    prefix = [batch] if batched else []
    for i, ((index, trans), dims) in enumerate(zip(pairs, ((pm, pk), (pn, pk)))):
        dest = name + f"_packed{i}"
        matrix = shapes[index][-2:]
        stage = pack(matrix, dims, trans, f"a{index}", dest)
        if batched:
            stage = batched_stage(stage, batch, [math.prod(matrix) * 4, math.prod(dims) * 2])
        work[dest] = {"shape": [*prefix, *dims], "dtype": "bf16", "alignment": 16}
        stages.append(stage)
        packed.append(dest)
    padded = (m, n) != (pm, pn)
    destination = name + "_padded" if padded else "output"
    if padded:
        work[destination] = {"shape": [*prefix, pm, pn], "dtype": "f32", "alignment": 16}
    entry = name + "_gemm"
    gemm = TensorStage(entry, op, tuple(packed), destination,
                       generate(plan).replace(".entry gemm(", f".entry {entry}("), plan.launch,
                       {"op": op, "math_mode": BF16_MATH, "plan": asdict(plan)}, plan)
    stages.append(batched_stage(gemm, batch, [pm * pk * 2, pn * pk * 2, pm * pn * 4]) if batched else gemm)
    if padded or len(inputs) == 3:
        epilogue = crop((m, n), (pm, pn), len(inputs) == 3, destination)
        stages.append(batched_stage(epilogue, batch, [pm * pn * 4, m * n * 4]) if batched else epilogue)
    return TensorRecipe(name, op, signature, work, tuple(stages))
