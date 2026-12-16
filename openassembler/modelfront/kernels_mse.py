"""Tiled means of FP32 squared differences for native model training."""
import hashlib
import math

from .kernels import KernelSpec, MAX_ELEMENTS, canonical, shape_of
from .kernels_general import _warp_tree, block_sum

MSE_TILE = 1024


def use_parallel_mse(spec):
    return spec.get("dtype", "f32") == "f32" and math.prod(spec["shape"]) >= 16384


def mse_partial_spec(count):
    return {"shape": [(count + MSE_TILE - 1) // MSE_TILE]}


def parallel_mse_output(plan, specs):
    if plan.get("loss", "mse") != "mse" or "training" in plan:
        return None
    outputs = plan.get("outputs", [])
    name = plan.get("loss_output") or (outputs[0] if len(outputs) == 1 else None)
    return name if name in outputs and name in specs and use_parallel_mse(specs[name]) else None


def emit_mse_reduction(op, inputs, output, attrs):
    shapes = tuple(shape_of(s) for s in inputs)
    out = shape_of(output)
    attrs = dict(attrs or {})
    if op == "mse_partials":
        if (len(shapes) != 2 or shapes[0] != shapes[1] or attrs
                or out != tuple(mse_partial_spec(math.prod(shapes[0]))["shape"])):
            raise ValueError("MSE partials require matching predictions and targets and one output per tile")
        return _mse_partials(shapes, out)
    count = attrs.get("count")
    if (set(attrs) != {"count"} or type(count) is not int or not 1 <= count <= MAX_ELEMENTS
            or shapes != (tuple(mse_partial_spec(count)["shape"]),) or math.prod(out) != 1):
        raise ValueError("MSE finalization requires the tile sums, original element count and one output")
    base = KernelSpec("", op, shapes, out, attrs, (1, 1, 1), 32, "")
    return block_sum(base, shapes[0][0], scale=1 / count)


def _mse_partials(shapes, out):
    """Sum consecutive tiles with identical arithmetic for aligned and shifted pointers."""
    count = math.prod(shapes[0])
    tile, threads = MSE_TILE, 128
    warps = threads // 32
    name = "oa_mse_partials_" + hashlib.sha256(canonical([shapes, out, tile, threads])).hexdigest()[:16]
    lines = [
        f".visible .entry {name}(.param .u64 a0,.param .u64 a1,.param .u64 output) {{",
        ".reg .b32 %r<8>; .reg .b64 %d<8>; .reg .pred %p<3>; .reg .f32 %f<12>;",
        f".shared .align 4 .b8 partials[{warps * 4}];",
        "ld.param.u64 %d0,[a0]; ld.param.u64 %d1,[a1]; ld.param.u64 %d2,[output];",
        "mov.u32 %r0,%tid.x; mov.u32 %r1,%ctaid.x;",
        f"mul.lo.u32 %r2,%r1,{tile}; mad.lo.u32 %r3,%r0,4,%r2;",
        "mul.wide.u32 %d3,%r3,4; add.u64 %d4,%d0,%d3; add.u64 %d5,%d1,%d3;",
        "mov.f32 %f0,0f00000000; mov.f32 %f1,0f00000000; mov.f32 %f2,0f00000000; mov.f32 %f3,0f00000000;",
        "or.b64 %d6,%d0,%d1; and.b64 %d6,%d6,15; setp.ne.u64 %p0,%d6,0; @%p0 bra scalar;",
    ]
    if count % tile:
        lines.append(f"setp.ge.u32 %p0,%r1,{count // tile}; @%p0 bra scalar;")
    for start in range(0, tile, threads * 4):
        offset = start * 4
        lines += [
            f"ld.global.v4.f32 {{%f4,%f5,%f6,%f7}},[%d4+{offset}];",
            f"ld.global.v4.f32 {{%f8,%f9,%f10,%f11}},[%d5+{offset}];",
        ]
        for lane in range(4):
            lines += _add_squared_difference(lane)
    lines += ["bra reduce;", "scalar:"]
    for start in range(0, tile, threads * 4):
        for lane in range(4):
            offset = start + lane
            lines += [
                f"add.u32 %r4,%r3,{offset}; setp.lt.u32 %p1,%r4,{count};",
                f"@%p1 ld.global.f32 %f{lane + 4},[%d4+{offset * 4}];",
                f"@%p1 ld.global.f32 %f{lane + 8},[%d5+{offset * 4}];",
                *_add_squared_difference(lane, "@%p1 "),
            ]
    lines += ["reduce: add.rn.f32 %f0,%f0,%f1; add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f0,%f0,%f2;"]
    _warp_tree(lines, "%f0", "%f1")
    lines += [
        "and.b32 %r4,%r0,31; shr.u32 %r5,%r0,5; mov.u32 %r6,partials; mad.lo.u32 %r7,%r5,4,%r6;",
        "setp.eq.u32 %p1,%r4,0; @%p1 st.shared.f32 [%r7],%f0; bar.sync 0;",
        "setp.ne.u32 %p2,%r5,0; @%p2 bra done;",
        f"setp.lt.u32 %p1,%r4,{warps}; mad.lo.u32 %r7,%r4,4,%r6; mov.f32 %f0,0f00000000;",
        "@%p1 ld.shared.f32 %f0,[%r7];",
    ]
    _warp_tree(lines, "%f0", "%f1")
    lines += [
        "setp.eq.u32 %p1,%r0,0; mul.wide.u32 %d3,%r1,4; add.u64 %d3,%d2,%d3;",
        "@%p1 st.global.f32 [%d3],%f0; done: ret;", "}",
    ]
    return KernelSpec(name, "mse_partials", shapes, out, {}, (out[0], 1, 1), threads, "\n".join(lines) + "\n")


def _add_squared_difference(lane, guard=""):
    value, target = f"%f{lane + 4}", f"%f{lane + 8}"
    return [f"{guard}sub.rn.f32 {value},{value},{target}; {guard}mul.rn.f32 {value},{value},{value};",
            f"{guard}add.rn.f32 %f{lane},%f{lane},{value};"]
