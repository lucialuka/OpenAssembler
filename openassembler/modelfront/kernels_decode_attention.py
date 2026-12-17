"""Split-key FP32 attention for short queries on SM80."""
from __future__ import annotations

import hashlib
import math

from .kernels import KernelSpec, _float, canonical, shape_of


DECODE_OPS = frozenset({"decode_attention", "decode_attention_partials", "decode_attention_merge"})
TILE_KEYS = 64
MAX_VALUE_WIDTH = 128
MAX_TILES = 512
_NEG_INF = "0fFF800000"
_LOG2E = _float(math.log2(math.e))


def decode_tile_count(query_length, keys, causal):
    keys_used = min(query_length, keys) if causal else keys
    return (keys_used + TILE_KEYS - 1) // TILE_KEYS


def decode_geometry(query, key, value, repeat, causal):
    if (len(query) not in (3, 4) or len(key) not in (3, 4) or len(value) not in (3, 4)
            or type(repeat) is not int or repeat < 1 or type(causal) is not bool):
        return None
    heads, rows, depth = math.prod(query[:-2]), query[-2], query[-1]
    keys, values = key[-2], value[-1]
    tiles = decode_tile_count(rows, keys, causal)
    if (not 1 <= rows <= 4 or not 8 <= depth <= 128 or depth % 8 or not 1 <= values <= MAX_VALUE_WIDTH
            or not 1 <= tiles <= MAX_TILES or key[-1] != depth or value[-2] != keys
            or heads != math.prod(key[:-2]) * repeat or key[:-2] != value[:-2]):
        return None
    return heads, rows, depth, keys, values, tiles


def _mask_strides(shape, target):
    if len(shape) > len(target):
        raise ValueError("decode attention mask exceeds query rank")
    padded = (1,) * (len(target) - len(shape)) + shape
    if any(size not in (1, expected) for size, expected in zip(padded, target)):
        raise ValueError("decode attention mask is not broadcastable to scores")
    return tuple(math.prod(padded[i + 1:]) if size != 1 else 0 for i, size in enumerate(padded))


def emit_decode_attention(op, inputs, output, attrs=None):
    attrs = dict(attrs or {})
    out = shape_of(output)
    if op == "decode_attention_merge":
        if len(inputs) != 1 or len(out) != 3 or attrs:
            raise ValueError("decode attention merge requires one tensor of tile statistics")
        partials = shape_of(inputs[0])
        if (len(partials) != 3 or partials[0] != out[0] * out[1] or partials[-1] != out[-1] + 2
                or not 2 <= partials[1] <= MAX_TILES or out[1] > 4 or out[-1] > MAX_VALUE_WIDTH):
            raise ValueError("decode attention statistics disagree with output shape")
        name = _name(op, [partials], out, attrs, None)
        threads = 256 if partials[1] >= 16 and out[-1] >= 64 else 128
        lines = _emit_merge(name, partials[1], out[-1], threads)
        return KernelSpec(name, op, (partials,), out, attrs, (partials[0], 1, 1), threads, lines)

    if len(inputs) not in (3, 4) or set(attrs) != {"repeat", "causal", "scale"}:
        raise ValueError("decode attention requires Q, K, V and a static attention policy")
    shapes = tuple(shape_of(spec) for spec in inputs[:3])
    geometry = decode_geometry(*shapes, attrs["repeat"], attrs["causal"])
    if geometry is None:
        raise ValueError("unsupported FP32 decode attention geometry")
    heads, rows, _, keys, values, tiles = geometry
    partial = op == "decode_attention_partials"
    expected = (heads * rows, tiles, values + 2) if partial else (heads, rows, values)
    if out != expected or partial != (tiles > 1):
        raise ValueError("decode attention output shape disagrees with tile geometry")
    mask_dtype, strides = None, None
    if len(inputs) == 4:
        if attrs["causal"]:
            raise ValueError("decode attention cannot combine an explicit mask and causal mode")
        mask_dtype = inputs[3].get("dtype", "f32")
        mask = shape_of(inputs[3], dtypes=("f32", "bool"))
        strides = _mask_strides(mask, (*shapes[0][:-1], keys))
        shapes += (mask,)
    name = _name(op, shapes, out, attrs, mask_dtype)
    if rows == 1 and (attrs["causal"] or keys == 1 and not mask_dtype):
        threads = 128
        grid = ((heads * values + threads - 1) // threads, 1, 1)
        ptx = _copy_single_key(name, heads, keys, values, attrs["repeat"], threads)
    else:
        _, _, depth, _, _, _ = geometry
        effective = min(rows, keys) if attrs["causal"] else keys
        tile_keys = TILE_KEYS if partial else max(16, 1 << (effective - 1).bit_length())
        threads = min(8 * tile_keys, 512 if values >= 96 else 256 if max(depth, values) >= 64 else 128)
        ptx = _emit_attention(name, shapes[0], geometry, attrs, partial, mask_dtype, strides, tile_keys, threads)
        grid = (heads * rows, tiles, 1)
    return KernelSpec(name, op, shapes, out, attrs, grid, threads, ptx)


def _name(op, inputs, output, attrs, mask_dtype):
    return f"oa_{op}_" + hashlib.sha256(canonical([inputs, output, attrs, mask_dtype])).hexdigest()[:16]


def _entry(name, parameters, weights, threads):
    args = ",".join(f".param .u64 {param}" for param in parameters)
    return [f".visible .entry {name}({args}) {{",
            ".reg .u32 %r<32>; .reg .b64 %d<16>; .reg .pred %p<10>; .reg .f32 %f<48>;",
            f".shared .align 4 .b8 weights[{weights * 4}];",
            ".shared .align 4 .b8 stats[8];",
            f".shared .align 4 .b8 sums[{threads * 4}];",
            "mov.u32 %r0,%tid.x; mov.u32 %r10,weights; mov.u32 %r11,stats;"]


def _warp_reduce(lines, op, value, temp, offsets):
    for delta in offsets:
        lines.extend((f"shfl.sync.bfly.b32 {temp},{value},{delta},31,0xffffffff;", f"{op} {value},{value},{temp};"))


def _mask_address(lines, query, strides):
    prefix = query[:-2]
    lines.append("mov.u32 %r18,0;")
    if strides[-2]:
        lines.append(f"mul.lo.u32 %r18,%r3,{strides[-2]};")
    if strides[-3]:
        lines += [f"rem.u32 %r19,%r2,{prefix[-1]};", f"mad.lo.u32 %r18,%r19,{strides[-3]},%r18;"]
    if len(strides) == 4 and strides[0]:
        lines += [f"div.u32 %r19,%r2,{prefix[-1]};", f"mad.lo.u32 %r18,%r19,{strides[0]},%r18;"]


def _copy_single_key(name, heads, keys, values, repeat, threads):
    return "\n".join([
        f".visible .entry {name}(.param .u64 query,.param .u64 key,.param .u64 value,.param .u64 output) {{",
        ".reg .u32 %r<7>; .reg .b64 %d<5>; .reg .pred %p<1>;",
        "ld.param.u64 %d0,[value]; ld.param.u64 %d1,[output]; mov.u32 %r0,%ctaid.x; mov.u32 %r1,%tid.x;",
        f"mad.lo.u32 %r2,%r0,{threads},%r1; setp.ge.u32 %p0,%r2,{heads * values}; @%p0 bra done;",
        f"div.u32 %r3,%r2,{values * repeat}; rem.u32 %r4,%r2,{values};",
        f"mad.lo.u32 %r5,%r3,{keys * values},%r4; mul.wide.u32 %d2,%r5,4; add.u64 %d2,%d0,%d2;",
        "mul.wide.u32 %d3,%r2,4; add.u64 %d3,%d1,%d3; ld.global.u32 %r6,[%d2]; st.global.u32 [%d3],%r6;",
        "done: ret;", "}", "",
    ])


def _emit_attention(name, query, geometry, attrs, partial, mask_dtype, strides, tile_keys, threads):
    _, rows, depth, keys, values, tiles = geometry
    repeat = attrs["repeat"]
    params = ("query", "key", "value", "mask", "output") if mask_dtype else ("query", "key", "value", "output")
    lines = _entry(name, params, tile_keys, threads)
    lines += ["ld.param.u64 %d0,[query]; ld.param.u64 %d1,[key]; ld.param.u64 %d2,[value];",
              "ld.param.u64 %d3,[output]; mov.u32 %r1,%ctaid.x;",
              f"div.u32 %r2,%r1,{rows}; rem.u32 %r3,%r1,{rows};",
              f"div.u32 %r7,%r2,{repeat}; mov.u32 %r5,%ctaid.y; mul.lo.u32 %r5,%r5,{tile_keys};",
              f"sub.u32 %r6,{keys},%r5; min.u32 %r6,%r6,{tile_keys};"]
    if attrs["causal"]:
        lines += ["add.u32 %r18,%r3,1; min.u32 %r6,%r6,%r18;"]
    if mask_dtype:
        lines.append("ld.param.u64 %d4,[mask];")
        _mask_address(lines, query, strides)
    lines += [f"mad.lo.u32 %r7,%r7,{keys},%r5;", f"mul.lo.u32 %r21,%r7,{values};",
              "mul.wide.u32 %d8,%r21,4; add.u64 %d8,%d2,%d8;",
              "and.b32 %r8,%r0,7; shr.u32 %r9,%r0,3;",
              f"mad.lo.u32 %r21,%r1,{depth},%r8; mul.wide.u32 %d5,%r21,4; add.u64 %d5,%d0,%d5;"]
    for part in range(depth // 8):
        lines.append(f"ld.global.f32 %f{25 + part},[%d5+{part * 32}];")
    if partial:
        lines += ["mov.u32 %r12,%ctaid.y;", f"mad.lo.u32 %r12,%r1,{tiles},%r12; mul.lo.u32 %r12,%r12,{values+2};"]
    else:
        lines.append(f"mul.lo.u32 %r12,%r1,{values};")
    lines += ["mul.wide.u32 %d9,%r12,4; add.u64 %d9,%d3,%d9;",
              "setp.eq.u32 %p1,%r8,0;", "score_loop:",
              "setp.lt.u32 %p2,%r9,%r6;", "mov.f32 %f0,0f00000000;",
              "add.u32 %r12,%r7,%r9;", f"mad.lo.u32 %r12,%r12,{depth},%r8;",
              "mul.wide.u32 %d6,%r12,4; add.u64 %d6,%d1,%d6;"]
    for part in range(depth // 8):
        lines.append(f"@%p2 ld.global.f32 %f{5 + part},[%d6+{part * 32}];")
    for part in range(depth // 8):
        lines.append(f"@%p2 fma.rn.f32 %f0,%f{25 + part},%f{5 + part},%f0;")
    _warp_reduce(lines, "add.rn.f32", "%f0", "%f1", (4, 2, 1))
    lines += [f"mul.rn.f32 %f0,%f0,{_float(attrs['scale'])};"]
    if mask_dtype:
        lines += ["add.u32 %r19,%r5,%r9;", f"mad.lo.u32 %r19,%r19,{strides[-1]},%r18;",
                  f"mul.wide.u32 %d7,%r19,{4 if mask_dtype == 'f32' else 1}; add.u64 %d7,%d4,%d7;",
                  "and.pred %p3,%p1,%p2;"]
        if mask_dtype == "f32":
            lines += ["@%p3 ld.global.f32 %f1,[%d7]; @%p3 add.rn.f32 %f0,%f0,%f1;"]
        else:
            lines += ["mov.u32 %r19,1; @%p3 ld.global.u8 %r19,[%d7];",
                      f"setp.eq.u32 %p4,%r19,0; @%p4 mov.f32 %f0,{_NEG_INF};"]
    lines += [f"@!%p2 mov.f32 %f0,{_NEG_INF};", "mad.lo.u32 %r12,%r9,4,%r10; @%p1 st.shared.f32 [%r12],%f0;",
              f"add.u32 %r9,%r9,{threads // 8}; setp.lt.u32 %p3,%r9,{tile_keys}; @%p3 bra score_loop;", "bar.sync 0;"]
    _normalize(lines, tile_keys, merge_width=0)
    if partial:
        lines += ["setp.eq.u32 %p1,%r0,0; @%p1 ld.shared.f32 %f0,[%r11]; @%p1 ld.shared.f32 %f1,[%r11+4];",
                  "@%p1 st.global.f32 [%d9],%f0; @%p1 st.global.f32 [%d9+4],%f1; add.u64 %d9,%d9,8;"]
    _value_sum(lines, values, pitch=values, partial=partial, threads=threads, rows=tile_keys)
    return "\n".join(lines) + "\n"


def _emit_merge(name, tiles, values, threads):
    lines = _entry(name, ("partials", "output"), tiles, threads)
    lines += ["ld.param.u64 %d0,[partials]; ld.param.u64 %d3,[output]; mov.u32 %r1,%ctaid.x;",
              f"mul.lo.u32 %r12,%r1,{tiles * (values + 2)}; mul.wide.u32 %d8,%r12,4; add.u64 %d8,%d0,%d8;",
              f"mul.lo.u32 %r12,%r1,{values}; mul.wide.u32 %d9,%r12,4; add.u64 %d9,%d3,%d9;",
              f"mov.u32 %r6,{tiles};"]
    _normalize(lines, tiles, merge_width=values + 2)
    lines.append("add.u64 %d8,%d8,8;")
    _value_sum(lines, values, pitch=values + 2, partial=False, threads=threads, rows=tiles)
    return "\n".join(lines) + "\n"


def _normalize(lines, count, *, merge_width):
    # One warp reduces and normalizes the tile. The same routine merges tile
    # maxima and denominators without ever materializing full attention scores.
    lines += ["setp.ge.u32 %p1,%r0,32; @%p1 bra normal_ready;", f"mov.f32 %f2,{_NEG_INF};",
              "mov.u32 %r13,%r0;", "max_loop:", f"setp.ge.u32 %p2,%r13,{count}; @%p2 bra max_reduce;"]
    if merge_width:
        lines += [f"mul.wide.u32 %d10,%r13,{merge_width * 4}; add.u64 %d10,%d8,%d10; ld.global.f32 %f0,[%d10];"]
    else:
        lines += ["mad.lo.u32 %r14,%r13,4,%r10; ld.shared.f32 %f0,[%r14];"]
    lines += ["max.f32 %f2,%f2,%f0; add.u32 %r13,%r13,32; bra max_loop;", "max_reduce:"]
    _warp_reduce(lines, "max.f32", "%f2", "%f1", (16, 8, 4, 2, 1))
    lines += [f"setp.eq.f32 %p3,%f2,{_NEG_INF};", "mov.f32 %f3,0f00000000; mov.u32 %r13,%r0;",
              "prob_loop:", f"setp.ge.u32 %p2,%r13,{count}; @%p2 bra prob_reduce;"]
    if merge_width:
        lines += [f"mul.wide.u32 %d10,%r13,{merge_width * 4}; add.u64 %d10,%d8,%d10;",
                  "ld.global.f32 %f0,[%d10]; ld.global.f32 %f4,[%d10+4];"]
    else:
        lines += ["mad.lo.u32 %r14,%r13,4,%r10; ld.shared.f32 %f0,[%r14];"]
    lines += [f"mov.f32 %f1,0f00000000; @!%p3 sub.rn.f32 %f1,%f0,%f2; @!%p3 mul.rn.f32 %f1,%f1,{_LOG2E};",
              "@!%p3 ex2.approx.ftz.f32 %f1,%f1; mad.lo.u32 %r14,%r13,4,%r10; st.shared.f32 [%r14],%f1;"]
    lines.append("fma.rn.f32 %f3,%f1,%f4,%f3;" if merge_width else "add.rn.f32 %f3,%f3,%f1;")
    lines += ["add.u32 %r13,%r13,32; bra prob_loop;", "prob_reduce:"]
    _warp_reduce(lines, "add.rn.f32", "%f3", "%f1", (16, 8, 4, 2, 1))
    lines += ["setp.eq.u32 %p1,%r0,0; @%p1 st.shared.f32 [%r11],%f2; @%p1 st.shared.f32 [%r11+4],%f3;",
              "normal_ready: bar.sync 0;"]


def _value_sum(lines, values, *, pitch, partial, threads, rows):
    channels = max(8, 1 << (values - 1).bit_length())
    groups = threads // channels
    lines += [f"and.b32 %r16,%r0,{channels-1}; shr.u32 %r15,%r0,{channels.bit_length()-1};",
              f"setp.lt.u32 %p1,%r16,{values}; mov.f32 %f20,0f00000000;"]
    if rows >= groups * 4:
        lines += [f"value_four: add.u32 %r17,%r15,{3 * groups}; setp.ge.u32 %p2,%r17,%r6; @%p2 bra value_loop;",
                  "mad.lo.u32 %r14,%r15,4,%r10;",
                  f"mad.lo.u32 %r17,%r15,{pitch},%r16; mul.wide.u32 %d11,%r17,4; add.u64 %d11,%d8,%d11;"]
        for part in range(4):
            lines += [f"@%p1 ld.global.f32 %f{5 + part},[%d11+{part * groups * pitch * 4}];",
                      f"ld.shared.f32 %f{9 + part},[%r14+{part * groups * 4}];"]
        for part in range(4):
            lines.append(f"@%p1 fma.rn.f32 %f20,%f{9 + part},%f{5 + part},%f20;")
        lines.append(f"add.u32 %r15,%r15,{4 * groups}; bra value_four;")
    lines += [
              "value_loop: setp.ge.u32 %p2,%r15,%r6; @%p2 bra value_reduce;",
              "mad.lo.u32 %r14,%r15,4,%r10; ld.shared.f32 %f21,[%r14];",
              f"mad.lo.u32 %r17,%r15,{pitch},%r16; mul.wide.u32 %d11,%r17,4; add.u64 %d11,%d8,%d11;",
              "@%p1 ld.global.f32 %f22,[%d11]; @%p1 fma.rn.f32 %f20,%f21,%f22,%f20;",
              f"add.u32 %r15,%r15,{groups}; bra value_loop;", "value_reduce:"]
    if groups > 1:
        lines += ["mov.u32 %r17,sums; mad.lo.u32 %r14,%r0,4,%r17; st.shared.f32 [%r14],%f20; bar.sync 0;",
                  f"setp.ge.u32 %p2,%r0,{channels}; @%p2 bra done;"]
        for group in range(1, groups):
            lines += [f"ld.shared.f32 %f21,[%r14+{4 * channels * group}]; add.rn.f32 %f20,%f20,%f21;"]
    if not partial:
        lines += ["ld.shared.f32 %f21,[%r11+4]; setp.ne.f32 %p2,%f21,0f00000000;",
                  "@%p2 rcp.approx.ftz.f32 %f21,%f21; mul.rn.f32 %f20,%f20,%f21;"]
    lines += ["mul.wide.u32 %d11,%r16,4; add.u64 %d11,%d9,%d11; @%p1 st.global.f32 [%d11],%f20; done: ret;", "}"]
