"""PTX forms that nvcc emits for common CUDA C (rounding-mode and flush-to-zero
arithmetic, unordered compares with literals, integer atomics, votes, shuffles with a
lane-valid predicate and constant registers, bit counts, __syncwarp, extern __shared__,
half/bfloat16/int8 conversions and half arithmetic). Each kernel is compiled by the OA
backend, encoded with ptxas-observed templates, run on the SASS emulator and compared
byte for byte with the PTX reference interpreter on random inputs. No toolkit needed."""
from __future__ import annotations

import random
import struct
import sys
from pathlib import Path

import pytest

from openassembler.backend import ra
from openassembler.emu.machine import Launch as SassLaunch
from openassembler.emu.machine import Machine, Memory
from openassembler.emu.program import load_listing
from openassembler.isa.encode import Encoder
from openassembler.ptx.interp import Launch as InterpLaunch
from openassembler.ptx.interp import run_kernel
from openassembler.ptx.parse import parse_module

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from bench_build import listing  # noqa: E402

_ENCODER = []
HEADER = ".version 8.7\n.target sm_80\n.address_size 64\n"
PROLOGUE = """
 .reg .f32 %f<40>; .reg .b32 %r<40>; .reg .b64 %rd<8>; .reg .pred %p<8>; .reg .b16 %rs<16>;
 ld.param.u64 %rd1, [a]; cvta.to.global.u64 %rd1, %rd1;
 mov.u32 %r30, %tid.x; mul.wide.u32 %rd2, %r30, 64; add.s64 %rd3, %rd1, %rd2;
 ld.global.f32 %f1, [%rd3]; ld.global.f32 %f2, [%rd3+4]; ld.global.f32 %f3, [%rd3+8];
 ld.global.u32 %r1, [%rd3+12]; ld.global.u32 %r2, [%rd3+16];
"""


def check(body, *, threads=32, shared=""):
    ptx = HEADER + shared + f".visible .entry k(.param .u64 a)\n{{{PROLOGUE}{body}\n ret;\n}}\n"
    module = parse_module(ptx)
    kernel = module.kernels["k"]
    code, state = ra.compile_kernel(kernel)
    if not _ENCODER:
        _ENCODER.append(Encoder("sm_80"))
    ra.encode_code(_ENCODER[0], code, state["labels"])
    program = load_listing(listing(code, state["labels"]))
    rng = random.Random(len(body))
    words = []
    for _ in range(threads * 16):
        words.append(struct.unpack("<I", struct.pack("<f", rng.uniform(-8, 8)))[0] if rng.random() < 0.7
                     else rng.getrandbits(32))
    base = 0x10000
    raw = struct.pack(f"<{len(words)}I", *words)

    def fresh():
        memory = Memory()
        memory.write_bytes(base, raw)
        return memory

    interp, emulated = fresh(), fresh()
    run_kernel(module, "k", InterpLaunch(block=(threads, 1, 1), params={"a": base}), interp)
    Machine(program, SassLaunch(block=(threads, 1, 1), params=struct.pack("<Q", base), param_base=0x160),
            emulated).run()
    size = len(raw)
    got = bytes(emulated.read(base + i, 1) for i in range(size))
    want = bytes(interp.read(base + i, 1) for i in range(size))
    assert got == want, "OA SASS differs from the PTX reference interpreter"
    return code


STORE = " st.global.f32 [%rd3+{o}], %f{r};"


@pytest.mark.parametrize("form", [
    "add.rz.f32 %f10, %f1, %f2;", "add.rm.ftz.f32 %f10, %f1, %f2;", "sub.rp.f32 %f10, %f1, %f2;",
    "mul.rz.f32 %f10, %f1, %f2;", "mul.ftz.f32 %f10, %f1, %f2;", "mul.rp.ftz.sat.f32 %f10, %f1, %f2;",
    "fma.rm.f32 %f10, %f1, 0f437C0000, %f2;", "fma.rn.ftz.f32 %f10, %f1, %f2, %f3;",
    "fma.rz.sat.f32 %f10, %f1, %f2, %f3;", "add.sat.f32 %f10, %f1, %f2;", "min.ftz.f32 %f10, %f1, %f2;",
    "max.ftz.f32 %f10, %f1, %f2;", "neg.ftz.f32 %f10, %f1;", "abs.ftz.f32 %f10, %f1;",
])
def test_rounding_flush_and_saturating_float_arithmetic(form):
    code = check(form + STORE.format(o=20, r=10))
    assert any(text.split()[0].split(".")[0] in ("FADD", "FMUL", "FFMA", "FMNMX") for text, *_ in code)


@pytest.mark.parametrize("cmp", ["equ", "ltu", "leu", "num", "gtu", "neu"])
def test_unordered_comparisons_with_literals(cmp):
    check(f" setp.{cmp}.f32 %p1, %f1, 0f3F800000; selp.u32 %r10, 1, 0, %p1; st.global.u32 [%rd3+20], %r10;")


def test_copysign_copies_only_the_sign_bit():
    check("""
 copysign.f32 %f10, %f1, %f2; st.global.f32 [%rd3+20], %f10;
 copysign.f32 %f11, 0f80000000, 0f00000001; st.global.f32 [%rd3+24], %f11;
 copysign.f32 %f12, 0f00000000, 0fFF812345; st.global.f32 [%rd3+28], %f12;
 copysign.f32 %f13, 0f80000000, 0f00000000; st.global.f32 [%rd3+32], %f13;
 setp.ne.u32 %p1, %r1, 0;
 mov.f32 %f14, 0f7F800000;
 @%p1 copysign.f32 %f14, %f1, %f14; st.global.f32 [%rd3+36], %f14;""")


@pytest.mark.parametrize("op", ["max.s32", "min.s32", "max.u32", "min.u32", "and.b32", "or.b32", "xor.b32"])
def test_integer_atomics_return_and_reduce(op):
    check(f" atom.global.{op} %r10, [%rd3+20], %r1; st.global.u32 [%rd3+24], %r10;"
          f" red.global.{op} [%rd3+28], %r2;")


def test_votes_shuffles_bit_counts_and_warp_sync():
    check(""" setp.gt.f32 %p1, %f1, 0f00000000;
 mov.u32 %r20, -1; mov.u32 %r21, 31; mov.u32 %r22, 16;
 vote.sync.ballot.b32 %r3, %p1, %r20; st.global.u32 [%rd3+20], %r3;
 vote.sync.any.pred %p2, %p1, -1; selp.u32 %r4, 1, 0, %p2; st.global.u32 [%rd3+24], %r4;
 vote.sync.all.pred %p3, %p1, -1; selp.u32 %r5, 1, 0, %p3; st.global.u32 [%rd3+28], %r5;
 shfl.sync.down.b32 %r6|%p4, %r1, %r22, %r21, %r20; selp.u32 %r7, 1, 0, %p4; add.s32 %r6, %r6, %r7;
 st.global.u32 [%rd3+32], %r6;
 shfl.sync.up.b32 %r8|%p5, %r1, 3, 0, -1; selp.u32 %r9, 1, 0, %p5; add.s32 %r8, %r8, %r9;
 st.global.u32 [%rd3+36], %r8;
 shfl.sync.bfly.b32 %r10|%p6, %r1, 1, 31, -1; selp.u32 %r11, 1, 0, %p6; add.s32 %r10, %r10, %r11;
 st.global.u32 [%rd3+40], %r10;
 popc.b32 %r12, %r1; clz.b32 %r13, %r2; brev.b32 %r14, %r1;
 st.global.u32 [%rd3+44], %r12; st.global.u32 [%rd3+48], %r13; st.global.u32 [%rd3+52], %r14;
 bar.warp.sync -1;""")


def test_dynamic_shared_memory_follows_static_arrays():
    check(""" .shared .align 4 .f32 buf[64];
 mov.u32 %r5, %tid.x; shl.b32 %r6, %r5, 2;
 mov.u32 %r7, buf; add.s32 %r8, %r7, %r6; st.shared.f32 [%r8], %f1;
 mov.u32 %r9, dyn; add.s32 %r10, %r9, %r6; st.shared.f32 [%r10], %f2;
 bar.sync 0;
 xor.b32 %r11, %r5, 1; shl.b32 %r12, %r11, 2;
 add.s32 %r13, %r7, %r12; ld.shared.f32 %f10, [%r13];
 add.s32 %r14, %r9, %r12; ld.shared.f32 %f11, [%r14]; add.f32 %f12, %f10, %f11;
 st.global.f32 [%rd3+20], %f12;""",
          shared=".extern .shared .align 16 .b8 dyn[];\n")
    module = parse_module(HEADER + ".extern .shared .align 16 .b8 dyn[];\n.visible .entry k(.param .u64 a)\n{\n"
                          " .reg .b32 %r<4>;\n mov.u32 %r1, dyn;\n ret;\n}\n")
    assert [(d.name, d.extern, d.size) for d in module.kernels["k"].decls] == [("dyn", True, 0)]


def test_half_bfloat16_and_int8_conversions_and_half_arithmetic():
    check(""" cvt.rn.f16.f32 %rs1, %f1; cvt.rn.f16.f32 %rs2, %f2; cvt.rn.f16.f32 %rs3, %f3;
 cvt.f32.f16 %f10, %rs1; st.global.f32 [%rd3+20], %f10;
 cvt.rn.bf16.f32 %rs4, %f2; cvt.f32.bf16 %f11, %rs4; st.global.f32 [%rd3+24], %f11;
 st.global.u16 [%rd3+28], %rs2;
 ld.global.s8 %rs5, [%rd3+12]; cvt.rn.f32.s16 %f12, %rs5; st.global.f32 [%rd3+32], %f12;
 ld.global.u8 %rs6, [%rd3+13]; cvt.rn.f32.u16 %f13, %rs6; st.global.f32 [%rd3+36], %f13;
 cvt.s32.s16 %r10, %rs5; st.global.u32 [%rd3+40], %r10;
 add.rn.f16 %rs7, %rs1, %rs2; sub.rn.f16 %rs8, %rs7, %rs3; mul.rn.f16 %rs9, %rs8, %rs1;
 fma.rn.f16 %rs10, %rs9, %rs2, %rs3; cvt.f32.f16 %f14, %rs10; st.global.f32 [%rd3+44], %f14;
 mov.b32 %r11, {%rs1, %rs2}; mov.b32 %r12, {%rs3, %rs10};
 add.rn.f16x2 %r13, %r11, %r12; mul.rn.f16x2 %r14, %r13, %r11; fma.rn.f16x2 %r15, %r14, %r12, %r11;
 sub.rn.f16x2 %r16, %r15, %r12; mov.b32 {%rs11, %rs12}, %r16;
 cvt.f32.f16 %f15, %rs11; cvt.f32.f16 %f16, %rs12; st.global.f32 [%rd3+48], %f15; st.global.f32 [%rd3+52], %f16;""")


def test_loop_before_barrier_reconverges_the_warp():
    """A per-thread loop before bar.sync leaves warps split; like ptxas, the phase is
    wrapped in BSSY/BSYNC so the barrier sees converged warps (the A100 otherwise let
    other warps read shared data before the late half stored it)."""
    from openassembler.build import generate
    ptx = HEADER + """.visible .entry k(.param .u64 a, .param .u32 n)
{
 .reg .f32 %f<8>; .reg .b32 %r<16>; .reg .b64 %rd<8>; .reg .pred %p<4>;
 .shared .align 4 .f32 red[128];
 ld.param.u64 %rd1, [a]; cvta.to.global.u64 %rd1, %rd1; ld.param.u32 %r1, [n];
 mov.u32 %r2, %tid.x; mov.f32 %f1, 0f00000000; mov.u32 %r3, %r2;
 setp.ge.u32 %p1, %r3, %r1; @%p1 bra DONE;
LOOP:
 mul.wide.u32 %rd2, %r3, 4; add.s64 %rd3, %rd1, %rd2; ld.global.f32 %f2, [%rd3]; add.f32 %f1, %f1, %f2;
 add.s32 %r3, %r3, 128; setp.lt.u32 %p2, %r3, %r1; @%p2 bra LOOP;
DONE:
 mov.u32 %r4, red; shl.b32 %r5, %r2, 2; add.s32 %r6, %r4, %r5; st.shared.f32 [%r6], %f1;
 bar.sync 0;
 ld.shared.f32 %f3, [%r4]; mul.wide.u32 %rd4, %r2, 4; add.s64 %rd5, %rd1, %rd4; st.global.f32 [%rd5], %f3;
 ret;
}
"""
    kernel = parse_module(ptx).kernels["k"]
    code, labels, *_ = generate(kernel, "sm_80", "opt")
    texts = [text for text, _ in code]
    bar = next(i for i, t in enumerate(texts) if t.startswith("BAR.SYNC"))
    assert texts[0].startswith("BSSY B0") and texts[bar - 1].startswith("BSYNC B0")


@pytest.mark.parametrize("literal", [0, 1])
def test_move_literal_predicate_uses_the_ptx_truth_value(literal):
    check(f"mov.pred %p1, {literal}; selp.u32 %r10, 11, 44, %p1; st.global.u32 [%rd3+20], %r10;")
