#!/usr/bin/env python3
"""Record SASS instruction forms the encoder has no template for, from ptxas itself.

    uv run --no-project python tools/mine_forms.py            # report only
    uv run --no-project python tools/mine_forms.py --write    # append to specs/sm_80/arithmetic_templates.json

Each probe is a small PTX kernel whose instructions ptxas compiles into the wanted SASS
forms (CUDA C constructs: rounding-mode and flush-to-zero arithmetic, comparisons with
immediates, integer atomics, votes, predicated shuffles, conversions). Every observed
(word, text) pair whose template key is missing is added unchanged: words are copied
from ptxas's output, never synthesized, so hidden bits keep their observed values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from openassembler import oracle  # noqa: E402
from openassembler.emu.program import parse_insn  # noqa: E402
from openassembler.isa.encode import Encoder, key  # noqa: E402

SPEC = ROOT / "specs" / "sm_80" / "arithmetic_templates.json"
HEADER = ".version 8.7\n.target sm_80\n.address_size 64\n"


def kernel(name, body, regs=".reg .f32 %f<32>; .reg .b32 %r<32>; .reg .b64 %rd<8>; .reg .pred %p<8>; "
                            ".reg .b16 %rs<8>; .reg .f64 %fd<8>;"):
    return (f".visible .entry {name}(.param .u64 a)\n{{\n {regs}\n ld.param.u64 %rd1, [a];\n"
            f" cvta.to.global.u64 %rd1, %rd1;\n ld.global.f32 %f1, [%rd1]; ld.global.f32 %f2, [%rd1+4];\n"
            f" ld.global.f32 %f3, [%rd1+8]; ld.global.u32 %r1, [%rd1+12]; ld.global.u32 %r2, [%rd1+16];\n"
            f"{body}\n ret;\n}}\n")


def f32_probes():
    out = []
    store = 20
    lines = []
    for op in ("add", "sub", "mul", "fma"):
        for rnd in ("rn", "rz", "rm", "rp"):
            for ftz in ("", ".ftz"):
                for sat in ("", ".sat"):
                    args = "%f1, %f2, %f3" if op == "fma" else "%f1, %f2"
                    imm = "%f1, 0f3F800001, %f3" if op == "fma" else "%f1, 0f3F800001"
                    for i, a in enumerate((args, imm)):
                        lines.append(f" {op}.{rnd}{ftz}{sat}.f32 %f{4 + i}, {a}; st.global.f32 [%rd1+{store}], %f{4 + i};")
                        store += 4
    for op in ("min", "max"):
        for ftz in ("", ".ftz"):
            lines.append(f" {op}{ftz}.f32 %f6, %f1, %f2; st.global.f32 [%rd1+{store}], %f6;")
            store += 4
    for op in ("neg", "abs"):
        lines.append(f" {op}.ftz.f32 %f6, %f1; st.global.f32 [%rd1+{store}], %f6;")
        store += 4
    for i in range(0, len(lines), 24):
        out.append(kernel(f"probe_f32_{i}", "\n".join(lines[i:i + 24])))
    cmp_lines = []
    for cmp in ("eq", "ne", "lt", "le", "gt", "ge", "equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan"):
        for ftz in ("", ".ftz"):
            for rhs in ("%f2", "0f3F800000"):
                cmp_lines.append(f" setp.{cmp}{ftz}.f32 %p1, %f1, {rhs}; selp.u32 %r3, 1, 0, %p1; "
                                 f"st.global.u32 [%rd1+{store}], %r3;")
                store += 4
    for i in range(0, len(cmp_lines), 28):
        out.append(kernel(f"probe_setp_{i}", "\n".join(cmp_lines[i:i + 28])))
    return out


def int_probes():
    atom = []
    for op, types in (("max", ("s32", "u32")), ("min", ("s32", "u32")), ("and", ("b32",)), ("or", ("b32",)),
                      ("xor", ("b32",)), ("inc", ("u32",)), ("dec", ("u32",))):
        for t in types:
            atom.append(f" atom.global.{op}.{t} %r3, [%rd1+64], %r1; st.global.u32 [%rd1+128], %r3;")
            atom.append(f" red.global.{op}.{t} [%rd1+68], %r2;")
    vote = [" setp.gt.f32 %p1, %f1, 0f00000000;",
            " vote.sync.ballot.b32 %r3, %p1, -1; st.global.u32 [%rd1+20], %r3;",
            " vote.sync.any.pred %p2, %p1, -1; selp.u32 %r4, 1, 0, %p2; st.global.u32 [%rd1+24], %r4;",
            " vote.sync.all.pred %p3, %p1, -1; selp.u32 %r5, 1, 0, %p3; st.global.u32 [%rd1+28], %r5;",
            " shfl.sync.down.b32 %r6|%p4, %r1, 1, 31, -1; selp.u32 %r7, 1, 0, %p4; add.s32 %r6, %r6, %r7; st.global.u32 [%rd1+32], %r6;",
            " shfl.sync.bfly.b32 %r8|%p5, %r1, 1, 31, -1; selp.u32 %r9, 1, 0, %p5; add.s32 %r8, %r8, %r9; st.global.u32 [%rd1+36], %r8;",
            " shfl.sync.idx.b32 %r10|%p6, %r1, 0, 31, -1; selp.u32 %r11, 1, 0, %p6; add.s32 %r10, %r10, %r11; st.global.u32 [%rd1+40], %r10;",
            " shfl.sync.up.b32 %r12|%p7, %r1, 1, 0, -1; selp.u32 %r13, 1, 0, %p7; add.s32 %r12, %r12, %r13; st.global.u32 [%rd1+44], %r12;",
            " bar.warp.sync -1;",
            " popc.b32 %r14, %r1; st.global.u32 [%rd1+48], %r14;",
            " clz.b32 %r15, %r2; st.global.u32 [%rd1+52], %r15;",
            " brev.b32 %r16, %r1; st.global.u32 [%rd1+56], %r16;"]
    conv = [" ld.global.u16 %rs1, [%rd1+48]; cvt.f32.f16 %f6, %rs1; st.global.f32 [%rd1+52], %f6;",
            " cvt.rn.f16.f32 %rs2, %f1; st.global.u16 [%rd1+56], %rs2;",
            " ld.global.u16 %rs3, [%rd1+60]; cvt.f32.bf16 %f7, %rs3; st.global.f32 [%rd1+64], %f7;",
            " cvt.rn.bf16.f32 %rs4, %f2; st.global.u16 [%rd1+68], %rs4;",
            " ld.global.s8 %rs5, [%rd1+72]; cvt.rn.f32.s16 %f8, %rs5; st.global.f32 [%rd1+76], %f8;",
            " ld.global.u8 %rs6, [%rd1+80]; cvt.rn.f32.u16 %f9, %rs6; st.global.f32 [%rd1+84], %f9;",
            " cvt.f64.f32 %fd1, %f1; cvt.f64.f32 %fd2, %f2; add.rn.f64 %fd3, %fd1, %fd2; mul.rn.f64 %fd4, %fd3, %fd1;"
            " fma.rn.f64 %fd5, %fd4, %fd2, %fd3; cvt.rn.f32.f64 %f10, %fd5; st.global.f32 [%rd1+88], %f10;",
            " ld.global.f64 %fd6, [%rd1+96]; setp.lt.f64 %p1, %fd6, %fd1; selp.f64 %fd7, %fd6, %fd1, %p1; st.global.f64 [%rd1+104], %fd7;"]
    half = [" ld.global.u16 %rs1, [%rd1+20]; ld.global.u16 %rs2, [%rd1+200]; ld.global.u16 %rs3, [%rd1+400];",
            " add.rn.f16 %rs4, %rs1, %rs2; st.global.u16 [%rd1+26], %rs4;",
            " sub.rn.f16 %rs5, %rs1, %rs2; st.global.u16 [%rd1+28], %rs5;",
            " mul.rn.f16 %rs6, %rs1, %rs2; st.global.u16 [%rd1+30], %rs6;",
            " fma.rn.f16 %rs7, %rs1, %rs2, %rs3; st.global.u16 [%rd1+32], %rs7;",
            " ld.global.u32 %r3, [%rd1+36]; ld.global.u32 %r4, [%rd1+40]; ld.global.u32 %r5, [%rd1+44];",
            " add.rn.f16x2 %r6, %r3, %r4; st.global.u32 [%rd1+48], %r6;",
            " sub.rn.f16x2 %r7, %r3, %r4; st.global.u32 [%rd1+52], %r7;",
            " mul.rn.f16x2 %r8, %r3, %r4; st.global.u32 [%rd1+56], %r8;",
            " fma.rn.f16x2 %r9, %r3, %r4, %r5; st.global.u32 [%rd1+60], %r9;"]
    return [kernel("probe_atom", "\n".join(atom)), kernel("probe_vote", "\n".join(vote)),
            kernel("probe_conv", "\n".join(conv)), kernel("probe_half", "\n".join(half))]


def harvest(ptx_texts):
    observed = []
    scratch = oracle.SCRATCH
    scratch.mkdir(parents=True, exist_ok=True)
    for index, text in enumerate(ptx_texts):
        src = scratch / f"mine_forms_{index}.ptx"
        cubin = scratch / f"mine_forms_{index}.cubin"
        src.write_text(HEADER + text)
        try:
            oracle.ptxas(src, cubin, "sm_80")
        except Exception as error:                  # noqa: BLE001
            print(f"ptxas rejected probe {index}: {str(error).splitlines()[0] if str(error) else error}")
            continue
        for insn in oracle.disasm_cubin(cubin):
            observed.append((insn.word, insn.text, f"mine_forms_{index}"))
    return observed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    encoder = Encoder("sm_80")
    observed = harvest(f32_probes() + int_probes())
    new, seen = [], set()
    for word, text, probe in observed:
        try:
            k = key(parse_insn(0, text, word))
        except Exception:                            # noqa: BLE001
            continue
        if k in encoder.templates or k in seen:
            continue
        seen.add(k)
        new.append({"word": f"{word:032x}", "text": text, "probe": probe})
    for row in new:
        print(row["text"])
    print(f"{len(new)} new form(s)")
    if args.write and new:
        rows = json.loads(SPEC.read_text())
        rows.extend(new)
        SPEC.write_text(json.dumps(rows, indent=1) + "\n")
        print(f"appended to {SPEC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
