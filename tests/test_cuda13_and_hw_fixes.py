"""Tests for CUDA 13.0 ELF ABI v8 SM architecture checks and cvt.f32.f16 fixed-latency lowering."""
from __future__ import annotations

from pathlib import Path
import pytest

from openassembler import native_ownership
from openassembler.backend import ra
from openassembler.container.elf import EM_CUDA, Elf, SHT_NULL, SHT_PROGBITS, SHT_STRTAB, Section
from openassembler.ptx.parse import parse_module

ROOT = Path(__file__).resolve().parent.parent


def _make_cubin_elf(*, machine: int = EM_CUDA, abi_ver: int = 7, flags: int = 80) -> bytes:
    names = ["", ".shstrtab", ".text.k"]
    strings = b""
    offsets = []
    for name in names:
        offsets.append(len(strings))
        strings += name.encode() + b"\0"
    sections = [
        Section("", SHT_NULL, 0, 0, 0, 0, 0, 0, 1, 0, 0, b""),
        Section(".shstrtab", SHT_STRTAB, 0, 0, 64, len(strings), 0, 0, 1, 0, offsets[1], strings),
        Section(".text.k", SHT_PROGBITS, 6, 0, 128, 16, 0, 16 << 24, 16, 0, offsets[2], b"\x18\x79" + b"\0" * 14),
    ]
    for sec in sections[1:]:
        sec.orig_size = 0
    ident = bytearray(b"\x7fELF\x02\x01\x01" + b"\0" * 9)
    ident[8] = abi_ver
    elf = Elf(bytes(ident), 2, machine, 1, 0, flags, 64, 56, 64, 1, 0, 0, sections, [])
    return elf.serialize()


@pytest.mark.parametrize(
    "abi_ver,flags,expected_sm",
    [
        (7, 0x0050, 80),
        (7, 0x500550, 80),
        (7, 0x560556, 86),
        (8, 0x6005004, 80),
        (8, 0x6005604, 86),
        (8, 0x6005904, 89),
        (8, 0x6005A04, 90),
    ],
)
def test_elf_cuda_sm_abi_versions(abi_ver, flags, expected_sm):
    raw = _make_cubin_elf(abi_ver=abi_ver, flags=flags)
    elf = Elf.parse(raw)
    assert elf.cuda_sm == expected_sm
    if expected_sm == 80:
        inv = native_ownership.inventory(raw)
        assert "k" in inv
    else:
        with pytest.raises(ValueError, match="SM80"):
            native_ownership.inventory(raw)


def test_elf_cuda_sm_rejects_non_cuda_machine():
    raw = _make_cubin_elf(machine=62, abi_ver=8, flags=0x6005004)
    elf = Elf.parse(raw)
    assert elf.cuda_sm == 0
    with pytest.raises(ValueError, match="SM80"):
        native_ownership.inventory(raw)


def test_cvt_f32_f16_lowers_to_fixed_latency_hadd2():
    ptx_path = ROOT / "corpus" / "sm_80" / "ptx" / "p_cvt_f32_f16.ptx"
    if not ptx_path.is_file():
        pytest.skip("corpus/sm_80/ptx/p_cvt_f32_f16.ptx missing")
    k = parse_module(ptx_path.read_text()).kernels["p_cvt_f32_f16"]
    code, _ = ra.compile_kernel(k)
    hadd = [(t, ctl) for t, ctl in code if t.startswith("HADD2.F32")]
    assert len(hadd) == 1
    _, ctl = hadd[0]
    assert ctl.wbar == 7, f"HADD2.F32 must not set a write scoreboard: {ctl}"
    assert ctl.stall >= 5, f"HADD2.F32 needs >= 5 stall cycles on SM80: {ctl}"


def test_hmma_dot_f32_a100_special_values():
    from openassembler.emu import fp, tensor

    for kind, fmt, a_max, b_huge in (
        ("bf16", fp.BF16, 0x7F7F, 0x7F7F),
        ("tf32", fp.F32, 0x7F7FE000, 0x7F7FE000),
    ):
        m = tensor.MMA_MODEL[kind]
        zero = fp.Val(False)
        k_len = 8 if kind == "tf32" else 16
        pad = [(zero, zero)] * (k_len - 1)
        one = fp.decode(0x3F80 if fmt is fp.BF16 else 0x3F800000, fmt)
        fltmax = fp.decode(0x7F7FFFFF, fp.F32)

        # Product overflow (> FLT_MAX) produces +inf on SM80, not FLT_MAX clamp.
        over = [(fp.decode(a_max, fmt), fp.decode(b_huge, fmt))] + pad
        assert tensor.dot_f32(over, zero, m) == 0x7F800000
        assert tensor.dot_f32(over, fltmax, m) == 0x7F800000

        # Negative overflow produces -inf.
        sign = 0x8000 if fmt is fp.BF16 else 0x80000000
        neg_over = [(fp.decode(a_max | sign, fmt), fp.decode(b_huge, fmt))] + pad
        assert tensor.dot_f32(neg_over, zero, m) == 0xFF800000

        # FLT_MAX + 1.0 stays finite FLT_MAX.
        assert tensor.dot_f32([(one, one)] + pad, fltmax, m) == 0x7F7FFFFF

        # Subnormals are preserved without FTZ.
        sub_min = fp.decode(0x0001 if fmt is fp.BF16 else 0x00002000, fmt)
        assert tensor.dot_f32([(sub_min, one)] + pad, zero, m) == (0x00010000 if fmt is fp.BF16 else 0x00002000)

    # f16 max*max + FLT_MAX fits within 2^128 so it stays finite FLT_MAX; NaNs canonicalize;
    # normal inputs with a subnormal product preserve subnormals (no FTZ).
    m16 = tensor.MMA_MODEL["f16"]
    z = fp.Val(False)
    pad16 = [(z, z)] * 15
    f16_max = fp.decode(0x7BFF, fp.F16)
    fltmax = fp.decode(0x7F7FFFFF, fp.F32)
    assert tensor.dot_f32([(f16_max, f16_max)] + pad16, fltmax, m16) == 0x7F7FFFFF
    assert tensor.dot_f32([(fp.decode(0x7C00, fp.F16), z)] + pad16, z, m16) == 0x7FFFFFFF
    assert tensor.dot_f32([(fp.decode(0x1F000000, fp.F32), fp.decode(0x1F000000, fp.F32))] + [(z, z)] * 7,
                          z, tensor.MMA_MODEL["tf32"]) == 0x00080000


def test_fp32_linear_gemm_stays_within_128_registers():
    from openassembler.build import generate
    from openassembler.container.cubin import required_regcount
    from openassembler.modelfront.kernels import emit_kernel

    spec = emit_kernel("linear", [{"shape": [516, 192]}, {"shape": [4096, 192]}], {"shape": [516, 4096]})
    k = parse_module(".version 8.7\n.target sm_80\n.address_size 64\n" + spec.ptx).kernels[spec.name]
    code, _labels, _words, _info, _exits = generate(k, "sm_80", "opt")
    nregs = required_regcount([t for t, _ in code])
    assert nregs <= 128, f"expected <= 128 regs for 2 CTAs/SM on SM80, got {nregs}"
