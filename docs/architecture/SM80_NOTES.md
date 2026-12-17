# SM80 hardware and encoding notes

What OpenAssembler learned about A100 machine code by treating NVIDIA's tools as
black boxes: compiling varied PTX with `ptxas`, flipping bits, disassembling with
`nvdisasm`, and timing on real A100s. Each value below holds for the tested forms;
none is a complete A100 specification. Raw data lives in `specs/sm_80`,
`corpus/sm_80`, and `docs/evidence/`.

## Method

- **Corpus**: 541 standalone PTX forms, 13,816 observed instructions under CUDA
  12.8 (`13,800` under CUDA 13.0 across `81` base opcodes in `pairs.jsonl`).
  `Encoder("sm_80")` learns **627 templates across 86 base mnemonics** from
  `pairs.jsonl` plus `specs/sm_80/`. A bit-flip campaign mutated 128-bit words
  to find fields (`136` seeds in `specs/sm_80/bitflip.json`; `137` under CUDA 13.0
  with `090.1`). `reencode_cubin` re-encodes `13,742/13,800 = 99.6%` with
  `541/541` matching disassembly; `compile_check.py` compiles `374/541` in-scope
  probes (`4,608` vs `4,323` instructions, `+6.6%`). `TensorEncoder` bundles
  `54` tensor templates separately.
- **Acceptance gate** for any encoding: PTX parses → emulator gives the expected
  result → encoder produces a word → `nvdisasm` accepts the container → words match
  where support is claimed → A100 output and canaries pass.
- **Rule**: never re-encode from disassembly text alone. One `ISETP` immediate form
  has bits that `nvdisasm` does not print but that change execution, so templates
  keep every observed bit.
- NVIDIA binaries are never decompiled or redistributed; the CUDA toolkit is
  fetched by the user (`env/fetch_cuda.sh`).

## Instruction word

Each instruction is 128 bits. Common fields (meaning depends on the opcode):

| Bits | Field |
|---|---|
| 0–8 | Opcode |
| 9–11 | Operand form (register / immediate / constant bank / uniform register) |
| 12–14, 15 | Guard predicate (`7` = always), negation |
| 105–108 | Stall cycles |
| 109 | Yield (active low: `0` lets the warp switch) |
| 110–112 | Write scoreboard |
| 113–115 | Read scoreboard |
| 116–121 | Wait mask (scoreboards to wait on) |
| 122–125 | Operand reuse cache flags |

`nvdisasm` rejects no-yield (bit 109 = 1) with stall `0` or `12–15`. The encoder
range-checks every field before packing, closing silent truncations that produced
a different valid instruction.

**Special registers** (`S2R` source field, bits 72–79): `SR_LANEID` 0x00,
`SR_VIRTID` 0x03, `SR_TID.X/Y/Z` 0x21–0x23, `SR_CTAID.X/Y/Z` 0x25–0x27,
`SR_SMEMSZ` 0x32, `SR_EQMASK` 0x38, `SR_LTMASK` 0x39, `SR_GEMASK` 0x3C,
`SR_VIRTUALSMID` 0x43, `SR_CLOCKLO` 0x50. `%ntid.*` and `%nctaid.*` are read
from constant bank `c[0x0]` at offsets `0x0–0x14`; kernel parameters start at
`c[0x0][0x160]`.

## Cubin container

A cubin is an ELF64 (`EM_CUDA=190`) file with per-kernel `.text` sections, symbols, parameter
metadata (`.nv.info`, `14` `EIATTR` tags `0x04..0x5F`), and resource declarations. OA keeps a
ptxas-built container for the same PTX, replaces only owned `.text.<kernel>` sections, fixes
exit-related offsets (`EXIT_INSTR_OFFSETS = 0x1C`), retires stale helper symbols/relocs, and
sets `required_regcount = max(16, hi + 3)` in both `sh_info >> 24` and `.nv.info` (`REGCOUNT = 0x2F`).
Unsupported ELF layouts fail; this is not a CUDA linker.

**CUDA 13.0 ELF ABI v8**: CUDA 12.8 (`e_ident[8] == 7`) stores the SM target in
the low byte of `e_flags`, whereas CUDA 13.0 (`e_ident[8] == 8`, e.g.
`e_flags = 0x6005004` for `sm_80`) encodes SM in `(e_flags >> 8) & 0xFF`
(`openassembler/container/elf.py`).

## Scalar latencies and scoreboards

Corrected 42-case A100 sweep (`corpus/sm_80/hw_latency.json`; `41/42` pairs match
between Nov Modal CUDA 12.8 and Dec 7 Colab CUDA 13.0, while `MOV>IADD3.a` shifted
from `1` cycle on Modal to `4` cycles on Colab), minimum safe distances:

| Dependency | Cycles |
|---|---:|
| Same-pipe ALU/FMA → ALU/FMA | 4 |
| Cross-pipe | 5 |
| Predicate definition → `SEL` | 4 |
| Predicate definition → guarded instruction or branch | 13 |
| `IADD3` → `STG.d` / `IMAD`,`FFMA` → `STG.d` | 2 / 1 |
| `BAR` in code with `LDS/STS.64` | ≥ 6 issue gap (1-cycle model corrupted 64-bit exchanges) |

Variable-latency operations (memory, some conversions) use scoreboards with WAR
protection, and scoreboard slots must retire before reuse. Conversely, `cvt.f32.f16`
lowers to `HADD2.F32` on the fixed-latency FMA pipe (`var_lat=False` in `backend/ra.py`);
marking it variable-latency failed 128/128 lanes on A100 hardware until corrected.

**Convergence.** Conditional writers before a CTA barrier failed 64 of 768 A100
launches until the scheduler inserted `BSSY`/`BSYNC` for forward regions that
all reach the same next barrier. The emulator's implicit reconvergence cannot
detect this; hardware runs are required.

**Lesson**: a scheduler matching mined control fields on probes produced
invalid SASS on ordinary kernels. A passing probe does not make an arbitrary
reordering legal.

## Tensor cores (HMMA)

Clocked `%clock64` probe, empty loop subtracted (2.0 cycles empty on A100):

| Pattern | Cycles per HMMA |
|---|---:|
| One dependent accumulator chain | 24.02 |
| Two independent chains | 12.01 |
| Three independent chains | 8.01 |

Interleaving independent chains helps, but production keeps conservative
spacing (`HMMA8` and a `15`-cycle drain) because a general scheduler must model
`LDSM` operand readiness, async-copy visibility, address reuse, and observers
(stores, barriers) together. All 45 audited GEMM regions fail closed in the
experimental dependency scheduler.

**Numerics.** Measured A100 MMA lanes match this model bit for bit on finite
normal inputs (1,024/1,024 lanes per type) and across 104 special-value probes
(`f16` 33/33, `bf16` 35/35, `tf32` 36/36 in `emu/tensor.py`): per step of 8
products (4 for TF32), each product is aligned at its nominal exponent with the
FP32 accumulator, truncated toward zero 24 bits below the largest term, summed
exactly, and rounded toward zero. Special values on SM80: any NaN or invalid
`0 × inf` / `inf - inf` canonicalizes to `0x7fffffff`; subnormals and subnormal
products (`2^-130 -> 0x00080000`) are preserved without FTZ; signed-zero
cancellation yields `+0.0`; intermediate or final overflow (`>= 2^128`)
saturates to `±inf` (`0x7f800000` / `0xff800000`) while `FLT_MAX + 1.0` stays `FLT_MAX`.

## Async copy, LDSM and shared memory

The tensor pipeline is `cp.async.cg` → `commit_group` → `wait_group` → `bar.sync`
→ `ldmatrix` → `HMMA`. Async-copy completion is tracked separately from ordinary
scoreboards. `LDSM` reads its shared address asynchronously, so rewriting the
address register too early is a hazard even when PTX looks sequential. GEMM uses
a symmetric XOR swizzle that preserves `LDSM` fragment mapping and reduces bank
conflicts.

## Arithmetic

- **Division and special cases** reuse measured `ptxas` sequences with explicit register roles.
- **FCHK**: the fast division FMA residual can underflow for dividends below $2^{-102}$
  and corrupt a normal quotient; the emulator models this guard.
- **Constant 32-bit division/remainder**: multiply-high, shift, and correction,
  formally proved (`66/66` cases via Z3 + exhaustive $2^{32}$ test). Division by 7
  in a loop: `0.629 -> 0.464 ms`.
- **64-bit select and low-64 multiply**: composed from 32-bit `SEL` and
  `IMAD`/`IMAD.HI` (including unsigned high-word carry for signed products).
- **Literals**: decimal PTX literals parse as binary64 and convert at use.

## Performance gap to ptxas

On identical PTX, OA's tensor GEMM executes the same tensor instruction count as
`ptxas` but more address and control work. Nsight Compute (`ncu 2025.3.1`, CUDA 13.0)
measurements on `NVIDIA A100-SXM4-40GB`:

- **FP16 Tensor GEMM (`1024×4096×1024`)**: OA `78,048 ns` (`62.29%` tensor pipe
  active, `42.59%` wait stall, `12.70%` long-scoreboard, `216` regs) vs
  same-source `ptxas` `63,392 ns` (`72.69%`, `34.99%` wait, `231` regs) vs
  cuBLAS `GemmEx` `62,848 ns` (`72.94%`, `32.48%` wait, `220` regs).
- **FP16 Tensor GEMM (`16384×4096×4096`)**: OA `2,848,064 ns` (`80.06%` tensor
  active) vs same-source `ptxas` `2,668,896 ns` (`85.49%`) vs cuBLAS `GemmEx`
  `2,589,024 ns` (`88.15%`).

On **FP32 GEMM** (`causal_decoder-standard` LM head `516×4096×192`), `ncu` showed
`oa_fp32` initially spilled past the 128-register occupancy cliff (`130` regs,
`1` CTA/SM limit, `12.49%` warps active, `53.17%` FMA active, `170,560 ns`).
Recomputing epilogue CTA/thread coordinates after `gemm_loop` in
`modelfront/kernels_general.py` lowered registers to `126` (`2` CTAs/SM),
lifting warps active to `17.91%`, FMA active to `63.71%`, and cutting kernel time
by `19.3%` to `137,664 ns` (vs cuBLAS SGEMM `82,304 ns`, `57` regs, `83.26%` FMA).

## Hardware limits

A100 has no TMA, thread-block clusters, DPX, or FP8 tensor cores; software
substitutes must be measured as separate designs.

## Promotion rules

A backend change needs exact numerical checks, valid disassembly, resource and
occupancy limits, paired A100 timing in an independent held-out session, and
hardware counters for any claimed mechanism.

## Barriers after divergent loops

`bar.sync` requires a converged warp. Loop phases entered only at their start and
exiting only into a barrier are wrapped in `BSSY`/`BSYNC`, and shared accesses keep
at least `6` issue cycles before the next `BAR.SYNC`. Validate shared-memory kernels
on A100 after dirtying shared memory, because the functional emulator reconverges
implicitly.

## Recording new instruction forms

`tools/mine_forms.py` compiles PTX probes with `ptxas`, disassembles them, and
appends missing template keys to `specs/sm_80/arithmetic_templates.json` while
caching field maps in `specs/sm_80/synth_fieldmaps.json`.
