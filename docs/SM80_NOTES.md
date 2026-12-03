# SM80 hardware and encoding notes

What OpenAssembler learned about A100 machine code by treating NVIDIA's tools as
black boxes: compiling varied PTX with ptxas, flipping bits, disassembling with
nvdisasm, and timing on real A100s. Each value below holds for the tested forms;
none is a complete A100 specification. Raw data lives in `specs/sm_80`,
`corpus/sm_80` and `docs/evidence/`.

## Method

- **Corpus**: 541 standalone PTX forms, 13,816 observed instructions, 88 opcode
  families. A 137-seed bit-flip campaign mutated 128-bit words to find fields.
- **Acceptance gate** for any encoding: PTX parses → emulator gives the expected
  result → encoder produces a word → nvdisasm accepts the container → words match
  where support is claimed → A100 output and canaries pass.
- **Rule**: never re-encode from disassembly text alone. One `ISETP` immediate form
  has bits that nvdisasm does not print but that change execution, so templates
  keep every observed bit.
- NVIDIA binaries are never decompiled or redistributed; the CUDA toolkit is
  fetched by the user (`env/fetch_cuda.sh`).

## Instruction word

Each instruction is 128 bits. Common fields (meaning depends on the opcode):

| Bits | Field |
|---|---|
| 0–8 | Opcode |
| 9–11 | Operand form (register / immediate / constant bank / uniform register) |
| 12–14, 15 | Guard predicate (7 = always), negation |
| 105–108 | Stall cycles |
| 109 | Yield (active low: 0 lets the warp switch) |
| 110–112 | Write scoreboard |
| 113–115 | Read scoreboard |
| 116–121 | Wait mask (scoreboards to wait on) |
| 122–125 | Operand reuse cache flags |

nvdisasm rejects no-yield (bit 109 = 1) with stall 0 or 12–15. The encoder
range-checks every field before packing, which closed a class of silent
truncations that produced a different valid instruction.

**Special registers** (`S2R` source field, bits 72–79): `SR_LANEID` 0x00,
`SR_VIRTID` 0x03, `SR_TID.X/Y/Z` 0x21–0x23, `SR_CTAID.X/Y/Z` 0x25–0x27,
`SR_SMEMSZ` 0x32, `SR_EQMASK` 0x38, `SR_LTMASK` 0x39, `SR_GEMASK` 0x3C,
`SR_VIRTUALSMID` 0x43, `SR_CLOCKLO` 0x50. `%ntid.*` and `%nctaid.*` are read
from constant bank `c[0x0]` at offsets 0x0–0x14; kernel parameters start at
`c[0x0][0x160]`.

## Cubin container

A cubin is an ELF file with per-kernel `.text` sections, symbols, parameter
metadata (`.nv.info`) and resource declarations. OA keeps a ptxas-built container
for the same PTX, replaces only owned `.text.<kernel>` sections, fixes
exit-related offsets and sets the register count in both `.nv.info` locations.
The declared count must cover the highest written register (measured by a
register-count sweep). Unsupported ELF layouts fail; this is not a CUDA linker.

## Scalar latencies and scoreboards

Corrected 42-case A100 sweep, minimum safe distances for the tested pairs:

| Dependency | Cycles |
|---|---:|
| Same-pipe ALU/FMA → ALU/FMA | ~4 |
| Cross-pipe | ~5 |
| Predicate definition → `SEL` | ~4 |
| Predicate definition → guarded instruction or branch | ~13 |
| `BAR` in code with `LDS/STS.64` | ≥ 6 issue gap (a 1-cycle model corrupted 64-bit exchanges) |

Variable-latency operations (memory, some conversions) use scoreboards. A later
write to a register that an in-flight instruction still reads must wait for that
read (write-after-read); dropping that edge gives shorter but wrong code. A
scoreboard slot must retire before reuse.

**Convergence.** Conditional writers before a CTA barrier failed 64 of 768 A100
launches until the scheduler inserted a `BSSY`/`BSYNC` pair for forward regions
that all reach the same next barrier. The emulator's implicit reconvergence cannot
detect this; hardware runs are required.

**Lesson**: a scheduler that matched mined control fields on probes produced
invalid SASS on ordinary kernels. A passing probe does not make an arbitrary
reordering legal.

## Tensor cores (HMMA)

Clocked `%clock64` probe, empty loop subtracted:

| Pattern | Cycles per HMMA |
|---|---:|
| One dependent accumulator chain | ~24 |
| Two independent chains | ~12 |
| Three independent chains | ~8 |

Interleaving independent chains helps, but production keeps conservative
spacing (HMMA8 and a 15-cycle drain) because a general scheduler must also model
LDSM operand readiness, async-copy visibility, address reuse and observers
(stores, barriers) together. All 45 audited GEMM regions still fail closed in the
experimental dependency scheduler.

**Numerics.** Measured A100 MMA lanes match this model bit for bit on finite
normal inputs (1,024/1,024 lanes per type): per step of 8 products (4 for TF32),
each product is aligned at its nominal exponent together with the FP32
accumulator, truncated toward zero 24 bits below the largest term, summed exactly
and rounded toward zero (`emu/tensor.py`). Inf/NaN/subnormal behavior is a
hypothesis.

## Async copy, LDSM and shared memory

The tensor pipeline is `cp.async.cg` → `commit_group` → `wait_group` → `bar.sync`
→ `ldmatrix` → `HMMA`. Async-copy completion is tracked separately from ordinary
scoreboards. LDSM reads its shared address asynchronously, so rewriting the
address register too early is a hazard even when the PTX looks sequential. Some
`DEPBAR` threshold changes pass and others fail; a passing barrier probe is not a
reason to remove a dependency. The GEMM uses a symmetric XOR swizzle that keeps
the LDSM fragment mapping and reduces bank conflicts.

## Arithmetic

- **Division and special cases** reuse measured ptxas sequences with register
  roles and exceptional paths made explicit.
- **FCHK**: the fast division path's FMA residual can underflow for dividends
  below 2^-102 and corrupt a normal quotient; the emulator models this guard
  (the earlier [-125, 126] range was wrong).
- **Constant 32-bit division/remainder**: multiply-high, shift and correction,
  proven for its domain (17 divisors surveyed). Division by 7 in a loop: 0.629 →
  0.464 ms.
- **64-bit select and low-64 multiply** are composed from existing 32-bit `SEL`
  and `IMAD`/`IMAD.HI` words; the unsigned high-word carry is needed even for
  signed products.
- **Literals**: decimal PTX literals must be parsed as binary64 and then
  converted at use; converting directly to f32 has a real rounding counterexample.

## Performance gap to ptxas

On the same PTX, OA's tensor GEMM executes the same number of tensor
instructions as ptxas but more address and control work. FP16 1024×4096×1024:

| Method | Dynamic instructions | Tensor active | Long-scoreboard stall |
|---|---:|---:|---:|
| OA, direct pointers + early advance | 4.37 M | 62.0% | 12.8% |
| Same-source ptxas | 3.23 M | 72.1% | 9.2% |
| cuBLAS GemmEx | 5.42 M | 73.1% | 1.8% |

The target is overlapping tensor, memory and observer work without adding scalar
overhead, not issuing more HMMA. Measured GEMM policies (tile 64 with
copy-address reuse, direct pointers, Morton order) improve OA's own reference
1.03–2.46× but do not close the gap on any of the 42 contracts.

## Hardware limits

The A100 has no TMA, thread-block clusters, DPX or FP8 tensor cores. No compiler
flag enables them; software substitutes must be measured as separate designs.

## Promotion rules

A backend change needs exact numerical checks, valid disassembly, resource and
occupancy limits, paired A100 timing in an independent held-out session, and
counters for any claimed mechanism. Keep the conservative fallback outside the
measured contracts, and never swap in a new winner after seeing held-out results.

## Barriers after divergent loops (a hardware-only failure)

`bar.sync` is aligned: a warp must reach it converged. A phase that contains a loop
with per-thread trip counts (`for (j = tid; j < n; j += blockDim.x)` before
`__syncthreads()`) leaves the warp split. ptxas wraps such a phase in
`BSSY`/`BSYNC`; OA only did so for branch-only (acyclic) phases. On an A100 the
barrier then released other warps before the late half of the warp had stored to
shared memory, and they read whatever the previous kernel had left there: a CUDA C
block softmax returned wrong rows only when it was the first kernel after a GEMM,
deterministically, and the emulator (which reconverges implicitly and has no
memory latency) agreed with the interpreter. Filling shared memory with garbage in
a preceding kernel (`run --spec` with two steps) made every row fail and exposed
it. Loop phases that are entered only at their start and leave only into the
barrier are now reconverged like ptxas does, and a shared load/store keeps at
least 6 issue cycles before the next `BAR.SYNC` (ptxas leaves 4+).

**Lesson**: a kernel that passes `--verify` can still be wrong on hardware when it
depends on convergence or latency; check shared-memory kernels on the A100 after
dirtying shared memory, and against an independent reference.

## Recording new instruction forms

`tools/mine_forms.py` compiles PTX probes with ptxas, disassembles them and appends
every instruction whose template key (mnemonic, modifiers, operand kinds) the
encoder lacks to `specs/sm_80/arithmetic_templates.json`, copying the observed
words unchanged. Field maps are cached in `specs/sm_80/synth_fieldmaps.json`, so
encoding needs no toolkit afterwards. Forms ptxas never emits (for example
`FSETP.LTU` with an immediate, because ptxas swaps operands) are avoided in
instruction selection rather than synthesized.
