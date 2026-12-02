# CUDA ragged backward scalar coverage

## Summary and status

Implemented on A100/SM80, December 1, 2026. The native backend admits the exact
wide conversion, unary and FP32 atomic forms that blocked the original CUDA
embedding-bag backward. Both unchanged CUDA source and frozen diagnostic PTX
pass full table-gradient checks at both original scales. The historical
whole-stack diagnosis retains its original unsupported rows.

## Supported contract

| PTX form | Native behavior |
|---|---|
| `cvt.rn.f32.s64/u64` | Full signed/unsigned int64 conversion to FP32, nearest-even rounding |
| `cvt.rz.f32.s64/u64` | Full signed/unsigned int64 conversion to FP32, rounding toward zero |
| `neg.s64` | Wrapping two's-complement negation, including the minimum signed integer |
| `not.b64` | Bitwise complement of both halves |
| `atom.global.add.f32`, `atom.relaxed.gpu.global.add.f32` | GPU-relaxed FP32 atomic addition, returning the original raw 32 bits |
| `red.global.add.f32`, `red.relaxed.gpu.global.add.f32` | Same FP32 addition effect without a returned value |

Wide sources may be registers, scalar parameters or integer literals. Copies,
in-place destinations, predication and inactive tails retain their value
semantics. Conversion sources occupy aligned register pairs.

Global FP32 atomic addition rounds each update to nearest and flushes subnormal
inputs/results to signed zero, following NVIDIA's
[PTX atomic contract](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom).
Old-value returns preserve the original memory bits, including subnormal and
NaN payloads. NaN result payloads need not match one canonical encoding.
Contended floating accumulation has no fixed inter-thread order. Tests use
exactly representable increments for independent old-value linearization checks
and fixed tolerances for full ragged gradients.

Addresses must be valid, naturally aligned four-byte global locations. Literal
offsets must be divisible by four. Updates remain side effects when their
destination is unused. FP32 sources use registers or floating literals, subject
to the existing parser use-type conversion rules. No-return reductions use the
recovered returning atomic with an unused internal result.

## Source-lifetime repair

The initial A100 gate passed safe/mined conversion checks and failed the scheduled
variant, while all three software execution modes passed. Wide `I2F` reads its
source asynchronously. A later instruction could reuse the upper source register
before collection; the write scoreboard protected only the conversion result.

The scheduler now adds a read scoreboard specifically to `I2F.S64/U64`, covering
both source registers. Later overwrites wait for it. The corrected A100 gate
passes every optimization level. Existing 32-bit conversion scheduling is
unchanged. The failed archive and corrective regression are retained in the
[experiment](../../compiler_exp/cuda_ragged_backward/README.md).

## Validation

The candidate uses existing recovered `I2F.S64/U64`, `LOP3`, carry-add and
`ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU` encodings. The
[encoding observations](../../compiler_exp/cuda_ragged_backward/recovered-encodings.json)
bind the original corpus words. No encoder table or field was guessed or changed.

Independent gates cover 312 full PTX/native/poisoned numerical executions across
all four optimization levels, and 414 A100 OA/ptxas launches. Cases include
conversion ties/extrema, values above 32/53 bits, parameter/immediate sources,
predication, aliases, inactive tails, positive/negative subnormals, infinities,
NaNs, signed zero and inter-CTA atomic contention.

The A100 total includes 24 complete original backward regions: original CUDA
and frozen PTX, both original scales, two changing inputs, OA safe/opt and
same-source ptxas controls. Int64 inputs are preserved. Every run initializes
the full output table, compares every gradient element against independent
FP64 accumulation, and checks input immutability and guards. The original
`rtol=2e-4`, `atol=2e-5` remain. No new performance ratio is claimed.

Independent auditing reloads all 414 raw runs and compares all 40 OA native
binaries/register counts with locally regenerated output. Production copies
are bound to audited source hashes before promotion. One stale FP32-add
rejection becomes an unsupported `.noftz` rejection; numerical checks retain
their original expectations.

## Limitations and implementation

FP32 shared atomics, acquire/release FP32 forms, system/CTA scopes, `.noftz`,
FP64 atomics and other floating atomic operations remain rejected. Conversion
round-up/down and FP64 results remain outside this extension. The PTX reference
also rejects floating atomic semantics outside the four admitted global forms.
General memory safety, arbitrary concurrent ordering and efficient sparse
aggregation retain their separate gaps.

[Admission](../../openassembler/backend/contracts.py),
[selection](../../openassembler/backend/ra.py),
[scheduling](../../openassembler/backend/compile.py),
[PTX reference](../../openassembler/ptx/semantics.py) and
[regressions](../../tests/test_ragged_scalars.py) own the production behavior.
The [model EmbeddingBag route](gaps-ragged.md) remains a separate deterministic
dense lowering; this extension makes the original custom CUDA derivative usable.
