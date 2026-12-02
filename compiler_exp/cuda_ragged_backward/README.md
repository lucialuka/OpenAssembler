# Original CUDA ragged backward coverage cycle

## Gap and candidate

The independent whole-stack report first rejects original CUDA embedding-bag
backward at `cvt.rn.f32.s64`. Its separate scalar audit identifies `neg.s64`,
`not.b64` and `atom.global.add.f32`. `baseline-rejections.json` preserves the
first failure at all four levels; `corpus/` retains unchanged CUDA and diagnostic
PTX. No offset contract is narrowed at the source boundary.

The candidate connects recovered SASS encodings to full-width signed/unsigned
int64-to-FP32 conversion with RN/RZ rounding, wrapping wide unary operations,
and GPU-relaxed global FP32 atomic addition/reduction. Reductions emit the
returning atomic with an unused internal result. Other scopes, ordering,
shared/noftz and floating types remain unsupported.

`make_candidate.py` freezes four production modules and creates isolated
candidates. Production imports no experiment source. Promotion checks unchanged
baseline bytes and exact independently audited source hashes.

## Experiments and results

- `fixtures.py` supplies integer-only conversion rounding, arbitrary-precision
  wrapping, full buffers and independent atomic linearization checks. Contention
  uses exactly representable quarter/half increments. Special values cover
  signed-zero/subnormal behavior, infinities, overflow and NaN class; old-value
  returns preserve raw bits.
- `offline.py` runs 312 complete PTX/normal/poisoned numerical checks at safe,
  mined, sched and opt levels, with guards and input immutability.
- `hardware_gate.py` compares original-source ptxas with all four OA levels on
  A100: 390 scalar/atomic launches and 24 original backward regions. Both source
  forms and scales, two changed inputs, and OA safe/opt plus ptxas controls retain
  complete zeroing and full gradient comparison against independent FP64.
- `audit.py` rechecks all 414 raw before/after runs, original source identities,
  full mathematical expectations and every native word/register count across
  40 OA binaries. Large local archives are Git-ignored; compact ledgers and
  exact source snapshots are retained.

Hardware uses A100-SXM4-40GB, Python 3.12, Torch 2.7.1 and CUDA 12.8.1. Local
tests use Python 3.12.10/Torch 2.7.1/pytest 8.4.2. Original gradient tolerances
remain `rtol=2e-4`, `atol=2e-5`. No benchmark ratio is claimed.

## Retained failures and corrections

The first A100 run fails scheduled int64 conversion after 19 successful runs.
Safe/mined and ptxas pass, as does native software execution. The corrected
scheduler adds a read scoreboard specifically for wide `I2F`, protecting both
source halves until asynchronous collection. The second A100 run passes all
414 launches. Final reference tightening explicitly rejects unmodeled floating
scopes/noftz forms, with a fresh complete hardware run.

The first focused gate expected raw64 floating literals to reject after the
parser had already normalized their use type. Those two invalid controls were
replaced with invalid vectors, preserving parser semantics. Separate reference
controls cover noftz/shared/system/generic atomic cases directly.

An initial suite observer copied tests into a temporary directory and lost
repository-relative fixtures. A second collected Git-ignored transported tests
with duplicate module names. Both collection failures remain. The corrected
observer uses real maintained paths, excludes ignored whole-stack archives,
and stages one stale rejection in memory. Original CUDA/PTX have their separate
hardware gates above.

The optional exhaustive sweep was stopped deliberately after 1,802 passing
tests and 393 seconds in unchanged rational-arithmetic controls, consistent
with the request to finish quickly. That is an interrupted run, not a full-suite
pass. The completed production gate covers 917 relevant admission, wide-scalar,
atomic, ordering and new regression cases. All 122 new cases pass independently.
The previous model A100 archive also reproduces all 110 native outputs exactly.
The wheel gate checks 129 packaged Python sources and regenerates all 40 new
native binaries. `validation.json` binds the completed gates separately from
the interrupted optional sweep.

Online documentation tooling was temporarily unavailable. Direct retrieval of
the official NVIDIA PTX specification succeeded after disabling the local proxy.
`ptx-reference.json` retains its source hash and relevant context.
`recovered-encodings.json` retains existing instruction/word observations.

## Reproduction and integration

From the repository root with the supported Python environment:

```sh
python compiler_exp/cuda_ragged_backward/run_tests.py --candidate tests/test_backend_atomics.py tests/test_backend_atomic_ordering.py tests/test_backend_wide.py tests/test_backend_contracts.py
python compiler_exp/cuda_ragged_backward/offline.py --candidate
modal run compiler_exp/cuda_ragged_backward/run_modal.py
```

`hardware-*.json` binds transported sources and archive hashes.
`candidate-audit.json`, `promotion.json` and the production audit bind integrated
code. The supported contract and remaining limits are in the
[CUDA ragged dossier](../../docs/compiler/gaps-cuda-ragged.md). This closes the
report's four concrete backward rejection points; the 51-gap program, automatic
custom-op integration and broader floating atomics remain open.
