# Ragged EmbeddingBag coverage cycle

## Gap and proposed solution

The independent November 28 diagnosis rejects both original recommender scales
at `nn.EmbeddingBag`. `baseline-rejections.json` preserves those actual first
rejections; `baseline/` preserves the four production modules before this cycle.
The original workload mathematics, shapes, losses, AdamW settings and tolerances
are unchanged. Selected original sources are retained under `corpus/` because
the original whole-stack test directory is Git-ignored.

The candidate supports positive-size, exact-shape FP32 tables and external 1D
int64 indices/offsets with sum/mean and both terminal-offset spellings. Empty
bags produce zero; duplicate indices accumulate complete dense gradients.
Offsets are validated on the host before any native launch. Plan loading derives
and verifies the complete required domains from forward steps.

Forward threads own bag/feature pairs. Backward threads own dense table/feature
pairs, scan tokens in order and binary-search bag offsets only for matching
indices. Every output element is written. This avoids a concurrent zero-fill
region and gives a deterministic derivative, at the cost of work proportional
to vocabulary × width × tokens. Efficient sparse aggregation and the report's
original CUDA int64-conversion/FP32-atomic gaps remain separate work.

## Experiments and validation

`make_candidate.py` creates exact experimental snapshots. `install_candidate.py`
loads them in an isolated process. Production sources remain unchanged until
`promote.py` verifies the candidate proof and checks the original source bytes.

- The CPU gate checks all forward outputs and table gradients against independent
  Torch/autograd, all four storage policies, reused parameters, positional and
  keyword calls, and shape/dtype/effect/input-domain rejection cases. The complete
  candidate model regression suite passes 819 tests, including 71 focused cases.
- `offline.py` runs 16 small kernels in PTX, normal native and poisoned native
  execution, at safe and opt levels: 96 complete numerical checks with guards,
  input immutability, singleton bags, empty bags and duplicate rows.
- `hardware_gate.py` executes three changed-input native training updates for
  each original scale. Every update checks predictions, loss, full parameter
  gradients, updated parameters and both AdamW moments. Additional sum/mean
  cases exercise both offset spellings and width 35 with storage reuse. A100
  passes 140 full tensor/state checks and two independent Kineto launch audits.
- `audit.py` independently reloads all complete tensors, recaptures the unchanged
  original graphs, regenerates all emitted PTX, and compares every encoded native
  kernel and register count with the saved cubin. Source/archive hashes bind the
  final candidate and its promoted production copy.

The local environment is Python 3.12.10, Torch 2.7.1 and pytest 8.4.2. The hardware
environment uses CUDA 12.8.1, Python 3.12, Torch 2.7.1 and A100-SXM4-40GB, with
TF32 disabled. Numerical tolerance remains `rtol=2e-4`, `atol=2e-5` from the report.
Per-update wall observations in the archive include host work and are diagnostic
only, without warmup/distributions or a comparator performance claim.

## Retained attempts

The original temporary Python environment had lost its configuration and package
entry files. The first local launch logs reflect that environment failure. A
fresh isolated Python 3.12 environment was installed from the offline cache.
The first focused gate then passed 66 cases and rejected `max_norm` via the
existing capture-mutation diagnostic; its overly specific expected error text
was corrected without relaxing the semantic rejection.

The first A100 gate passes all 140 checks. A subsequent source review corrected
positional functional option indices and added four explicit positional cases.
The final hardware run uses that corrected complete snapshot. The earlier
successful archive and logs remain historical evidence. The numerical emitter
is unchanged between these runs. Failed gates and original results are retained.

The first wheel observer regenerated all native outputs successfully, then
looked up a CPU reference module that the native audit had never imported.
The corrected observer explicitly imports every inspected module before checking
that its path belongs to the extracted wheel. This changes only the observer.

## Reproduction

Run from the repository root, with Python 3.12/Torch 2.7.1/pytest installed:

```sh
python compiler_exp/ragged_embedding/run_tests.py --candidate tests/test_model*.py
python compiler_exp/ragged_embedding/offline.py --candidate
modal run compiler_exp/ragged_embedding/run_modal.py
```

The configured local proxy is disabled for the retained Modal invocation; see
the command in the session log. `hardware-*.json` records the exact source and
artifact hashes. Large zip archives remain local and Git-ignored. Native checks
and concise audit ledgers remain tracked. `promotion.json` and the production
audit bind the integrated code. The implementation contract is in
[the ragged dossier](../../docs/compiler/gaps-ragged.md).
