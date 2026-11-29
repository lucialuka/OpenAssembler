# Coverage improvements from the independent whole-stack diagnosis

The November 28 report finds original model rejections at `chunk`, `rsqrt`,
subtraction and `EmbeddingBag`. Independent probes also identify division,
negation, square roots, SiLU, splitting, slicing and large-vocabulary
cross-entropy. This cycle targets the shared algebra/indexing foundations used
by forecasting, geometric attention and token decoding.

## Gap and candidate

`baseline.json` retains eight actual original-source rejections at both report
scales. The original report and workloads are preserved. Frozen graph/kernel/
reference sources are in `baseline/`. `make_candidate.py` produces three exact
candidate modules. `install_candidate.py` loads those modules in an isolated
process, and `kernels_coverage.py` holds the new emitted primitives.

The candidate lowers subtraction, negation, square and SiLU into existing typed
FP32 operations. Native divide and root kernels supply explicit derivatives.
Basic integer/slice/None/ellipsis indexing and chunk/split materialize contiguous
copies. Their derivatives scatter into independent zero-filled buffers, followed
by the existing graph accumulation rules. This preserves reuse and overlap of
read-only source expressions without introducing writeable aliases.

Large-vocabulary CE uses lane-strided loops for the row maximum, stable
exponential sum and gradient. Each warp owns a row and retains constant register
storage as vocabulary width grows. Existing label validation, loss scaling,
finite-value assumptions and element bounds remain required. Existing CE kernels
for up to 1,024 classes retain their emitted source.

## Experiments

- `cpu_gate.py` compares independent eager forward/backward values for ten
  operator probes and the six original forecasting/geometric/decoder cases.
- `run_tests.py` checks typed/effect/shape negatives, partial chunks and split
  sections, broadcast gradients, reused slices and both storage planner policies.
- `offline.py` checks every input/output byte and memory guard around 102
  PTX/normal/poisoned native executions, including 1,025/2,048/4,096 classes.
- `run_modal.py` transports exact candidate snapshots and unchanged model source
  to A100. The gate performs three changed-input training updates per original
  case and checks predictions, loss, input/parameter gradients, parameters and
  AdamW moments against CPU eager Torch. Profiler ownership is checked separately.

The initial hardware attempt passed the small forecasting training checks before
its profiler observer omitted a required non-scalar gradient seed. Its report,
archive and `first-hardware-gate.py` remain retained. The corrected observer supplies
an explicit seed and reruns all cases. Tolerances remain those of the original
whole-stack experiment, `rtol=2e-4` and `atol=2e-5`.

The first candidate regression loader retained old package exports and exception
classes after installing source snapshots. Its failed logs remain. Production
regressions run in fresh processes. Existing capability rejection tests need
explicit updates when the corresponding positive coverage is admitted.

Ragged EmbeddingBag, the CUDA int64/FP32-atomic backward path, general dynamic
shapes, RNG/dtype expansion and performance remain independent work. The original
benchmark timing tables are historical observations. This experiment measures
correctness and native ownership.


## Promoted results

The implementation is in production after independent candidate validation.
`promotion.json` binds the exact three modified modules, new primitive emitter
and test contract updates. Fresh production model regression passes 748 tests,
including 65 focused coverage tests.

The second hardware observer completed all six original model cases and 318
full-state checks before attempting primitive poisoning ahead of initialization.
The independent audit accepts only that explicitly complete model region and its
six profiler audits. The successful `primitives-20261128T151821Z.json` supplies
all 30 supplementary checks. Current matrix selection changed during the run,
so `current-20261128T152125Z.json` reruns the affected standard forecasting case
with 57 additional checks. Its code replaces that case in current native audit
comparisons. The union reproduces 415 exact current native outputs and retains
all historical outcomes. `production-audit-*.json` contain the independent proofs.

The original source graph is regenerated and compared with each retained plan.
Two final frontend validation changes preserve these original plans: literal
strings cannot acquire tensor output roles, and Tensor.split accepts its standard
`split_size` keyword. Supplementary A100 tests include the keyword tuple output.

The original whole-stack source directory is ignored by the repository. Exact
selected source copies are retained in `corpus/` for review. Production imports
no experiment files. Historical benchmark timings are not rerun or relabeled by
this correctness/coverage cycle.

The final `validation.json` binds 748 production model tests, 65 focused tests,
102 independent offline executions, all three production audits and the installed
wheel. The wheel preserves 132 source identities and all 415 native outputs.
Documentation checks pass.
