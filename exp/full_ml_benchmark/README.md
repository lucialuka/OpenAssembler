# Whole-repository benchmark

This benchmark runs ten PyTorch repositories through OpenAssembler, PyTorch
eager, and PyTorch with Inductor. Six fixtures come from the [whole-stack
suite](../model_perf/whole_stack_source/PROTOCOL.md). The four models here
cover depthwise convolution, a decoder-only language model, a vision
transformer and a model that registers its own kernels.

Run from the repository root on an NVIDIA A100 with CUDA build tools and
PyTorch with Inductor and Triton available. Start with a single workload.

```bash
PYTHONPATH=. python -m exp.full_ml_benchmark.repos.bench_repos \
  --repos cnn_energy --scales large --modes training \
  --samples 9 --warmups 3 --out-dir /tmp/oa-cnn-energy-training
```

Omit `--repos` to run all ten fixtures. Choose `small`, `standard`, or `large`
scales and `inference` or `training` modes. `--resume --retry-failed` reuses
completed results and runs failed cases again. Use a separate output directory
when comparing compiler revisions.

Each candidate has a cold-build record. Warm results include CUDA event and
synchronized wall times from randomized samples. TF32 is disabled. Training
uses equivalent optimizer settings. The Inductor arm compiles the model and
its backward while its optimizer runs through PyTorch. A case that fails
capture, correctness or timing stays in the JSON with a failure reason.
The training check validates BatchNorm running buffers and compares integer
counters exactly after each of three steps.
Read `repos_results.json` for raw timings and trial order, and `repos_summary.md`
for the comparison table. See the [A100 branch review](../triton_parity/a100_review/README.md)
for prior measurements and the conventions used for reporting parity.
