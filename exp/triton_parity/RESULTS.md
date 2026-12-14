# Whole-stack parity: OpenAssembler vs eager PyTorch vs Inductor/Triton

One Modal A100-40GB per run; each case runs `exp/model_perf/whole_stack_source/gpu_worker.py`
unchanged. Times are µs per step measured in the same worker; `ind/oa` > 1 means OA is faster.
Raw run directories (`runs/`) are git-ignored; regenerate with:

```sh
python -m modal run exp/triton_parity/run_modal.py --label final --cases all --env OA_PROFILE_HOST=1,OA_COVERAGE_SMOKE=1
python exp/triton_parity/summarize.py exp/triton_parity/runs/<run>
```

`OA_PROFILE_HOST=1` adds host-enqueue timing and an 8-step CUDA-graph vs direct-launch bit-exactness
check per case; `OA_COVERAGE_SMOKE=1` runs `coverage_smoke.py` (new operators trained on the GPU and
compared with the CPU reference).

The wider benchmark review adds large shapes and separates branch results from
follow-up A100 measurements. [Benchmark review](a100_review/README.md)

## Genuine A100-40GB / CUDA 13.0 (`stage3`, 2026-12-07)

Colab `NVIDIA A100-SXM4-40GB` (driver `580.82.07`, CUDA `13.0.88`, PyTorch `2.14.1+cu130`, Triton `3.8.0`).
All **12/12** cases pass after adding runtime-length `tokens` parameter support for `EmbeddingBag`
(`ragged_recommender`) and dropping FP32 `tiled_gemm` registers from `130` to `126` (`causal_decoder-standard`
inference improved from `378 µs` earlier in the same session to `349 µs`, beating Inductor `1.49×`):

```text
case                               oa                train oa/eager/ind (us)  ind/oa        infer oa/eager/ind (us)  ind/oa
causal_decoder-small               passed                     1086/3292/2936    2.70                    147/583/506    3.44
causal_decoder-standard            passed                     1744/3652/3359    1.93                    349/612/518    1.49
cnn_energy-small                   passed                      437/1657/1803    4.13                    114/367/490    4.31
cnn_energy-standard                passed                      648/1752/1963    3.03                    143/381/519    3.63
gated_forecaster-small             passed                      526/2109/2339    4.45                    100/222/345    3.46
gated_forecaster-standard          passed                      533/1947/2224    4.17                    101/196/323    3.19
geometric_attention-small          passed                      433/1614/1536    3.55                    108/326/360    3.35
geometric_attention-standard       passed                      516/1642/1635    3.17                    133/339/371    2.79
ragged_recommender-small           passed                      873/2231/2672    3.06                    332/237/449    1.35
ragged_recommender-standard        passed                     8566/2571/3212    0.37                    355/235/425    1.20
residual_regression-small          passed                      375/1452/1796    4.79                    103/230/375    3.63
residual_regression-standard       passed                      440/1410/1750    3.98                    138/237/387    2.81
```

## Final (`final2-20261202T113816Z`)

```text
case                               oa                train oa/eager/ind (us)  ind/oa        infer oa/eager/ind (us)  ind/oa
causal_decoder-small               passed                      738/2273/2033    2.76                    124/511/385    3.10
causal_decoder-standard            passed                     1583/2354/2091    1.32                    357/420/339    0.95
cnn_energy-small                   passed                      352/1323/1444    4.10                     85/269/382    4.52
cnn_energy-standard                passed                      586/1310/1428    2.44                    131/280/422    3.22
gated_forecaster-small             passed                      337/1428/1531    4.55                     70/152/219    3.13
gated_forecaster-standard          passed                      369/1456/1595    4.33                     77/153/218    2.84
geometric_attention-small          passed                      327/1440/1238    3.79                     78/270/265    3.40
geometric_attention-standard       passed                      489/1481/1375    2.81                    122/275/270    2.21
ragged_recommender-small           unsupported                    -/1659/1883       -                      -/172/272       -
    error: exp/model_perf/whole_stack_source/repos/ragged_recommender/model.py:14 in forward: unsupported native model node %embedding : [num_users
ragged_recommender-standard        unsupported                    -/1687/1925       -                      -/167/262       -
    error: exp/model_perf/whole_stack_source/repos/ragged_recommender/model.py:14 in forward: unsupported native model node %embedding : [num_users
residual_regression-small          passed                      256/1092/1281    4.99                     78/185/279    3.57
residual_regression-standard       passed                      379/1094/1319    3.48                    127/188/270    2.14
```

Graph replay matched direct launches bit-for-bit in every case (6 graphed steps each).
Forward host enqueue for causal_decoder-small (24 launches) went 429 µs (first host profile) → 194 µs (per-phase graphs) → 155 µs (device-side index checks) → 52 µs (guarded forward fast path).

## Baseline before this work (`baseline-20261202T095635Z`)

```text
case                               oa                train oa/eager/ind (us)  ind/oa        infer oa/eager/ind (us)  ind/oa
causal_decoder-small               passed                     5296/2375/2122    0.40                   1233/411/332    0.27
causal_decoder-standard            passed                    10008/2406/2166    0.22                   6065/473/440    0.07
cnn_energy-small                   passed                     2190/1305/1430    0.65                    459/269/382    0.83
cnn_energy-standard                passed                     4610/1314/1432    0.31                   1380/280/421    0.31
gated_forecaster-small             passed                     2675/1465/1563    0.58                    338/152/215    0.64
gated_forecaster-standard          passed                     2658/1471/1607    0.60                    344/151/213    0.62
geometric_attention-small          passed                     2295/1537/1466    0.64                    567/269/269    0.48
geometric_attention-standard       passed                     2153/1417/1311    0.61                    597/269/267    0.45
ragged_recommender-small           unsupported                    -/1658/1880       -                      -/172/279       -
    error: exp/model_perf/whole_stack_source/repos/ragged_recommender/model.py:14 in forward: unsupported native model node %embedding : [num_users
ragged_recommender-standard        unsupported                    -/1775/2038       -                      -/172/270       -
    error: exp/model_perf/whole_stack_source/repos/ragged_recommender/model.py:14 in forward: unsupported native model node %embedding : [num_users
residual_regression-small          passed                     1645/1079/1243    0.76                    310/182/267    0.86
residual_regression-standard       passed                     1652/1107/1321    0.80                    351/191/273    0.78
```
