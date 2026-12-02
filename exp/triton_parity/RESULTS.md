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
