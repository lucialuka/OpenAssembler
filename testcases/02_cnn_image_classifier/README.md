# 02 - CNN image classifier

3×16×16 images → two `Conv2d` + ReLU + `MaxPool2d` blocks → `AdaptiveAvgPool2d(1)` → `Linear`
(10 classes), trained with cross-entropy and AdamW.

| File | Role |
|---|---|
| `model.py` | the model contract; only `Conv2d` (groups=1), pooling, ReLU, flatten and `Linear` |
| `openassembler.toml` | shapes `[[8, 3, 16, 16]]`, `loss = "cross_entropy"`, AdamW, 3 verified steps |
| `kernels/conv.py` | `depthwise_conv3x3` (an operator the model route cannot compile), `channel_affine_relu` |
| `kernels/pool.py` | `global_avg_pool` (one 64-thread block per image-channel plane) |
| `kernels/head.py` | `softmax_xent_rows` (uses `exp`/`log`, int32 labels), `argmax_rows` (int32 output) |
| `launch/inference_tail.json` | a 5-kernel pipeline over NCHW data and a classifier head, with an explicit integer label list |
| `train.py` | plain PyTorch loop on the CPU, ignored by OpenAssembler |

```text
compile . --backend modal --verify
compile . --frontend native --backend modal --verify --out-dir output/kernels
run . --backend modal --verify-application
run . --out-dir output/kernels --spec launch/inference_tail.json --backend modal
```

Things this example demonstrates: 4-D data indexed by hand (NCHW), `int32` array parameters,
nested constant-bound loops with boundary checks, `while` loops that stride over a plane, and
integer buffers initialised from a list in a launch spec. The depthwise kernel is the typical
reason a repository has a custom kernel: grouped/depthwise convolution is on the "not
supported" list of the model route, so the model uses a dense convolution and the depthwise
kernel stays a standalone kernel.
