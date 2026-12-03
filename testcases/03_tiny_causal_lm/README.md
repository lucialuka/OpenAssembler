# 03 - Tiny causal language model

A 2-layer decoder-only transformer (vocabulary 64, width 32, 2 heads, sequence 16, batch 4):
token embedding + learned positions, pre-LayerNorm causal self-attention, GELU MLP, LayerNorm and
an output head; trained for next-token prediction with cross-entropy and AdamW.

| File | Role |
|---|---|
| `model.py` | the model contract; int64 token input, `scaled_dot_product_attention(is_causal=True)`, no bias on the fused qkv projection |
| `openassembler.toml` | shapes `[[4, 16]]`, `input_dtypes = ["i64"]`, `input_ranges = [[0, 64]]`, cross-entropy, AdamW, 4 verified steps |
| `kernels/embed_norm.py` | `embedding_gather` (int32 token ids), `rmsnorm_rows` (block per row, **64 threads**) |
| `kernels/attention.py` | `rope_apply` (rotary embeddings), `causal_softmax_rows` (block per row, **32 threads**) |
| `kernels/swiglu.cu` | `swiglu`, a CUDA C kernel (`extern "C"`, compiled via `nvcc --ptx`) |
| `launch/decoder_ops.json` | a 5-kernel pipeline: gather → norm → rope → softmax → swiglu |
| `train.py` | plain PyTorch loop on the CPU, ignored by OpenAssembler |

```text
compile . --backend modal --verify
compile . --frontend native --backend modal --verify --out-dir output/kernels
run . --backend modal --verify-application
run . --out-dir output/kernels --spec launch/decoder_ops.json --backend modal
```

Things this example demonstrates: an integer-input model (`input_dtypes`/`input_ranges`), a
learned `nn.Parameter` positional table, strided `while` loops with two shared-memory
reductions in one kernel (max, then sum), a Python and a CUDA C kernel in the same `kernels/`
folder, and why the fused qkv projection has no bias (a key bias has an exactly zero gradient,
and Adam turns that numerical noise into random updates that make `--verify` fail).
