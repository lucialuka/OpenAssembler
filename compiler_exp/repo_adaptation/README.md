# Repository compatibility tests

The five repositories in [corpus/](corpus/) exercise model discovery and the
native compile and replay commands. The test copies each repository into a
temporary directory, uses the discovered training configuration, checks that
the source still has no OpenAssembler configuration, and compares the build and
replay against the CPU reference. It also checks the reports for vendor compute
and for GPU code generation during replay. A sixth test creates a DataLoader
training repository with gradient clipping. [Test harness](../../tests/test_arbitrary_repos_modal.py)

| Repository | Compatibility exercised |
|---|---|
| `nanogpt_tiny` | Dataclass configuration, optional targets, dropout, causal masks and embedding lookup |
| `resnet_tiny` | BatchNorm, in-place ReLU, residual updates, padding and a training script |
| `mha_gqa_transformer` | Multihead attention, grouped-query attention, RMSNorm and a `SimpleNamespace` config |
| `hf_style_model` | Optional attention masks, dictionary outputs and cross-entropy with ignored labels |
| `custom_ext_repo` | A CUDA extension translation unit and custom autograd functions |

Run on a Linux host with an A100, CUDA tools, and PyTorch installed.

```sh
OPENASSEMBLER_TEST_A100_BACKEND=local python -m pytest -q tests/test_arbitrary_repos_modal.py
```

Set `OPENASSEMBLER_TEST_A100_BACKEND` to `modal` or an SSH backend alias to
exercise the same workflow remotely. The `OPENASSEMBLER_RUN_MODAL=1` setting
continues to select Modal.

These fixtures exercise common repository patterns with small fixed shapes. Use
your model's representative batch shapes, precisions and inputs for acceptance
testing. [Engineer guide](../../docs/guides/ML_REPO_GUIDE.md)
