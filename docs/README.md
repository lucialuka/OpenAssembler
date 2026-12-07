# OpenAssembler documentation

Start with the [OpenAssembler Wiki](WIKI.md) for a map of the compiler,
workflows, verification, and repository layout.

| I want to… | Read |
|---|---|
| Install and run something | [GETTING_STARTED.md](GETTING_STARTED.md) |
| Compile my PyTorch model (inference or training) | [MODELS.md](MODELS.md) |
| Compile PTX, CUDA C/C++ or typed Python kernels | [KERNELS.md](KERNELS.md) |
| Compile and run **my own ML repository** (zero-config workflow, overrides, custom kernels) | [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md) |
| Have an AI agent adapt my repository for me | [ML_REPO_AGENT_PROMPT.md](ML_REPO_AGENT_PROMPT.md) |
| See complete example repositories | [testcases/](../testcases/) |
| Look up a command or flag | [COMMANDS.md](COMMANDS.md) |
| Know what works today, how fast it is, and what is missing | [STATUS.md](STATUS.md) |
| Understand how the compiler is built | [ARCHITECTURE.md](ARCHITECTURE.md) |
| See the A100 encoding, latency and tensor-core findings | [SM80_NOTES.md](SM80_NOTES.md) |
| See every idea that was tried and how it turned out | [RESEARCH.md](RESEARCH.md) |
| Contribute | [DEVELOPMENT.md](DEVELOPMENT.md) |

Raw measurement records that the code or experiments reference are kept in
[evidence/](evidence/); experiment drivers and results are in `exp/` and
`compiler_exp/` at the repository root.
