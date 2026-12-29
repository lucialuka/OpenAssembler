# Getting started

## Install

Homebrew on macOS or Linux installs OpenAssembler with its own Python 3.12,
compiler data, and the Modal client. No virtual environment or source checkout
is needed:

```sh
brew tap lucialuka/openassembler https://github.com/lucialuka/OpenAssembler
brew install lucialuka/openassembler/openassembler
openassembler --version
```

The tap URL is needed because OpenAssembler is not in `homebrew/core`. The
formula pins a source commit with a checksum; `brew test lucialuka/openassembler/openassembler`
verifies that the encoder loads.

Start the interactive shell with `openassembler`. At its prompt, type commands
without the `openassembler` prefix (`compile`, `run`, `cnr`, `inspect`, `help`),
press Tab to complete, and `exit` to leave. In your own ML repository, omitting
the path uses the current directory. Your project's Python environment can stay
active; OpenAssembler uses its own.

## Update

```sh
openassembler update --check   # check whether a newer version is available
openassembler update           # install it
```

`openassembler update` upgrades the Homebrew formula that is actually installed
(`openassembler` from homebrew-core, or `lucialuka/openassembler/openassembler`
from the custom tap). The same command updates a source Git checkout.

## Choose where work runs

Pass one `--backend` value per command:

| Backend | Use when | Needs |
|---|---|---|
| `modal` | No local NVIDIA GPU | `modal setup` once (default GPU request `A100-40GB`) |
| `user@host` or an SSH alias | You have an A100 machine | Noninteractive SSH; on the host: Python 3.12+, CUDA 12.8+ tools to compile, driver + A100 to run, compatible PyTorch for models |
| `local` | You are on a Linux A100 host | CUDA tools to compile; driver + A100 to run |

> [!NOTE]
> On macOS, local compilation runs inside a Colima Linux VM, while GPU execution requires `--backend modal` or SSH:
> ```bash
> brew install colima
> colima start
> openassembler-fetch-cuda
> openassembler-cuda ptxas --version
> ```

Keep sources inside Colima's mounted home directory. Check an SSH host with
`ssh -o BatchMode=yes HOST 'python3 --version; nvidia-smi; ptxas --version'`;
keys, ports, and jump hosts belong in `~/.ssh/config`.

Remote builds upload the repository (Git-ignored files, symlinks, environments,
and the output directory are excluded; limit 256 MiB / 20,000 files) and the
installed compiler. `--budget` limits each stage (30–1800 s). After a hard
interrupt, check `modal app list` and stop leftovers with `modal app stop APP_ID`.

## First kernel

From a source checkout:

```text
compile examples/vector_add.py --backend local --out-dir output/first-kernel --verify
run output/first-kernel --spec examples/run_spec.json --backend modal
```

The build writes `manifest.json`, `cubin/vector_add.cubin`, and
`sass/vector_add.sass`. `--verify` checks the SASS in OA's emulator against the
PTX interpreter without a GPU; `run` launches it on the A100 described by the
spec. Use `--backend modal` for the compile step too if you have no CUDA tools.
See [KERNELS.md](../reference/KERNELS.md).

## First model

```text
cnr examples/native_model --backend modal --verify
run examples/native_model --backend modal --verify-application
```

This captures a small residual MLP, compiles OA kernels for forward, backward,
MSE, and SGD, trains three steps, and compares outputs, gradients, and parameters
with a CPU reference. For your own repository, start with `inspect PATH --preflight`,
then see [ML_REPO_GUIDE.md](ML_REPO_GUIDE.md) and [MODELS.md](../reference/MODELS.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` from `.venv/bin/openassembler` | An older install shadows Homebrew. Run `deactivate; hash -r; openassembler`, or call `"$(brew --prefix openassembler)/bin/openassembler"`. A shell alias to `/opt/homebrew/opt/openassembler/bin/openassembler` (Intel Mac: `/usr/local`, Linux: `/home/linuxbrew/.linuxbrew`) makes it permanent. |
| Formula found in two taps | `brew untap qingyang-lucas-fang/openassembler` |
| `zsh: bad pattern` with `--backend` | Pass a single value such as `--backend modal`, not a bracketed list. |
| Unsupported Python/PTX/model operation | The diagnostic names the source line or FX node. Check [KERNELS.md](../reference/KERNELS.md) or [MODELS.md](../reference/MODELS.md); there is no fallback. |
| `ptxas`/`nvdisasm`/`nvcc` not found | Install CUDA 12.8 tools, start Colima on macOS, or compile with `--backend modal`. |
| Modal fails before building | Run `modal setup`; `--dry-run` does not check credentials. |
| SSH works interactively but builds fail | The noninteractive `PATH` differs; test with `ssh -o BatchMode=yes`. |
| `run` says the build is missing | `run` never compiles. Compile first, and pass the same `--out-dir` to both. |
| `run` warns the source changed | Recompile; replay uses the saved bundle. |
| Kernel argument or launch mismatch | Compare entry names, parameter order, and sizes in `manifest.json` with your `--spec`. |
| Need more detail on a failure | Keep the output directory and read `compile-error.json`; include it and a minimal reproducer in bug reports. |
