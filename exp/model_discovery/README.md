# Evaluating assisted model discovery

This benchmark measures how often OpenAssembler recovers the intended PyTorch
factory, constructor, input shapes, data types, and integer ranges without a
TOML file. It also measures how often discovery abstains when the repository
leaves a required choice open. The tabular regressor is a control from
`testcases/`. The other repositories are small, source-defined fixtures with
known contracts, including a registry-based factory with an explicit shape
hint and an indirect model invocation with the input definition late in the
file.

## Reproduce the comparison

Run from the checkout root with PyTorch and NumPy installed. Start Ollama on
the client and install the default local model.

```bash
ollama pull nemotron-mini:4b
python -m exp.model_discovery.evaluate --out /tmp/oa-discovery.json
```

Use `--static-only` to run with no provider. Use `--case late_batch` to limit
the run to one fixture. Select `--assistant nemotron` with `NVIDIA_API_KEY` set
to run the same comparison on hosted NVIDIA Nemotron. The model overrides
described in the [repository guide](../../docs/guides/ML_REPO_GUIDE.md#assisted-model-discovery)
apply here as well.

The evaluator compares three methods.

- **Static** runs built-in source discovery.
- **Single pass** sends the start of each selected Python file and makes one
  request. It uses the same discovery model and argument checks as the harness.
- **Harness** picks numbered excerpts around model and tensor evidence, offers
  references to statically understood tensors, requests structured JSON from
  Ollama, and makes up to one repair request after a contract check fails.

An exact result requires the expected metadata, a successful CPU graph
capture, and native kernel planning. A different but capturable contract
counts as incorrect. A provider error or invalid JSON counts separately from
an abstention. The JSON report includes discovery time, capture time, context
size, token counts when available, and the outcome of each attempt. Discovery
time includes client processing, provider latency, and any repair. It measures
build setup time and excludes inference latency.

## Local Nemotron results

This run used `nemotron-mini:4b` with Ollama 0.33.3 on an Apple Silicon Mac.
Five fixtures had a known contract and two required abstention. The
[per-case report](nemotron-mini-4b.json) contains the actual proposed contracts
and attempt timings.

| Method | Exact contract and capture | Correct abstention | Other outcomes |
| --- | ---: | ---: | --- |
| Static | 3/5 | 2/2 | Two unresolved contracts |
| Single pass | 3/5 | 0/2 | An unsupported proposal, an abstention on a resolvable case, invalid JSON, and one incorrect contract that passed capture |
| Harness | 5/5 | 2/2 | None in this run |

The static cases included the unchanged tabular sources, a constructor with
positional expansion and keyword-only arguments, and a model receiving both
int64 IDs and a boolean mask. The harness recovered the two remaining cases.
It used one attempt and 4.34 seconds for the indirect late-batch invocation.
The input packet shrank from 5,549 to 1,236 bytes. The registry factory used
the explicit shape hint and one repair, taking 6.19 seconds over two requests.
Both harness abstentions took less than 0.06 seconds and skipped the API.

Both recovered repositories passed `openassembler cnr` with Ollama and
`--verify --backend modal` without TOML or source edits. The mixed-type case
passed the same checks using static discovery. Each build and replay verified
three iterations on NVIDIA A100-SXM4-40GB.

| Repository | CLI input | Build verification | Replay verification |
| --- | --- | --- | --- |
| Late batch | Inferred | [Passed](https://modal.com/apps/qingyang-lucas-fang/main/ap-qg6spqHAC937QstvvoVp7P) | [Passed](https://modal.com/apps/qingyang-lucas-fang/main/ap-jSliuE0afiaRr0snWOpv6B) |
| Registry factory | `--input-shapes '[[4,5]]'` | [Passed](https://modal.com/apps/qingyang-lucas-fang/main/ap-5KNfMpqZnadXfHcC31izMA) | [Passed](https://modal.com/apps/qingyang-lucas-fang/main/ap-6tVWVlcDhcexPZ4cAaub6T) |
| Mixed types | Inferred | [Passed](https://modal.com/apps/qingyang-lucas-fang/main/ap-4WYkrRA0GnWjesgxhXG8oB) | [Passed](https://modal.com/apps/qingyang-lucas-fang/main/ap-OJExqp2v0glWoeD9Iph6kD) |

These are controlled cases used during development. The hosted API path had
mocked tests, and live hosted comparison still requires an NVIDIA API key.
The next coverage check is an independently authored corpus with a declared
contract for each repository and a verified A100 build for each recovered
model.
