"""Compare compiler-grounded discovery with the installed Nemotron model."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

from openassembler import project
from openassembler.modelfront import discovery_assistant, discovery_harness
from openassembler.modelfront.discovery import discover_model

from .corpus import build_corpus
from .evaluate import _aggregate_config_metrics, grade_proposal


MODEL_CONTEXT = 4096
REPLY_TOKENS = 512
EVIDENCE_BYTES = 6800
METHODS = {
    "local_policy": "trained offline policy and CPU preflight",
    "ollama_existing": "existing Ollama proposal and local contract validation",
    "ollama_compiler_harness": "same Ollama model with compact AST evidence and compiler feedback",
    "local_then_ollama": "trained offline policy, then compiler-grounded Ollama on abstention",
}


def compact_evidence(evidence):
    """Keep structured observations and source fragments within a small-model prompt budget."""
    symbols = evidence["symbols"]
    compact = {key: evidence[key] for key in ("entrypoint_hint", "input_shapes_hint", "unresolved_gaps")
               if evidence.get(key)}
    for key in ("training_signals", "factories", "dataclasses", "custom_kernels", "constants"):
        if symbols.get(key):
            compact[key] = symbols[key]
    compact["modules"] = [
        {key: module[key] for key in (
            "file", "name", "init_defaults", "forward_args", "has_fp64_init", "has_dropout",
            "has_inplace", "returns_dict_keys", "returns_tuple_len", "is_primary_model",
        ) if module.get(key)}
        for module in symbols["modules"]
    ]
    compact["config_files"] = [
        {"file": config["file"], "hparams": config["hparams"]}
        for config in symbols["config_files"] if config["hparams"]
    ]
    compact["python_excerpts"] = snippets = {}

    def serialize():
        return json.dumps(compact, separators=(",", ":"), ensure_ascii=True)

    for key in ("constants", "dataclasses", "custom_kernels", "unresolved_gaps", "modules", "config_files"):
        if len(serialize()) <= EVIDENCE_BYTES:
            break
        compact.pop(key, None)
    if len(serialize()) > EVIDENCE_BYTES:
        return None

    files = list(evidence["python_excerpts"].items())
    for index, (path, source) in enumerate(files):
        allowance = (EVIDENCE_BYTES - len(serialize())) // (len(files) - index)
        lines = [line for line in source.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        snippets[path] = "\n".join(lines)
        while lines and len(json.dumps({path: snippets[path]}, ensure_ascii=True)) > allowance:
            lines.pop(len(lines) // 2)
            snippets[path] = "\n".join(lines)
        if not lines:
            del snippets[path]
    return serialize()


def summarize(method, rows):
    for row in rows:
        failed_requests = sum(not request.get("done_reason") for request in row["requests"])
        row["failed_requests"] = failed_requests
        if failed_requests and not row["solvable"]:
            row["grade"]["correct_negative_rejection"] = False
    result = _aggregate_config_metrics(method, METHODS[method], rows)
    result["failed_requests"] = sum(row["failed_requests"] for row in rows)
    return result


def portable_evaluation(value):
    """Keep local paths out of reports, including paths in FX tracebacks."""
    project_dir = Path(__file__).resolve().parents[2]
    prefixes = {
        f"{project_dir}/": "",
        f"{Path.home()}/": "<home>/",
        f"{sys.prefix}/": "<python>/",
    }

    def normalize(item):
        if isinstance(item, str):
            for prefix, replacement in prefixes.items():
                item = item.replace(prefix, replacement)
            return re.sub(r"""/[^\s"']*/oa-eval-[^/\s"']+/[^/\s"']+/""", "<fixture>/", item)
        if isinstance(item, dict):
            return {key: normalize(child) for key, child in item.items()}
        if isinstance(item, list):
            return [normalize(child) for child in item]
        return item

    return normalize(value)


def evaluate(cases, model, *, policy_only=False):
    configurations = {"local_policy": []} if policy_only else {name: [] for name in METHODS}
    transport = discovery_assistant._send

    for case in cases:
        with case.materialized() as root:
            files, _ = project.walk(root, root / "output")
            started = time.perf_counter()
            report = discover_model(root, files)
            static_ms = 1000 * (time.perf_counter() - started)

            def measure(method):
                requests = []

                def send(endpoint, payload, **kwargs):
                    if endpoint != discovery_assistant.OLLAMA_ENDPOINT:
                        raise RuntimeError("The live evaluation uses the local Ollama endpoint")
                    payload = {**payload, "model": model}
                    event = {
                        "prompt_bytes": sum(len(m["content"].encode()) for m in payload["messages"]),
                    }
                    requests.append(event)
                    response = transport(endpoint, payload, **kwargs)
                    event.update({field: response.get(field) for field in (
                        "prompt_eval_count", "eval_count", "total_duration", "done_reason",
                    )})
                    return response

                def call_ollama(messages, _model):
                    compact = compact_evidence(json.loads(messages[1]["content"]))
                    if compact is None:
                        raise discovery_assistant.AssistError("structured evidence exceeded the model prompt budget")
                    messages = [messages[0], {"role": "user", "content": compact}, *messages[2:]]
                    response = send(discovery_assistant.OLLAMA_ENDPOINT, {
                        "messages": messages, "stream": False, "think": False,
                        "format": {"type": ["object", "null"]},
                        "options": {"temperature": 0, "num_ctx": MODEL_CONTEXT, "num_predict": REPLY_TOKENS},
                    })
                    try:
                        return response["message"]["content"]
                    except (KeyError, TypeError):
                        raise discovery_assistant.AssistError("Ollama did not return a contract") from None

                result, error = report, None
                started = time.perf_counter()
                try:
                    if not report.get("ready"):
                        if method == "ollama_existing":
                            with patch.object(discovery_assistant, "_send", new=send):
                                result = discovery_assistant.assist(root, files, report, assistant="ollama")
                        else:
                            result = discovery_harness.discover_with_harness(
                                root, files, report, provider="local" if method == "local_policy" else "nemotron",
                                call_fn=call_ollama if method == "ollama_compiler_harness" else None,
                                use_cache=False,
                            )
                except (discovery_assistant.AssistError, ValueError) as exc:
                    error = str(exc)
                elapsed = static_ms + 1000 * (time.perf_counter() - started)
                proposed = result.get("model") if result.get("ready") and error is None else None
                meta = result.get("assistance", {})
                return {
                    "case_id": case.case_id, "group": case.group, "solvable": case.ground_truth.solvable,
                    "elapsed_ms": round(elapsed, 2), "api_calls": len(requests), "requests": requests,
                    "rounds": meta.get("rounds", len(requests)), "repairs": meta.get("repairs", []),
                    "stage_ms": meta.get("stage_ms", {}), "gates": meta.get("gates", {}),
                    "error": error, "grade": grade_proposal(root, case, proposed),
                }

            for name in configurations:
                if name == "local_then_ollama":
                    continue
                configurations[name].append(measure(name))
            if not policy_only:
                local = configurations["local_policy"][-1]
                harness = configurations["ollama_compiler_harness"][-1]
                if local["grade"]["accepted"]:
                    hybrid = {**local, "path": "local"}
                else:
                    hybrid = {**harness, "path": "ollama",
                              "elapsed_ms": round(local["elapsed_ms"] + harness["elapsed_ms"] - static_ms, 2)}
                configurations["local_then_ollama"].append(hybrid)
            summary = " ".join(
                f"{name}={rows[-1]['grade']['full_contract_match']}/{rows[-1]['api_calls']}"
                for name, rows in configurations.items()
            )
            print(case.case_id, summary, flush=True)

    return {name: summarize(name, rows) for name, rows in configurations.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy-only", action="store_true", help="Run the offline policy without Ollama.")
    parser.add_argument("--case", action="append", help="Run only the named held-out case. Repeat to select more.")
    parser.add_argument("--model", default=os.environ.get("OPENASSEMBLER_OLLAMA_MODEL",
                                                          discovery_assistant.DEFAULT_OLLAMA_MODEL))
    args = parser.parse_args()
    cases = build_corpus()
    if args.case:
        choices = set(args.case)
        if unknown := choices - {case.case_id for case in cases}:
            parser.error(f"unknown case names {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case.case_id in choices]

    payload = {"schema": 1, "host": platform.platform()}
    if not args.policy_only:
        base = discovery_assistant.OLLAMA_ENDPOINT.removesuffix("/chat")
        local = build_opener(ProxyHandler({}))
        with local.open(f"{base}/tags", timeout=5) as response:
            installed = next((model for model in json.load(response)["models"] if model["name"] == args.model), None)
        if installed is None:
            parser.error(f"{args.model} is required in the local Ollama installation")
        with local.open(f"{base}/version", timeout=5) as response:
            version = json.load(response)["version"]
        discovery_assistant._send(discovery_assistant.OLLAMA_ENDPOINT, {
            "model": args.model, "messages": [{"role": "user", "content": "Return JSON null."}],
            "stream": False, "think": False, "options": {"num_ctx": MODEL_CONTEXT, "num_predict": 8},
        })
        payload.update(
            model=args.model, model_digest=installed["digest"], model_details=installed["details"],
            ollama_version=version, model_context=MODEL_CONTEXT, harness_reply_tokens=REPLY_TOKENS,
            harness_evidence_bytes=EVIDENCE_BYTES,
        )
    payload["configurations"] = evaluate(cases, args.model, policy_only=args.policy_only)
    args.out.write_text(json.dumps(portable_evaluation(payload), indent=2) + "\n")


if __name__ == "__main__":
    main()
