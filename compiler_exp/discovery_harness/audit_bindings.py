"""Repeat hybrid discovery on unchanged complex checkouts, offline and read-only.

Run from the project root with Python 3.12+ and pass a testcases/ directory.
The provider callback records calls and always abstains. No credentials needed.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.dont_write_bytecode = True

from openassembler import repository
from openassembler.modelfront.discovery_assistant import AssistError
from openassembler.modelfront.discovery_harness import discover_with_harness
from openassembler.modelfront.discovery_context import build_repo_context
from openassembler.modelfront.discovery_policy import LocalDiscoveryPolicy


def audit(path):
    start = time.monotonic()
    plan = repository.inspect(path)
    base = plan.model_discovery
    tasks = []

    def abstain(messages, model):
        tasks.append(len(messages[1]["content"].encode()))
        return {"ranked_ids": []}

    status = "static"
    if not base.get("ready"):
        try:
            discover_with_harness(path, plan.files, base, provider="hybrid", use_cache=False, call_fn=abstain)
            status = "accepted"
        except AssistError as error:
            status = error.code
    elapsed = time.monotonic() - start
    context = build_repo_context(path, plan.files, base, max_files=0)
    ranked = LocalDiscoveryPolicy().rank(context, base)
    first = next(iter(ranked["candidates"]), {})
    model = first.get("model", {})
    interface = base.get("scaffolding", {}).get("forward_interface", {})
    return {
        "case": path.name[:2], "source_digest": context["source_digest"],
        "root": interface.get("factory"), "required": interface.get("required", []),
        "dict_constructor": any(isinstance(a, dict) for a in model.get("factory_args", [])),
        "local_abstention": ranked["reason"], "hybrid": status,
        "request_bytes": tasks, "discovery_ms": round(elapsed * 1000, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("testcases", type=Path)
    args = parser.parse_args()
    paths = sorted(p for p in args.testcases.resolve().glob("[01][0-9]_*")
                   if p.is_dir() and 6 <= int(p.name[:2]) <= 17)
    if not paths:
        parser.error("no testcases matching 06–17")
    print(json.dumps([audit(p) for p in paths], indent=2))


if __name__ == "__main__":
    main()
