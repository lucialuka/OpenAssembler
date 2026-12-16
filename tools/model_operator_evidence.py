"""Collect operator evidence from verified OpenAssembler A100 model bundles."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from openassembler.modelfront.kernels import tensor_specs
from openassembler.modelfront.runtime import validate_bundle


def _launch_identities(ledger):
    identities = {}
    for kind in ("kernels", "tensor_kernels", "custom_kernels"):
        for entry, record in ledger.get(kind, {}).items():
            identities[entry] = (record["compiled_by"], record.get("cubin_sha256", ledger["cubin_sha256"]),
                                 record["text_sha256"])
    return identities


def _verify_report(report, identities):
    if (report.get("schema") != 1 or report.get("backend") != "openassembler"
            or report.get("verified") is not True or report.get("passed") is not True
            or report.get("vendor_compute_launches") != 0 or report.get("gpu_codegen_during_replay") != 0):
        raise ValueError("report needs a passing native verification run")
    device = report["device"]
    if device["cc"] != "8.0" or "A100" not in device["name"]:
        raise ValueError("report needs an NVIDIA A100 verification run")
    checks, launches = report["checks"], report["launch_ledger"]
    if not checks or any(check.get("passed") is not True for check in checks):
        raise ValueError("report needs passing verification checks")
    if report.get("launch_count") != len(launches):
        raise ValueError("launch count differs from the verification ledger")
    for launch in launches:
        identity = (launch.get("compiled_by"), launch.get("cubin_sha256"), launch.get("text_sha256"))
        if identity != identities.get(launch.get("entry")):
            raise ValueError(f"verification launch identity differs for {launch.get('entry')}")
    return Counter(launch["entry"] for launch in launches)


def _tensor_metadata(spec):
    return {"shape": spec["shape"], "dtype": spec.get("dtype", "f32")}


def _step_evidence(ledger, specs, reports, report_launches):
    recipes = ledger.get("tensor_recipes", {})
    for step in ledger["steps"]:
        entry = step.get("entry")
        if entry in recipes:
            entries = [stage["entry"] for stage in recipes[entry]["stages"]]
        else:
            entries = [entry] if entry else []
        output = step["output"]
        mode_launches = {name: counts for name, counts in report_launches.items()
                         if reports[name]["mode"] == "training" or step["phase"] in ("forward", "state")}
        yield {"operator": step["kernel"], "phase": step["phase"], "output_name": output,
               "inputs": [_tensor_metadata(specs[name]) for name in step["inputs"]],
               "output": _tensor_metadata(specs[output]),
               "attributes": step.get("attrs", {}), "alias": step.get("alias", False),
               "entries": entries, "launches_by_report": {
                   name: {entry: counts[entry] for entry in entries} for name, counts in mode_launches.items()},
               "verified_in": [name for name, counts in mode_launches.items()
                               if entries and all(counts[entry] for entry in entries)]}


def audit(bundle):
    failure = bundle / "compile-error.json"
    if not (bundle / "plan.json").is_file() and failure.is_file():
        raw = json.loads(failure.read_text())
        return {"bundle": str(bundle), "error": raw.get("error", "compilation failed"),
                "failed_sources": raw.get("failed_sources", []), "build_errors": raw.get("build_errors", [])}
    plan, ledger, _ = validate_bundle(bundle)
    identities = _launch_identities(ledger)
    reports, launches = {}, {}
    for name, filename in (("build", "model-build-report.json"), ("replay", "model-run.json")):
        path = bundle / filename
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        try:
            counts = _verify_report(report, identities)
        except (KeyError, TypeError, ValueError) as error:
            reports[name] = {"error": str(error)}
            continue
        launches[name] = counts
        reports[name] = {"device": report["device"], "mode": report["mode"], "input_source": report["input_source"],
                         "iterations": report["iterations"], "checks": len(report["checks"]),
                         "launches": sum(counts.values())}
    rows = list(_step_evidence(ledger, tensor_specs(plan), reports, launches))
    mapped = {entry for row in rows for entry in row["entries"]}
    return {"bundle": str(bundle), "math": plan.get("math", "fp32"), "plan_sha256": ledger["plan_sha256"],
            "reports": reports, "steps": rows,
            "helper_launches": {name: {entry: count for entry, count in counts.items() if entry not in mapped}
                                for name, counts in launches.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, nargs="+", help="directory containing a compiled model bundle")
    parser.add_argument("--out", type=Path, help="write JSON to a file")
    args = parser.parse_args()
    bundles = []
    verified = Counter()
    for path in sorted(set(path.resolve() for path in args.bundle)):
        try:
            evidence = audit(path)
        except (OSError, KeyError, TypeError, ValueError) as error:
            evidence = {"bundle": str(path), "error": str(error)}
        bundles.append(evidence)
        operators = {(step["operator"], step["phase"]) for step in evidence.get("steps", []) if step["verified_in"]}
        verified.update(operators)
    summary = [{"operator": name, "phase": phase, "bundles": count}
               for (name, phase), count in sorted(verified.items())]
    result = {"schema": 1, "scope": "Lowered operations launched in verified A100 model runs",
              "verified_operators": summary, "bundles": bundles}
    data = json.dumps(result, indent=2) + "\n"
    if args.out is None:
        print(data, end="")
    else:
        args.out.write_text(data)
    return int(any("error" in bundle or not bundle["reports"]
                   or any("error" in report for report in bundle["reports"].values()) for bundle in bundles))


if __name__ == "__main__":
    raise SystemExit(main())
