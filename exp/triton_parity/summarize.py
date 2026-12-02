"""Print OA vs eager vs Inductor/Triton timings from a run directory."""
import json
import sys
from pathlib import Path


def median(record, scope):
    value = record.get(scope)
    return value["median"] if value else None


def main(run):
    run = Path(run)
    rows = []
    for result_path in sorted(run.glob("*/result.json")):
        result = json.loads(result_path.read_text())
        oa = result.get("candidates", {}).get("oa", {})
        status = oa.get("status", "missing")
        train = result.get("training_timings", {}).get("candidates", {})
        infer = result.get("inference_timings", {}).get("candidates", {})
        def t(table, name):
            return median(table.get(name, {}), "synchronized_wall_us")
        row = {"case": result_path.parent.name, "oa": status,
               "train_us": {k: t(train, k) for k in ("oa", "eager", "inductor")},
               "infer_us": {k: t(infer, k) for k in ("oa", "eager", "inductor")},
               "error": (oa.get("error") or "")[:160]}
        rows.append(row)
    print(f"{'case':34} {'oa':10} {'train oa/eager/ind (us)':>30} {'ind/oa':>7} {'infer oa/eager/ind (us)':>30} {'ind/oa':>7}")
    for r in rows:
        tr, inf = r["train_us"], r["infer_us"]
        fmt = lambda d: "/".join("-" if d[k] is None else f"{d[k]:.0f}" for k in ("oa", "eager", "inductor"))
        ratio = lambda d: f"{d['inductor']/d['oa']:.2f}" if d["oa"] and d["inductor"] else "-"
        print(f"{r['case']:34} {r['oa']:10} {fmt(tr):>30} {ratio(tr):>7} {fmt(inf):>30} {ratio(inf):>7}")
        if r["error"]:
            print("    error:", r["error"])
    (run / "table.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
