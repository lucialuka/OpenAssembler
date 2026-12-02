"""Profile the host side of Runtime.forward / train_step for one built case.

Run after gpu_worker.py has produced ``<out>/oa-warm_cache``:
    python profile_host.py <out> [iterations]
Prints per-call wall time and the top cProfile entries by own time.
"""
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

import torch

from openassembler.modelfront.runtime import Runtime

out = Path(sys.argv[1])
iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 300
runtime = Runtime.load(out / "oa-warm_cache")
plan = runtime.plan
domains = {d["name"]: d for d in plan.get("index_domains", [])}
inputs = {}
for spec in plan["inputs"]:
    if spec.get("dtype") == "i64":
        d = domains.get(spec["name"], {"lower": 0, "upper": 2})
        inputs[spec["name"]] = torch.randint(d["lower"], d["upper"], spec["shape"], device="cuda")
    else:
        inputs[spec["name"]] = torch.randn(spec["shape"], device="cuda")


def forward():
    runtime.forward(inputs)


for _ in range(20):
    forward()
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(iterations):
    forward()
enqueue = (time.perf_counter() - start) / iterations * 1e6
torch.cuda.synchronize()
print(json.dumps({"case": out.name, "launches": len(runtime.launch_ledger), "forward_enqueue_us": round(enqueue, 1)}))
profile = cProfile.Profile()
profile.enable()
for _ in range(iterations):
    forward()
profile.disable()
torch.cuda.synchronize()
stats = pstats.Stats(profile)
stats.sort_stats("tottime").print_stats(18)

# Graph replay must be bit-identical to direct launches, including the steps
# whose learning-rate / bias-correction scalars are patched into graph nodes.
direct, graphed = Runtime.load(out / "oa-warm_cache"), Runtime.load(out / "oa-warm_cache")
name = plan["outputs"][0]
spec = next(s for s in plan["buffers"].items() if s[0] == name)[1]
if plan.get("loss") == "cross_entropy":
    target = torch.randint(0, spec["shape"][1], spec["shape"][:1], device="cuda")
else:
    target = torch.randn(spec["shape"], device="cuda")
mismatches, replayed = [], 0
for step in range(8):
    if step == 0:
        direct.forward(inputs)
        direct._graph_capable = False
    a = direct.train_step(inputs, target, 1e-3)
    b = graphed.train_step(inputs, target, 1e-3)
    torch.cuda.synchronize()
    replayed += "train_step" in graphed._graphs
    pairs = [("loss", a["loss"], b["loss"])] + [(k, direct.weights[k], graphed.weights[k]) for k in direct.weights]
    pairs += [(f"{k}.{m}", v, graphed._optimizer_state[k][m]) for k, moments in direct._optimizer_state.items()
              for m, v in moments.items()]
    mismatches += [f"step{step}:{label}" for label, x, y in pairs if not torch.equal(x, y)]
print(json.dumps({"graph_check": "passed" if not mismatches else "failed", "steps_with_graph": replayed,
                  "mismatches": mismatches[:10]}))
