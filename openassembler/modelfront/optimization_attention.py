"""Keep attention keys and values compact and fuse the score epilogue."""
from __future__ import annotations

from collections import Counter

from .precision import TF32X3_MATH


def _view_input(step):
    if step and step["kernel"] == "copy" and step.get("view") is True and not step["attrs"]:
        return step["inputs"][0]
    return None


def _compact_operand(name, producers, specs):
    """Recognize the contiguous view/broadcast chain emitted for SDPA GQA."""
    expanded = _view_input(producers.get(name))
    broad_name = _view_input(producers.get(expanded))
    broadcast = producers.get(broad_name)
    if not broadcast or broadcast["kernel"] != "broadcast_to" or broadcast["attrs"]:
        return name, 1, ()
    singleton, = broadcast["inputs"]
    compact = _view_input(producers.get(singleton))
    if compact is None:
        return name, 1, ()
    left, right = specs[singleton]["shape"], specs[broad_name]["shape"]
    original, grouped = specs[compact]["shape"], specs[expanded]["shape"]
    if len(right) not in (4, 5) or left[-3] != 1 or right[-3] <= 1:
        return name, 1, ()
    if (left[:-3] != right[:-3] or left[-2:] != right[-2:]
            or original != [*left[:-3], *left[-2:]]
            or grouped != [*right[:-4], right[-4] * right[-3], *right[-2:]]):
        return name, 1, ()
    return compact, right[-3], (name, expanded, broad_name, singleton)


def compact_attention_products(plan):
    if plan.get("math", "fp32") not in ("fp32", TF32X3_MATH):
        return
    steps, specs = plan.get("steps", []), plan.get("buffers", {})
    backward = plan.get("backward", {})
    derivatives = backward.get("steps", [])
    producers = {step["output"]: step for step in steps}
    counts = Counter(name for step in [*steps, *derivatives] for name in step["inputs"])
    exposed = set(plan.get("outputs", [])) | set(plan.get("state_updates", {}).values())
    obsolete, probabilities = set(), set()

    for softmax in steps:
        if softmax["kernel"] != "masked_softmax":
            continue
        scored = softmax["inputs"][0]
        mask_add = producers.get(scored)
        if mask_add and mask_add["kernel"] == "broadcast_add":
            scored = mask_add["inputs"][0]
        scaled = _view_input(producers.get(scored))
        mul = producers.get(scaled)
        if not mul or mul["kernel"] != "mul" or set(mul["attrs"]) != {"scalar"}:
            continue
        score, = mul["inputs"]
        product = producers.get(score)
        if not product or product["kernel"] != "bmm" or counts[score] != 1 or score in exposed:
            continue
        query, transposed = product["inputs"]
        transpose = producers.get(transposed)
        if not transpose or transpose["kernel"] != "permute" or transpose["attrs"].get("axes") != [0, 2, 1]:
            continue
        _, rows, columns = specs[score]["shape"]
        depth = specs[query]["shape"][-1]
        if not (32 <= rows <= 1024 and 32 <= columns <= 1024 and 32 <= depth <= 128):
            continue
        key, = transpose["inputs"]
        key, repeat, expanded = _compact_operand(key, producers, specs)
        causal = scored == softmax["inputs"][0] and softmax["attrs"].get("causal") is True and all(
            counts[name] == 1 and name not in exposed for name in (scored, scaled)
        )
        tile = "32x32" if rows < 64 else "64x32"
        mul.update(kernel="attention_scores", inputs=[query, key],
                   attrs={"scale": mul["attrs"]["scalar"], "repeat": repeat, "causal": causal, "tile": tile})
        obsolete.update((score, transposed, *expanded))
        probabilities.add(softmax["output"])

    for product in steps:
        if product["kernel"] != "bmm":
            continue
        weights, value = product["inputs"]
        probability = _view_input(producers.get(weights))
        dropout = producers.get(probability)
        if dropout and dropout["kernel"] == "dropout_rng":
            probability = dropout["inputs"][0]
        if probability not in probabilities:
            continue
        value, repeat, expanded = _compact_operand(value, producers, specs)
        tile = "64x32" if specs[value]["shape"][-1] <= 32 else "64x64"
        product.update(kernel="attention_values", inputs=[weights, value], attrs={"repeat": repeat, "tile": tile})
        obsolete.update(expanded)

    if obsolete:
        _defer_attention_operands(plan, obsolete, exposed, derivatives)


def _defer_attention_operands(plan, obsolete, forward_live, derivatives):
    """Remove obsolete forward buffers and build any retained copies during backward."""
    backward = plan.get("backward", {})
    backward_live = {name for step in derivatives for name in step["inputs"]}
    backward_live.update(backward.get("grad_inputs", {}).values())
    backward_live.update(backward.get("grad_parameters", {}).values())
    forward, deferred = [], []
    for step in reversed(plan["steps"]):
        output = step["output"]
        if output not in obsolete or output in forward_live:
            forward.append(step)
            forward_live.update(step["inputs"])
        elif output in backward_live:
            deferred.append(step)
            backward_live.update(step["inputs"])
        else:
            del plan["buffers"][output]
    plan["steps"] = list(reversed(forward))
    if deferred:
        backward["steps"] = [*reversed(deferred), *derivatives]
