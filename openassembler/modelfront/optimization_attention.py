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


def _decode_operands(product, producers, specs):
    """Match the complete SDPA expression emitted by graph capture."""
    from .kernels_decode_attention import decode_geometry

    weights, value = product["inputs"]
    probabilities = _view_input(producers.get(weights))
    softmax = producers.get(probabilities)
    if not softmax or softmax["kernel"] != "masked_softmax" or set(softmax["attrs"]) != {"causal"}:
        return None
    scored, *mask = softmax["inputs"]
    scores_with_mask = scored
    add = producers.get(scored)
    if not mask and add and add["kernel"] == "broadcast_add" and not add["attrs"]:
        scored, mask_name = add["inputs"]
        mask = [mask_name]
    scaled = _view_input(producers.get(scored))
    scale = producers.get(scaled)
    if not scale or scale["kernel"] != "mul" or set(scale["attrs"]) != {"scalar"}:
        return None
    scores, = scale["inputs"]
    dot = producers.get(scores)
    if not dot or dot["kernel"] != "bmm":
        return None
    flat_query, transpose_name = dot["inputs"]
    query = _view_input(producers.get(flat_query))
    transpose = producers.get(transpose_name)
    if query is None or not transpose or transpose["kernel"] != "permute" or transpose["attrs"] != {"axes": [0, 2, 1]}:
        return None
    key, = transpose["inputs"]
    operands, expanded = [query], []
    repeats = []
    for name in (key, value):
        compact, repeat, dead = _compact_operand(name, producers, specs)
        if repeat == 1:
            parent = _view_input(producers.get(name))
            if parent is not None:
                compact, dead = parent, (name,)
        operands.append(compact)
        repeats.append(repeat)
        expanded.extend(dead)
    if repeats[0] != repeats[1]:
        return None
    causal = softmax["attrs"]["causal"]
    geometry = decode_geometry(*(specs[name]["shape"] for name in operands), repeats[0], causal)
    if not geometry or any(specs[name].get("dtype", "f32") != "f32" for name in operands):
        return None
    heads, rows, _, keys, values, tiles = geometry
    if specs[product["output"]]["shape"] != [heads, rows, values] or specs[scored]["shape"] != [
            *specs[query]["shape"][:-1], keys]:
        return None
    if mask and (causal or specs[mask[0]].get("dtype", "f32") not in ("f32", "bool")):
        return None
    dead = {weights, probabilities, scored, scores_with_mask, scaled, scores, flat_query, transpose_name, *expanded}
    attrs = {"repeat": repeats[0], "causal": causal, "scale": scale["attrs"]["scalar"]}
    return [*operands, *mask], attrs, dead, heads * rows, values, tiles


def fuse_decode_attention(plan):
    """Fuse inference SDPA with short queries and retire the unused derivative graph."""
    if plan.get("math", "fp32") != "fp32" or "training" in plan:
        return
    steps = plan.get("steps", [])
    specs = plan.get("buffers", {})
    producers = {step["output"]: step for step in steps}
    obsolete, rewritten = set(), []
    for step in steps:
        match = _decode_operands(step, producers, specs) if step["kernel"] == "bmm" else None
        if match is None:
            rewritten.append(step)
            continue
        inputs, attrs, dead, fibers, values, tiles = match
        output = step["output"]
        if tiles == 1:
            rewritten.append({**step, "kernel": "decode_attention", "inputs": inputs, "attrs": attrs})
        else:
            partials = f"{output}_decode_tiles"
            while partials in specs:
                partials += "_"
            specs[partials] = {"shape": [fibers, tiles, values + 2], "dtype": "f32"}
            rewritten += [{"kernel": "decode_attention_partials", "inputs": inputs, "output": partials, "attrs": attrs},
                          {**step, "kernel": "decode_attention_merge", "inputs": [partials], "attrs": {}}]
        obsolete.update(dead)
    if not obsolete:
        return
    plan["steps"] = rewritten
    backward = plan.pop("backward", {})
    derivative_values = {step["output"] for step in backward.get("steps", [])}
    derivative_values.update(backward.get("seed_grads", {}).values())
    for name in derivative_values:
        specs.pop(name, None)
    plan["inference_only"] = True
    exposed = set(plan.get("outputs", [])) | set(plan.get("state_updates", {}).values())
    _defer_attention_operands(plan, obsolete, exposed, [])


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
