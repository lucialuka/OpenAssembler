"""Graph rewrites, immutable storage views and guarded lifetime planning.

Only capture-tagged, contiguous, immutable shape reinterpretations are admitted.
Explicit clones retain their allocation and updateable parameter storage never
backs an exposed alias. Arithmetic and reduction order for live values are preserved.
"""
from __future__ import annotations

import copy
import math
from collections import Counter

from .precision import TF32X3_MATH


def _fuse_selected_linear(plan):
    """Keep only projections whose captured scores are used in one shortlist."""
    if plan.get("math", "fp32") not in ("fp32", TF32X3_MATH):
        return
    steps, specs = plan.get("steps", []), plan.get("buffers", {})
    backward = plan.get("backward", {})
    uses = Counter(name for step in [*steps, *backward.get("steps", [])] for name in step.get("inputs", []))
    exposed = set(plan.get("outputs", [])) | set(plan.get("state_updates", {}).values())
    exposed.update(backward.get("grad_inputs", {}).values())
    exposed.update(backward.get("grad_parameters", {}).values())
    producers = {step["output"]: step for step in steps}
    removed = set()
    shortlist_operands = set()
    inserted = {}
    from .kernels_selected_linear import pack_shared_projection, selected_linear_policy

    def single_producer(name):
        return producers.get(name) if uses[name] == 1 and name not in exposed else None

    for gather in steps:
        shared = gather["kernel"] == "index_select"
        if gather["kernel"] not in ("gather", "index_select") or (shared and plan.get("math", "fp32") != "fp32"):
            continue
        dense, index = gather["inputs"]
        logical = specs[dense]["shape"]
        indices = specs[index]["shape"]
        if gather["attrs"]["dim"] != len(logical) - 1:
            continue
        linear = single_producer(dense)
        replaced = [dense]
        if linear is not None and linear["kernel"] == "copy" and linear.get("view") is True:
            # Linear flattens leading dimensions and restores them with a
            # contiguous view. Keep the original rank on the selected output.
            if (not shared and logical[:-1] != indices[:-1]) or linear.get("attrs"):
                continue
            flat, = linear["inputs"]
            linear = single_producer(flat)
            if linear is None or specs[flat]["shape"] != [math.prod(logical[:-1]), logical[-1]]:
                continue
            replaced.append(flat)
        if linear is None or linear["kernel"] != "linear":
            continue
        source, weight = linear["inputs"][:2]
        data_shape, weight_shape = specs[source]["shape"], specs[weight]["shape"]
        if shared and (len(indices) != 1 or math.prod(logical[:-1]) != data_shape[0]):
            continue
        work = [data_shape[0], indices[0]] if shared else indices
        policy = selected_linear_policy(data_shape, weight_shape, work, shared=shared)
        geometry = {"m": data_shape[0], "n": weight_shape[0], "k": data_shape[1]}
        tuning = {"forward_tile", "vector_loads"}
        linear_attrs = linear.get("attrs", {})
        if any(attr not in tuning and (attr not in geometry or geometry[attr] != value)
               for attr, value in linear_attrs.items()):
            continue
        tile = linear_attrs.get("forward_tile")
        packed = shared and pack_shared_projection(data_shape, weight_shape, indices[0], policy, original_tile=tile)
        if policy is None and not packed:
            continue
        wrap = shared and gather["attrs"].get("wrap_negative") is True
        if packed:
            inserted[gather["output"]] = _pack_projection_weights(gather, linear, index, indices[0], specs, wrap)
        else:
            if wrap:
                policy["wrap_negative"] = True
            gather.update(kernel="linear_gather", inputs=[*linear["inputs"], index], attrs=policy)
        removed.update(replaced)
        shortlist_operands.update((("linear_dx", weight, index), ("linear_dw", source, index)))
    if removed:
        plan["steps"] = [emitted for step in steps if step["output"] not in removed
                         for emitted in inserted.get(step["output"], (step,))]
        for name in removed:
            del specs[name]
        _specialize_selected_linear_backward(backward, specs, shortlist_operands)


def _pack_projection_weights(select, linear, index, count, specs, wrap):
    """Select weight and bias rows once for all activation rows."""
    from .kernels_selected_linear import packed_projection_attrs

    output = select["output"]
    source, *parameters = linear["inputs"]
    steps, args = [], [source]

    def buffer(suffix, shape):
        name = f"_oa_{output}_{suffix}"
        while name in specs:
            name += "_"
        specs[name] = {"shape": shape, "dtype": "f32"}
        return name

    for number, operand in enumerate(parameters):
        packed = buffer(f"parameter_{number}", [count, *specs[operand]["shape"][1:]])
        steps.append({"kernel": "index_select", "inputs": [operand, index], "output": packed,
                      "attrs": {"dim": 0, "wrap_negative": wrap}})
        args.append(packed)
    rows, depth = specs[source]["shape"]
    flat_shape = [rows, count]
    flat = output if specs[output]["shape"] == flat_shape else buffer("flat", flat_shape)
    steps.append({"kernel": "linear", "inputs": args, "output": flat,
                  "attrs": packed_projection_attrs(rows, depth, count)})
    if flat != output:
        steps.append({"kernel": "copy", "inputs": [flat], "output": output, "attrs": {}, "view": True})
    return steps


def _specialize_selected_linear_backward(backward, specs, shortlist_operands):
    from .kernels_general import GEMM_TILES, choose_tile
    from .kernels_indexing import index_select_mask_shape
    from .kernels_selected_backward import (
        nonfinite_tile_shape, nonzero_row_shape, packed_shortlist_dx_policy, selected_gradient_policy,
        shortlist_matrix_depth,
    )

    steps = backward.get("steps", [])
    producers = {step["output"]: step for step in steps}
    rewritten, flags, masks = [], {}, {}
    compact = {}
    prunable = set()

    def emit(op, inputs, shape, dtype="f32", attrs=None):
        name = f"_oa_{op}_{len(rewritten)}"
        while name in specs:
            name += "_"
        specs[name] = {"shape": list(shape), "dtype": dtype}
        rewritten.append({"kernel": op, "inputs": inputs, "output": name, "attrs": attrs or {}})
        return name

    for step in steps:
        op = step["kernel"]
        if op not in ("linear_dx", "linear_dw", "bias_grad"):
            rewritten.append(step)
            continue
        gradient, *operands = step["inputs"]
        view = producers.get(gradient)
        scatter = view
        if view and view["kernel"] == "copy" and view.get("view") and not view["attrs"]:
            scatter = producers.get(view["inputs"][0])
        if not scatter or scatter["kernel"] not in ("gather_backward", "index_select_backward"):
            rewritten.append(step)
            continue
        key = scatter["output"]
        if op == "bias_grad":
            if key in compact and specs[gradient]["shape"] == [math.prod(specs[key]["shape"][:-1]), specs[key]["shape"][-1]]:
                packed, mask = compact[key]
                picked_bias = emit("bias_grad", [packed], [specs[packed]["shape"][1]])
                step.update(kernel="bias_grad_expand", inputs=[picked_bias, mask], attrs={})
                prunable.add(gradient)
            rewritten.append(step)
            continue
        operand, = operands
        index = scatter["inputs"][1]
        shared = scatter["kernel"] == "index_select_backward"
        dense_shape = specs[scatter["output"]]["shape"]
        index_shape = specs[index]["shape"]
        operand_shape = specs[operand]["shape"]
        gradient_shape = specs[gradient]["shape"]
        # A sum between the gather derivative and projection could introduce
        # values outside the shortlist. A contiguous reshape preserves them.
        rows, width = math.prod(dense_shape[:-1]), dense_shape[-1]
        if ((op, operand, index) not in shortlist_operands or scatter["attrs"]["dim"] != len(dense_shape) - 1
                or (not shared and dense_shape[:-1] != index_shape[:-1]) or gradient_shape != [rows, width]):
            rewritten.append(step)
            continue
        wrap = scatter["attrs"].get("wrap_negative", False)
        count, depth = index_shape[-1], operand_shape[1]
        # The shortest reductions on small projections can cost less than the
        # extra launches for preparing and expanding compact gradients.
        substantial = rows * width >= (1 << 19) or count >= 8
        if (shared and substantial and 32 <= rows <= 512 and 4096 <= width <= 32768
                and 4 <= count <= 512 and 128 <= depth <= 1024):
            dense_tile, compact_tile = (choose_tile(1, size, depth) for size in (width, count))
            # Changing whether a zero-padded FMA is present can change signed zero.
            same_padding = bool(rows % GEMM_TILES[dense_tile][2]) == bool(rows % GEMM_TILES[compact_tile][2])
            if op == "linear_dx" or same_padding:
                if key not in compact:
                    if len(scatter["inputs"]) == 3:
                        mask = scatter["inputs"][2]
                    else:
                        mask = emit("index_select_mask", [index], index_select_mask_shape([width], index_shape, 0),
                                    "i64", {"wrap_negative": wrap})
                    packed = emit("shortlist_grad", [scatter["inputs"][0], index, mask], [rows, count],
                                  attrs={"wrap_negative": wrap})
                    compact[key] = (packed, mask)
                packed, mask = compact[key]
                if op == "linear_dw":
                    selected = emit("linear_dw", [packed, operand], [count, depth])
                    columns = emit("nonfinite_columns", [operand], [depth], "bool")
                    step.update(kernel="linear_dw_expand", inputs=[selected, mask, columns], attrs={})
                else:
                    order = emit("shortlist_order", [index], [count], "i64", {"width": width, "wrap_negative": wrap})
                    nonfinite = emit("nonfinite_tiles", [operand], nonfinite_tile_shape(operand_shape), "bool")
                    if packed_shortlist_dx_policy(rows, count):
                        padded = shortlist_matrix_depth(count)
                        ordered_seeds = emit("shortlist_matrix_seeds", [packed, order], [rows, padded], attrs={"width": width})
                        ordered_weights = emit("shortlist_matrix_weights", [operand, order], [padded, depth])
                        product = emit("linear_dx", [ordered_seeds, ordered_weights], [rows, depth])
                        step.update(kernel="linear_dx_checked", inputs=[packed, operand, product, mask, nonfinite], attrs={})
                    else:
                        step.update(kernel="linear_dx_compact", inputs=[packed, operand, order, mask, nonfinite], attrs={})
                prunable.update((key, gradient))
                rewritten.append(step)
                continue
        selection_layout = [rows, count] if shared else index_shape
        if selected_gradient_policy(op, gradient_shape, operand_shape, selection_layout):
            if operand not in flags:
                flags[operand] = emit("nonfinite_tiles", [operand], nonfinite_tile_shape(operand_shape), "bool")
            metadata = index
            if op == "linear_dw":
                if gradient not in masks:
                    masks[gradient] = emit("nonzero_rows", [gradient], nonzero_row_shape(gradient_shape), "i64")
                metadata = masks[gradient]
            options = {"wrap_negative": True} if op == "linear_dx" and wrap else {}
            step.update(kernel=f"{op}_selected", inputs=[gradient, operand, metadata, flags[operand]], attrs=options)
        rewritten.append(step)
    live = set(backward.get("grad_inputs", {}).values()) | set(backward.get("grad_parameters", {}).values())
    kept = []
    for step in reversed(rewritten):
        name = step["output"]
        if name in prunable and name not in live:
            del specs[name]
        else:
            live.update(step["inputs"])
            kept.append(step)
    backward["steps"] = kept[::-1]


def optimize_plan(plan: dict, *, storage_views: bool = True, reuse_storage: bool = False,
                  inference: bool = False) -> dict:
    result = copy.deepcopy(plan)
    if result.get('aliases') or result.get('storage'):
        raise ValueError('optimize a captured plan before introducing storage metadata')
    _fuse_selected_linear(result)
    from .optimization_attention import compact_attention_products, fuse_decode_attention
    if inference:
        fuse_decode_attention(result)
    compact_attention_products(result)
    from .kernels_mse import parallel_mse_output
    loss_output = parallel_mse_output(result, result.get("buffers", {}))
    if loss_output is not None:
        result["mse_partials_for"] = loss_output
    shortlist_updates = _fusable_shortlist_sgd(result)
    if shortlist_updates:
        result["shortlist_sgd"] = sorted(shortlist_updates)
    if not storage_views:
        if reuse_storage:
            result['storage'] = storage_layout(result)
        return result
    aliases = _derive_views(result)
    if aliases:
        result['aliases'] = aliases
    result['optimization'] = {'storage_views': storage_views, 'aliased_copies': len(aliases),
                              'numerical_transformations': loss_output is not None}
    if reuse_storage:
        result['storage'] = storage_layout(result)
    return result


def _fusable_shortlist_sgd(plan):
    from .optimizer import optimizer_options

    backward = plan.get("backward", {})
    gradients = backward.get("grad_parameters", {})
    expansions = {step["output"]: step for step in backward.get("steps", [])
                  if step["kernel"] in ("linear_dw_expand", "bias_grad_expand")}
    if (not expansions or plan.get("clip_grad_norm") is not None
            or optimizer_options(plan.get("optimizer")) != {"name": "sgd"}):
        return {}
    readers = {name for step in backward.get("steps", []) for name in step["inputs"]}
    parameter_uses = Counter(gradients.values())
    parameters = {spec["name"] for spec in plan.get("parameters", [])}
    return {name: expansions[gradient] for name, gradient in gradients.items()
            if name in parameters and gradient in expansions and gradient not in readers
            and parameter_uses[gradient] == 1}


def shortlist_sgd_expansions(plan):
    """Validate the parameter gradients that the optimizer may materialize."""
    if "shortlist_sgd" not in plan:
        return {}
    expected = _fusable_shortlist_sgd(plan)
    if not expected or plan["shortlist_sgd"] != sorted(expected):
        raise ValueError("saved shortlist SGD differs from available terminal parameter gradients")
    return expected


def _derive_views(plan: dict) -> dict:
    specs = plan.get('buffers', {})
    parameters = {x['name'] for x in plan.get('parameters', [])}
    aliases = {}
    for phase, steps in (('forward', plan.get('steps', [])),
                         ('backward', plan.get('backward', {}).get('steps', []))):
        for step in steps:
            if (step.get('kernel') != 'copy' or step.get('view') is not True
                    or len(step.get('inputs', [])) != 1 or step.get('attrs')):
                continue
            source, output = step['inputs'][0], step.get('output')
            if source not in specs or output not in specs or source == output:
                raise ValueError('storage view needs two defined distinct tensors')
            left, right = specs[source], specs[output]
            if left.get('dtype', 'f32') != right.get('dtype', 'f32'):
                raise ValueError('storage views cannot change tensor dtype')
            if math.prod(left['shape']) != math.prod(right['shape']):
                raise ValueError('storage views must preserve element count')
            root = source
            while root in aliases:
                root = aliases[root]['source']
            # Parameter updates occur after forward/backward. Retaining a copy
            # preserves the original value of views exposed in model outputs.
            if root in parameters:
                continue
            aliases[output] = {'source': source, 'shape': list(right['shape']), 'phase': phase}
    return aliases


def validate_aliases(plan: dict) -> dict:
    """Re-derive aliases from capture tags; reject injected or changed storage."""
    aliases = plan.get('aliases', {})
    if not isinstance(aliases, dict):
        raise ValueError('native plan storage aliases must be a mapping')
    expected = _derive_views(plan)
    if aliases and aliases != expected:
        raise ValueError('native plan storage aliases differ from the captured immutable views')
    return aliases


def storage_layout(plan: dict) -> dict:
    '''Assign exact-size guarded slots to tensors with disjoint live intervals.

    The timeline spans the entire forward/backward region. Output and returned
    gradient roots remain live through its end. All aliases extend the lifetime
    of their real storage root; caller inputs and parameters never enter a slot.
    Inputs and outputs of the same launch cannot share a slot. Execution must
    remain on the runtime's one bound CUDA stream. Tensor recipe packing and
    loss/update helpers keep their separate workspaces.
    '''
    aliases = validate_aliases(plan)
    specs = dict(plan.get('buffers', {}))
    external = {s['name'] for s in plan.get('inputs', []) + plan.get('parameters', [])}
    for spec in plan.get('inputs', []) + plan.get('parameters', []):
        specs[spec['name']] = spec

    def root(name):
        seen = set()
        while name in aliases:
            if name in seen:
                raise ValueError('native storage aliases contain a cycle')
            seen.add(name)
            name = aliases[name]['source']
        if name not in specs:
            raise ValueError('native storage refers to an undefined tensor')
        return name

    forward = plan.get('steps', [])
    backward = plan.get('backward', {})
    end = len(forward) + len(backward.get('steps', [])) + 2
    private = set(specs) - external - set(aliases)
    lifetimes = {}

    def touch(name, point):
        name = root(name)
        if name in private:
            interval = lifetimes.setdefault(name, [point, point])
            interval[0] = min(interval[0], point)
            interval[1] = max(interval[1], point)

    for point, step in enumerate(forward):
        for name in [*step.get('inputs', []), step['output']]:
            touch(name, point)
    # Seeds may be filled or bound immediately after forward, before the first
    # backward launch. Reserve them from this boundary rather than first read.
    for name in backward.get('seed_grads', {}).values():
        touch(name, len(forward))
    for point, step in enumerate(backward.get('steps', []), len(forward) + 1):
        for name in [*step.get('inputs', []), step['output']]:
            touch(name, point)
    exposed = [*plan.get('outputs', []), *backward.get('grad_inputs', {}).values(),
               *backward.get('grad_parameters', {}).values(), *plan.get('state_updates', {}).values()]
    for expansion in shortlist_sgd_expansions(plan).values():
        exposed.extend(expansion["inputs"])
    for name in exposed:
        touch(name, end)
    for name in private:
        # Keep unused declarations dedicated instead of inferring a write or
        # deleting them. prepare() separately validates actual dataflow.
        lifetimes.setdefault(name, [0, end])
    slots, assignments, occupied = [], {}, []
    itemsize = {'f32': 4, 'i64': 8, 'bool': 1}
    for name in sorted(private, key=lambda n: (lifetimes[n][0], n)):
        spec = specs[name]
        dtype = spec.get('dtype', 'f32')
        count = math.prod(spec['shape'])
        if dtype not in itemsize or count <= 0:
            raise ValueError('native storage slots require nonempty f32, i64 or bool tensors')
        begin, finish = lifetimes[name]
        eligible = [i for i, slot in enumerate(slots)
                    if slot['dtype'] == dtype and slot['elements'] == count and occupied[i] < begin]
        if eligible:
            index = eligible[0]
        else:
            index = len(slots)
            slots.append({'dtype': dtype, 'elements': count, 'members': []})
            occupied.append(-1)
        slots[index]['members'].append(name)
        assignments[name] = index
        occupied[index] = finish
    return {'schema': 1, 'policy': 'exact-size-liveness-v1', 'slots': slots,
            'assignments': assignments, 'lifetimes': lifetimes,
            'logical_buffers': len(private), 'physical_slots': len(slots),
            'logical_bytes': sum(math.prod(specs[n]['shape']) * itemsize[specs[n].get('dtype', 'f32')] for n in private),
            'physical_bytes': sum(slot['elements'] * itemsize[slot['dtype']] for slot in slots)}


def validate_storage(plan: dict) -> dict | None:
    '''Re-derive the schedule rather than trusting persisted pointer aliases.'''
    if 'storage' not in plan:
        return None
    layout = plan['storage']
    if not isinstance(layout, dict) or layout != storage_layout(plan):
        raise ValueError('native storage schedule differs from its complete live intervals')
    return layout
