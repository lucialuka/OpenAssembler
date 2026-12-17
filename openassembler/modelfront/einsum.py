"""Lower static Einstein summation to native views, reductions and matrix products."""

import math
import string
from collections import Counter
from itertools import combinations

from .kernels import MAX_ELEMENTS
from .kernels_batched import MAX_PERMUTE_RANK, tiny_bmm_widths


_LETTERS = string.ascii_uppercase + string.ascii_lowercase


def einsum_arguments(args):
    """Return FX operand references and the equation in string form."""
    if not args:
        raise ValueError("einsum requires an equation and operands")
    if isinstance(args[0], str):
        operands = args[1:]
        if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
            operands = operands[0]
        return operands, args[0]

    def subscript(indices):
        if not isinstance(indices, (list, tuple)) or any(
                item is not Ellipsis and (type(item) is not int or not 0 <= item < 52) for item in indices):
            raise ValueError("einsum needs static integer sublists")
        return "".join("..." if item is Ellipsis else _LETTERS[item] for item in indices)

    operand_end = len(args) - len(args) % 2
    equation = ",".join(subscript(indices) for indices in args[1:operand_end:2])
    if operand_end < len(args):
        equation += "->" + subscript(args[-1])
    return args[:operand_end:2], equation


def _normalize(equation, shapes):
    left, arrow, right = "".join(equation.split()).partition("->")
    terms = left.split(",")
    if not shapes or len(terms) != len(shapes):
        raise ValueError("einsum equation and operand count disagree")
    widths = []
    for term, shape in zip(terms, shapes):
        if len(shape) > MAX_PERMUTE_RANK:
            raise ValueError(f"einsum operand rank exceeds {MAX_PERMUTE_RANK}")
        letters = term.replace("...", "", 1)
        if any(c not in _LETTERS for c in letters):
            raise ValueError("invalid einsum input subscript")
        width = len(shape) - len(letters)
        if width < 0 or width and "..." not in term:
            raise ValueError("einsum subscript rank disagrees with its operand")
        widths.append(width)
    ellipsis = tuple(f"@{i}" for i in range(max(widths)))

    def expand(term, axes):
        start, dots, end = term.partition("...")
        if not dots:
            return tuple(start)
        return (*start, *axes, *end)

    labels = [expand(term, ellipsis[len(ellipsis)-width:]) for term, width in zip(terms, widths)]
    sizes = {}
    for term, shape in zip(labels, shapes):
        local = {}
        for label, size in zip(term, shape):
            if local.setdefault(label, size) != size:
                raise ValueError("repeated einsum subscripts require equal dimensions")
            old = sizes.get(label, 1)
            if old != size and old != 1 and size != 1:
                raise ValueError("einsum subscript dimensions are not broadcastable")
            sizes[label] = max(old, size)
    if arrow:
        output = expand(right, ellipsis)
        if len(set(output)) != len(output) or any(label not in sizes for label in output):
            raise ValueError("einsum output subscripts must be distinct input subscripts")
    else:
        counts = Counter(label for term in labels for label in term)
        output = (*ellipsis, *(c for c in _LETTERS if counts[c] == 1))
    if len(output) > MAX_PERMUTE_RANK or math.prod(sizes[c] for c in output) > MAX_ELEMENTS:
        raise ValueError("einsum output exceeds native model tensor limits")
    return labels, output, sizes


def lower_einsum(equation, operands, output, specs, emit, view, fresh, *, math_mode):
    """Emit a contraction using the same operations as the rest of the model graph."""
    shapes = [tuple(specs[name]["shape"]) for name in operands]
    terms, output_axes, sizes = _normalize(equation, shapes)
    output_shape = tuple(specs[output]["shape"])
    if output_shape != tuple(sizes[c] for c in output_axes):
        raise ValueError("einsum output disagrees with shape propagation")

    def reshape(name, shape):
        return name if tuple(specs[name]["shape"]) == tuple(shape) else view([name], fresh("einsum_view", shape))

    def permute(name, axes):
        if tuple(axes) == tuple(range(len(axes))):
            return name
        dims = [specs[name]["shape"][i] for i in axes]
        return emit("permute", [name], fresh("einsum_permute", dims), {"axes": list(axes)})

    def diagonal(name, axes):
        unique = tuple(dict.fromkeys(axes))
        if len(unique) == len(axes):
            return name, axes
        groups = [tuple(i for i, label in enumerate(axes) if label == c) for c in unique]
        grouped = permute(name, [i for group in groups for i in group])
        logical = [math.prod(specs[name]["shape"][i] for i in group) for group in groups]
        for i, group in enumerate(groups):
            if len(group) == 1:
                continue
            width = specs[name]["shape"][group[0]]
            if width == 1:
                continue
            before, after = math.prod(logical[:i]), math.prod(logical[i+1:])
            packed = reshape(grouped, (before, logical[i], after))
            stride = (logical[i] - 1) // (width - 1)
            grouped = emit("basic_slice", [packed], fresh("einsum_diagonal", (before, width, after)),
                           {"index": [[0, 1, before], [0, stride, width], [0, 1, after]]})
            logical[i] = width
        return reshape(grouped, logical), unique

    def eliminate(name, axes, keep):
        if all(c in keep for c in axes):
            return name, axes
        retained = tuple(c for c in axes if c in keep)
        reduced = emit("sum_to", [name], fresh("einsum_sum", [sizes[c] if c in keep else 1 for c in axes]))
        return reshape(reduced, [sizes[c] for c in retained]), retained

    operands_and_axes = []
    for name, axes in zip(operands, terms):
        name, axes = diagonal(name, axes)
        active = tuple(axis for axis, dim in zip(axes, specs[name]["shape"]) if dim != 1)
        operands_and_axes.append((reshape(name, [sizes[c] for c in active]), active))
    active_output = tuple(c for c in output_axes if sizes[c] != 1)
    output_set = set(active_output)

    def layout(left, right, keep):
        shared = set(left) & set(right)
        batch = tuple(c for c in left if c in shared and c in keep)
        contract = tuple(c for c in left if c in shared and c not in keep)
        rows = tuple(c for c in left if c not in shared)
        cols = tuple(c for c in right if c not in shared)
        tiny = bool(batch and math_mode == "fp32"
                    and tiny_bmm_widths(math.prod(sizes[c] for c in cols), math.prod(sizes[c] for c in contract)))
        right_matrix = contract + cols if batch and not tiny else cols + contract
        return batch + rows + contract, batch + right_matrix, batch + rows + cols, tiny

    def contract(lhs, rhs, keep, final):
        a, left = eliminate(*lhs, set(rhs[1]) | keep)
        b, right = eliminate(*rhs, set(lhs[1]) | keep)

        def reorder(name, have, want):
            return permute(name, [have.index(c) for c in want])

        summed = (set(left) & set(right)) - keep
        if not summed:
            axes = active_output if final else tuple(dict.fromkeys((*left, *right)))

            def align(name, have):
                name = reorder(name, have, [c for c in axes if c in have])
                return reshape(name, [sizes[c] if c in have else 1 for c in axes])

            result = emit("broadcast_mul", [align(a, left), align(b, right)],
                          fresh("einsum_mul", [sizes[c] for c in axes]))
            return result, axes

        def packing_cost(one, two):
            left_order, right_order, result, tiny = layout(one, two, keep)
            copies = (math.prod(sizes[c] for c in one) * (one != left_order)
                      + math.prod(sizes[c] for c in two) * (two != right_order)
                      + math.prod(sizes[c] for c in result) * (final and result != active_output))
            return copies, not tiny

        if packing_cost(right, left) < packing_cost(left, right):
            a, b, left, right = b, a, right, left
        a_order, b_order, axes, tiny = layout(left, right, keep)
        shared = set(left) & set(right)
        batch = math.prod(sizes[c] for c in shared & keep)
        m = math.prod(sizes[c] for c in left if c not in shared)
        n = math.prod(sizes[c] for c in right if c not in shared)
        k = math.prod(sizes[c] for c in summed)
        a, b = reorder(a, left, a_order), reorder(b, right, b_order)
        if tiny:
            result = emit("bmm_tiny", [reshape(a, (batch, m, k)), reshape(b, (batch, n, k))],
                          fresh("einsum_bmm", (batch, m, n)))
        elif batch > 1:
            result = emit("bmm", [reshape(a, (batch, m, k)), reshape(b, (batch, k, n))],
                          fresh("einsum_bmm", (batch, m, n)))
        else:
            result = emit("linear", [reshape(a, (m, k)), reshape(b, (n, k))],
                          fresh("einsum_linear", (m, n)), {"m": m, "n": n, "k": k})
        return reshape(result, [sizes[c] for c in axes]), axes

    while len(operands_and_axes) > 1:
        axes_list = [set(axes) for _, axes in operands_and_axes]
        uses = Counter(c for axes in axes_list for c in axes)
        choices = []
        for i, j in combinations(range(len(axes_list)), 2):
            left, right = axes_list[i], axes_list[j]
            merged = left | right
            keep = {c for c in merged if c in output_set or uses[c] > (c in left) + (c in right)}
            elements = math.prod(sizes[c] for c in keep)
            if len(keep) <= MAX_PERMUTE_RANK and elements <= MAX_ELEMENTS:
                choices.append((math.prod(sizes[c] for c in merged), elements, i, j, keep))
        if not choices:
            raise ValueError("einsum contraction would exceed native model intermediate limits")
        _, _, i, j, keep = min(choices)
        result = contract(operands_and_axes[i], operands_and_axes[j], keep, len(axes_list) == 2)
        operands_and_axes[i] = result
        del operands_and_axes[j]

    name, axes = eliminate(*operands_and_axes[0], output_set)
    ordered = permute(name, [axes.index(c) for c in active_output])
    return view([ordered], output)
