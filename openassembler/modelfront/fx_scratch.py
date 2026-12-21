"""Functional FX capture of proven writes into fresh scratch tensors."""
from __future__ import annotations

import operator
import weakref


def index_sum(messages, index, axis, shape):
    """Shape propagation and eager semantics for the native ordered reduction."""
    return messages.new_zeros(shape).index_add_(axis, index, messages)


def index_sum_like(messages, index, axis, template):
    import torch
    return torch.zeros_like(template).index_add_(axis, index, messages)


def scratch_zeros(shape, complex_storage=False):
    import torch
    return torch.zeros(
        shape, dtype=torch.complex64 if complex_storage else torch.float32, device="cpu")


def slice_replace(base, replacement, key):
    result = base.clone()
    result[key] = replacement
    return result


def collect_scratch_writes(torch, graph, enabled):
    """Prove scratch mutations and collect complete zero-filled slice writes for stacking."""
    from .graph import ModelGraphError, _node_error

    writes = [node for node in graph.nodes if node.op == "call_function" and node.target is operator.setitem]
    reductions = [node for node in graph.nodes if enabled and node.op == "call_method"
                  and node.target == "index_add_" and len(node.args) == 4 and not node.kwargs
                  and isinstance(node.args[0], torch.fx.Node) and node.args[0].op == "call_function"
                  and node.args[0].target is torch.zeros_like and len(node.args[0].args) == 1 and not node.args[0].kwargs]
    if not writes and not reductions:
        return {}

    def reject(node, reason):
        raise ModelGraphError(_node_error(node, reason))

    groups = {}
    cloned = {}
    for write in writes:
        dest, key, value = write.args
        if (enabled and isinstance(dest, torch.fx.Node) and dest.op == "call_method"
                and dest.target == "clone" and len(dest.args) == 1 and not dest.kwargs
                and isinstance(value, torch.fx.Node) and value is not dest and not write.users):
            cloned.setdefault(dest, []).append(write)
            continue
        if (not enabled or not isinstance(dest, torch.fx.Node) or dest.op != "call_function"
                or dest.target is not torch.zeros_like or len(dest.args) != 1 or dest.kwargs
                or not isinstance(value, torch.fx.Node) or value is dest):
            reject(write, "native indexed writes require allow_inplace and fresh torch.zeros_like scratch")
        key = key if isinstance(key, tuple) else (key,)
        indices = [(axis, item) for axis, item in enumerate(key) if type(item) is int]
        if len(indices) != 1 or any(type(item) is not int and item != slice(None) for item in key):
            reject(write, "scratch assignment must select one fixed index and full slices")
        axis, index = indices[0]
        groups.setdefault(dest, []).append((write, axis, index, len(key)))

    positions = {node: i for i, node in enumerate(graph.nodes)}
    for dest, items in groups.items():
        last, last_axis, *_ = items[-1]
        assignments = {write for write, *_ in items}
        if len(items) > 256 or any(axis != last_axis for _, axis, _, _ in items):
            reject(last, "scratch writes require one axis and at most 256 assignments")
        if any(user not in assignments and positions[user] <= positions[last] for user in dest.users):
            reject(last, "scratch tensor is read before its final assignment")
    for dest, assignments in cloned.items():
        last = assignments[-1]
        readers = [reader for reader in dest.users if reader not in assignments]
        if len(assignments) > 256 or any(positions[user] <= positions[last] for user in readers):
            reject(last, "cloned scratch needs at most 256 writes before its first read")
    for reduction in reductions:
        dest = reduction.args[0]
        if (dest in reduction.args[2:]
                or any(positions[user] <= positions[reduction] for user in dest.users if user is not reduction)):
            reject(reduction, "indexed accumulation requires a fresh scratch tensor before its first read")
    for dest, assignments in cloned.items():
        readers = [reader for reader in dest.users if reader not in assignments]
        result = dest.args[0]
        for write in assignments:
            with graph.inserting_before(write):
                result = graph.call_function(slice_replace, (result, write.args[2], write.args[1]))
                result.meta = dict(write.meta)
            graph.erase_node(write)
        for reader in readers:
            reader.replace_input_with(dest, result)
        graph.erase_node(dest)
    for reduction in reductions:
        dest, axis, index, messages = reduction.args
        with graph.inserting_before(reduction):
            result = graph.call_function(index_sum_like, (messages, index, axis, dest.args[0]))
            result.meta = dict(reduction.meta)
        reduction.replace_all_uses_with(result)
        dest.replace_all_uses_with(result)
        graph.erase_node(reduction)
        graph.erase_node(dest)
    return groups


def stack_slice_writes(torch, graph, groups):
    """Replace complete writes along one axis with a stack of the assigned values."""
    from .graph import ModelGraphError, _node_error

    for dest, items in groups.items():
        last, axis, *_ = items[-1]
        meta = dest.meta["tensor_meta"]
        if (meta.dtype != torch.float32 or len(meta.shape) > 8 or axis >= len(meta.shape)
                or any(key_size > len(meta.shape) for _, _, _, key_size in items)):
            raise ModelGraphError(_node_error(last, "scratch assignment requires an FP32 tensor and a valid axis"))
        axis_size = meta.shape[axis]
        indexed = {idx % axis_size: write.args[2] for write, _, idx, _ in items if -axis_size <= idx < axis_size}
        if len(indexed) != len(items) or len(indexed) != axis_size:
            raise ModelGraphError(_node_error(last, "scratch assignments must cover each index of the axis exactly once"))
        slice_shape = (*meta.shape[:axis], *meta.shape[axis + 1:])
        for write, *_ in items:
            src_meta = write.args[2].meta.get("tensor_meta")
            if (not hasattr(src_meta, "shape") or tuple(src_meta.shape) != slice_shape or src_meta.dtype != meta.dtype):
                raise ModelGraphError(_node_error(write, "scratch assignment requires identical slice shape and dtype"))
        with graph.inserting_after(last):
            stack = graph.call_function(torch.stack, ([indexed[i] for i in range(axis_size)],), {"dim": axis})
            stack.meta = dict(dest.meta)
        dest.replace_all_uses_with(stack)
        for write, *_ in items:
            graph.erase_node(write)
        graph.erase_node(dest)


def capture_scratch(torch, tracer):
    """Track provenance while tracing. Never infer freshness from zero contents.

    FX normally stores torch.zeros with constant dimensions as a module
    attribute. Mutating that attribute during ShapeProp would incorrectly bake
    the example values into every invocation. Rebind subsequent uses to the
    functional result, including when the scratch tensor itself is returned.
    """
    from torch.utils._pytree import tree_map_only

    class ScratchMode(torch.overrides.TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.fresh = weakref.WeakValueDictionary()
            self.rows = {}
            self.written = {}

        def read(self, tensor):
            self.fresh.pop(id(tensor), None)
            if row := self.rows.pop(id(tensor), None):
                recorded, root, _ = row
                if recorded() is tensor:
                    self.fresh.pop(id(root), None)
            return tracer.scratch_results.get(id(tensor), (None, tensor))[1]

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (func is torch.Tensor.__getitem__ and len(args) == 2 and not kwargs
                    and self.fresh.get(id(args[0])) is args[0] and args[0].dtype == torch.float32
                    and (id(args[0]) not in tracer.scratch_results or id(args[0]) in self.written)
                    and args[0].ndim >= 2 and type(args[1]) is int):
                dest, index = args
                length = dest.shape[0]
                index = index + length if index < 0 else index
                already_written = index in self.written.get(id(dest), ())
                duplicate = any(ref() is not None and root is dest and other == index
                                for ref, root, other in self.rows.values())
                if 0 <= index < length and not already_written and not duplicate:
                    row = func(dest, index)
                    self.rows[id(row)] = weakref.ref(row), dest, index
                    return row
            if (func is torch.Tensor.index_add_ and len(args) == 4 and not kwargs
                    and type(args[1]) is int and all(isinstance(v, torch.fx.Proxy) for v in args[2:])
                    and id(args[0]) in self.rows):
                view, axis, index, messages = args
                recorded, root, row = self.rows.pop(id(view))
                ready = self.fresh.get(id(root)) is root and row not in self.written.get(id(root), ())
                if recorded() is view and ready:
                    result = tracer.create_proxy("call_function", index_sum,
                                                 (messages, index, axis, tuple(view.shape)), {})
                    current = tracer.scratch_results.get(id(root))
                    if current is None:
                        parent = tracer.create_proxy("call_function", scratch_zeros, (tuple(root.shape),), {})
                    else:
                        parent = current[1]
                    updated = tracer.create_proxy("call_function", slice_replace, (parent, result, row), {})
                    tracer.scratch_results[id(root)] = root, updated
                    tracer.scratch_results[id(view)] = view, result
                    self.written.setdefault(id(root), set()).add(row)
                    return result
            if (func is torch.Tensor.index_add_ and len(args) == 4 and not kwargs
                    and self.fresh.get(id(args[0])) is args[0] and args[0].dtype == torch.float32
                    and type(args[1]) is int
                    and isinstance(args[2], (torch.fx.Proxy, torch.Tensor))
                    and isinstance(args[3], (torch.fx.Proxy, torch.Tensor))
                    and any(isinstance(value, torch.fx.Proxy) for value in args[2:])):
                dest, axis, index, messages = args
                self.fresh.pop(id(dest))
                result = tracer.create_proxy("call_function", index_sum,
                                             (messages, index, axis, tuple(dest.shape)), {})
                # Keep dest alive for identity-based reuse until tracing ends.
                tracer.scratch_results[id(dest)] = dest, result
                return result
            if (func is torch.Tensor.scatter_add_ and len(args) == 4 and not kwargs
                    and self.fresh.get(id(args[0])) is args[0] and args[0].dtype == torch.float32
                    and type(args[1]) is int and isinstance(args[2], (torch.fx.Proxy, torch.Tensor))
                    and isinstance(args[3], torch.fx.Proxy)):
                dest, axis, index, messages = args
                if id(dest) not in self.written and not any(root is dest for _, root, _ in self.rows.values()):
                    current = tracer.scratch_results.get(id(dest))
                    base = current[1] if current else tracer.create_proxy("call_function", scratch_zeros,
                                                                        (tuple(dest.shape),), {})
                    result = tracer.create_proxy("call_function", torch.scatter_add, (base, axis, index, messages), {})
                    tracer.scratch_results[id(dest)] = dest, result
                    return result
            if (func is torch.Tensor.__setitem__ and len(args) == 3 and not kwargs
                    and self.fresh.get(id(args[0])) is args[0]
                    and args[0].dtype in (torch.float32, torch.complex64)):
                dest, key, value = args
                current = tracer.scratch_results.get(id(dest))
                has_row_alias = (id(dest) in self.written
                                 or any(ref() is not None and root is dest for ref, root, _ in self.rows.values()))
                scalar_write = current is not None and dest.dtype == torch.float32 and type(value) in (int, float)
                if not has_row_alias and (isinstance(value, torch.fx.Proxy) or scalar_write):
                    if current is None:
                        base = tracer.create_proxy("call_function", scratch_zeros,
                                                   (tuple(dest.shape), dest.dtype == torch.complex64), {})
                    else:
                        base = current[1]
                    result = tracer.create_proxy("call_function", slice_replace, (base, value, key), {})
                    tracer.scratch_results[id(dest)] = dest, result
                    return None
            if self.fresh or tracer.scratch_results:
                rebound = args and id(args[0]) in tracer.scratch_results
                args, kwargs = tree_map_only(torch.Tensor, self.read, (args, kwargs))
                if rebound:
                    # Unbound C Tensor methods reject a Proxy as "self".
                    # Dispatch through the proxy so FX records the read.
                    method = getattr(func, "__name__", "")
                    if method == "__get__":
                        return getattr(args[0], func.__self__.__name__)
                    if getattr(torch.Tensor, method, None) is func:
                        return getattr(args[0], method)(*args[1:], **kwargs)
            result = func(*args, **kwargs)
            if (func is torch.zeros and "out" not in kwargs and isinstance(result, torch.Tensor)
                    and result.dtype in (torch.float32, torch.complex64) and result.device.type == "cpu"
                    and result.layout == torch.strided and not result.requires_grad):
                self.fresh[id(result)] = result
            return result

    return ScratchMode()
