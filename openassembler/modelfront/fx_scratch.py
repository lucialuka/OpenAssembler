"""Functional FX capture of proven writes into fresh zero-filled scratch tensors."""
from __future__ import annotations

import weakref


def index_sum(messages, index, axis, shape):
    """Shape propagation and eager semantics for the native ordered reduction."""
    return messages.new_zeros(shape).index_add_(axis, index, messages)


def scratch_zeros(shape, complex_storage=False):
    import torch
    return torch.zeros(
        shape, dtype=torch.complex64 if complex_storage else torch.float32, device="cpu")


def slice_replace(base, replacement, key):
    result = base.clone()
    result[key] = replacement
    return result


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
                    and all(isinstance(v, torch.fx.Proxy) for v in args[2:])):
                dest, axis, index, messages = args
                self.fresh.pop(id(dest))
                result = tracer.create_proxy("call_function", index_sum,
                                             (messages, index, axis, tuple(dest.shape)), {})
                # Keep dest alive for identity-based reuse until tracing ends.
                tracer.scratch_results[id(dest)] = dest, result
                return result
            if (func is torch.Tensor.__setitem__ and len(args) == 3 and not kwargs
                    and self.fresh.get(id(args[0])) is args[0] and args[0].dtype == torch.complex64
                    and isinstance(args[2], torch.fx.Proxy)):
                dest, key, value = args
                current = tracer.scratch_results.get(id(dest))
                if current is None:
                    base = tracer.create_proxy("call_function", scratch_zeros, (tuple(dest.shape), True), {})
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
