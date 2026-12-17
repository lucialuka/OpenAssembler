"""Functional FX capture of a single indexed accumulation into fresh zeros."""
from __future__ import annotations

import weakref


def index_sum(messages, index, axis, shape):
    """Shape propagation and eager semantics for the native ordered reduction."""
    return messages.new_zeros(shape).index_add_(axis, index, messages)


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

        def read(self, tensor):
            self.fresh.pop(id(tensor), None)
            return tracer.scratch_results.get(id(tensor), (None, tensor))[1]

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (func is torch.Tensor.index_add_ and len(args) == 4 and not kwargs
                    and self.fresh.get(id(args[0])) is args[0] and type(args[1]) is int
                    and all(isinstance(v, torch.fx.Proxy) for v in args[2:])):
                dest, axis, index, messages = args
                self.fresh.pop(id(dest))
                result = tracer.create_proxy("call_function", index_sum,
                                             (messages, index, axis, tuple(dest.shape)), {})
                # Keep dest alive for identity-based reuse until tracing ends.
                tracer.scratch_results[id(dest)] = dest, result
                return result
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
                    and result.dtype == torch.float32 and result.device.type == "cpu"
                    and result.layout == torch.strided and not result.requires_grad):
                self.fresh[id(result)] = result
            return result

    return ScratchMode()
