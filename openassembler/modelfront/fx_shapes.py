"""Observe input-dependent selection lengths without specializing tensor values."""
from __future__ import annotations

import copy
import math
import sys


def operation_location():
    frame = sys._getframe(1)
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module != "torch" and not module.startswith(("openassembler.", "torch.")):
            return frame.f_code.co_filename, frame.f_lineno, frame.f_lasti
        frame = frame.f_back
    return None


class ShapeProfile:
    def __init__(self, profiles):
        self.profiles = profiles
        self.visits = {}

    def _take(self, key, label):
        visit = self.visits.get(key, 0)
        counts = [profile.get(key, ()) for profile in self.profiles]
        if any(len(items) <= visit for items in counts):
            raise ValueError(f"missing example for this {label}")
        value = counts[0][visit]
        if any(items[visit] != value for items in counts):
            raise ValueError(f"{label} differs across the example batches")
        self.visits[key] = visit + 1
        return value

    def selection_length(self, location, source_shape, mask_shape):
        key = "selection", location, tuple(source_shape), tuple(mask_shape)
        length = self._take(key, "Boolean selection length")
        if not 1 <= length <= math.prod(mask_shape):
            raise ValueError("Boolean selection must have a positive captured length")
        return length

    def branch_value(self, location):
        return self._take(("branch", location), "Boolean branch condition")


def guard_boolean(value, expected):
    if bool(value) != expected:
        raise ValueError("Boolean branch condition differs from the compiled example")
    return value


def observe_example_shapes(torch, model, method, batches):
    class Observe(torch.overrides.TorchFunctionMode):
        def __init__(self):
            self.counts = {}

        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.Tensor.__getitem__ and len(args) == 2:
                source, mask = args
                if isinstance(mask, tuple) and len(mask) == 1:
                    mask = mask[0]
                if (isinstance(source, torch.Tensor) and isinstance(mask, torch.Tensor) and mask.dtype == torch.bool
                        and mask.ndim > 0 and source.shape[:mask.ndim] == mask.shape):
                    key = "selection", operation_location(), tuple(source.shape), tuple(mask.shape)
                    self.counts.setdefault(key, []).append(result.shape[0])
            elif (func is torch.Tensor.__bool__ and len(args) == 1
                  and args[0].dtype == torch.bool and args[0].ndim == 0):
                self.counts.setdefault(("branch", operation_location()), []).append(result)
            return result

    profiles = []
    for batch in batches:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            owner = copy.deepcopy(model)
            call = owner if method == "forward" else getattr(owner, method)
            inputs = [value.detach().clone() for value in batch]
            with Observe() as observer:
                call(*inputs)
            profiles.append(observer.counts)
    return ShapeProfile(profiles)
