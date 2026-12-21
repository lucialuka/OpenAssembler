"""Observe input-dependent selection lengths without specializing tensor values."""
from __future__ import annotations

import copy
import sys


def mask_location():
    frame = sys._getframe(1)
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module != "torch" and not module.startswith(("openassembler.", "torch.")):
            return frame.f_code.co_filename, frame.f_lineno, frame.f_lasti
        frame = frame.f_back
    return None


class MaskLengths:
    def __init__(self, profiles):
        self.profiles = profiles
        self.visits = {}

    def select(self, location, shape):
        key = location, tuple(shape)
        visit = self.visits.get(key, 0)
        counts = [profile.get(key, ()) for profile in self.profiles]
        if any(len(items) <= visit for items in counts):
            raise ValueError("missing example shape for this Boolean selection")
        length = counts[0][visit]
        if any(items[visit] != length for items in counts):
            raise ValueError("Boolean selection length differs across the example batches")
        if not 1 <= length <= shape[0]:
            raise ValueError("Boolean selection must have a positive captured length")
        self.visits[key] = visit + 1
        return length


def observe_mask_lengths(torch, model, method, batches):
    class Observe(torch.overrides.TorchFunctionMode):
        def __init__(self):
            self.counts = {}

        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if (func is torch.Tensor.__getitem__ and len(args) == 2
                    and all(isinstance(arg, torch.Tensor) for arg in args) and args[1].dtype == torch.bool
                    and args[1].ndim == 1 and args[0].ndim >= 1 and args[0].shape[0] == args[1].numel()):
                key = mask_location(), tuple(args[0].shape)
                self.counts.setdefault(key, []).append(result.shape[0])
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
    return MaskLengths(profiles)
