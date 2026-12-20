"""Bind statically proven, read-only record fields at the flat tensor boundary."""
from types import SimpleNamespace


class RecordForward:
    def forward(self, *values):
        fields = dict(zip(self.input_fields, values, strict=True))
        record = SimpleNamespace(**fields)
        if self.method == "forward":
            return self.inner(record)
        return getattr(self.inner, self.method)(record)


def bind_record(model, fields, method="forward"):
    import torch

    class Wrapped(RecordForward, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = model
            self.input_fields = tuple(fields)
            self.method = method

    return Wrapped()
