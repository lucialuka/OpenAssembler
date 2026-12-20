"""Bind statically proven, read-only record fields at the flat tensor boundary."""
from types import SimpleNamespace


class RecordForward:
    def forward(self, *values):
        fields = dict(zip(self.input_fields, values, strict=True))
        return self.inner(SimpleNamespace(**fields))


def bind_record(model, fields):
    import torch

    class Wrapped(RecordForward, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = model
            self.input_fields = tuple(fields)

    return Wrapped()
