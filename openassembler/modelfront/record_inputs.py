"""Bind statically proven, read-only record fields at the flat tensor boundary."""
from types import SimpleNamespace


def validate_record_constants(constants, fields):
    """Read small FP32 constants from a pinned record contract."""
    if not isinstance(constants, dict) or not fields or len(constants) + len(fields) > 64:
        raise ValueError("model.record_constants requires a named record with at most 64 fields")
    for name, values in constants.items():
        if (type(name) is not str or not name.isascii() or not name.isidentifier()
                or not name[0].isalpha() or len(name) > 64 or name in fields):
            raise ValueError("model.record_constants must name public fields absent from input_fields")
        if (not isinstance(values, list) or not 1 <= len(values) <= 256
                or any(type(value) not in (float, int) or not abs(value) <= 3.4028234663852886e38
                       for value in values)):
            raise ValueError(f"model.record_constants.{name} requires 1 to 256 finite FP32 values")
    return {name: [float(value) for value in values] for name, values in sorted(constants.items())}


class RecordForward:
    def forward(self, *values):
        fields = dict(zip(self.input_fields, values, strict=True))
        fields.update({name: tensor.clone() for name, tensor in self.record_constants.items()})
        record = SimpleNamespace(**fields)
        if self.method == "forward":
            return self.inner(record)
        return getattr(self.inner, self.method)(record)


def bind_record(model, fields, method="forward", *, constants=None):
    import torch

    class Wrapped(RecordForward, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = model
            self.input_fields = tuple(fields)
            self.method = method
            self.record_constants = {name: torch.tensor(values, dtype=torch.float32, device="cpu")
                                     for name, values in (constants or {}).items()}

    return Wrapped()
