"""Bind statically proven, read-only record fields at the flat tensor boundary."""
import inspect
from types import SimpleNamespace


def validate_record_constants(constants, fields):
    """Read fixed tensors and integer metadata from a pinned record contract."""
    if not isinstance(constants, dict) or not fields or len(constants) + len(fields) > 64:
        raise ValueError("model.record_constants requires a named record with at most 64 fields")
    result = {}
    for name, values in constants.items():
        if (type(name) is not str or not name.isascii() or not name.isidentifier()
                or not name[0].isalpha() or len(name) > 64 or name in fields):
            raise ValueError("model.record_constants must name public fields absent from input_fields")
        if type(values) is int and -2**31 <= values < 2**31:
            result[name] = values
        elif (isinstance(values, dict) and set(values) == {"dtype", "values"} and values["dtype"] == "i64"
              and isinstance(values["values"], list) and 1 <= len(values["values"]) <= 65536
              and all(type(v) is int and -2**63 <= v < 2**63 for v in values["values"])):
            result[name] = {"dtype": "i64", "values": list(values["values"])}
        elif (isinstance(values, list) and 1 <= len(values) <= 256
              and all(type(v) in (float, int) and abs(v) <= 3.4028234663852886e38 for v in values)):
            result[name] = [float(v) for v in values]
        else:
            raise ValueError(f"model.record_constants.{name} needs an integer, a finite FP32 vector or an int64 vector")
    return dict(sorted(result.items()))


class RecordForward:
    def forward(self, *values):
        count = len(self.input_fields)
        fields = dict(zip(self.input_fields, values[:count], strict=True))
        fields.update({name: value if type(value) is int else value.clone() for name, value in self.record_constants.items()})
        supplied = dict(zip(self.input_arguments, values[count:], strict=True))
        trailing = [supplied[name] for name in self.argument_order]
        record = SimpleNamespace(**fields)
        if self.method == "forward":
            return self.inner(record, *trailing)
        return getattr(self.inner, self.method)(record, *trailing)


def bind_record(model, fields, method="forward", *, constants=None, arguments=()):
    import torch

    class Wrapped(RecordForward, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = model
            self.input_fields = tuple(fields)
            self.input_arguments = tuple(arguments)
            self.argument_order = tuple(name for name in inspect.signature(getattr(model, method)).parameters
                                        if name in self.input_arguments) if self.input_arguments else ()
            if set(self.argument_order) != set(self.input_arguments):
                raise ValueError("compiled record arguments differ from the model signature")
            self.method = method
            self.record_constants = {}
            for name, values in (constants or {}).items():
                if type(values) is int:
                    self.record_constants[name] = values
                elif isinstance(values, dict):
                    self.record_constants[name] = torch.tensor(values["values"], dtype=torch.int64, device="cpu")
                else:
                    self.record_constants[name] = torch.tensor(values, dtype=torch.float32, device="cpu")

    return Wrapped()


class SequenceForward:
    def forward(self, *values):
        args = [list(values[start:stop]) if grouped else values[start]
                for start, stop, grouped in self.bindings]
        if self.method == "forward":
            return self.inner(*args)
        return getattr(self.inner, self.method)(*args)


def bind_sequences(model, groups, tensor_count, method="forward"):
    """Bind consecutive ABI tensors to fixed-length lists in a positional signature."""
    import torch

    params = list(inspect.signature(getattr(model, method)).parameters.values())
    bindings, names, used = [], [], set()
    start = 0
    for param in params:
        if param.kind not in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD) or start == tensor_count:
            if param.default is param.empty:
                raise ValueError("tensor input lists require a fully bound positional model signature")
            continue
        grouped = param.name in groups
        stop = start + groups.get(param.name, 1)
        if stop > tensor_count:
            raise ValueError("tensor input lists exceed the supplied tensors")
        bindings.append((start, stop, grouped))
        if grouped:
            names.extend(f"{param.name}_{i}" for i in range(stop - start))
            used.add(param.name)
        else:
            names.append(param.name)
        start = stop
    if start != tensor_count or used != groups.keys() or len(set(names)) != len(names):
        raise ValueError("tensor input list names or lengths disagree with the model signature")

    class Wrapped(SequenceForward, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = model
            self.method = method
            self.input_names = tuple(names)
            self.bindings = tuple(bindings)

    return Wrapped()
