"""``[[model.custom_ops]]`` in openassembler.toml: register custom kernels without
editing the model source.

    [[model.custom_ops]]
    replace = "model.py:bias_gelu"            # a function or torch.autograd.Function the model calls
    kernel = "kernels/act.py:bias_gelu"       # Python @kernel, CUDA C/C++ or PTX, relative to the root
    args = ["x", "bias", "out", "x.shape[0]", "x.shape[1]"]
    # optional: grid = "(x.numel() + 255) // 256", block = 256, smem = 0, zero_outputs = false,
    #           reference = "ref.py:bias_gelu_cpu", name = "bias_gelu",
    #           backward = "derive" | "none" | "<name of another [[model.custom_ops]] entry>"

``args``/``grid``/``block``/``smem`` are Python expressions over the reference's
parameter names and the outputs (``out``, or ``out0``, ``out1``, ...); ``math`` is
available. A function is replaced wherever the loaded repository modules refer to it;
an autograd.Function keeps working eagerly and is intercepted only during capture.
"""
from __future__ import annotations

import importlib.util
import inspect
import math
import sys
from pathlib import Path

KEYS = {"replace", "kernel", "args", "grid", "block", "smem", "zero_outputs", "reference", "name", "backward",
        "workspaces"}
_BUILTINS = {"min": min, "max": max, "len": len, "int": int, "float": float, "abs": abs, "round": round,
             "tuple": tuple, "range": range}


def validate(entries) -> list[dict]:
    if not isinstance(entries, list) or any(not isinstance(e, dict) for e in entries):
        raise ValueError("model.custom_ops must be an array of tables ([[model.custom_ops]])")
    names = set()
    for index, entry in enumerate(entries):
        where = f"model.custom_ops[{index}]"
        unknown = set(entry) - KEYS
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)} (allowed: {sorted(KEYS)})")
        for key in ("replace", "kernel"):
            if not isinstance(entry.get(key), str) or ":" not in entry[key]:
                raise ValueError(f"{where}.{key} must be 'path/to/file:name'")
            rel_part, _, attr_part = entry[key].rpartition(":")
            if not rel_part or not attr_part or any(not p.isidentifier() for p in attr_part.split(".")):
                raise ValueError(f"{where}.{key} must be 'path/to/file:name' (e.g. model.py:fn or model.py:Class.method)")
        if "reference" in entry and (not isinstance(entry["reference"], str) or ":" not in entry["reference"]):
            raise ValueError(f"{where}.reference must be 'path/to/file:name'")
        if "args" in entry and (not isinstance(entry["args"], list) or any(not isinstance(a, str) for a in entry["args"])):
            raise ValueError(f"{where}.args must be a list of expression strings")
        if "workspaces" in entry:
            workspaces = entry["workspaces"]
            if (not isinstance(workspaces, list) or not 1 <= len(workspaces) <= 16
                    or any(type(expr) is not str or not expr for expr in workspaces)):
                raise ValueError(f"{where}.workspaces must be a list of 1 to 16 shape expressions")
            if "args" not in entry or entry.get("backward") != "none":
                raise ValueError(f"{where}.workspaces requires explicit args and backward = 'none'")
        for key in ("grid", "block", "smem"):
            value = entry.get(key)
            if value is not None and not (isinstance(value, str) or type(value) is int or
                                          (isinstance(value, list) and all(type(v) is int for v in value))):
                raise ValueError(f"{where}.{key} must be an int, a list of ints or an expression string")
        if "zero_outputs" in entry and type(entry["zero_outputs"]) is not bool:
            raise ValueError(f"{where}.zero_outputs must be true or false")
        name = entry.get("name", entry["replace"].rsplit(":", 1)[1])
        if not isinstance(name, str) or name in names:
            raise ValueError(f"{where}.name must be a unique string")
        names.add(name)
    for index, entry in enumerate(entries):
        backward = entry.get("backward", "derive")
        if not isinstance(backward, str) or (backward not in ("derive", "none") and backward not in names):
            raise ValueError(f"model.custom_ops[{index}].backward must be 'derive', 'none' or the name of "
                             "another custom op entry")
    return entries


def _module_for(root: Path, relative: str):
    path = (root / relative).resolve()
    if not path.is_file() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"custom op source {relative!r} is not a file in the repository")
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve() == path:
            return module
    name = "_oa_custom_source_" + str(abs(hash(str(path))))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _resolve_with_parent(root: Path, target: str):
    relative, _, attribute = target.rpartition(":")
    module = _module_for(root, relative)
    parent = module
    parts = attribute.split(".")
    for part in parts[:-1]:
        if not hasattr(parent, part):
            raise ValueError(f"custom op: {relative} has no {attribute!r}")
        parent = getattr(parent, part)
    attr_name = parts[-1]
    if not hasattr(parent, attr_name):
        raise ValueError(f"custom op: {relative} has no {attribute!r}")
    return module, parent, attr_name, getattr(parent, attr_name)


def _resolve(root: Path, target: str):
    module, _, _, value = _resolve_with_parent(root, target)
    return module, value


def _expression(text, parameters, workspace_count=0):
    code = compile(text, f"<custom_ops expression {text!r}>", "eval")

    def evaluate(*values):
        scope = dict(zip(parameters, values))
        extra = values[len(parameters):]
        if workspace_count:
            extra, workspaces = extra[:-workspace_count], extra[-workspace_count:]
            scope.update({f"work{i}": value for i, value in enumerate(workspaces)})
        if len(extra) == 1:
            scope["out"] = extra[0]
        for index, value in enumerate(extra):
            scope[f"out{index}"] = value
        return eval(code, {"__builtins__": _BUILTINS, "math": math}, scope)

    return evaluate


def _launch_value(value, parameters):
    if isinstance(value, str):
        return _expression(value, parameters)
    if isinstance(value, list):
        return tuple(value)
    return value


def _expressions(texts, parameters, workspace_count=0):
    evaluators = [_expression(text, parameters, workspace_count) for text in texts]

    def evaluate(*values):
        return tuple(expr(*values) for expr in evaluators)

    return evaluate


def apply(root: Path, entries: list[dict]) -> list:
    """Create the CustomOp objects and install them; returns them in order."""
    import torch
    from openassembler.ops import CustomOp, _decorate_function_class
    root = Path(root).resolve()
    created = {}
    ordered = sorted(entries, key=lambda e: e.get("backward", "derive") not in ("derive", "none"))
    for entry in ordered:
        module, parent, attr_name, target = _resolve_with_parent(root, entry["replace"])
        reference = _resolve(root, entry["reference"])[1] if "reference" in entry else None
        is_function_class = isinstance(target, type) and issubclass(target, torch.autograd.Function)
        is_class_member = isinstance(parent, type)
        static_member = inspect.getattr_static(parent, attr_name) if is_class_member else None
        is_staticmethod = isinstance(static_member, staticmethod)
        is_classmethod = isinstance(static_member, classmethod)
        is_instance_method = is_class_member and not is_staticmethod and not is_classmethod and not is_function_class
        if is_classmethod and reference is None:
            raw_cls_fn = static_member.__func__
            def bound_cls_ref(*args, _fn=raw_cls_fn, _cls=parent, **kwargs):
                return _fn(_cls, *args, **kwargs)
            bound_cls_ref.__name__ = attr_name
            try:
                sig = inspect.signature(raw_cls_fn)
                bound_cls_ref.__signature__ = sig.replace(parameters=list(sig.parameters.values())[1:])
            except (TypeError, ValueError):
                pass
            signature_source = bound_cls_ref
        else:
            bound_cls_ref = None
            signature_source = reference or (target.forward if is_function_class else target)
        try:
            parameters = list(inspect.signature(signature_source).parameters)
        except (TypeError, ValueError):
            parameters = []
        if reference is None and (is_function_class or is_instance_method):
            parameters = parameters[1:]                     # forward(ctx, ...) or method(self, ...)
        name = entry.get("name", entry["replace"].rsplit(":", 1)[1])
        backward = entry.get("backward", "derive")
        backward = None if backward == "none" else backward if backward == "derive" else created[backward]
        workspaces = entry.get("workspaces", ())
        if any(f"work{i}" in parameters for i in range(len(workspaces))):
            raise ValueError(f"custom op {name}: reference parameter conflicts with a workspace name")
        options = dict(
            grid=_launch_value(entry.get("grid"), parameters),
            block=_launch_value(entry.get("block", 256), parameters),
            smem=_launch_value(entry.get("smem", 0), parameters),
            args=_expressions(entry["args"], parameters, len(workspaces)) if "args" in entry else None,
            workspaces=_expressions(workspaces, parameters) if workspaces else None,
            backward=backward, zero_outputs=entry.get("zero_outputs", False))
        kernel = entry["kernel"]
        if is_function_class:
            if getattr(target, "_openassembler_custom_op", None) is None:
                _decorate_function_class(target, kernel, reference=reference,
                                         defined_in=str(root / "openassembler.toml"), name=name, **options)
            created[name] = target._openassembler_custom_op
            continue
        if isinstance(target, CustomOp):
            created[name] = target
            continue
        ref_fn = reference or bound_cls_ref or target
        op = CustomOp(
            ref_fn, kernel, name=name, defined_in=str(root / "openassembler.toml"),
            _bind_self=is_instance_method, _pass_self_to_reference=(reference is None), **options,
        )
        replaced = 0
        if is_class_member:
            setattr(parent, attr_name, staticmethod(op) if (is_staticmethod or is_classmethod) else op)
            replaced += 1
        for loaded in list(sys.modules.values()):
            file = getattr(loaded, "__file__", None)
            if not file or not Path(file).resolve().is_relative_to(root):
                continue
            for attribute, value in list(vars(loaded).items()):
                if value is target:
                    setattr(loaded, attribute, op)
                    replaced += 1
        if not replaced:
            raise ValueError(f"custom op {name}: {entry['replace']} is not referenced by any loaded module")
        created[name] = op
    return list(created.values())
