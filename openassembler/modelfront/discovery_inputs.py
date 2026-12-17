"""Static evidence about a model's public forward interface. No repository imports."""
from __future__ import annotations

import ast
from pathlib import Path


def loss_module(rel: str, name: str) -> bool:
    path = Path(rel.lower())
    return (any(part in ("loss", "losses") for part in path.parts[:-1])
            or path.name.startswith("loss") or path.name.endswith(("_loss.py", "_losses.py"))
            or name.endswith(("Loss", "Criterion")))


def _record_fields(definitions, canonical):
    for (rel, name), node in definitions.items():
        if isinstance(node, ast.ClassDef) and any(
            canonical(rel, dec.func if isinstance(dec, ast.Call) else dec) == "dataclasses.dataclass"
            for dec in node.decorator_list
        ):
            fields = {s.target.id for s in node.body
                      if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
            if fields:
                yield name, fields


def forward_interface(key, definitions, canonical):
    """Describe required arguments only. Never turn a list or a record into a tensor."""
    rel, name = key
    cls = definitions.get(key)
    if not isinstance(cls, ast.ClassDef):
        return None
    methods = {s.name: s for s in cls.body if isinstance(s, ast.FunctionDef)}
    forward = methods.get("forward")
    result = {"entrypoint": rel, "factory": name, "required": [], "issues": []}
    if forward is None:
        alternatives = sorted(m for m in methods if m.startswith("forward_"))
        if not alternatives:
            return None  # Possibly inherited.
        result["issues"].append(f"{rel}:{cls.lineno}: missing forward() (found {', '.join(alternatives)})")
        return result
    args = forward.args
    positional = args.posonlyargs + args.args
    required = positional[1:len(positional) - len(args.defaults)]
    required.extend(a for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is None)
    records = list(_record_fields(definitions, canonical))
    for arg in required:
        item = {"name": arg.arg, "line": arg.lineno}
        ann = arg.annotation
        kind = canonical(rel, ann.value if isinstance(ann, ast.Subscript) else ann).split(".")[-1]
        if kind in ("list", "List", "dict", "Dict", "Tuple", "tuple", "Mapping", "Sequence"):
            item["container"] = kind
        elif kind != "Tensor" and records:
            reads = {n.attr for n in ast.walk(forward)
                     if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                     and n.value.id == arg.arg and isinstance(n.ctx, ast.Load)}
            matches = [(record, sorted(fields & reads)) for record, fields in records
                       if record == kind or (not kind and len(reads) >= 2 and reads <= fields)]
            if len(matches) == 1:
                item["container"], item["fields"] = matches[0]
        if "container" in item:
            fields = f" ({', '.join(item['fields'])})" if item.get("fields") else ""
            result["issues"].append(
                f"{rel}:{arg.lineno}: forward argument {arg.arg!r} uses {item['container']}{fields}. "
                "Native capture requires positional tensors with fixed shapes"
            )
        result["required"].append(item)
    return result
