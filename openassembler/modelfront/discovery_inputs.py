"""Static evidence about a model's public forward interface. No repository imports."""
from __future__ import annotations

import ast
import json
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
                tensor_fields = set()
                integer_fields = set()
                if (not node.bases and not node.keywords and len(node.decorator_list) == 1
                        and all(isinstance(s, ast.AnnAssign) or
                                isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                for s in node.body)):
                    tensor_fields = {s.target.id for s in node.body if isinstance(s, ast.AnnAssign)
                                     and isinstance(s.target, ast.Name) and s.value is None
                                     and canonical(rel, s.annotation) == "torch.Tensor"}
                    integer_fields = {s.target.id for s in node.body if isinstance(s, ast.AnnAssign)
                                      and isinstance(s.target, ast.Name) and s.value is None
                                      and canonical(rel, s.annotation) in ("int", "builtins.int")}
                yield name, fields, tensor_fields, integer_fields


def _child_forward(key, function, call, definitions, canonical, local_key):
    rel, _ = key
    owner = definitions[key]
    positionals = function.args.posonlyargs + function.args.args
    ref = call.func
    if (not positionals or not isinstance(ref, ast.Attribute) or not isinstance(ref.value, ast.Name)
            or ref.value.id != positionals[0].arg or call.keywords):
        return None
    if any(isinstance(n, ast.FunctionDef) and (n.name == ref.attr or n.name in ("__getattr__", "__getattribute__", "__setattr__"))
           for n in owner.body):
        return None
    constructors = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
    if len(constructors) != 1:
        return None
    init = constructors[0]
    params = init.args.posonlyargs + init.args.args
    if not params or init.decorator_list:
        return None
    writes = {n for n in ast.walk(owner) if isinstance(n, ast.Attribute) and n.attr == ref.attr
              and isinstance(n.ctx, (ast.Store, ast.Del))}
    if len(writes) != 1:
        return None
    for line in init.body:
        if not isinstance(line, ast.Assign) or len(line.targets) != 1 or not isinstance(line.value, ast.Call):
            continue
        dest = line.targets[0]
        if (dest not in writes or not isinstance(dest.value, ast.Name) or dest.value.id != params[0].arg):
            continue
        target_key = local_key(rel, line.value.func)
        target = definitions.get(target_key)
        if (not isinstance(target, ast.ClassDef) or target.decorator_list or target.keywords
                or [canonical(target_key[0], base) for base in target.bases] != ["torch.nn.Module"]):
            return None
        if any(isinstance(n, ast.FunctionDef) and n.name in ("__call__", "__getattr__", "__getattribute__")
               for n in target.body):
            return None
        methods = [n for n in target.body if isinstance(n, ast.FunctionDef) and n.name == "forward"]
        if len(methods) == 1 and not methods[0].decorator_list:
            return target_key, methods[0]
    return None


def _record_reads(key, method, parameter, definitions, canonical, local_key):
    """Follow a record through statically bound submodule calls and plain field reads."""
    memo = {}

    def visit(owner, fn, arg, depth):
        signature = owner, fn.name, arg
        if signature in memo:
            return memo[signature]
        if depth > 4 or len(memo) >= 32:
            return None
        memo[signature] = None
        nodes = list(ast.walk(fn))
        refs = {n for n in nodes if isinstance(n, ast.Name) and n.id == arg}
        attrs = {n.value: n.attr for n in nodes if isinstance(n, ast.Attribute)
                 and isinstance(n.ctx, ast.Load) and n.value in refs}
        remaining = refs - attrs.keys()
        fields = set(attrs.values())
        for call in nodes:
            if not remaining:
                break
            if not isinstance(call, ast.Call):
                continue
            positions = [i for i, n in enumerate(call.args) if n in remaining and isinstance(n.ctx, ast.Load)]
            if not positions:
                continue
            binding = _child_forward(owner, fn, call, definitions, canonical, local_key)
            if binding is None:
                return None
            child, forward = binding
            args = forward.args
            params = (args.posonlyargs + args.args)[1:]
            if (args.vararg or args.kwarg or not len(params) - len(args.defaults) <= len(call.args) <= len(params)
                    or any(isinstance(n, ast.Starred) for n in call.args)):
                return None
            for i in positions:
                inherited = visit(child, forward, params[i].arg, depth + 1)
                if inherited is None:
                    return None
                fields.update(inherited)
                remaining.remove(call.args[i])
        if remaining:
            return None
        memo[signature] = fields
        return fields

    return visit(key, method, parameter, 0)


def forward_interface(key, definitions, canonical, local_key, method="forward"):
    """Describe required arguments only. Never turn a list or a record into a tensor."""
    rel, name = key
    cls = definitions.get(key)
    if not isinstance(cls, ast.ClassDef):
        return None
    methods = {s.name: s for s in cls.body if isinstance(s, ast.FunctionDef)}
    forward = methods.get(method)
    result = {"entrypoint": rel, "factory": name, "required": [], "issues": []}
    if forward is None:
        if method != "forward":
            result["issues"].append(f"{rel}:{cls.lineno}: no method named {method!r} on {name}")
            return result
        alternatives = sorted(m for m in methods if m.startswith("forward_"))
        if not alternatives:
            return None  # Possibly inherited.
        result["alternate_methods"] = alternatives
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
            proven = _record_reads(key, forward, arg.arg, definitions, canonical, local_key)
            reads = proven if proven is not None else {
                n.attr for n in ast.walk(forward) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                and n.value.id == arg.arg and isinstance(n.ctx, ast.Load)
            }
            matches = [(record, fields, tensor_fields, integer_fields)
                       for record, fields, tensor_fields, integer_fields in records
                       if record == kind or (not kind and len(reads) >= 2 and reads <= fields)]
            if len(matches) == 1:
                record, fields, tensor_fields, integer_fields = matches[0]
                item["container"], item["fields"] = record, sorted(fields & reads)
                if (len(positional) > 1 and arg is positional[1] and not args.vararg and not args.kwarg
                        and all(a in positional and canonical(rel, a.annotation) == "torch.Tensor"
                                for a in required if a is not arg)
                        and proven is not None and 0 < len(reads) <= 64 and reads <= tensor_fields | integer_fields
                        and all(f.isascii() and f[0].isalpha() and len(f) <= 64 for f in reads)):
                    extra = sorted(a.arg for a in required if a is not arg)
                    if extra or reads & integer_fields:
                        result["record_layout"] = {"fields": sorted(reads & tensor_fields),
                                                   "integer_fields": sorted(reads & integer_fields),
                                                   "arguments": extra}
                    else:
                        result["input_fields"] = sorted(reads)
        if "container" in item:
            fields = f" ({', '.join(item['fields'])})" if item.get("fields") else ""
            requirement = "Native capture requires positional tensors with fixed shapes"
            if result.get("input_fields"):
                requirement = ("Supply --example-batch with named arrays " +
                               ", ".join("batch." + f for f in result["input_fields"]))
            result["issues"].append(
                f"{rel}:{arg.lineno}: {method} argument {arg.arg!r} uses {item['container']}{fields}. {requirement}"
            )
        result["required"].append(item)
    return result


def observed_config(root, files, target, definitions):
    """Look up a required dict parameter when an exact input batch was supplied."""
    from .discovery_context import build_repo_context

    cls = definitions.get(target)
    if not isinstance(cls, ast.ClassDef):
        return None
    init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if not init or init.args.defaults or len(init.args.args) != 2 or init.args.posonlyargs:
        return None
    param = init.args.args[1].arg
    if not any(isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
               and n.value.id == param for n in ast.walk(init)):
        return None
    signals = build_repo_context(root, files, None, max_files=0)["symbols"]["training_signals"]
    configs = []
    for call in signals["model_instantiations"]:
        if (call["target_file"], call["target"]) != target:
            continue
        args = call["factory_args"]
        if len(args) != 1 or not isinstance(args[0], dict) or call["factory_kwargs"] or call["factory_config"]:
            return None
        configs.append(args[0])
    if not configs:
        return None
    if len({json.dumps(c, sort_keys=True) for c in configs}) > 1:
        raise ValueError(f"{target[0]}:{target[1]} has conflicting constructor configs. Specify factory_args in openassembler.toml")
    return configs[0]


def component_arguments(root, files, target, definitions, local_key):
    """Resolve a single scalar constructor signature from direct parent assignments.

    Reuse the static config reader only for explicitly selected components.
    Unobserved parents (including intermediate layers) provide no evidence.
    Reject ambiguous or data-dependent arguments instead of constructing an
    arbitrary instance with the class defaults.
    """
    from .discovery_context import _assign_const_target, _eval_const, build_repo_context

    context = build_repo_context(root, files, None, max_files=0)
    found = None
    for call in context["symbols"]["training_signals"]["model_instantiations"]:
        parent = call["target_file"], call["target"]
        cls = definitions.get(parent)
        if not isinstance(cls, ast.ClassDef):
            continue
        init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if init is None:
            continue
        params = [a.arg for a in [*init.args.posonlyargs, *init.args.args][1:]]
        args = call["factory_args"]
        env = {}
        if len(args) == len(params) == 1 and isinstance(args[0], dict) and not call["factory_kwargs"]:
            env[params[0]] = args[0]
        for stmt in init.body:
            # A call nested in a conditional or depending on a loop variable
            # has no single proven signature. Never carry a stale local over
            # a reassignment or a comprehension binding.
            nodes = list(ast.walk(stmt))
            calls = [n for n in nodes if isinstance(n, ast.Call) and local_key(parent[0], n.func) == target]
            assignment = isinstance(stmt, (ast.Assign, ast.AnnAssign))
            if calls and not assignment:
                raise ValueError("conditional component constructor")
            if calls and any(isinstance(n, (ast.IfExp, ast.Lambda, ast.NamedExpr)) for n in nodes):
                raise ValueError("conditional component constructor")
            shadowed = {n.id for gen in nodes if isinstance(gen, ast.comprehension)
                        for n in ast.walk(gen.target) if isinstance(n, ast.Name)}
            local = {k: v for k, v in env.items() if k not in shadowed}
            for node in calls:
                positional = [_eval_const(a, local) for a in node.args]
                keywords = {k.arg: _eval_const(k.value, local) for k in node.keywords}
                if None in keywords or any(type(v) not in (str, bool, int, float, type(None))
                                           for v in (*positional, *keywords.values())):
                    raise ValueError("unresolved component constructor")
                signature = (positional, keywords)
                if found is not None and json.dumps(signature, sort_keys=True) != json.dumps(found, sort_keys=True):
                    raise ValueError("conflicting component constructors")
                found = signature
            if assignment:
                value = _eval_const(stmt.value, env)
            for n in nodes:
                if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    env.pop(n.id, None)
                if (isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del))
                        and isinstance(n.value, ast.Name) and n.value.id == "self"):
                    env.pop(f"self.{n.attr}", None)
                if isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    # Mutable config aliases cannot be tracked soundly.
                    env.clear()
            if assignment:
                for dest in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                    if isinstance(dest, ast.Attribute) and isinstance(dest.value, ast.Name) and dest.value.id == "self":
                        env[f"self.{dest.attr}"] = value
                    else:
                        _assign_const_target(dest, value, env)
    return found
