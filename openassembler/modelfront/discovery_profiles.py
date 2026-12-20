"""Read one static input profile from a directly called inference helper.

This is an AST shape pass. It never imports application code, runs a loop,
loads a checkpoint, or interprets a tensor value as a dimension.
"""
from __future__ import annotations

import ast
import json

from .discovery_context import (
    _UNKNOWN, _apply_slice_to_shape, _assign_const_target, _dotted,
    _eval_const, _eval_tensor_spec, _extract_func_params, _is_valid_shape, _import_target,
)
from .discovery_datasets import DatasetProfiles


def static_inference_contract(root, files, roots):
    """Build the one observed profile when all eligible call sites agree."""
    from .discovery_context import build_repo_context
    from .discovery_policy import synthesize_candidates

    context = build_repo_context(root, files, None, max_files=0)
    profiles = context["symbols"]["training_signals"]["inference_profiles"]
    relevant = [p for p in profiles if (p["target_file"], p["target"]) in roots]
    fields = ("target_file", "target", "forward_method", "inputs", "factory_args", "factory_kwargs", "factory_config")
    if len({json.dumps([profile[k] for k in fields], sort_keys=True) for profile in relevant}) != 1:
        return None
    selected = relevant[0]
    for candidate in synthesize_candidates(context, None):
        model = candidate["model"]
        if ("input_profile" in candidate and not candidate["features"]["has_unsupported_while"]
                and (model["entrypoint"], model["factory"]) == (selected["target_file"], selected["target"])):
            return model, candidate["input_profile"]
    return None


def first_iteration(stmt, env):
    """Return constants for the first item of a nonempty ordered iterable."""
    it = stmt.iter
    enumerated = (isinstance(it, ast.Call) and _dotted(it.func) == "enumerate"
                  and len(it.args) == 1 and not it.keywords)
    if enumerated:
        it = it.args[0]
    if isinstance(it, ast.Call) and _dotted(it.func) == "range" and not it.keywords:
        args = [_eval_const(arg, env) for arg in it.args]
        if not 1 <= len(args) <= 3 or not all(type(n) is int for n in args) or args[2:] == [0]:
            return {}
        first = next(iter(range(*args)), _UNKNOWN)
        if first is _UNKNOWN:
            return {}
    else:
        values = _eval_const(it, env)
        if not isinstance(values, (tuple, list)) or not values:
            return {}
        first = values[0]
    result = {}
    _assign_const_target(stmt.target, (0, first) if enumerated else first, result)
    return result


def _spec(shape, dtype="f32", upper=1):
    if _is_valid_shape(shape):
        return {"shape": shape, "dtype": dtype, "range": [0, upper]}


def _axis(node, env, rank):
    dim = _eval_const(node, env) if node is not None else 0
    if type(dim) is int and -rank <= dim < rank:
        return dim % rank


class _Shapes:
    def __init__(self, env, imports, transforms):
        self.env = env
        self.imports = imports
        self.transforms = transforms
        self.tensors = {}
        self.closures = {}
        self.remaining = 384

    def expr(self, node, depth=0):
        self.remaining -= 1
        if depth > 12 or self.remaining < 0:
            return None

        def read(arg):
            return self.expr(arg, depth + 1)

        if isinstance(node, ast.Name):
            return self.tensors.get(node.id)
        if isinstance(node, ast.Subscript):
            base = read(node.value)
            if base:
                shape = _apply_slice_to_shape(base["shape"], node.slice, self.env)
                if shape:
                    return {**base, "shape": shape}
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = read(node.left), read(node.right)
            if a and b:
                return a if a == b and a["dtype"] == "f32" else None
            other = node.right if a else node.left
            if (a or b) and (a or b)["dtype"] == "f32" and type(_eval_const(other, self.env)) in (int, float):
                return a or b
        if not isinstance(node, ast.Call) or any(k.arg is None for k in node.keywords):
            return None
        name = _import_target(_dotted(node.func), self.imports)
        kw = {k.arg: k.value for k in node.keywords}
        args = node.args
        if name in {"torch.randn", "torch.rand", "torch.zeros", "torch.ones"}:
            if set(kw) <= {"device", "size", "dtype"} and (
                    "dtype" not in kw or _dotted(kw["dtype"]) in ("torch.float32", "torch.float")):
                return _eval_tensor_spec(node, self.env, {})
        elif name == "torch.arange" and len(args) == 1 and set(kw) <= {"device", "dtype"}:
            n = _eval_const(args[0], self.env)
            if "dtype" not in kw or _dotted(kw["dtype"]) in ("torch.long", "torch.int64"):
                return _spec([n], "i64", n)
        elif name == "torch.linspace" and len(args) == 3 and set(kw) <= {"device"}:
            return _spec([_eval_const(args[2], self.env)])
        elif name == "torch.nn.functional.normalize" and len(args) == 1 and set(kw) <= {"dim", "eps", "p"}:
            x = read(args[0])
            if x and x["dtype"] == "f32":
                return x
        elif name == "torch.full" and len(args) == 2 and set(kw) <= {"device", "dtype"}:
            size, value = (_eval_const(a, self.env) for a in args)
            if (isinstance(size, (tuple, list)) and type(value) is float
                    and ("dtype" not in kw or _dotted(kw["dtype"]) in ("torch.float32", "torch.float"))):
                return _spec(list(size))
        elif name == "torch.tensor" and len(args) == 1 and set(kw) <= {"device", "dtype"}:
            values = _eval_const(args[0], self.env)
            if (isinstance(values, (list, tuple)) and 1 <= len(values) <= 64
                    and all(type(v) is int and -2**31 <= v < 2**31 for v in values)
                    and ("dtype" not in kw or _dotted(kw["dtype"]) in ("torch.long", "torch.int64"))):
                return {"shape": [len(values)], "dtype": "i64", "range": [min(values), max(values) + 1]}
        elif name == "torch.cat" and args and isinstance(args[0], (ast.List, ast.Tuple)):
            if not 1 <= len(args[0].elts) <= 64 or len(args) > 2 or set(kw) - {"dim"}:
                return None
            items = [read(a) for a in args[0].elts]
            if items[0] and all(t == items[0] for t in items):
                dims = list(items[0]["shape"])
                dim = _axis(args[1] if len(args) == 2 else kw.get("dim"), self.env, len(dims))
                if dim is not None:
                    dims[dim] *= len(items)
                    if _is_valid_shape(dims):
                        return {**items[0], "shape": dims}
        elif name == "torch.stack" and args and isinstance(args[0], (ast.List, ast.Tuple)):
            if not 1 <= len(args[0].elts) <= 64 or len(args) > 2 or set(kw) - {"dim"}:
                return None
            items = [read(a) for a in args[0].elts]
            if items[0] and all(t == items[0] for t in items):
                dims = list(items[0]["shape"])
                dim = _axis(args[1] if len(args) == 2 else kw.get("dim"), self.env, len(dims) + 1)
                if dim is not None and items[0]["dtype"] == "f32":
                    dims.insert(dim, len(items))
                    return _spec(dims)
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "unsqueeze" and len(args) == 1 and not kw:
            x = read(node.func.value)
            if x and len(x["shape"]) < 8:
                dims = list(x["shape"])
                dim = _axis(args[0], self.env, len(dims) + 1)
                if dim is not None:
                    dims.insert(dim, 1)
                    return {**x, "shape": dims}
        elif name in self.transforms and len(args) == 1 and not kw:
            fn, imports = self.transforms[name]
            x = read(args[0])
            if x and len(fn.body) <= 32:
                child = _Shapes({}, imports, {})
                child.tensors[fn.args.args[0].arg] = x
                return child.block(fn.body)
        return None

    def block(self, body, model=None, methods=None, *, allow_closure=True):
        for stmt in body:
            self.remaining -= 1
            if self.remaining < 0:
                return None
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            if isinstance(stmt, ast.For) and model:
                first = first_iteration(stmt, self.env)
                if not first or any(k in self.tensors or k == model for k in first):
                    return None
                self.env.update(first)
                return self.block(stmt.body, model, methods, allow_closure=allow_closure)
            if model and allow_closure and isinstance(stmt, ast.FunctionDef):
                if (stmt.name == model or stmt.decorator_list or not _plain_parameters(stmt)
                        or stmt.args.defaults or model in {arg.arg for arg in stmt.args.args}):
                    return None
                self.closures[stmt.name] = stmt
                continue
            if isinstance(stmt, ast.Return) and not model:
                return self.expr(stmt.value)
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Return)):
                return None
            value = stmt.value
            if model and isinstance(value, ast.Call):
                name = _dotted(value.func)
                prefix, _, method = name.partition(".")
                if prefix == model and method in methods and not value.keywords:
                    params, defaults = methods[method]
                    inputs = [self.expr(a) for a in value.args]
                    if all(inputs) and 1 <= len(inputs) <= 8 and len(inputs) <= len(params) and all(
                            p in defaults for p in params[len(inputs):]):
                        return {"inputs": inputs, "names": params[:len(inputs)], "forward_method": method}
                    return None
                if name == model:
                    params, defaults = methods.get("forward", ([], {}))
                    if not 1 <= len(value.args) <= min(8, len(params)) or any(
                            k.arg not in params[len(value.args):] or k.arg not in defaults
                            or defaults[k.arg] is not None
                            or _eval_const(k.value, self.env) is not None for k in value.keywords):
                        return None
                    inputs = [self.expr(a) for a in value.args]
                    if all(inputs) and all(p in defaults for p in params[len(inputs):]):
                        return {"inputs": inputs, "names": params[:len(inputs)], "forward_method": "forward"}
                    return None
                if allow_closure and name in self.closures:
                    return self._closure(self.closures[name], value, model, methods)
            if isinstance(stmt, ast.AnnAssign):
                if stmt.value is None:
                    continue
                target = stmt.target
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
            else:
                return None
            if isinstance(target, ast.Name) and target.id != model:
                spec, constant = self.expr(value), _eval_const(value, self.env)
                self.closures.pop(target.id, None)
                self.tensors.pop(target.id, None)
                self.env.pop(target.id, None)
                if spec:
                    self.tensors[target.id] = spec
                elif constant is not _UNKNOWN:
                    self.env[target.id] = constant
            elif (isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, ast.Call)
                  and isinstance(value.func, ast.Attribute) and value.func.attr == "unbind"
                  and len(value.args) == 1 and not value.keywords):
                x = self.expr(value.func.value)
                if not x or x["dtype"] != "f32":
                    return None
                dims = list(x["shape"])
                dim = _axis(value.args[0], self.env, len(dims))
                if dim is None or dims.pop(dim) != len(target.elts) or not _is_valid_shape(dims):
                    return None
                for elt in target.elts:
                    if not isinstance(elt, ast.Name) or elt.id == model:
                        return None
                    self.env.pop(elt.id, None)
                    self.tensors[elt.id] = _spec(dims)
            elif isinstance(target, (ast.Tuple, ast.List)):
                names = [elt.id for elt in target.elts if isinstance(elt, ast.Name)]
                values = _eval_const(value, self.env)
                if (len(names) != len(target.elts) or model in names
                        or not isinstance(values, (list, tuple)) or len(values) != len(names)):
                    return None
                for name, item in zip(names, values, strict=True):
                    self.closures.pop(name, None)
                    self.tensors.pop(name, None)
                    self.env[name] = item
            else:
                return None
        return None

    def _closure(self, fn, call, model, methods):
        if call.keywords or len(call.args) != len(fn.args.args) or len(fn.body) > 32:
            return None
        child = _Shapes(dict(self.env), self.imports, self.transforms)
        child.tensors = dict(self.tensors)
        for param, arg in zip(fn.args.args, call.args, strict=True):
            child.env.pop(param.arg, None)
            child.tensors.pop(param.arg, None)
            spec = self.expr(arg)
            if spec:
                child.tensors[param.arg] = spec
            elif (value := _eval_const(arg, self.env)) is not _UNKNOWN:
                child.env[param.arg] = value
            else:
                return None
        child.remaining = self.remaining
        return child.block(fn.body, model, methods, allow_closure=False)


def _plain_parameters(fn):
    args = fn.args
    return (args.args and not args.posonlyargs and not args.kwonlyargs
            and not args.vararg and not args.kwarg)


def _constructor_dimensions(cls, instance, model_name):
    """Project single assignments of literal dimensions on the observed instance."""
    init = next((stmt for stmt in cls.body if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__"), None)
    if init is None or not _plain_parameters(init) or len(init.body) > 128 or instance["factory_config"]:
        return {}
    self_name = init.args.args[0].arg
    params, defaults = _extract_func_params(init, {}, skip_self=True)
    values = {**defaults, **dict(zip(params, instance["args"])), **instance["kwargs"]}
    explicitly_assigned = {}
    name_writes = set()
    for stmt in init.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            explicitly_assigned[id(target)] = target
            if isinstance(target, (ast.Tuple, ast.List)):
                explicitly_assigned.update({id(n): n for n in target.elts})
    assigned = {}
    for node in ast.walk(init):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and _dotted(node.value) == self_name:
            assigned[node.attr] = assigned.get(node.attr, 0) + 1
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and id(node) not in explicitly_assigned:
            name_writes.add(node.id)
    if len(assigned) > 64:
        return {}
    for stmt in init.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        value = _eval_const(stmt.value, {k: v for k, v in values.items() if k not in name_writes})
        if isinstance(target, ast.Attribute) and _dotted(target.value) == self_name and assigned[target.attr] == 1:
            values[f"{self_name}.{target.attr}"] = value
        else:
            for node in ast.walk(target):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    values.pop(node.id, None)
            _assign_const_target(target, value, values)
    prefix = self_name + "."
    return {model_name + key[len(self_name):]: v for key, v in values.items()
            if key.startswith(prefix) and type(v) is int}


def collect_profiles(rel, units, module_to_rel, modules, profiles):
    """Make a per-file probe for statically bound @inference_mode functions."""
    unit = units[rel]
    imports = unit["imports"]
    helpers = {}
    for fn in unit["tree"].body:
        if not isinstance(fn, ast.FunctionDef) or not _plain_parameters(fn) or len(fn.decorator_list) != 1:
            continue
        dec = fn.decorator_list[0]
        if (isinstance(dec, ast.Call) and not dec.args and not dec.keywords
                and _import_target(_dotted(dec.func), imports) == "torch.inference_mode"):
            helpers[fn.name] = fn
    if not helpers:
        return None
    datasets = DatasetProfiles(rel, units, module_to_rel)

    # Resolve at most one additional plain, single-tensor transform.
    transforms = {}
    files = {rel} | {module_to_rel.get(name.rpartition(".")[0]) for name in imports.values()}
    for file in sorted(files - {None})[:64]:
        src = units[file]
        for fn in src["tree"].body:
            if (isinstance(fn, ast.FunctionDef) and not fn.decorator_list
                    and _plain_parameters(fn) and len(fn.args.args) == 1):
                key = fn.name if file == rel else src["module"] + "." + fn.name
                transforms[key] = (fn, src["imports"])

    budget = 32

    def probe(call, model_vars, caller, iteration, data_values):
        nonlocal budget
        if not budget or not isinstance(call.func, ast.Name) or call.func.id not in helpers:
            return
        fn = helpers[call.func.id]
        params = fn.args.args
        model = params[0].arg
        model_arg = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == model), None)
        if not isinstance(model_arg, ast.Name):
            return
        info = model_vars.get(model_arg.id)
        if not info or info["is_factory"] or not info["constructor_resolved"] or len(profiles) >= 32:
            return
        if iteration:
            caller = {**caller, **iteration}
        budget -= 1
        mod = modules[info["target"]]
        annotation = _import_target(_dotted(params[0].annotation), imports)
        module, _, typ = annotation.rpartition(".")
        if (typ != mod["name"] or (module_to_rel.get(module) if module else rel) != mod["file"]
                or len(call.args) > len(params)):
            return
        names = [arg.arg for arg in params]
        env = {name: _eval_const(default, {}) for name, default in
               zip(reversed(names), reversed(fn.args.defaults))}
        bound = dict(zip(names, call.args))
        for kw in call.keywords:
            if kw.arg not in names or kw.arg in bound:
                return
            bound[kw.arg] = kw.value
        if set(names) - bound.keys() - env.keys():
            return
        cls = next((c for c in units[mod["file"]]["tree"].body
                    if isinstance(c, ast.ClassDef) and c.name == mod["name"]), None)
        if cls is None:
            return
        target_imports = units[mod["file"]]["imports"]
        methods = {}
        for m in cls.body:
            if (not isinstance(m, ast.FunctionDef) or not _plain_parameters(m)
                    or m.decorator_list or m.name.startswith("_")):
                continue
            all_tensors = len(m.args.args) > 1 and all(
                _import_target(_dotted(p.annotation), target_imports) == "torch.Tensor" for p in m.args.args[1:])
            if m.name == "forward" or m.name.startswith("forward_") or all_tensors:
                methods[m.name] = _extract_func_params(m, {}, skip_self=True)
        env.update(_constructor_dimensions(cls, info, model))
        shape_pass = _Shapes(env, imports, transforms)
        dataset_input = False
        for name, arg in bound.items():
            if name == model:
                continue
            value = _eval_const(arg, caller)
            env[name] = value
            if datasets.classes:
                spec = datasets.read(arg, caller, data_values)
                if isinstance(spec, dict) and set(spec) == {"shape", "dtype", "range"}:
                    shape_pass.tensors[name] = spec
                    dataset_input = True
        binding = shape_pass.block(fn.body, model, methods)
        if not binding:
            return
        profiles.append({"target": mod["name"], "target_file": mod["file"],
                         "file": rel, "line": call.lineno, "helper": fn.name, **binding,
                         "factory_args": info["args"], "factory_kwargs": info["kwargs"],
                         "factory_config": info["factory_config"],
                         **({"dataset_profile": True} if dataset_input else {})})

    return probe, datasets if datasets.classes else None
