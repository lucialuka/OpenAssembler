"""Static tensor metadata for an observed call to a fixed-shape dataset.

Only the bounded synthetic path of a supported Dataset is interpreted. No
repository functions, dataset reads or NumPy kernels run during discovery.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import math

from .discovery_context import _UNKNOWN, _apply_slice_to_shape, _dotted, _eval_const, _import_target, _is_valid_shape


_SCALAR = object()
_RNG = object()
_DEVICE = object()
_DTYPES = {
    "numpy.float32": "f32", "numpy.int64": "i64",
    "torch.float32": "f32", "torch.float": "f32", "torch.int64": "i64", "torch.long": "i64",
}


class _UnprovenDataset(Exception):
    """The observed path has effects outside the shape pass."""


@dataclass(frozen=True)
class _Array:
    shape: tuple[int, ...]
    dtype: str | None = None
    indices: tuple[int, int] | None = None

    def resize(self, dims):
        return replace(self, shape=tuple(dims)) if _is_valid_shape(dims) else _UNKNOWN

    def tensor(self):
        if self.dtype == "f32" or (self.dtype == "i64" and self.indices is not None):
            return {"shape": list(self.shape), "dtype": self.dtype, "range": list(self.indices or (0, 1))}
        return _UNKNOWN


def _axis(axis, rank):
    return axis % rank if type(axis) is int and -rank <= axis < rank else None


def _bind(fn, args, keywords, env, *, skip_self=False):
    formals = fn.args
    if formals.posonlyargs or formals.kwonlyargs or formals.vararg or formals.kwarg or fn.decorator_list:
        return None
    params = [p.arg for p in formals.args[int(skip_self):]]
    if len(args) > len(params):
        return None
    bound = dict(zip(params, args))
    for key, value in keywords.items():
        if key not in params or key in bound:
            return None
        bound[key] = value
    for name, default in zip(reversed(params), reversed(formals.defaults)):
        if name not in bound:
            bound[name] = _eval_const(default, env)
    return bound if set(bound) == set(params) else None


class _ShapeReader:
    def __init__(self, imports, methods, self_name):
        self.imports = imports
        self.methods = methods
        self.self_name = self_name
        self.state = {}
        self.remaining = 480

    def name(self, node):
        return _import_target(_dotted(node), self.imports)

    def expr(self, node, env, depth):
        self.remaining -= 1
        if self.remaining < 0 or depth > 14:
            raise _UnprovenDataset

        def read(value):
            return self.expr(value, env, depth + 1)

        constants = {**self.state, **env}
        value = _eval_const(node, constants)
        if value is not _UNKNOWN:
            return value
        if self.name(node) == "math.pi":
            return math.pi
        if isinstance(node, ast.ListComp):
            # An unknown loop index must never supply a dimension. The range
            # supplies the length and the element supplies the invariant shape.
            gen, *rest = node.generators
            if (not rest and not gen.ifs and not gen.is_async and isinstance(gen.target, ast.Name)
                    and isinstance(gen.iter, ast.Call) and _dotted(gen.iter.func) == "range"
                    and len(gen.iter.args) == 1 and not gen.iter.keywords):
                count = read(gen.iter.args[0])
                if type(count) is int and 1 <= count <= 64:
                    item = self.expr(node.elt, {**env, gen.target.id: _SCALAR}, depth + 1)
                    return [item] * count
        if isinstance(node, (ast.Tuple, ast.List)):
            return [read(x) for x in node.elts]
        if isinstance(node, ast.Dict) and all(k is not None for k in node.keys):
            keys = [_eval_const(k, env) for k in node.keys]
            if all(type(k) is str for k in keys) and len(set(keys)) == len(keys):
                return dict(zip(keys, (read(v) for v in node.values), strict=True))
        if isinstance(node, ast.Subscript):
            base = read(node.value)
            if isinstance(base, _Array):
                shape = _apply_slice_to_shape(list(base.shape), node.slice, constants)
                return base.resize(shape)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = read(node.operand)
            if isinstance(x, _Array):
                return replace(x, indices=None)
            if x is _SCALAR:
                return _SCALAR
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            a, b = read(node.left), read(node.right)
            if isinstance(a, _Array) and isinstance(b, _Array):
                rank = max(len(a.shape), len(b.shape))
                lhs = (1,) * (rank - len(a.shape)) + a.shape
                rhs = (1,) * (rank - len(b.shape)) + b.shape
                if all(x == y or x == 1 or y == 1 for x, y in zip(lhs, rhs, strict=True)):
                    return _Array(tuple(max(x, y) for x, y in zip(lhs, rhs, strict=True)))
            for array, scalar in ((a, b), (b, a)):
                if isinstance(array, _Array) and (scalar is _SCALAR or type(scalar) in (int, float)):
                    return _Array(array.shape)
            if all(x is _SCALAR or type(x) in (int, float) for x in (a, b)):
                return _SCALAR
        if not isinstance(node, ast.Call):
            return _UNKNOWN
        if any(k.arg is None for k in node.keywords):
            raise _UnprovenDataset
        name = self.name(node.func)
        kw = {k.arg: read(k.value) for k in node.keywords}
        args = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                items = read(arg.value)
                if not isinstance(items, (tuple, list)) or len(items) > 8:
                    return _UNKNOWN
                args.extend(items)
            else:
                args.append(read(arg))
        dtype_node = next((k.value for k in node.keywords if k.arg == "dtype"), None)
        dtype = _DTYPES.get(self.name(dtype_node))
        if name == "float" and len(args) == 1 and not kw:
            return _SCALAR if args[0] is _SCALAR else _UNKNOWN
        if name == "numpy.random.default_rng" and len(args) == 1 and type(args[0]) is int and not kw:
            return _RNG
        if name in ("numpy.arange", "numpy.linspace") and set(kw) <= {"dtype", "endpoint"}:
            size = args[0] if name == "numpy.arange" and len(args) == 1 else (
                args[2] if name == "numpy.linspace" and len(args) == 3
                and all(type(x) in (int, float) or x is _SCALAR for x in args[:2]) else None)
            if _is_valid_shape([size]):
                indices = (0, size) if name == "numpy.arange" and ("dtype" not in kw or dtype == "i64") else None
                return _Array((size,), dtype or ("i64" if indices else None), indices)
        if name == "numpy.meshgrid" and kw == {"indexing": "ij"} and 1 <= len(args) <= 4 and all(
                isinstance(a, _Array) and len(a.shape) == 1 for a in args):
            shape = tuple(a.shape[0] for a in args)
            if _is_valid_shape(shape):
                return [_Array(shape, a.dtype) for a in args]
        if name in ("numpy.sin", "numpy.cos", "numpy.arccos", "numpy.zeros_like") and not kw and len(args) == 1:
            return replace(args[0], indices=None) if isinstance(args[0], _Array) else _UNKNOWN
        if name == "math.exp" and len(args) == 1 and not kw and (
                type(args[0]) in (float, int) or args[0] is _SCALAR):
            return _SCALAR
        if name == "numpy.repeat" and not kw and len(args) == 2 and isinstance(args[0], _Array):
            arr, count = args
            if type(count) is int and count > 0:
                return arr.resize([math.prod(arr.shape) * count])
        if name == "numpy.argsort" and set(kw) == {"axis"} and len(args) == 1 and isinstance(args[0], _Array):
            arr = args[0]
            axis = _axis(kw["axis"], len(arr.shape))
            if axis is not None:
                return _Array(arr.shape, "i64", (0, arr.shape[axis]))
        if name == "numpy.stack" and set(kw) <= {"axis"} and len(args) == 1:
            items = args[0]
            if isinstance(items, (list, tuple)) and 1 <= len(items) <= 64 and all(isinstance(x, _Array) for x in items):
                first = items[0]
                axis = _axis(kw.get("axis", 0), len(first.shape) + 1)
                if axis is not None and all(x.shape == first.shape for x in items):
                    shape = (*first.shape[:axis], len(items), *first.shape[axis:])
                    types = {x.dtype for x in items}
                    ranges = [x.indices for x in items]
                    indices = (min(r[0] for r in ranges), max(r[1] for r in ranges)) if all(ranges) else None
                    if _is_valid_shape(shape):
                        return _Array(shape, first.dtype if len(types) == 1 else None, indices)
        if name == "torch.from_numpy" and len(args) == 1 and not kw and isinstance(args[0], _Array):
            return args[0].tensor()
        if name == "torch.tensor" and len(args) == 1 and dtype == "f32" and set(kw) == {"dtype"}:
            items = args[0]
            if isinstance(items, (list, tuple)) and _is_valid_shape([len(items)]) and all(
                    type(x) in (int, float) or x is _SCALAR for x in items):
                return _Array((len(items),), "f32").tensor()
        if name in ("torch.zeros", "torch.ones", "torch.randn") and set(kw) <= {"dtype"}:
            shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
            if _is_valid_shape(shape) and (dtype == "f32" or "dtype" not in kw):
                return _Array(tuple(shape), "f32").tensor()
        if isinstance(node.func, ast.Attribute):
            base = read(node.func.value)
            method = node.func.attr
            if base is _RNG and method == "uniform" and not kw and len(args) in (1, 2):
                return _SCALAR if all(type(a) in (int, float) or a is _SCALAR for a in args) else _UNKNOWN
            if isinstance(base, _Array):
                if method == "astype" and len(args) == 1 and not kw:
                    return replace(base, dtype=_DTYPES.get(self.name(node.args[0])))
                if method == "reshape" and args == [-1] and not kw:
                    return base.resize([math.prod(base.shape)])
                if method == "sum" and not args and set(kw) == {"axis"}:
                    axis = _axis(kw["axis"], len(base.shape))
                    if axis is not None:
                        return _Array(base.shape[:axis] + base.shape[axis + 1:])
            if (_dotted(node.func.value) == self.self_name and method in self.methods
                    and method not in ("__init__", "__getitem__") and depth < 9):
                helper = self.methods[method]
                bound = _bind(helper, args, kw, {}, skip_self=True)
                if bound is not None and helper.args.args[0].arg == self.self_name:
                    return self.block(helper.body, bound, depth + 1)
        if name == "os.path.join":
            # Only needed as an opaque file path in a recognized fallback.
            return _UNKNOWN
        raise _UnprovenDataset

    def block(self, stmts, env, depth=0, *, setup=False, item=False):
        for stmt in stmts:
            self.remaining -= 1
            if self.remaining < 0 or depth > 14:
                raise _UnprovenDataset
            if isinstance(stmt, ast.Return):
                if setup:
                    raise _UnprovenDataset
                return self.expr(stmt.value, env, depth + 1)
            if isinstance(stmt, ast.If) and item and self._file_fallback(stmt):
                if self.block(stmt.orelse, env, depth + 1) is not None:
                    raise _UnprovenDataset
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                value = self.expr(stmt.value, env, depth + 1)
                if isinstance(target, ast.Name):
                    env[target.id] = value
                elif isinstance(target, ast.Attribute) and _dotted(target.value) == self.self_name and setup:
                    self.state[_dotted(target)] = value
                elif isinstance(target, (ast.List, ast.Tuple)):
                    items = value if isinstance(value, (list, tuple)) and len(value) == len(target.elts) else (
                        [_UNKNOWN] * len(target.elts))
                    for binding, val in zip(target.elts, items, strict=True):
                        if isinstance(binding, ast.Name):
                            env[binding.id] = val
                        elif isinstance(binding, ast.Attribute) and _dotted(binding.value) == self.self_name and setup:
                            self.state[_dotted(binding)] = val
                        else:
                            raise _UnprovenDataset
                else:
                    raise _UnprovenDataset
                continue
            if isinstance(stmt, ast.Expr):
                if isinstance(stmt.value, ast.Constant) and type(stmt.value.value) is str:
                    continue
                call = stmt.value
                if isinstance(call, ast.Call) and (
                        (self.name(call.func) == "numpy.fill_diagonal" and len(call.args) == 2
                         and isinstance(call.args[0], ast.Name) and isinstance(env.get(call.args[0].id), _Array)
                         and not call.keywords) or (setup and _super_init(call))):
                    continue
            raise _UnprovenDataset
        return None

    def _file_fallback(self, stmt):
        predicate = stmt.test
        if (not stmt.orelse or not isinstance(predicate, ast.Call) or self.name(predicate.func) != "os.path.exists"
                or len(predicate.args) != 1 or predicate.keywords or not isinstance(predicate.args[0], ast.Name)):
            return False
        path = predicate.args[0].id
        return any(isinstance(node, ast.Call) and self.name(node.func) == "numpy.load" and len(node.args) == 1
                   and isinstance(node.args[0], ast.Name) and node.args[0].id == path
                   for part in stmt.body for node in ast.walk(part))


def _super_init(call):
    attr = call.func
    return (isinstance(attr, ast.Attribute) and attr.attr == "__init__" and not call.args and not call.keywords
            and isinstance(attr.value, ast.Call) and _dotted(attr.value.func) == "super"
            and not attr.value.args and not attr.value.keywords)


@dataclass(frozen=True)
class _Dataset:
    cls: ast.ClassDef
    imports: dict
    args: tuple
    keywords: dict

    def sample(self, index):
        methods = {m.name: m for m in self.cls.body if isinstance(m, ast.FunctionDef)}
        init, item = methods.get("__init__"), methods.get("__getitem__")
        if init is None or item is None or not init.args.args or not item.args.args:
            return _UNKNOWN
        self_name = init.args.args[0].arg
        if item.args.args[0].arg != self_name or len(item.args.args) != 2:
            return _UNKNOWN
        setup = _bind(init, self.args, self.keywords, {}, skip_self=True)
        accessor = _bind(item, [index], {}, {}, skip_self=True)
        reader = _ShapeReader(self.imports, methods, self_name)
        if setup is None or accessor is None:
            return _UNKNOWN
        try:
            reader.block(init.body, setup, setup=True)
            record = reader.block(item.body, accessor, item=True)
        except _UnprovenDataset:
            return _UNKNOWN
        if isinstance(record, dict):
            return {k: spec for k, spec in record.items()
                    if isinstance(spec, dict) and set(spec) == {"shape", "dtype", "range"}}
        return _UNKNOWN


class DatasetProfiles:
    """Resolve local imported Dataset classes and metadata-only dataflow in callers."""

    def __init__(self, rel, units, module_to_rel):
        self.imports = units[rel]["imports"]
        self.classes = {}
        self.samples_remaining = 8
        for target in set(self.imports.values()):
            module, _, name = target.rpartition(".")
            file = module_to_rel.get(module)
            if file is None:
                continue
            src = units[file]
            for cls in src["tree"].body:
                if (isinstance(cls, ast.ClassDef) and cls.name == name and not cls.decorator_list and not cls.keywords
                        and len(cls.bases) == 1
                        and _import_target(_dotted(cls.bases[0]), src["imports"]) == "torch.utils.data.Dataset"):
                    self.classes[target] = (cls, src["imports"])

    @staticmethod
    def mutable(value):
        return isinstance(value, (dict, _Dataset))

    def read(self, node, env, values, depth=0):
        if depth > 8:
            return _UNKNOWN

        def subexpr(value):
            return self.read(value, env, values, depth + 1)

        if isinstance(node, ast.Name):
            return values.get(node.id, _UNKNOWN)
        if isinstance(node, ast.Subscript):
            base = subexpr(node.value)
            key = _eval_const(node.slice, env)
            if isinstance(base, _Dataset) and type(key) is int and 0 <= key <= 1024:
                if self.samples_remaining:
                    self.samples_remaining -= 1
                    return base.sample(key)
                return _UNKNOWN
            if isinstance(base, dict) and type(key) is str:
                return base.get(key, _UNKNOWN)
        if not isinstance(node, ast.Call) or any(k.arg is None for k in node.keywords):
            return _UNKNOWN
        name = _import_target(_dotted(node.func), self.imports)
        if name in self.classes:
            args = tuple(_eval_const(a, env) for a in node.args)
            kw = {k.arg: _eval_const(k.value, env) for k in node.keywords}
            if all(v is not _UNKNOWN for v in (*args, *kw.values())):
                return _Dataset(*self.classes[name], args, kw)
        if name == "torch.device" and len(node.args) == 1 and not node.keywords:
            arg = node.args[0]
            choices = (arg.body, arg.orelse) if isinstance(arg, ast.IfExp) else (arg,)
            if all(_eval_const(v, env) in ("cpu", "cuda") for v in choices):
                return _DEVICE
        if isinstance(node.func, ast.Attribute) and len(node.args) == 1 and not node.keywords:
            base = subexpr(node.func.value)
            if isinstance(base, dict) and set(base) == {"shape", "dtype", "range"}:
                if node.func.attr == "to" and subexpr(node.args[0]) is _DEVICE:
                    return base
                if node.func.attr == "unsqueeze" and len(base["shape"]) < 8:
                    axis = _axis(_eval_const(node.args[0], env), len(base["shape"]) + 1)
                    if axis is not None:
                        shape = base["shape"]
                        return {**base, "shape": [*shape[:axis], 1, *shape[axis:]]}
        return _UNKNOWN
