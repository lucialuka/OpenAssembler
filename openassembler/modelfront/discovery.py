"""Infer model entrypoints and observed shapes without importing user code.

This is deliberately a small static analysis, not execution of training scripts.
Ambiguous models/shapes require a CLI override; missing information is never
replaced with a guessed batch size, optimizer, precision or training objective.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .discovery_inputs import component_arguments, forward_interface, loss_module, observed_config


_UNKNOWN = object()


@dataclass(frozen=True)
class _Tensor:
    shape: tuple[int, ...]


@dataclass(frozen=True)
class _ScaffoldTensor:
    dtype: str
    shape: tuple[int, ...]
    value_range: tuple[int, int]


@dataclass
class _ConfigInstance:
    module: str
    cls: str
    kwargs: dict
    fields: dict


@dataclass
class _Instance:
    key: tuple[str, str]
    args: list
    kwargs: dict
    factory_config: dict | None = None


class _TupleLiteral(list):
    """Shape/example container, excluded from JSON constructor arguments."""


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted(node.value)
        return f'{prefix}.{node.attr}' if prefix else ''
    return ''


def _json_value(value):
    if isinstance(value, _TupleLiteral):
        return False  # A constructor must not silently receive a list for a tuple.
    if value is None or type(value) in (bool, str, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if isinstance(value, (tuple, list)):
        return all(_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(type(k) is str and _json_value(v) for k, v in value.items())
    return False


def _shape(value):
    return (isinstance(value, (list, tuple)) and 0 < len(value) <= 8
            and all(type(d) is int and 0 < d <= 2**28 for d in value)
            and math.prod(value) <= 2**28)


def _apply_model_policy(model, hints):
    model.update(math="fp32", mode=hints["mode"])
    if hints["mode"] == "training" or hints["loss"] != "mse":
        model["loss"] = hints["loss"]
    for key in ("ignore_index", "label_smoothing", "output_key", "output_index", "optimizer",
                "learning_rate", "weight_decay", "momentum", "beta1", "beta2", "epsilon",
                "lr_schedule", "dropout", "autograd_functions", "prepare", "clip_grad_norm"):
        if hints.get(key) is not None:
            model[key] = hints[key]
    if hints.get("allow_inplace"):
        model["allow_inplace"] = True


def _parse_model_sources(root_path, files):
    from openassembler import project

    root = Path(root_path).resolve()
    if files is None:
        files, _ = project.walk(root, root / 'output')
    files = list(files)
    units, modules = {}, {}
    for path in files:
        if path.suffix != '.py' or path.stat().st_size > 2 * 1024 * 1024:
            continue
        rel = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_text(), filename=rel)
        except (ValueError, SyntaxError, UnicodeError, OSError):
            continue
        parts = list(Path(rel).with_suffix('').parts)
        if parts[-1] == '__init__':
            parts.pop()
        module = '.'.join(parts)
        modules[module] = rel
        if parts and parts[0] == 'src':
            modules['.'.join(parts[1:])] = rel
        units[rel] = {'tree': tree, 'module': module, 'imports': {}}
    for rel, unit in units.items():
        package = unit['module'].split('.')
        if Path(rel).name != '__init__.py':
            package = package[:-1]
        for node in unit['tree'].body:
            if isinstance(node, ast.Import):
                for item in node.names:
                    unit['imports'][item.asname or item.name.split('.')[0]] = item.name if item.asname else item.name.split('.')[0]
            elif isinstance(node, ast.ImportFrom):
                prefix = '.'.join(package[:len(package) - node.level + 1]) if node.level else ''
                origin = '.'.join(p for p in (prefix, node.module) if p)
                for item in node.names:
                    unit['imports'][item.asname or item.name] = f'{origin}.{item.name}'

    def canonical(rel, node):
        name = _dotted(node)
        head, _, tail = name.partition('.')
        return units[rel]['imports'].get(head, head) + ('.' + tail if tail else '')

    def local_key(rel, node, seen=()):
        name = canonical(rel, node)
        if '.' not in name:
            return rel, name
        module, _, symbol = name.rpartition('.')
        key = modules.get(module, ''), symbol
        # Resolve package re-exports, e.g. from models import Net where
        # models/__init__.py imports Net from .network.
        if key[0] and key not in seen and symbol in units[key[0]]['imports']:
            return local_key(key[0], ast.Name(id=symbol), (*seen, key))
        return key

    definitions = {(rel, node.name): node for rel, unit in units.items()
                   for node in unit['tree'].body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    return root, files, units, modules, definitions, canonical, local_key


def _require_record_fields(interface, input_fields):
    expected = (interface or {}).get("input_fields")
    if not expected:
        raise ValueError("named batch fields require a single read-only tensor record in forward")
    if expected != input_fields:
        raise ValueError(f"named batch fields must match forward fields {expected}. Got {input_fields}")


def validate_record_fields(root, entrypoint, factory, input_fields, files=None, *, forward_method="forward",
                           input_args=(), integer_fields=()):
    """Check the record layout independently of whether we can infer a constructor."""
    _, _, _, _, definitions, canonical, local_key = _parse_model_sources(root, files)
    interface = forward_interface((entrypoint, factory), definitions, canonical, local_key, method=forward_method)
    if input_args or integer_fields:
        observed = (interface or {}).get("record_layout")
        expected = {"fields": input_fields, "integer_fields": list(integer_fields), "arguments": list(input_args)}
        if observed != expected:
            raise ValueError(f"named batch layout must match the forward signature {observed}. Got {expected}")
    else:
        _require_record_fields(interface, input_fields)


def discover_model(root: Path, files=None, *, entrypoint=None, input_shapes=None, input_fields=None,
                   forward_method="forward") -> dict:
    """Return a JSON report with an optional inferred ``model`` configuration."""
    if not isinstance(forward_method, str) or not forward_method.isidentifier() or forward_method.startswith("_"):
        raise ValueError("model.forward_method must name a public method")
    root, files, units, modules, definitions, canonical, local_key = _parse_model_sources(root, files)
    classes = set()
    while True:
        more = {key for key, node in definitions.items() if isinstance(node, ast.ClassDef)
                and any(canonical(key[0], base) == 'torch.nn.Module' or local_key(key[0], base) in classes
                        for base in node.bases)}
        if more <= classes:
            break
        classes |= more
    candidates = set(classes)
    for key, node in definitions.items():
        if not isinstance(node, ast.FunctionDef):
            continue
        returns = [n.value for n in node.body if isinstance(n, ast.Return)]
        if len(returns) == 1 and isinstance(returns[0], ast.Call):
            target = returns[0].func
            builtin = canonical(key[0], target)
            if local_key(key[0], target) in classes or (builtin.startswith('torch.nn.')
                    and builtin.removeprefix('torch.nn.').isidentifier()
                    and builtin.removeprefix('torch.nn.')[:1].isupper()):
                candidates.add(key)

    observations, examples = [], {}

    def value(rel, node, env):
        if isinstance(node, ast.Name):
            return env.get(node.id, _UNKNOWN)
        if isinstance(node, ast.Constant):
            return node.value if _json_value(node.value) else _UNKNOWN
        if isinstance(node, (ast.List, ast.Tuple)):
            items = [value(rel, child, env) for child in node.elts]
            return _TupleLiteral(items) if isinstance(node, ast.Tuple) else items
        if isinstance(node, ast.Dict):
            keys = [value(rel, n, env) if n else _UNKNOWN for n in node.keys]
            return {k: value(rel, v, env) for k, v in zip(keys, node.values)} if all(type(k) is str for k in keys) else _UNKNOWN
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = value(rel, node.operand, env)
            return (-operand if isinstance(node.op, ast.USub) else operand) if type(operand) in (int, float) else _UNKNOWN
        if not isinstance(node, ast.Call):
            return _UNKNOWN
        name = canonical(rel, node.func)
        if name in {'torch.randn', 'torch.rand', 'torch.zeros', 'torch.ones', 'torch.empty'}:
            dtype = next((canonical(rel, kw.value) for kw in node.keywords if kw.arg == 'dtype'), 'torch.float32')
            if dtype not in ('torch.float32', 'torch.float'):
                return _UNKNOWN
            dims = [value(rel, arg, env) for arg in node.args]
            if not dims:
                dims = next((value(rel, kw.value, env) for kw in node.keywords if kw.arg == 'size'), [])
            elif len(dims) == 1 and isinstance(dims[0], list):
                dims = dims[0]
            return _Tensor(tuple(dims)) if _shape(dims) else _UNKNOWN
        key = local_key(rel, node.func)
        if key in candidates:
            args = []
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    expanded = value(rel, arg.value, env)
                    if not isinstance(expanded, list):
                        return _UNKNOWN
                    args.extend(expanded)
                else:
                    args.append(value(rel, arg, env))
            kwargs = {kw.arg: value(rel, kw.value, env) for kw in node.keywords if kw.arg}
            if (all(kw.arg for kw in node.keywords) and _json_value(args) and _json_value(kwargs)):
                return _Instance(key, args, kwargs)
        target = value(rel, node.func, env) if isinstance(node.func, ast.Call) else env.get(_dotted(node.func), _UNKNOWN)
        if isinstance(target, _Instance):
            inputs = [value(rel, arg, env) for arg in node.args]
            if inputs and not node.keywords and all(isinstance(item, _Tensor) for item in inputs):
                observations.append({'entrypoint': target.key[0], 'factory': target.key[1],
                                     'factory_args': target.args, 'factory_kwargs': target.kwargs,
                                     'input_shapes': [list(item.shape) for item in inputs],
                                     'evidence': f'{rel}:{node.lineno}'})
        if isinstance(node.func, ast.Attribute) and node.func.attr in ('eval', 'train', 'cpu', 'contiguous', 'to', 'cuda'):
            inner_val = value(rel, node.func.value, env)
            if isinstance(inner_val, _Instance):
                return inner_val
            if isinstance(inner_val, _Tensor) and node.func.attr in ('eval', 'train', 'cpu', 'contiguous', 'cuda'):
                return inner_val
            if isinstance(inner_val, _Tensor) and node.func.attr == 'to':
                bad_dtype = any(
                    canonical(rel, a) in ('torch.float64', 'torch.double', 'torch.float16', 'torch.half',
                                          'torch.bfloat16', 'torch.long', 'torch.int64', 'torch.bool', 'bool')
                    for a in [*node.args, *(kw.value for kw in node.keywords if kw.arg == 'dtype')]
                )
                if not bad_dtype:
                    return inner_val
            return _UNKNOWN
        return _UNKNOWN

    def scan(rel, body, inherited):
        env = dict(inherited)
        for node in body:
            if isinstance(node, ast.FunctionDef):
                local = dict(env)
                for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                    local.pop(arg.arg, None)
                positional = [*node.args.posonlyargs, *node.args.args]
                for arg, default in zip(positional[-len(node.args.defaults):], node.args.defaults):
                    local[arg.arg] = value(rel, default, env)
                for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if default is not None:
                        local[arg.arg] = value(rel, default, env)
                scan(rel, node.body, local)
            elif isinstance(node, ast.ClassDef):
                continue  # A submodule's forward is not an application example.
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                result = value(rel, node.value, env) if node.value else _UNKNOWN
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        env[target.id] = result
                        if target.id in ('example_input', 'example_inputs'):
                            items = result if isinstance(result, list) else [result]
                            if items and all(isinstance(item, _Tensor) for item in items):
                                examples.setdefault(rel, []).append(([list(item.shape) for item in items], f'{rel}:{node.lineno}'))
            elif isinstance(node, (ast.Expr, ast.Return)) and node.value:
                value(rel, node.value, env)
            elif isinstance(node, (ast.If, ast.With, ast.For, ast.While, ast.Try)):
                scan(rel, node.body, env)
                scan(rel, getattr(node, 'orelse', []), env)
                scan(rel, getattr(node, 'finalbody', []), env)
        return env

    for rel, unit in units.items():
        scan(rel, unit['tree'].body, {})

    # Factories are preferable to their implementation classes when neither is
    # observed at a call site. Multiple factories never pick by filename/order.
    defaults = []
    composed = {local_key(rel, call.func) for (rel, name) in classes
                for call in ast.walk(definitions[(rel, name)]) if isinstance(call, ast.Call)
                if local_key(rel, call.func) in classes and local_key(rel, call.func) != (rel, name)}
    # Keep helpers visible in the inventory but out of implicit model selection.
    # Explicit entrypoints and standalone loss-only projects remain selectable.
    if not entrypoint:
        losses = {key for key in classes if loss_module(*key)}
        if classes - composed - losses:
            composed |= losses
    roots = candidates - composed
    for key in sorted(candidates):
        node = definitions[key]
        if isinstance(node, ast.ClassDef):
            node = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == '__init__'), None)
            offset = 1
        else:
            offset = 0
        callable_without_args = node is None or (len(node.args.posonlyargs) + len(node.args.args) - offset <= len(node.args.defaults)
                                                   and all(n is not None for n in node.args.kw_defaults))
        defaults.append({'entrypoint': key[0], 'factory': key[1], 'callable_without_args': callable_without_args})
    if entrypoint:
        if ':' in entrypoint:
            entry, sep, factory = entrypoint.rpartition(':')
            if not sep or not factory.isidentifier() or entry not in units:
                raise ValueError('--entrypoint must be a Python path inside SRC followed by :FACTORY, e.g. models/net.py:Net')
            choices = [item for item in observations if (item['entrypoint'], item['factory']) == (entry, factory)]
            selected = {'entrypoint': entry, 'factory': factory, 'factory_args': [], 'factory_kwargs': {}}
        else:
            entry = entrypoint
            if entry not in units:
                raise ValueError('--entrypoint must be a Python path inside SRC or SRC:FACTORY, e.g. models/net.py:Net')
            file_obs = [item for item in observations if item['entrypoint'] == entry]
            non_comp_obs = [item for item in file_obs if (item['entrypoint'], item['factory']) not in composed]
            choices = non_comp_obs if non_comp_obs else file_obs
            eligible = [item for item in defaults if item['entrypoint'] == entry
                        and item['callable_without_args'] and not item['factory'].startswith('_')
                        and (item['entrypoint'], item['factory']) not in composed]
            factories = [item for item in eligible if (item['entrypoint'], item['factory']) not in classes]
            implementations = set()
            for item in factories:
                node = definitions[item['entrypoint'], item['factory']]
                returned = next(n.value for n in node.body if isinstance(n, ast.Return))
                implementations.add(local_key(item['entrypoint'], returned.func))
            eligible = [item for item in eligible if (item['entrypoint'], item['factory']) not in implementations]
            selected = {k: v for k, v in eligible[0].items() if k != 'callable_without_args'} if len(eligible) == 1 else None
    else:
        choices = [item for item in observations if (item['entrypoint'], item['factory']) not in composed]
        eligible = [item for item in defaults if item['callable_without_args'] and not item['factory'].startswith('_')
                    and (item['entrypoint'], item['factory']) not in composed]
        factories = [item for item in eligible if (item['entrypoint'], item['factory']) not in classes]
        implementations = set()
        for item in factories:
            node = definitions[item['entrypoint'], item['factory']]
            returned = next(n.value for n in node.body if isinstance(n, ast.Return))
            implementations.add(local_key(item['entrypoint'], returned.func))
        eligible = [item for item in eligible if (item['entrypoint'], item['factory']) not in implementations]
        selected = {k: v for k, v in eligible[0].items() if k != 'callable_without_args'} if len(eligible) == 1 else None
    # A simple tabular model sometimes has no tensor example: its direct input
    # Linear fixes the feature dimension, and the application declares a literal
    # batch-size default. Require both; never invent a batch or sequence length.
    if not choices and selected and input_shapes is None and not examples.get(selected['entrypoint']):
        key = selected['entrypoint'], selected['factory']
        node = definitions.get(key)
        if isinstance(node, ast.FunctionDef):
            returned = [n.value for n in node.body if isinstance(n, ast.Return)]
            if len(returned) == 1 and isinstance(returned[0], ast.Call) and not returned[0].args and not returned[0].keywords:
                key = local_key(key[0], returned[0].func)
                node = definitions.get(key)
        if isinstance(node, ast.ClassDef):
            methods = {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
            forward, init = methods.get('forward'), methods.get('__init__')
            if (forward and init and len(forward.args.args) >= 2
                    and len(forward.args.args) - len(forward.args.defaults) <= 2):
                tensor_name = forward.args.args[1].arg
                direct = {n.func.attr for n in ast.walk(forward) if isinstance(n, ast.Call)
                          and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                          and n.func.value.id == 'self' and len(n.args) == 1
                          and isinstance(n.args[0], ast.Name) and n.args[0].id == tensor_name}
                env = {arg.arg: value(key[0], default, {}) for arg, default in
                       zip(init.args.args[-len(init.args.defaults):], init.args.defaults)}
                widths = set()
                for assignment in init.body:
                    if not isinstance(assignment, ast.Assign) or not isinstance(assignment.value, ast.Call):
                        continue
                    call = assignment.value
                    if canonical(key[0], call.func) != 'torch.nn.Linear':
                        continue
                    if not any(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                               and t.value.id == 'self' and t.attr in direct for t in assignment.targets):
                        continue
                    width = value(key[0], call.args[0], env) if call.args else next(
                        (value(key[0], kw.value, env) for kw in call.keywords if kw.arg == 'in_features'), _UNKNOWN)
                    if type(width) is int and width > 0:
                        widths.add(width)
                batches = {}
                for rel, unit in units.items():
                    for call in ast.walk(unit['tree']):
                        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                                and call.func.attr == 'add_argument' and any(isinstance(a, ast.Constant)
                                and a.value in ('--batch-size', '--batch_size') for a in call.args)):
                            batch = next((value(rel, kw.value, {}) for kw in call.keywords if kw.arg == 'default'), _UNKNOWN)
                            if type(batch) is int and batch > 0:
                                batches[batch] = f'{rel}:{call.lineno}'
                if len(widths) == len(batches) == 1:
                    batch = next(iter(batches))
                    dims = [batch, next(iter(widths))]
                    if _shape(dims):
                        choices = [{**selected, 'input_shapes': [dims],
                                    'evidence': f'{batches[batch]}; {key[0]}: direct input Linear'}]
    if input_shapes is not None:
        if not isinstance(input_shapes, list) or not input_shapes or not all(_shape(s) for s in input_shapes):
            raise ValueError('--input-shapes must be JSON positive integer shapes, e.g. \'[[17, 8]]\' (at most 2**28 elements per input)')
        choices = [{**item, 'input_shapes': input_shapes} for item in choices]
    constructor_error = None
    if input_shapes is not None and not choices:
        # A caller-provided batch settles only the tensor inputs. Keep the
        # constructor bound to the observed config, even for a required cfg.
        key = ((selected["entrypoint"], selected["factory"]) if selected else
               next(iter(roots)) if not entrypoint and len(roots) == 1 else None)
        if key in roots and key in classes:
            try:
                cfg = observed_config(root, files, key, definitions)
                if cfg is not None:
                    selected = {"entrypoint": key[0], "factory": key[1], "factory_args": [cfg]}
            except ValueError as exc:
                constructor_error = str(exc)
    if not choices and selected:
        shape_options = [(input_shapes, 'CLI --input-shapes')] if input_shapes is not None else examples.get(selected['entrypoint'], [])
        choices = [{**selected, 'input_shapes': shapes, 'evidence': evidence} for shapes, evidence in shape_options]
    unique = {}
    for item in choices:
        key = json.dumps({k: v for k, v in item.items() if k != 'evidence'}, sort_keys=True)
        unique.setdefault(key, item)
    error, model = None, None
    if len(unique) == 1:
        model = dict(next(iter(unique.values())))
        model.pop('evidence', None)
        model.update(mode='inference', math='fp32')
    elif len(unique) > 1:
        error = 'multiple model/constructor/shape contracts were found; select --entrypoint FILE:FACTORY and --input-shapes \'[[BATCH, FEATURES]]\''
    elif candidates or entrypoint:
        error = ('cannot infer one model and its exact FP32 input shapes; use --entrypoint FILE:FACTORY '
                 'and --input-shapes \'[[BATCH, FEATURES]]\', or provide an openassembler.toml [model] contract')
    scaffolding = _build_scaffolding(
        root=root,
        files=files,
        units=units,
        modules=modules,
        definitions=definitions,
        classes=classes,
        candidates=candidates,
        composed=composed,
        canonical=canonical,
        local_key=local_key,
        model=model,
        defaults=defaults,
        entrypoint=entrypoint,
        input_shapes=input_shapes,
        strict_ambiguous=(len(unique) > 1),
    )
    effective_model = model
    if scaffolding.get('ready') and scaffolding.get('model_config'):
        effective_model = dict(scaffolding['model_config'])
        if model is not None and not effective_model.get('factory_config'):
            if model.get('factory_args') and not effective_model.get('factory_args'):
                effective_model['factory_args'] = model['factory_args']
            if model.get('factory_kwargs') and not effective_model.get('factory_kwargs'):
                effective_model['factory_kwargs'] = model['factory_kwargs']
        error = None
    if constructor_error:
        scaffolding.update(ready=False, model_config=None, constructor_error=constructor_error)
    if scaffolding.get("constructor_error"):
        error, effective_model = scaffolding["constructor_error"], None
    if effective_model and input_shapes is not None:
        key = effective_model["entrypoint"], effective_model["factory"]
        interface = forward_interface(key, definitions, canonical, local_key, method=forward_method)
        if input_fields:
            _require_record_fields(interface, input_fields)
            effective_model["input_fields"] = input_fields
            scaffolding.update(ready=True, model_config=effective_model, forward_interface=interface)
        elif interface and interface["issues"]:
            error = f"{key[1]}: " + " / ".join(interface["issues"])
            scaffolding.update(ready=False, model_config=None, forward_interface=interface)
            effective_model = None
    if effective_model is None and not entrypoint and len(roots) == 1 and not unique and not constructor_error:
        key = next(iter(roots))
        interface = forward_interface(key, definitions, canonical, local_key, method=forward_method)
        if interface and (scaffolding.get("factory") in (None, key[1])):
            scaffolding.update(entrypoint=key[0], factory=key[1], forward_interface=interface)
            if interface["issues"]:
                error = f"{key[1]}: " + " / ".join(interface["issues"])
            elif interface["required"]:
                names = ", ".join(arg["name"] for arg in interface["required"])
                error = (f"cannot infer exact FP32 input shapes for {key[0]}:{key[1]} "
                         f"forward({names}). Provide a representative --example-batch or --input-shapes")
    input_profile = None
    if (effective_model is None and input_shapes is None and not input_fields and not unique
            and not constructor_error and not entrypoint and forward_method == "forward"
            and any(isinstance(node, ast.FunctionDef) and any(
                isinstance(decorator, ast.Call) and canonical(rel, decorator.func) == "torch.inference_mode"
                for decorator in node.decorator_list) for (rel, _), node in definitions.items())):
        from .discovery_profiles import static_inference_contract

        selected_profile = static_inference_contract(root, files, roots)
        if selected_profile:
            effective_model, input_profile = selected_profile
            error = None
            scaffolding.update(ready=True, model_config=effective_model, input_profile=input_profile,
                               mode=effective_model["mode"], entrypoint=effective_model["entrypoint"],
                               factory=effective_model["factory"], input_shapes=effective_model["input_shapes"],
                               input_dtypes=effective_model.get("input_dtypes", []),
                               input_ranges=effective_model.get("input_ranges", []))
    if input_fields and (not effective_model or effective_model.get("input_fields") != input_fields):
        raise ValueError(error or "named batch fields cannot bind the selected model")
    if effective_model and forward_method != "forward":
        effective_model["forward_method"] = forward_method
    scope = (
        'Inferred training model with synthetic inputs at the discovered shapes; host data loading and extension launch logic are not compiled.'
        if (effective_model or {}).get('mode') == 'training'
        else 'Forward inference with typed synthetic inputs at the discovered shapes; host training loops, losses, optimizers and extension launch logic are not compiled.'
    )
    return {'schema': 1, 'ready': effective_model is not None, 'model': effective_model, 'candidates': defaults,
            'observations': list(unique.values()), 'error': error,
            **({'input_profile': input_profile} if input_profile else {}),
            'scaffolding': scaffolding,
            'scope': scope}


def _eval_static(rel, node, env, canonical):
    """Evaluate static Python expressions (constants, arithmetic, dicts/lists/tuples, config attributes)."""
    if node is None:
        return _UNKNOWN
    if isinstance(node, ast.Name):
        return env.get(node.id, _UNKNOWN)
    if isinstance(node, ast.Constant):
        return node.value if (node.value is None or type(node.value) in (bool, str, int)
                              or (type(node.value) is float and math.isfinite(node.value))) else _UNKNOWN
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_eval_static(rel, child, env, canonical) for child in node.elts]
        if any(item is _UNKNOWN for item in items):
            return _UNKNOWN
        return _TupleLiteral(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.Dict):
        keys = [_eval_static(rel, k, env, canonical) for k in node.keys]
        vals = [_eval_static(rel, v, env, canonical) for v in node.values]
        if any(type(k) is not str or v is _UNKNOWN for k, v in zip(keys, vals)):
            return _UNKNOWN
        return dict(zip(keys, vals))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        op = _eval_static(rel, node.operand, env, canonical)
        if type(op) in (int, float):
            return -op if isinstance(node.op, ast.USub) else op
        return _UNKNOWN
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
        left = _eval_static(rel, node.left, env, canonical)
        right = _eval_static(rel, node.right, env, canonical)
        if type(left) in (int, float) and type(right) in (int, float):
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv) and right != 0:
                return left // right
            if isinstance(node.op, ast.Mod) and right != 0:
                return left % right
        return _UNKNOWN
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        base = env.get(node.value.id, _UNKNOWN)
        if isinstance(base, dict) and node.attr in base:
            return base[node.attr]
        return _UNKNOWN
    return _UNKNOWN


def _build_scaffolding(*, root, files, units, modules, definitions, classes, candidates,
                       composed, canonical, local_key, model, defaults,
                       entrypoint=None, input_shapes=None, strict_ambiguous=False) -> dict:
    """Collect training, dtype/range, dataclass/SimpleNamespace config, shape, and Adam-bias hints.

    Consumed only by `openassembler init` and `inspect --preflight`; never mutates
    `discover_model()['model']` or weakens strict discovery defaults.
    """
    # 1. Collect @dataclass and plain config classes and their literal default fields.
    dataclasses: dict[tuple[str, str], dict] = {}
    dataclass_order: dict[tuple[str, str], list[str]] = {}
    dataclass_modules: dict[tuple[str, str], str] = {}
    dataclass_by_name: dict[str, tuple[str, str]] = {}
    for (rel, name), node in definitions.items():
        if not isinstance(node, ast.ClassDef):
            continue
        if (rel, name) in classes:
            continue
        if any(canonical(rel, base) == "torch.autograd.Function" or _dotted(base).endswith("Function") for base in node.bases):
            continue
        is_dc = any(canonical(rel, d) in ("dataclasses.dataclass", "dataclass")
                    or (isinstance(d, ast.Call) and canonical(rel, d.func) in ("dataclasses.dataclass", "dataclass"))
                    for d in node.decorator_list)
        fields = {}
        order = []
        dc_env: dict = {}
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                order.append(stmt.target.id)
                if stmt.value is not None:
                    val = _eval_static(rel, stmt.value, dc_env, canonical)
                    if val is not _UNKNOWN:
                        fields[stmt.target.id] = val
                        dc_env[stmt.target.id] = val
            elif not is_dc and isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                val = _eval_static(rel, stmt.value, dc_env, canonical)
                if val is not _UNKNOWN:
                    order.append(stmt.targets[0].id)
                    fields[stmt.targets[0].id] = val
                    dc_env[stmt.targets[0].id] = val
        init_fn = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if not is_dc and init_fn is not None:
            pos_args = [a.arg for a in [*init_fn.args.posonlyargs, *init_fn.args.args][1:]]
            defaults_offset = len(pos_args) - len(init_fn.args.defaults)
            for idx, arg_name in enumerate(pos_args):
                if arg_name not in order:
                    order.append(arg_name)
                if idx >= defaults_offset:
                    val = _eval_static(rel, init_fn.args.defaults[idx - defaults_offset], dc_env, canonical)
                    if val is not _UNKNOWN:
                        fields[arg_name] = val
                        dc_env[arg_name] = val
        if not is_dc and not fields and not order:
            continue
        dataclasses[(rel, name)] = fields
        dataclass_order[(rel, name)] = order
        dataclass_modules[(rel, name)] = units[rel]["module"] or Path(rel).stem
        dataclass_by_name[name] = (rel, name)

    # 2. Extract training/config/tensor/call-site hints across files.
    hints: dict = {
        "mode": "inference",
        "loss": "mse",
        "optimizer": None,
        "learning_rate": None,
        "weight_decay": None,
        "momentum": None,
        "beta1": None,
        "beta2": None,
        "epsilon": None,
        "lr_schedule": None,
        "ignore_index": None,
        "label_smoothing": None,
        "output_key": None,
        "output_index": None,
        "dropout": None,
        "allow_inplace": False,
        "autograd_functions": None,
        "prepare": None,
        "clip_grad_norm": None,
    }
    default_hints = hints.copy()
    observed_tensors: dict[str, list[tuple[str, list[int], list[int]]]] = {}
    tensor_evidence: list[dict] = []
    model_instances: list[dict] = []
    call_observations: list[dict] = []
    unusable_model_calls: set[tuple[str, str]] = set()
    scaffold_examples: dict[str, list[list[tuple[str, list[int], list[int]]]]] = {}
    helper_defs: dict[tuple[str, str], ast.FunctionDef] = {}
    called_helpers_with_model: set[tuple[str, str]] = set()
    _active_helpers: set[tuple[str, str]] = set()
    has_dropout_gt0 = False
    has_mha_bias = False
    mha_locations: list[str] = []
    qkv_bias_locations: list[str] = []
    norm_bias_locations: list[str] = []
    batches: dict[int, str] = {}

    dataset_classes: dict[tuple[str, str], ast.ClassDef] = {}
    for (rel, name), node in definitions.items():
        if isinstance(node, ast.ClassDef) and (rel, name) not in classes:
            if any(canonical(rel, base) in ("torch.utils.data.Dataset", "Dataset")
                   or _dotted(base).endswith("Dataset") for base in node.bases):
                dataset_classes[(rel, name)] = node

    def _config_from_call(rel, call: ast.Call, env: dict) -> dict | None:
        key = local_key(rel, call.func)
        cname = canonical(rel, call.func)
        dc_key = key if key in dataclasses else (dataclass_by_name.get(cname.rsplit(".", 1)[-1]) if cname.rsplit(".", 1)[-1] in dataclass_by_name else None)
        if dc_key and dc_key in dataclasses:
            merged = dict(dataclasses[dc_key])
            order = dataclass_order.get(dc_key, [])
            for idx, arg in enumerate(call.args):
                if idx < len(order):
                    val = _eval_static(rel, arg, env, canonical)
                    if val is not _UNKNOWN:
                        merged[order[idx]] = val
            for kw in call.keywords:
                if kw.arg:
                    val = _eval_static(rel, kw.value, env, canonical)
                    if val is not _UNKNOWN:
                        merged[kw.arg] = val
            return {"__config_class__": dc_key[1], "__config_module__": dataclass_modules[dc_key], **merged}
        if cname in ("types.SimpleNamespace", "SimpleNamespace"):
            merged = {}
            for kw in call.keywords:
                if kw.arg:
                    val = _eval_static(rel, kw.value, env, canonical)
                    if val is not _UNKNOWN:
                        merged[kw.arg] = val
            return {"__config_class__": "SimpleNamespace", "__config_module__": "types", **merged}
        return None

    def _unwrap_chain(rel, expr: ast.AST):
        forced_dtype = None
        inner = expr
        while isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
            attr = inner.func.attr
            if attr == "bool":
                forced_dtype = "bool"
                inner = inner.func.value
                continue
            if attr == "long":
                forced_dtype = "i64"
                inner = inner.func.value
                continue
            if attr in ("float", "cpu", "contiguous", "eval", "train", "cuda"):
                if attr == "float":
                    forced_dtype = "f32"
                inner = inner.func.value
                continue
            if attr == "to":
                for arg in [*inner.args, *(kw.value for kw in inner.keywords if kw.arg == "dtype")]:
                    cname = canonical(rel, arg)
                    if cname in ("torch.bool", "bool"):
                        forced_dtype = "bool"
                    elif cname in ("torch.long", "torch.int64"):
                        forced_dtype = "i64"
                    elif cname in ("torch.float32", "torch.float"):
                        forced_dtype = "f32"
                    elif cname in ("torch.float64", "torch.double"):
                        forced_dtype = "f64"
                inner = inner.func.value
                continue
            break
        return inner, forced_dtype

    def _apply_forced_dtype(tinfo, forced_dtype):
        if tinfo is None or forced_dtype is None:
            return tinfo
        if forced_dtype == "f64":
            return None
        _, shp, rng = tinfo
        if forced_dtype in ("bool", "f32"):
            return (forced_dtype, list(shp), [0, 1])
        return (forced_dtype, list(shp), list(rng))

    def _tensor_from_call(rel, call: ast.Call, env: dict, *, allow_scalar: bool = False):
        # Handle chained .bool(), .long(), .float(), .cpu(), .to(...), .cuda()
        inner, forced_dtype = _unwrap_chain(rel, call)
        if not isinstance(inner, ast.Call):
            return None
        cname = canonical(rel, inner.func)
        def _valid_shp(s):
            if allow_scalar and isinstance(s, (list, tuple)) and len(s) == 0:
                return True
            return _shape(s)
        if cname == "torch.tensor":
            if not inner.args:
                return None
            val = _eval_static(rel, inner.args[0], env, canonical)
            if val is _UNKNOWN:
                return None
            def _nested_shape_and_kind(v):
                if type(v) is bool:
                    return [], "bool"
                if type(v) is int:
                    return [], "i64"
                if type(v) is float:
                    return [], "f32"
                if isinstance(v, (list, tuple)) and v:
                    sub = [_nested_shape_and_kind(x) for x in v]
                    if any(s is None for s in sub):
                        return None
                    s0 = sub[0][0]
                    if any(s[0] != s0 for s in sub):
                        return None
                    kinds = {s[1] for s in sub}
                    kind = "f32" if "f32" in kinds else ("i64" if "i64" in kinds else "bool")
                    return [len(v), *s0], kind
                return None
            inferred = _nested_shape_and_kind(val)
            if inferred is None:
                return None
            tshp, inferred_dt = inferred
            if not _valid_shp(tshp):
                return None
            dt = forced_dtype
            if dt is None:
                kw_dtype = next((canonical(rel, kw.value) for kw in inner.keywords if kw.arg == "dtype"), None)
                if kw_dtype in ("torch.float64", "torch.double", "torch.float16", "torch.half", "torch.bfloat16"):
                    return None
                if kw_dtype == "torch.bool":
                    dt = "bool"
                elif kw_dtype in ("torch.long", "torch.int64"):
                    dt = "i64"
                elif kw_dtype in ("torch.float32", "torch.float"):
                    dt = "f32"
                elif kw_dtype is None:
                    dt = inferred_dt
                else:
                    return None
            if dt == "f64":
                return None
            rng = [0, max(2, val + 1)] if (dt == "i64" and type(val) is int and val >= 0) else ([0, 2] if dt == "i64" else [0, 1])
            return (dt, list(tshp), rng)
        if cname not in ("torch.randn", "torch.rand", "torch.zeros", "torch.ones", "torch.empty", "torch.randint"):
            return None
        dtype = forced_dtype
        if dtype is None:
            kw_dtype = next((canonical(rel, kw.value) for kw in inner.keywords if kw.arg == "dtype"), None)
            if kw_dtype in ("torch.float64", "torch.double"):
                return None
            if kw_dtype == "torch.bool":
                dtype = "bool"
            elif kw_dtype in ("torch.long", "torch.int64"):
                dtype = "i64"
            elif cname == "torch.randint":
                dtype = "i64"
            elif kw_dtype in (None, "torch.float32", "torch.float"):
                dtype = "f32"
            else:
                return None
        if dtype == "f64":
            return None
        if cname == "torch.randint":
            if len(inner.args) >= 3:
                lo = _eval_static(rel, inner.args[0], env, canonical)
                hi = _eval_static(rel, inner.args[1], env, canonical)
                shp = _eval_static(rel, inner.args[2], env, canonical)
            elif len(inner.args) == 2:
                lo = 0
                hi = _eval_static(rel, inner.args[0], env, canonical)
                shp = _eval_static(rel, inner.args[1], env, canonical)
            else:
                lo = next((_eval_static(rel, kw.value, env, canonical) for kw in inner.keywords if kw.arg == "low"), 0)
                hi = next((_eval_static(rel, kw.value, env, canonical) for kw in inner.keywords if kw.arg == "high"), _UNKNOWN)
                shp = next((_eval_static(rel, kw.value, env, canonical) for kw in inner.keywords if kw.arg == "size"), _UNKNOWN)
            if type(lo) is int and type(hi) is int and _valid_shp(shp) and -(2**31) <= lo < hi <= 2**31:
                return ("i64", list(shp), [lo, hi])
            return None
        dims = [_eval_static(rel, arg, env, canonical) for arg in inner.args]
        if not dims:
            dims = _eval_static(rel, next((kw.value for kw in inner.keywords if kw.arg == "size"), None), env, canonical)
        elif len(dims) == 1 and isinstance(dims[0], list):
            dims = dims[0]
        if _valid_shp(dims):
            return (dtype, list(dims), [0, 1])
        return None

    def _resolve_tensor_expr(rel, expr: ast.AST, env: dict, *, allow_scalar: bool = False):
        inner, forced_dtype = _unwrap_chain(rel, expr)
        tinfo = None
        if isinstance(inner, ast.Call):
            if (isinstance(inner.func, ast.Attribute) and inner.func.attr == "get"
                    and isinstance(inner.func.value, ast.Name) and inner.func.value.id in env):
                container = env[inner.func.value.id]
                if isinstance(container, dict) and "__tensor_dict__" in container and inner.args:
                    k = _eval_static(rel, inner.args[0], env, canonical)
                    if type(k) is str:
                        tinfo = container["__tensor_dict__"].get(k)
            if tinfo is None:
                tinfo = _tensor_from_call(rel, expr if forced_dtype is None else inner, env, allow_scalar=allow_scalar)
                if tinfo is not None and forced_dtype is not None:
                    tinfo = _apply_forced_dtype(tinfo, forced_dtype)
                return tinfo
        elif isinstance(inner, ast.Name):
            v = env.get(inner.id)
            if isinstance(v, dict) and "__tensor__" in v:
                tinfo = v["__tensor__"]
        elif isinstance(inner, ast.Subscript):
            if isinstance(inner.value, ast.Name) and inner.value.id in env:
                container = env[inner.value.id]
                if isinstance(container, dict) and "__tensor_dict__" in container:
                    k = _eval_static(rel, inner.slice, env, canonical)
                    if type(k) is str:
                        tinfo = container["__tensor_dict__"].get(k)
                elif isinstance(container, dict) and "__tensor_tuple__" in container:
                    idx = _eval_static(rel, inner.slice, env, canonical)
                    if type(idx) is int and 0 <= idx < len(container["__tensor_tuple__"]):
                        tinfo = container["__tensor_tuple__"][idx]
            elif (isinstance(inner.value, ast.Attribute) and isinstance(inner.value.value, ast.Name)
                  and inner.value.value.id == "self" and f"self.{inner.value.attr}" in env):
                v = env[f"self.{inner.value.attr}"]
                if isinstance(v, dict) and "__tensor__" in v:
                    dt, shp, rng = v["__tensor__"]
                    if len(shp) >= 1:
                        tinfo = (dt, list(shp[1:]), list(rng))
        return _apply_forced_dtype(tinfo, forced_dtype)

    def _dataset_from_call(rel, call: ast.Call, env: dict):
        cname = canonical(rel, call.func)
        if cname in ("torch.utils.data.TensorDataset", "TensorDataset"):
            items = [_resolve_tensor_expr(rel, a, env) for a in call.args]
            if items and all(item is not None for item in items):
                return ("tensor_dataset", items)
            return None
        ds_key = local_key(rel, call.func)
        if ds_key not in dataset_classes:
            return None
        ds_rel, _ = ds_key
        cls_node = dataset_classes[ds_key]
        ds_env = dict(global_cfg_env)
        init_fn = next((n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if init_fn is not None:
            pos_args = [a.arg for a in [*init_fn.args.posonlyargs, *init_fn.args.args][1:]]
            d_off = len(pos_args) - len(init_fn.args.defaults)
            for idx, arg_name in enumerate(pos_args):
                if idx >= d_off:
                    v = _eval_static(ds_rel, init_fn.args.defaults[idx - d_off], ds_env, canonical)
                    if v is not _UNKNOWN:
                        ds_env[arg_name] = v
            for arg, d in zip(init_fn.args.kwonlyargs, init_fn.args.kw_defaults):
                if d is not None:
                    v = _eval_static(ds_rel, d, ds_env, canonical)
                    if v is not _UNKNOWN:
                        ds_env[arg.arg] = v
            for idx, arg in enumerate(call.args):
                if idx < len(pos_args):
                    v = _eval_static(rel, arg, env, canonical)
                    if v is not _UNKNOWN:
                        ds_env[pos_args[idx]] = v
            for kw in call.keywords:
                if kw.arg:
                    v = _eval_static(rel, kw.value, env, canonical)
                    if v is not _UNKNOWN:
                        ds_env[kw.arg] = v
            for stmt in init_fn.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                    tgts = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    if len(tgts) == 1:
                        if isinstance(tgts[0], ast.Name):
                            tinfo = _resolve_tensor_expr(ds_rel, stmt.value, ds_env)
                            if tinfo is not None:
                                ds_env[tgts[0].id] = {"__tensor__": tinfo}
                            else:
                                v = _eval_static(ds_rel, stmt.value, ds_env, canonical)
                                if v is not _UNKNOWN:
                                    ds_env[tgts[0].id] = v
                        elif isinstance(tgts[0], ast.Attribute) and isinstance(tgts[0].value, ast.Name) and tgts[0].value.id == "self":
                            tinfo = _resolve_tensor_expr(ds_rel, stmt.value, ds_env)
                            if tinfo is not None:
                                ds_env[f"self.{tgts[0].attr}"] = {"__tensor__": tinfo}
                            else:
                                v = _eval_static(ds_rel, stmt.value, ds_env, canonical)
                                if v is not _UNKNOWN:
                                    ds_env[f"self.{tgts[0].attr}"] = v
        getitem = next((n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__getitem__"), None)
        if getitem is None:
            return None
        gi_env = dict(ds_env)
        for stmt in getitem.body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                tgts = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if len(tgts) == 1 and isinstance(tgts[0], ast.Name):
                    tinfo = _resolve_tensor_expr(ds_rel, stmt.value, gi_env, allow_scalar=True)
                    if tinfo is not None:
                        gi_env[tgts[0].id] = {"__tensor__": tinfo}
                    else:
                        v = _eval_static(ds_rel, stmt.value, gi_env, canonical)
                        if v is not _UNKNOWN:
                            gi_env[tgts[0].id] = v
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                rv = stmt.value
                if isinstance(rv, (ast.Tuple, ast.List)):
                    items = [_resolve_tensor_expr(ds_rel, elt, gi_env, allow_scalar=True) for elt in rv.elts]
                    if items and all(item is not None for item in items):
                        return ("tuple", items)
                elif isinstance(rv, ast.Dict):
                    keys = [_eval_static(ds_rel, k, gi_env, canonical) if k else _UNKNOWN for k in rv.keys]
                    if all(type(k) is str for k in keys):
                        vals = [_resolve_tensor_expr(ds_rel, v, gi_env, allow_scalar=True) for v in rv.values]
                        if vals and all(v is not None for v in vals):
                            return ("dict", dict(zip(keys, vals)))
                else:
                    tinfo = _resolve_tensor_expr(ds_rel, rv, gi_env, allow_scalar=True)
                    if tinfo is not None:
                        return ("single", tinfo)
        return None

    def _dataloader_from_call(rel, call: ast.Call, env: dict):
        cname = canonical(rel, call.func)
        if cname not in ("torch.utils.data.DataLoader", "DataLoader"):
            return None
        ds_node = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "dataset"), None)
        if ds_node is None:
            return None
        ds = None
        if isinstance(ds_node, ast.Name) and ds_node.id in env and isinstance(env[ds_node.id], dict):
            ds = env[ds_node.id].get("__dataset__")
        elif isinstance(ds_node, ast.Call):
            ds = _dataset_from_call(rel, ds_node, env)
        if ds is None:
            return None
        bs_node = call.args[1] if len(call.args) >= 2 else next((kw.value for kw in call.keywords if kw.arg == "batch_size"), None)
        if bs_node is None:
            batch_size = 1
        else:
            batch_size = _eval_static(rel, bs_node, env, canonical)
        if type(batch_size) is not int or batch_size <= 0:
            return None
        kind, payload = ds
        if kind == "tensor_dataset":
            batched = []
            for dt, shp, rng in payload:
                bshp = [batch_size, *shp[1:]]
                if not _shape(bshp):
                    return None
                batched.append((dt, bshp, list(rng)))
            return ("tuple", batched)
        if kind == "tuple":
            batched = []
            for dt, shp, rng in payload:
                bshp = [batch_size, *shp]
                if not _shape(bshp):
                    return None
                batched.append((dt, bshp, list(rng)))
            return ("tuple", batched)
        if kind == "dict":
            batched = {}
            for k, (dt, shp, rng) in payload.items():
                bshp = [batch_size, *shp]
                if not _shape(bshp):
                    return None
                batched[k] = (dt, bshp, list(rng))
            return ("dict", batched)
        if kind == "single":
            dt, shp, rng = payload
            bshp = [batch_size, *shp]
            if not _shape(bshp):
                return None
            return ("single", (dt, bshp, list(rng)))
        return None

    def _criterion_from_call(rel, call: ast.Call, env: dict):
        cname = canonical(rel, call.func)
        attr = call.func.attr if isinstance(call.func, ast.Attribute) else (call.func.id if isinstance(call.func, ast.Name) else "")
        if attr == "CrossEntropyLoss" or cname == "torch.nn.CrossEntropyLoss":
            info: dict = {"loss": "cross_entropy"}
            for kw in call.keywords:
                v = _eval_static(rel, kw.value, env, canonical)
                if kw.arg == "ignore_index" and type(v) is int:
                    info["ignore_index"] = v
                elif kw.arg == "label_smoothing" and type(v) in (int, float):
                    info["label_smoothing"] = float(v)
            return info
        if attr == "MSELoss" or cname == "torch.nn.MSELoss":
            return {"loss": "mse"}
        return None

    def _forward_params(key: tuple[str, str]) -> list[str]:
        cls_node = definitions.get(key)
        if not isinstance(cls_node, ast.ClassDef):
            return []
        fwd = next((n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "forward"), None)
        if fwd is None:
            return []
        return [a.arg for a in [*fwd.args.posonlyargs, *fwd.args.args][1:]] + [a.arg for a in fwd.args.kwonlyargs]

    def _forward_optional_targets(key: tuple[str, str]) -> set[str]:
        cls_node = definitions.get(key)
        if not isinstance(cls_node, ast.ClassDef):
            return set()
        fwd = next((n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "forward"), None)
        if fwd is None:
            return set()
        pos = [*fwd.args.posonlyargs, *fwd.args.args][1:]
        defaults_offset = len(pos) - len(fwd.args.defaults)
        out = set()
        for idx, arg in enumerate(pos):
            has_default = idx >= defaults_offset
            if has_default and arg.arg in ("targets", "target", "labels", "label"):
                out.add(arg.arg)
        for arg, d in zip(fwd.args.kwonlyargs, fwd.args.kw_defaults):
            if d is not None and arg.arg in ("targets", "target", "labels", "label"):
                out.add(arg.arg)
        return out

    # Pre-seed a global config env across files (e.g. dataclass defaults).
    global_cfg_env: dict = {}
    for (rel, name), fields in dataclasses.items():
        global_cfg_env[name] = {"__config_class__": name, "__config_module__": dataclass_modules[(rel, name)], **fields}

    # First inspect class definitions for Dropout, inplace=True, autograd.Function, MHA/QKV/Norm biases, prepare hints.
    for rel, unit in units.items():
        for node in ast.walk(unit["tree"]):
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    if canonical(rel, base) == "torch.autograd.Function" or _dotted(base).endswith("Function"):
                        hints["autograd_functions"] = "differentiate"
                # Inspect __init__ & forward for bias traps and Dropout/inplace
                cls_env = dict(global_cfg_env)
                init_fn = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
                linear_bias_attrs: dict[str, tuple[bool, int]] = {}
                norm_input_attrs: set[str] = set()
                if init_fn:
                    for arg, d in zip(init_fn.args.args[-len(init_fn.args.defaults):], init_fn.args.defaults):
                        v = _eval_static(rel, d, cls_env, canonical)
                        if v is not _UNKNOWN:
                            cls_env[arg.arg] = v
                    # Check `if cfg is None: cfg = SimpleNamespace(...)` inside __init__
                    for sub in ast.walk(init_fn):
                        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                            if isinstance(sub.value, ast.Call):
                                cfg = _config_from_call(rel, sub.value, cls_env)
                                if cfg is not None:
                                    cls_env[sub.targets[0].id] = cfg
                    # If __init__(self, config: GPTConfig) takes a dataclass parameter, seed cls_env[param]
                    for arg in init_fn.args.args[1:]:
                        if arg.arg not in cls_env and arg.annotation is not None:
                            ann_name = _dotted(arg.annotation).rsplit(".", 1)[-1]
                            if ann_name in dataclass_by_name:
                                dc_key = dataclass_by_name[ann_name]
                                cls_env[arg.arg] = {"__config_class__": dc_key[1], "__config_module__": dataclass_modules[dc_key], **dataclasses[dc_key]}
                        elif arg.arg not in cls_env and len(dataclasses) == 1 and arg.arg in ("cfg", "config"):
                            dc_key = next(iter(dataclasses))
                            cls_env[arg.arg] = {"__config_class__": dc_key[1], "__config_module__": dataclass_modules[dc_key], **dataclasses[dc_key]}
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Attribute):
                        tgt = sub.targets[0]
                        if isinstance(tgt.value, ast.Name) and tgt.value.id == "self" and isinstance(sub.value, ast.Call):
                            cname = canonical(rel, sub.value.func)
                            if cname == "torch.nn.Linear":
                                bias_kw = next((kw.value for kw in sub.value.keywords if kw.arg == "bias"), None)
                                bias_val = True if bias_kw is None else _eval_static(rel, bias_kw, cls_env, canonical)
                                if bias_val is True:
                                    linear_bias_attrs[tgt.attr] = (True, sub.lineno)
                                    if any(tok in tgt.attr.lower() for tok in ("qkv", "c_attn", "k_proj")):
                                        qkv_bias_locations.append(f"{rel}:{sub.lineno} ({node.name}.{tgt.attr})")
                    if isinstance(sub, ast.Call):
                        cname = canonical(rel, sub.func)
                        if cname == "torch.nn.MultiheadAttention":
                            bias_kw = next((kw.value for kw in sub.keywords if kw.arg == "bias"), None)
                            bias_val = True if bias_kw is None else _eval_static(rel, bias_kw, cls_env, canonical)
                            if bias_val is not False:
                                has_mha_bias = True
                                mha_locations.append(f"{rel}:{sub.lineno} ({node.name})")
                        # Detect self.norm(self.proj(x)) where self.proj is Linear(bias=True)
                        if (isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name)
                                and sub.func.value.id == "self" and sub.args):
                            arg0 = sub.args[0]
                            if (isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Attribute)
                                    and isinstance(arg0.func.value, ast.Name) and arg0.func.value.id == "self"):
                                norm_name = sub.func.attr.lower()
                                if "norm" in norm_name or "ln" in norm_name:
                                    norm_input_attrs.add(arg0.func.attr)
                for attr, (_, ln) in linear_bias_attrs.items():
                    if attr in norm_input_attrs:
                        norm_bias_locations.append(f"{rel}:{ln} ({node.name}.{attr} -> Norm)")

            if isinstance(node, ast.Call):
                cname = canonical(rel, node.func)
                cattr = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
                if cattr in ("cross_entropy", "CrossEntropyLoss") or cname in ("torch.nn.functional.cross_entropy", "torch.nn.CrossEntropyLoss"):
                    hints["loss"] = "cross_entropy"
                    for kw in node.keywords:
                        v = _eval_static(rel, kw.value, global_cfg_env, canonical)
                        if kw.arg == "ignore_index" and type(v) is int:
                            hints["ignore_index"] = v
                        elif kw.arg == "label_smoothing" and type(v) in (int, float):
                            hints["label_smoothing"] = float(v)
                if cname in ("torch.nn.Dropout", "torch.nn.functional.dropout"):
                    p_node = node.args[0] if (cname == "torch.nn.Dropout" and node.args) else (
                        node.args[1] if len(node.args) > 1 else next((kw.value for kw in node.keywords if kw.arg == "p"), None))
                    p_val = _eval_static(rel, p_node, global_cfg_env, canonical)
                    if p_val is _UNKNOWN or (type(p_val) in (int, float) and p_val > 0):
                        has_dropout_gt0 = True
                if cname in ("torch.nn.ReLU", "torch.nn.SiLU", "torch.nn.LeakyReLU", "torch.nn.Hardtanh",
                             "torch.nn.functional.relu", "torch.nn.functional.silu",
                             "torch.nn.functional.leaky_relu", "torch.nn.functional.hardtanh"):
                    for kw in node.keywords:
                        if kw.arg == "inplace" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            hints["allow_inplace"] = True
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("cuda", "half", "bfloat16", "double"):
                    hints["prepare"] = "auto_cpu_fp32"
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "to" and node.args:
                    arg0 = _eval_static(rel, node.args[0], global_cfg_env, canonical)
                    if (isinstance(arg0, str) and "cuda" in arg0) or canonical(rel, node.args[0]) in ("torch.float16", "torch.bfloat16", "torch.float64", "torch.half", "torch.double"):
                        hints["prepare"] = "auto_cpu_fp32"
                for kw in node.keywords:
                    if kw.arg == "device":
                        dv = _eval_static(rel, kw.value, global_cfg_env, canonical)
                        if isinstance(dv, str) and "cuda" in dv:
                            hints["prepare"] = "auto_cpu_fp32"
                    elif kw.arg == "dtype" and canonical(rel, kw.value) in ("torch.float16", "torch.bfloat16", "torch.float64", "torch.half", "torch.double"):
                        if cname not in ("torch.randn", "torch.rand", "torch.zeros", "torch.ones", "torch.empty", "torch.randint"):
                            hints["prepare"] = "auto_cpu_fp32"

    for (h_rel, h_name), h_node in definitions.items():
        if isinstance(h_node, ast.FunctionDef) and (h_rel, h_name) not in candidates:
            helper_defs[(h_rel, h_name)] = h_node

    def _unwrap_model_call(expr):
        cur = expr
        while (isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute)
               and cur.func.attr in ("to", "cuda", "cpu", "eval", "train", "contiguous")):
            cur = cur.func.value
        return cur

    def _model_from_call(rel, expr, env):
        ctor_node = _unwrap_model_call(expr)
        mkey = local_key(rel, ctor_node.func) if isinstance(ctor_node, ast.Call) else ("", "")
        if mkey not in candidates:
            return False, None
        f_args = []
        f_kwargs = {}
        f_config = None
        valid_simple = True
        for arg in ctor_node.args:
            ev = _config_from_call(rel, arg, env) if isinstance(arg, ast.Call) else _eval_static(rel, arg, env, canonical)
            if isinstance(ev, dict) and "__config_class__" in ev:
                f_config = {
                    "module": ev["__config_module__"],
                    "class": ev["__config_class__"],
                    "kwargs": {k: v for k, v in ev.items() if not k.startswith("__config_") and v is not None},
                }
            elif ev is not None and ev is not _UNKNOWN and _json_value(ev):
                f_args.append(ev)
            elif ev is None:
                f_args.append(None)
            else:
                valid_simple = False
        for kw in ctor_node.keywords:
            if not kw.arg:
                valid_simple = False
                continue
            ev = _config_from_call(rel, kw.value, env) if isinstance(kw.value, ast.Call) else _eval_static(rel, kw.value, env, canonical)
            if isinstance(ev, dict) and "__config_class__" in ev:
                f_config = {
                    "module": ev["__config_module__"],
                    "class": ev["__config_class__"],
                    "as_kwarg": kw.arg,
                    "kwargs": {k: v for k, v in ev.items() if not k.startswith("__config_") and v is not None},
                }
            elif ev is not _UNKNOWN and _json_value(ev):
                f_kwargs[kw.arg] = ev
            else:
                valid_simple = False
        if valid_simple or f_config is not None:
            return True, {
                "__model_key__": mkey,
                "entrypoint": mkey[0],
                "factory": mkey[1],
                "factory_args": f_args,
                "factory_kwargs": f_kwargs,
                "factory_config": f_config,
            }
        unusable_model_calls.add(mkey)
        return True, None

    # Scan module-level & function-level statements in order per file for train/eval scaffolding.
    def _scan_stmts(rel, stmts, env):
        env = dict(env)
        for node in stmts:
            if isinstance(node, ast.FunctionDef):
                local = dict(env)
                for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                    local.pop(arg.arg, None)
                positional = [*node.args.posonlyargs, *node.args.args]
                for arg, d in zip(positional[-len(node.args.defaults):], node.args.defaults):
                    v = _eval_static(rel, d, env, canonical)
                    if v is not _UNKNOWN:
                        local[arg.arg] = v
                _scan_stmts(rel, node.body, local)
                continue
            if isinstance(node, ast.ClassDef):
                continue
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                val_node = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                # Tuple unpacking `logits, loss = model(...)` or `x, y = batch`
                if len(targets) == 1 and isinstance(targets[0], (ast.Tuple, ast.List)):
                    elts = targets[0].elts
                    if isinstance(val_node, ast.Call):
                        if len(elts) >= 2 and isinstance(elts[0], ast.Name) and elts[0].id in ("logits", "out", "pred"):
                            if _dotted(val_node.func) in env and isinstance(env[_dotted(val_node.func)], dict) and "__model_key__" in env[_dotted(val_node.func)]:
                                hints["output_index"] = 0
                        _inspect_expr(rel, val_node, env)
                        continue
                    if isinstance(val_node, ast.Name) and val_node.id in env and isinstance(env[val_node.id], dict) and "__tensor_tuple__" in env[val_node.id]:
                        titems = env[val_node.id]["__tensor_tuple__"]
                        if len(elts) == len(titems):
                            for elt, tinfo in zip(elts, titems):
                                if isinstance(elt, ast.Name):
                                    env[elt.id] = {"__tensor__": tinfo}
                        continue
                if val_node is not None and len(targets) == 1 and isinstance(targets[0], ast.Name):
                    tname = targets[0].id
                    if isinstance(val_node, ast.Call):
                        ds = _dataset_from_call(rel, val_node, env)
                        if ds is not None:
                            env[tname] = {"__dataset__": ds}
                            continue
                        dl = _dataloader_from_call(rel, val_node, env)
                        if dl is not None:
                            env[tname] = {"__dataloader__": dl}
                            continue
                        crit = _criterion_from_call(rel, val_node, env)
                        if crit is not None:
                            hints["loss"] = crit["loss"]
                            if "ignore_index" in crit:
                                hints["ignore_index"] = crit["ignore_index"]
                            if "label_smoothing" in crit:
                                hints["label_smoothing"] = crit["label_smoothing"]
                            env[tname] = {"__criterion__": crit}
                            continue
                        cfg = _config_from_call(rel, val_node, env)
                        if cfg is not None:
                            env[tname] = cfg
                            continue
                        tinfo = _resolve_tensor_expr(rel, val_node, env)
                        if tinfo is not None:
                            env[tname] = {"__tensor__": tinfo}
                            observed_tensors.setdefault(tname, []).append(tinfo)
                            if len(tensor_evidence) < 64:
                                dtype, shape, bounds = tinfo
                                tensor_evidence.append(dict(entrypoint=rel, line=node.lineno, name=tname,
                                                            shape=shape, dtype=dtype, bounds=bounds))
                            if tname == "example_input":
                                scaffold_examples.setdefault(rel, []).append([tinfo])
                            continue
                        is_ctor, inst = _model_from_call(rel, val_node, env)
                        if is_ctor:
                            if inst is not None:
                                env[tname] = inst
                                model_instances.append(inst)
                            continue
                        # `out = model(...)`
                        _inspect_expr(rel, val_node, env)
                        if isinstance(val_node.func, ast.Name) and val_node.func.id in env:
                            target_inst = env[val_node.func.id]
                            if isinstance(target_inst, dict) and "__model_key__" in target_inst:
                                env[tname] = {"__model_output__": val_node.func.id}
                                continue
                    if tname == "example_inputs" and isinstance(val_node, (ast.Tuple, ast.List)):
                        items = [_resolve_tensor_expr(rel, elt, env) for elt in val_node.elts]
                        if items and all(item is not None for item in items):
                            scaffold_examples.setdefault(rel, []).append(items)
                            continue
                    if isinstance(val_node, ast.Subscript):
                        tinfo = _resolve_tensor_expr(rel, val_node, env)
                        if tinfo is not None:
                            env[tname] = {"__tensor__": tinfo}
                        _inspect_expr(rel, val_node, env)
                        continue
                    lit = _eval_static(rel, val_node, env, canonical)
                    if lit is not _UNKNOWN:
                        env[tname] = lit
                    elif val_node is not None:
                        _inspect_expr(rel, val_node, env)
            elif isinstance(node, (ast.Expr, ast.Return)) and node.value is not None:
                _inspect_expr(rel, node.value, env)
            elif isinstance(node, ast.For):
                loop_env = dict(env)
                dl = None
                bind_target = node.target
                iter_node = node.iter
                if isinstance(iter_node, ast.Call) and canonical(rel, iter_node.func) == "enumerate" and iter_node.args:
                    if isinstance(node.target, (ast.Tuple, ast.List)) and len(node.target.elts) == 2:
                        bind_target = node.target.elts[1]
                        iter_node = iter_node.args[0]
                if isinstance(iter_node, ast.Name) and iter_node.id in env and isinstance(env[iter_node.id], dict):
                    dl = env[iter_node.id].get("__dataloader__")
                elif isinstance(iter_node, ast.Call):
                    dl = _dataloader_from_call(rel, iter_node, env)
                if dl is not None:
                    dl_kind, dl_payload = dl
                    if dl_kind == "tuple":
                        if isinstance(bind_target, (ast.Tuple, ast.List)) and len(bind_target.elts) == len(dl_payload):
                            for elt, tinfo in zip(bind_target.elts, dl_payload):
                                if isinstance(elt, ast.Name):
                                    loop_env[elt.id] = {"__tensor__": tinfo}
                        elif isinstance(bind_target, ast.Name):
                            loop_env[bind_target.id] = {"__tensor_tuple__": dl_payload}
                    elif dl_kind == "dict" and isinstance(bind_target, ast.Name):
                        loop_env[bind_target.id] = {"__tensor_dict__": dl_payload}
                    elif dl_kind == "single" and isinstance(bind_target, ast.Name):
                        loop_env[bind_target.id] = {"__tensor__": dl_payload}
                _scan_stmts(rel, node.body, loop_env)
                _scan_stmts(rel, getattr(node, "orelse", []), env)
            elif isinstance(node, (ast.If, ast.With, ast.While, ast.Try)):
                _scan_stmts(rel, node.body, env)
                _scan_stmts(rel, getattr(node, "orelse", []), env)
                _scan_stmts(rel, getattr(node, "finalbody", []), env)

    def _inspect_expr(rel, expr, env):
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                val = env.get(sub.value.id)
                if (isinstance(val, dict) and "__model_output__" in val) or sub.value.id in ("out", "outputs", "output"):
                    if isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str) and sub.slice.value in ("logits", "output"):
                        hints["output_key"] = sub.slice.value
            if not isinstance(sub, ast.Call):
                continue
            fn = sub.func
            cname = canonical(rel, fn)
            attr = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if attr == "add_argument" and any(isinstance(a, ast.Constant) and a.value in ("--batch-size", "--batch_size") for a in sub.args):
                b = _eval_static(rel, next((kw.value for kw in sub.keywords if kw.arg == "default"), None), env, canonical)
                if type(b) is int and b > 0:
                    batches[b] = f"{rel}:{sub.lineno}"
            if attr == "backward":
                hints["mode"] = "training"
            if attr == "clip_grad_norm_" or cname in ("torch.nn.utils.clip_grad_norm_", "torch.nn.utils.clip_grad.clip_grad_norm_"):
                mn_node = next((kw.value for kw in sub.keywords if kw.arg == "max_norm"), None)
                if mn_node is None and len(sub.args) >= 2:
                    mn_node = sub.args[1]
                mn_val = _eval_static(rel, mn_node, env, canonical)
                if type(mn_val) in (int, float) and math.isfinite(mn_val) and float(mn_val) > 0.0:
                    hints["clip_grad_norm"] = float(mn_val)
            if attr in ("Adam", "AdamW", "SGD") or cname in ("torch.optim.Adam", "torch.optim.AdamW", "torch.optim.SGD"):
                hints["optimizer"] = attr.lower()
                hints["mode"] = "training"
                if len(sub.args) >= 2:
                    v_lr = _eval_static(rel, sub.args[1], env, canonical)
                    if type(v_lr) in (int, float):
                        hints["learning_rate"] = float(v_lr)
                for kw in sub.keywords:
                    v = _eval_static(rel, kw.value, env, canonical)
                    if kw.arg == "lr" and type(v) in (int, float):
                        hints["learning_rate"] = float(v)
                    elif kw.arg == "weight_decay" and type(v) in (int, float):
                        hints["weight_decay"] = float(v)
                    elif kw.arg == "momentum" and type(v) in (int, float):
                        hints["momentum"] = float(v)
                    elif kw.arg == "eps" and type(v) in (int, float):
                        hints["epsilon"] = float(v)
                    elif kw.arg == "betas" and isinstance(v, list) and len(v) == 2 and all(type(x) in (int, float) for x in v):
                        hints["beta1"], hints["beta2"] = float(v[0]), float(v[1])
            if attr == "CosineAnnealingLR" or cname.endswith(".CosineAnnealingLR"):
                t_max_node = sub.args[1] if len(sub.args) >= 2 else next((kw.value for kw in sub.keywords if kw.arg == "T_max"), None)
                t_max = _eval_static(rel, t_max_node, env, canonical)
                eta_min = _eval_static(rel, next((kw.value for kw in sub.keywords if kw.arg == "eta_min"), None), env, canonical)
                sched: dict = {"name": "cosine", "min_lr": float(eta_min) if type(eta_min) in (int, float) else 0.0}
                if type(t_max) is int and t_max > 0:
                    sched["total_steps"] = t_max
                hints["lr_schedule"] = sched
            elif attr == "StepLR" or cname.endswith(".StepLR"):
                step_size = _eval_static(rel, next((kw.value for kw in sub.keywords if kw.arg == "step_size"), None), env, canonical)
                gamma = _eval_static(rel, next((kw.value for kw in sub.keywords if kw.arg == "gamma"), None), env, canonical)
                sched = {"name": "step"}
                if type(step_size) is int and step_size > 0:
                    sched["step_size"] = step_size
                if type(gamma) in (int, float) and gamma >= 0:
                    sched["gamma"] = float(gamma)
                hints["lr_schedule"] = sched
            elif attr == "LinearLR" or cname.endswith(".LinearLR"):
                total_node = sub.args[3] if len(sub.args) >= 4 else next((kw.value for kw in sub.keywords if kw.arg == "total_iters"), None)
                total_iters = _eval_static(rel, total_node, env, canonical)
                sched = {"name": "linear"}
                if type(total_iters) is int and total_iters > 0:
                    sched["total_steps"] = total_iters
                hints["lr_schedule"] = sched
            if attr in ("cross_entropy", "CrossEntropyLoss"):
                hints["loss"] = "cross_entropy"
                for kw in sub.keywords:
                    v = _eval_static(rel, kw.value, env, canonical)
                    if kw.arg == "ignore_index" and type(v) is int:
                        hints["ignore_index"] = v
                    elif kw.arg == "label_smoothing" and type(v) in (int, float):
                        hints["label_smoothing"] = float(v)
            # Trace helper function calls (e.g. train_step(model, x, y, optimizer, criterion))
            hkey = local_key(rel, fn)
            if hkey in helper_defs and hkey not in _active_helpers:
                hnode = helper_defs[hkey]
                h_rel = hkey[0]
                h_env = dict(global_cfg_env)
                pos_args = [a.arg for a in [*hnode.args.posonlyargs, *hnode.args.args]]
                d_off = len(pos_args) - len(hnode.args.defaults)
                for idx_d, pname in enumerate(pos_args):
                    if idx_d >= d_off:
                        v = _eval_static(h_rel, hnode.args.defaults[idx_d - d_off], h_env, canonical)
                        if v is not _UNKNOWN:
                            h_env[pname] = v
                for arg, d in zip(hnode.args.kwonlyargs, hnode.args.kw_defaults):
                    if d is not None:
                        v = _eval_static(h_rel, d, h_env, canonical)
                        if v is not _UNKNOWN:
                            h_env[arg.arg] = v
                has_interesting = False
                def _bind_arg(pname, expr_node):
                    nonlocal has_interesting
                    if isinstance(expr_node, ast.Name) and expr_node.id in env:
                        bound = env[expr_node.id]
                        h_env[pname] = bound
                        if isinstance(bound, dict) and any(k in bound for k in ("__model_key__", "__tensor__", "__tensor_dict__", "__tensor_tuple__", "__dataloader__")):
                            has_interesting = True
                        return
                    tinfo = _resolve_tensor_expr(rel, expr_node, env)
                    if tinfo is not None:
                        h_env[pname] = {"__tensor__": tinfo}
                        has_interesting = True
                        return
                    v = _eval_static(rel, expr_node, env, canonical)
                    if v is not _UNKNOWN:
                        h_env[pname] = v
                for idx_a, a in enumerate(sub.args):
                    if idx_a < len(pos_args):
                        _bind_arg(pos_args[idx_a], a)
                for kw in sub.keywords:
                    if kw.arg:
                        _bind_arg(kw.arg, kw.value)
                if has_interesting:
                    _active_helpers.add(hkey)
                    called_helpers_with_model.add(hkey)
                    try:
                        _scan_stmts(h_rel, hnode.body, h_env)
                    finally:
                        _active_helpers.discard(hkey)
            inst = None
            if isinstance(fn, ast.Call):
                _, inst = _model_from_call(rel, fn, env)
            elif isinstance(fn, ast.Name):
                inst = env.get(fn.id)
            if isinstance(inst, dict) and "__model_key__" in inst:
                opt_targets = _forward_optional_targets(inst["__model_key__"])
                fwd_params = _forward_params(inst["__model_key__"])
                arg_tensors = []
                all_ok = True
                for idx_a, a in enumerate(sub.args):
                    pname = fwd_params[idx_a] if idx_a < len(fwd_params) else None
                    if pname in opt_targets:
                        continue
                    if isinstance(a, ast.Name) and (a.id in opt_targets or a.id in ("targets", "target", "labels", "label")):
                        continue
                    tinfo = _resolve_tensor_expr(rel, a, env)
                    if tinfo is not None:
                        arg_tensors.append(tinfo)
                    else:
                        all_ok = False
                kw_entries = []
                for kw in sub.keywords:
                    if not kw.arg or kw.arg in opt_targets or kw.arg in ("targets", "target", "labels", "label"):
                        continue
                    tinfo = _resolve_tensor_expr(rel, kw.value, env)
                    if tinfo is not None:
                        pos_idx = fwd_params.index(kw.arg) if kw.arg in fwd_params else len(fwd_params) + len(kw_entries)
                        kw_entries.append((pos_idx, tinfo))
                    else:
                        all_ok = False
                kw_entries.sort(key=lambda item: item[0])
                arg_tensors.extend(t for _, t in kw_entries)
                if arg_tensors and all_ok:
                    call_observations.append({
                        "entrypoint": inst["entrypoint"],
                        "factory": inst["factory"],
                        "factory_args": inst["factory_args"],
                        "factory_kwargs": inst["factory_kwargs"],
                        "factory_config": inst["factory_config"],
                        "inputs": arg_tensors,
                    })
                elif not all_ok:
                    unusable_model_calls.add(inst["__model_key__"])

    for rel, unit in units.items():
        _scan_stmts(rel, unit["tree"].body, global_cfg_env)

    # Resolve Dropout mode recommendation once `mode` is known.
    if has_dropout_gt0:
        hints["dropout"] = "rng" if hints["mode"] == "training" else "eval"

    def _dedup_records(records, *, include_inputs=True):
        seen = {}
        for rec in records:
            payload = {
                "entrypoint": rec["entrypoint"],
                "factory": rec["factory"],
                "factory_args": rec.get("factory_args", []),
                "factory_kwargs": rec.get("factory_kwargs", {}),
                "factory_config": rec.get("factory_config"),
            }
            if include_inputs:
                payload["inputs"] = rec.get("inputs", [])
            key = json.dumps(payload, sort_keys=True)
            seen.setdefault(key, rec)
        return list(seen.values())

    def _filter_entrypoint(records, ep):
        if not ep:
            return [c for c in records if (c["entrypoint"], c["factory"]) not in composed]
        if ":" in ep:
            entry, _, factory = ep.rpartition(":")
            return [c for c in records if (c["entrypoint"], c["factory"]) == (entry, factory)]
        in_file = [c for c in records if c["entrypoint"] == ep]
        non_comp = [c for c in in_file if (c["entrypoint"], c["factory"]) not in composed]
        return non_comp if non_comp else in_file

    # Choose best scaffolding model + inputs (never guessing when strict discovery saw ambiguity
    # or letting a composed submodule hijack whole-application discovery).
    chosen = None
    if strict_ambiguous:
        chosen = None
    elif model is not None:
        matched = _dedup_records(
            [c for c in call_observations if (c["entrypoint"], c["factory"]) == (model["entrypoint"], model["factory"])],
            include_inputs=True,
        )
        if len(matched) == 1:
            chosen = dict(matched[0])
        elif len(matched) > 1:
            chosen = None
        else:
            chosen = {
                "entrypoint": model["entrypoint"],
                "factory": model["factory"],
                "factory_args": model.get("factory_args", []),
                "factory_kwargs": model.get("factory_kwargs", {}),
                "factory_config": None,
                "inputs": [("f32", s, [0, 1]) for s in model["input_shapes"]],
            }
    else:
        call_pool = _dedup_records(_filter_entrypoint(call_observations, entrypoint), include_inputs=True)
        inst_pool = _dedup_records(_filter_entrypoint(model_instances, entrypoint), include_inputs=False)
        if len(call_pool) == 1:
            chosen = dict(call_pool[0])
        elif len(call_pool) > 1:
            chosen = None
        elif len(inst_pool) == 1:
            chosen = {**inst_pool[0], "inputs": [("f32", s, [0, 1]) for s in input_shapes] if input_shapes else []}
        elif len(inst_pool) > 1:
            chosen = None
        else:
            if entrypoint:
                if ":" in entrypoint:
                    entry, _, factory = entrypoint.rpartition(":")
                    chosen = {
                        "entrypoint": entry,
                        "factory": factory,
                        "factory_args": [],
                        "factory_kwargs": {},
                        "factory_config": None,
                        "inputs": [("f32", s, [0, 1]) for s in input_shapes] if input_shapes else [],
                    }
                else:
                    eligible = [d for d in defaults if d["entrypoint"] == entrypoint
                                and d["callable_without_args"] and not d["factory"].startswith("_")
                                and (d["entrypoint"], d["factory"]) not in composed]
                    if len(eligible) == 1:
                        chosen = {
                            "entrypoint": eligible[0]["entrypoint"],
                            "factory": eligible[0]["factory"],
                            "factory_args": [],
                            "factory_kwargs": {},
                            "factory_config": None,
                            "inputs": [("f32", s, [0, 1]) for s in input_shapes] if input_shapes else [],
                        }
            else:
                eligible = [d for d in defaults if d["callable_without_args"]
                            and (d["entrypoint"], d["factory"]) not in composed
                            and not d["factory"].startswith("_")]
                factories = [d for d in eligible if (d["entrypoint"], d["factory"]) not in classes]
                implementations = set()
                for item in factories:
                    fnode = definitions[item["entrypoint"], item["factory"]]
                    ret = next((n.value for n in fnode.body if isinstance(n, ast.Return) and isinstance(n.value, ast.Call)), None)
                    if ret is not None:
                        implementations.add(local_key(item["entrypoint"], ret.func))
                eligible = [d for d in eligible if (d["entrypoint"], d["factory"]) not in implementations]
                if len(eligible) == 1:
                    ep_key = (eligible[0]["entrypoint"], eligible[0]["factory"])
                    ex_list = scaffold_examples.get(eligible[0]["entrypoint"], [])
                    ex_inputs = ex_list[0] if len(ex_list) == 1 and ep_key not in unusable_model_calls else []
                    chosen = {
                        "entrypoint": eligible[0]["entrypoint"],
                        "factory": eligible[0]["factory"],
                        "factory_args": [],
                        "factory_kwargs": {},
                        "factory_config": None,
                        "inputs": [("f32", s, [0, 1]) for s in input_shapes] if input_shapes else ex_inputs,
                    }

    if chosen is not None and input_shapes is not None:
        existing_inputs = chosen.get("inputs") or []
        if len(existing_inputs) == len(input_shapes):
            chosen["inputs"] = [(d, s, r) for (d, _, r), s in zip(existing_inputs, input_shapes)]
        else:
            chosen["inputs"] = [("f32", s, [0, 1]) for s in input_shapes]

    # CNN / Transformer shape hints when --batch-size or config shapes are available.
    shape_hints: list[dict] = []
    img_sizes: dict[int, str] = {}
    seq_lens: dict[int, str] = {}
    for rel, unit in units.items():
        for call in ast.walk(unit["tree"]):
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "add_argument"):
                arg_names = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                default_val = _eval_static(rel, next((kw.value for kw in call.keywords if kw.arg == "default"), None), global_cfg_env, canonical)
                if type(default_val) is int and default_val > 0:
                    if any(n in ("--img-size", "--image-size", "--img_size", "--image_size") for n in arg_names):
                        img_sizes[default_val] = f"{rel}:{call.lineno}"
                    elif any(n in ("--seq-len", "--block-size", "--seq_len", "--block_size", "--max-len") for n in arg_names):
                        seq_lens[default_val] = f"{rel}:{call.lineno}"

    for (rel, cname), cls_node in definitions.items():
        if not isinstance(cls_node, ast.ClassDef) or (rel, cname) not in candidates or (rel, cname) in composed:
            continue
        cls_cfg_env = dict(global_cfg_env)
        init_fn = next((n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if init_fn:
            for arg in init_fn.args.args[1:]:
                if arg.annotation is not None:
                    ann_name = _dotted(arg.annotation).rsplit(".", 1)[-1]
                    if ann_name in dataclass_by_name:
                        dc_key = dataclass_by_name[ann_name]
                        cls_cfg_env[arg.arg] = {"__config_class__": dc_key[1], **dataclasses[dc_key]}
                elif len(dataclasses) == 1 and arg.arg in ("cfg", "config"):
                    dc_key = next(iter(dataclasses))
                    cls_cfg_env[arg.arg] = {"__config_class__": dc_key[1], **dataclasses[dc_key]}
        convs, embeds = [], []
        for sub in ast.walk(cls_node):
            if isinstance(sub, ast.Call):
                fn_name = canonical(rel, sub.func)
                if fn_name == "torch.nn.Conv2d":
                    in_ch = _eval_static(rel, sub.args[0], cls_cfg_env, canonical) if sub.args else None
                    if type(in_ch) is int and in_ch > 0:
                        convs.append(in_ch)
                elif fn_name == "torch.nn.Embedding":
                    num_emb = _eval_static(rel, sub.args[0], cls_cfg_env, canonical) if sub.args else None
                    if type(num_emb) is int and num_emb > 0:
                        embeds.append(num_emb)
        if convs:
            hint = {"entrypoint": rel, "factory": cname, "kind": "cnn", "in_channels": convs[0]}
            if len(batches) == 1:
                hint["batch_size"] = next(iter(batches))
            if len(img_sizes) == 1:
                hint["img_size"] = next(iter(img_sizes))
            elif chosen and chosen.get("factory_config"):
                fc_kw = chosen["factory_config"].get("kwargs", {})
                for k in ("image_size", "img_size"):
                    if type(fc_kw.get(k)) is int and fc_kw[k] > 0:
                        hint["img_size"] = fc_kw[k]
                        break
            if "batch_size" in hint and "img_size" in hint:
                hint["inferred_shape"] = [hint["batch_size"], hint["in_channels"], hint["img_size"], hint["img_size"]]
            shape_hints.append(hint)
        if embeds:
            hint = {"entrypoint": rel, "factory": cname, "kind": "transformer", "vocab_size": embeds[0]}
            if len(batches) == 1:
                hint["batch_size"] = next(iter(batches))
            if len(seq_lens) == 1:
                hint["seq_len"] = next(iter(seq_lens))
            elif chosen and chosen.get("factory_config"):
                fc_kw = chosen["factory_config"].get("kwargs", {})
                for k in ("block_size", "seq_len", "max_position_embeddings", "context_length"):
                    if type(fc_kw.get(k)) is int and fc_kw[k] > 0:
                        hint["seq_len"] = fc_kw[k]
                        break
            if "batch_size" in hint and "seq_len" in hint:
                hint["inferred_shape"] = [hint["batch_size"], hint["seq_len"]]
            shape_hints.append(hint)

    if chosen is not None and not chosen.get("inputs") and (chosen["entrypoint"], chosen["factory"]) not in unusable_model_calls:
        matching_hint = next(
            (h for h in shape_hints if (h["entrypoint"], h["factory"]) == (chosen["entrypoint"], chosen["factory"]) and "inferred_shape" in h),
            None,
        )
        if matching_hint:
            if matching_hint["kind"] == "cnn":
                chosen["inputs"] = [("f32", matching_hint["inferred_shape"], [0, 1])]
            elif matching_hint["kind"] == "transformer":
                chosen["inputs"] = [("i64", matching_hint["inferred_shape"], [0, matching_hint["vocab_size"]])]

    # Adam / AdamW zero-gradient bias trap warnings.
    adam_warnings = []
    if hints["optimizer"] in ("adam", "adamw"):
        if has_mha_bias:
            adam_warnings.append(
                f"ADAM_ZERO_GRAD_BIAS_TRAP: optimizer is {hints['optimizer'].upper()} and model uses "
                f"nn.MultiheadAttention(bias=True) at {', '.join(mha_locations)}; key bias receives ~0 true gradient "
                "which Adam amplifies via 1/(sqrt(v)+eps). Consider bias=False or widening atol."
            )
        if qkv_bias_locations:
            adam_warnings.append(
                f"ADAM_ZERO_GRAD_BIAS_TRAP: optimizer is {hints['optimizer'].upper()} with QKV Linear bias=True "
                f"at {', '.join(qkv_bias_locations)}; attention key bias has ~0 gradient and can amplify FP32 "
                "rounding noise under Adam. Consider bias=False or widening atol."
            )
        if norm_bias_locations:
            adam_warnings.append(
                f"ADAM_ZERO_GRAD_BIAS_TRAP: optimizer is {hints['optimizer'].upper()} with Linear bias=True "
                f"feeding LayerNorm/RMSNorm at {', '.join(norm_bias_locations)}; check atol/bias=False if "
                "parameter update verification fails."
            )

    constructor_error = None
    if entrypoint and ":" in entrypoint and chosen and (chosen["entrypoint"], chosen["factory"]) in composed:
        # Parent optimization, labels and output selectors describe a different
        # forward call. Keep only capture policies needed by inference.
        hints = {**default_hints, "allow_inplace": hints["allow_inplace"],
                 "dropout": "eval" if has_dropout_gt0 else None}
        adam_warnings = []
        if not any(chosen.get(k) for k in ("factory_args", "factory_kwargs", "factory_config")):
            key = chosen["entrypoint"], chosen["factory"]
            try:
                arguments = component_arguments(root, files, key, definitions, local_key)
                if arguments is not None:
                    chosen["factory_args"], chosen["factory_kwargs"] = arguments
                elif not any(d["callable_without_args"] and (d["entrypoint"], d["factory"]) == key for d in defaults):
                    raise ValueError("unresolved component constructor")
            except ValueError as exc:
                constructor_error = f"{entrypoint}: {exc}. Specify factory_args or factory_kwargs in openassembler.toml"

    sc_shapes = [item[1] for item in chosen["inputs"]] if chosen and chosen.get("inputs") else []
    sc_dtypes = [item[0] for item in chosen["inputs"]] if chosen and chosen.get("inputs") else []
    sc_ranges = [item[2] for item in chosen["inputs"]] if chosen and chosen.get("inputs") else []

    model_config = None
    if not constructor_error and chosen and chosen.get("entrypoint") and chosen.get("factory") and sc_shapes:
        model_config = {
            "entrypoint": chosen["entrypoint"],
            "factory": chosen["factory"],
            "input_shapes": sc_shapes,
        }
        if chosen.get("factory_args"):
            model_config["factory_args"] = chosen["factory_args"]
        if chosen.get("factory_kwargs"):
            model_config["factory_kwargs"] = chosen["factory_kwargs"]
        if chosen.get("factory_config"):
            model_config["factory_config"] = chosen["factory_config"]
        if any(d != "f32" for d in sc_dtypes):
            model_config["input_dtypes"] = sc_dtypes
            model_config["input_ranges"] = sc_ranges
        _apply_model_policy(model_config, hints)

    scaffolding = {
        **hints,
        **({"constructor_error": constructor_error} if constructor_error else {}),
        "ready": model_config is not None,
        "entrypoint": chosen["entrypoint"] if chosen else None,
        "factory": chosen["factory"] if chosen else None,
        "factory_args": chosen["factory_args"] if chosen else [],
        "factory_kwargs": chosen["factory_kwargs"] if chosen else {},
        "factory_config": chosen["factory_config"] if chosen else None,
        "input_shapes": sc_shapes,
        "input_dtypes": sc_dtypes,
        "input_ranges": sc_ranges,
        "tensor_evidence": tensor_evidence,
        "shape_hints": shape_hints,
        "adam_zero_grad_bias_warnings": adam_warnings,
        "model_config": model_config,
    }
    return scaffolding


def _toml_value(value) -> str:
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) in (int, float, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            if v is None:
                continue
            key_str = k if (isinstance(k, str) and k.isidentifier()) else json.dumps(str(k), ensure_ascii=True)
            parts.append(f"{key_str} = {_toml_value(v)}")
        return "{ " + ", ".join(parts) + " }"
    raise TypeError(f"unsupported TOML value: {value!r}")


def config_text(config: dict, *, minimal: bool = False) -> str:
    """A reproducible model configuration; JSON literals cover these TOML types."""
    defaults = {
        'math': 'fp32', 'mode': 'inference', 'seed': 7, 'steps': 3,
        'learning_rate': 0.01, 'rtol': 1e-4, 'atol': 1e-5, 'storage_views': True,
        'reuse_storage': False, 'tensor_packing': 'separate', 'execution': 'direct',
        'sass_listings': True, 'gpu': 'A100-40GB', 'budget': 900, 'build_backend': 'auto',
        'loss': 'mse', 'dropout': 'error', 'allow_inplace': False, 'prepare': 'strict',
        'autograd_functions': 'error', 'label_smoothing': 0.0, 'optimizer_fusion': False,
    }
    fields = ['entrypoint', 'factory', 'forward_method', 'input_shapes', 'input_fields', 'input_args', 'math', 'mode', 'seed', 'steps',
              'learning_rate', 'rtol', 'atol', 'storage_views', 'reuse_storage', 'tensor_packing',
              'execution', 'sass_listings', 'gpu', 'budget', 'build_backend']
    lines = ['# Inferred by OpenAssembler; source files were not modified.', '[model]']
    for key in fields:
        if key not in config or config[key] is None:
            continue
        if minimal and key in defaults and config[key] == defaults[key]:
            continue
        lines.append(f'{key} = {json.dumps(config[key], ensure_ascii=True)}')
    dtypes = config.get('input_dtypes')
    ranges = config.get('input_ranges')
    if dtypes and any(d != 'f32' for d in dtypes):
        lines.append(f'input_dtypes = {_toml_value(dtypes)}')
        if ranges:
            lines.append(f'input_ranges = {_toml_value(ranges)}')
    elif ranges and any(r != [0, 1] for r in ranges):
        lines.append(f'input_ranges = {_toml_value(ranges)}')
    if config.get('loss') and (config['loss'] != 'mse' or (not minimal and config.get('mode') == 'training')):
        lines.append(f'loss = {_toml_value(config["loss"])}')
    for opt_field in ('ignore_index', 'label_smoothing', 'output_key', 'output_index',
                      'dropout', 'allow_inplace', 'cpu_device_branches', 'prepare', 'autograd_functions',
                      'clip_grad_norm',
                      'optimizer', 'beta1', 'beta2', 'epsilon', 'weight_decay',
                      'momentum', 'dampening', 'nesterov', 'maximize', 'amsgrad',
                      'optimizer_fusion'):
        if opt_field not in config or config[opt_field] is None:
            continue
        if minimal and opt_field in defaults and config[opt_field] == defaults[opt_field]:
            continue
        if minimal and opt_field == 'optimizer' and config[opt_field] == 'sgd' and not any(
                config.get(k) is not None for k in ('weight_decay', 'momentum', 'dampening', 'nesterov', 'maximize')):
            continue
        lines.append(f'{opt_field} = {_toml_value(config[opt_field])}')
    if 'optimizer' not in config and isinstance(config.get('optimizer_policy'), dict):
        pol = config['optimizer_policy']
        if pol != {'name': 'sgd'}:
            lines.append(f'optimizer = {_toml_value(pol["name"])}')
            for k, v in pol.items():
                if k != 'name' and v is not None:
                    lines.append(f'{k} = {_toml_value(v)}')
    if config.get('lr_schedule'):
        lines.append(f'lr_schedule = {_toml_value(config["lr_schedule"])}')
    if config.get('factory_config'):
        lines.append(f'factory_config = {_toml_value(config["factory_config"])}')
    if config.get('requirements'):
        lines.append(f'requirements = {_toml_value(config["requirements"])}')
    if config.get('record_constants'):
        lines.append(f'record_constants = {_toml_value(config["record_constants"])}')
    if config.get('input_sequences'):
        lines.append(f'input_sequences = {_toml_value(config["input_sequences"])}')
    if config.get('profile_iterations') not in (None, 1):
        lines.append(f'profile_iterations = {_toml_value(config["profile_iterations"])}')
    # TOML has no null literal; JSON strings preserve optional constructor args.
    for key in ('factory_args', 'factory_kwargs'):
        if config.get(key):
            lines.append(f'{key}_json = {json.dumps(json.dumps(config[key]))}')
    if config.get('build_host'):
        lines.append(f'host = {json.dumps(config["build_host"])}')
    for op in config.get('custom_ops') or ():
        lines.append('')
        lines.append('[[model.custom_ops]]')
        for k, v in op.items():
            if v is not None:
                lines.append(f'{k} = {_toml_value(v)}')
    return '\n'.join(lines) + '\n'
