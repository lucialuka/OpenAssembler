"""A bounded CPU Torch FX capture bridge to OA-owned model kernels.

Tracing and shape propagation happen on CPU. The resulting JSON is an explicit
forward/backward program, not an Inductor backend or a generic Python compiler.
Unsupported operations fail with their FX node instead of falling back.
"""
from __future__ import annotations

import copy
import inspect
import math
import operator
from pathlib import Path


class ModelGraphError(ValueError):
    """The model is outside the admitted native graph contract."""


def _node_error(node, message):
    import re
    frames = re.findall(r'File "([^"]+)", line (\d+), in ([^\n]+)', node.meta.get('stack_trace', ''))
    package = Path(__file__).resolve().parents[1]
    for filename, line, function in reversed(frames):
        normalized = filename.replace('\\', '/')
        if '/torch/' not in normalized and not Path(filename).resolve().is_relative_to(package) \
                and not filename.startswith('<'):
            return f'{filename}:{line} in {function}: {message}'
    return message


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ModelGraphError("native model capture needs the optional PyTorch dependency") from exc
    return torch


def _attribute(module, target):
    for name in target.split("."):
        module = getattr(module, name)
    return module


# Tensors created inside forward (torch.arange, fixed masks) become FX constants of
# the traced module, not attributes of the model; the plan keeps their FP32 bytes.
CONSTANT_PREFIX = "constant:"
MAX_CONSTANT_ELEMENTS = 1 << 20


def extract_weights(model, plan):
    """Bind the CPU model state to the graph's canonical, alias-aware names."""
    torch = _torch()
    weights = {}
    for spec in plan["parameters"]:
        if spec["target"].startswith(CONSTANT_PREFIX):
            import base64
            data = base64.b64decode(plan["constants"][spec["target"]])
            weights[spec["name"]] = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(spec["shape"]).clone()
            continue
        try:
            value = _attribute(model, spec["target"])
        except AttributeError as exc:
            raise ModelGraphError(f"missing captured model state {spec['target']!r}") from exc
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.dtype != torch.float32 or list(value.shape) != spec["shape"]):
            raise ModelGraphError(f"model state {spec['target']!r} changed shape, dtype or CPU ownership")
        weights[spec["name"]] = value.detach().contiguous().clone()
    return weights


def flatten_outputs(plan, actual):
    """Validate a real model result against the captured container structure.

    Unlike a zip over results, this rejects missing/extra outputs and preserves
    canonical names when the same tensor is returned in multiple positions.
    """
    torch = _torch()
    result = {}

    def visit(structure, value, location):
        if "tensor" in structure:
            name = structure["tensor"]
            spec = plan["buffers"][name]
            if (not isinstance(value, torch.Tensor) or list(value.shape) != spec["shape"]
                    or value.dtype != torch.float32):
                raise ModelGraphError(f"{location}: model output differs from captured FP32 tensor shape {spec['shape']}")
            if name in result and result[name] is not value:
                raise ModelGraphError(f"{location}: captured repeated tensor output no longer aliases the same value")
            result[name] = value
        elif "tuple" in structure or "list" in structure:
            key = "tuple" if "tuple" in structure else "list"
            kind = tuple if key == "tuple" else list
            if not isinstance(value, kind) or len(value) != len(structure[key]):
                raise ModelGraphError(f"{location}: model output container differs from capture")
            for index, (child, item) in enumerate(zip(structure[key], value)):
                visit(child, item, f"{location}/{index}")
        elif "dict" in structure:
            if not isinstance(value, dict) or set(value) != set(structure["dict"]):
                raise ModelGraphError(f"{location}: model output dictionary differs from capture")
            for key, child in structure["dict"].items():
                visit(child, value[key], f"{location}/{key}")
        else:
            raise ModelGraphError("invalid native model output structure")

    structure = plan.get("output_structure")
    if structure is None:
        raise ModelGraphError("native model plan does not record its output structure")
    visit(structure, actual, "output")
    if set(result) != set(plan["outputs"]):
        raise ModelGraphError("captured output inventory differs from its container structure")
    return result


def capture_model(model, example_inputs, *, math_mode="fp32", source_root=None):
    """Capture a CPU ``nn.Module`` and emit a JSON-serializable native program.

    Supported operations include Linear, FP32 Conv2d with groups=1, ReLU, sigmoid, static sum/mean, tanh GELU, last-axis softmax and
    affine LayerNorm, rank-two through rank-four batch-broadcast matmul, reshape,
    rank-two through rank-four permutation and concatenation, broadcast arithmetic,
    dense int64 embeddings and Boolean/causal SDPA. Linear accepts
    any positive leading dimensions; flattening is explicit in the plan.
    Storage, scalar arithmetic and gradients are FP32. The explicit optional
    f16_rne_f32_accum mode rounds each matrix product's operands independently
    to half; batched products retain their independently bounded operand contract.
    Branches and parameter aliases receive explicit gradient accumulation.
    """
    torch = _torch()
    if math_mode not in ("fp32", "f16_rne_f32_accum"):
        raise ModelGraphError("native model capture requires explicit fp32 or f16_rne_f32_accum math")
    if not isinstance(model, torch.nn.Module):
        raise ModelGraphError("model factory must return a torch.nn.Module")
    if isinstance(example_inputs, torch.Tensor):
        example_inputs = (example_inputs,)
    elif isinstance(example_inputs, (tuple, list)):
        example_inputs = tuple(example_inputs)
    else:
        raise ModelGraphError("example_inputs must be a tensor or a sequence of tensors")
    if not example_inputs:
        raise ModelGraphError("capture requires at least one tensor input")
    model_state = [*model.named_parameters(), *model.named_buffers()]
    # Non-FP32 buffers (BatchNorm's int64 step counter) are allowed while the
    # graph never reads them; parameter() rejects any use.
    model_state = [(n, t) for n, t in model_state
                   if isinstance(t, torch.nn.Parameter) or not isinstance(t, torch.Tensor) or t.is_floating_point()]
    for label, tensor in [*(('input', x) for x in example_inputs), *model_state]:
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.dtype not in ((torch.float32, torch.int64, torch.bool) if label == "input" else (torch.float32,)) or tensor.layout != torch.strided
                or not tensor.is_contiguous() or any(dim <= 0 for dim in tensor.shape)):
            dtypes = "FP32, int64 index or Boolean mask" if label == "input" else "FP32"
            raise ModelGraphError(f"{label}: native model capture requires contiguous positive-shape CPU {dtypes} tensors")
        if tensor.dtype == torch.float32 and not bool(torch.isfinite(tensor).all()):
            raise ModelGraphError(f"{label}: FP32 capture examples and initial state must contain finite FP32 values")
    spans = []
    for name, tensor in model_state:
        begin, end = tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size()
        if any(id(tensor) != identity and begin < old_end and old_begin < end
               for old_begin, old_end, identity in spans):
            raise ModelGraphError(f"{name}: distinct model tensors with overlapping storage are unsupported")
        spans.append((begin, end, id(tensor)))
    captured = copy.deepcopy(model)
    before_state = {name: value.detach().clone() for name, value in
                    [*captured.named_parameters(), *captured.named_buffers()]}
    from openassembler.ops import CustomOp
    autograd_functions = []
    original_apply = torch.autograd.Function.apply.__func__

    def observed_apply(cls, *args, **kwargs):
        # A custom autograd.Function's forward is traced like any code; its own
        # backward is never seen. Record where, so training can refuse it.
        if not getattr(cls, "_openassembler_custom_op", None):
            import traceback
            frames = [f for f in traceback.extract_stack()[:-1]
                      if '/torch/' not in f.filename.replace('\\', '/') and 'openassembler' not in Path(f.filename).parts]
            where = f"{frames[-1].filename}:{frames[-1].lineno}" if frames else "?"
            entry = {"name": cls.__qualname__, "where": where}
            if entry not in autograd_functions:
                autograd_functions.append(entry)
        return original_apply(cls, *args, **kwargs)

    try:
        # Never execute shape propagation against the caller's mutable state.
        tracer = torch.fx.Tracer()
        tracer.record_stack_traces = True
        torch.autograd.Function.apply = classmethod(observed_apply)
        try:
            traced = torch.fx.GraphModule(captured, tracer.trace(captured))
        finally:
            torch.autograd.Function.apply = classmethod(original_apply)
    except Exception as exc:
        import traceback
        frames = [frame for frame in traceback.extract_tb(exc.__traceback__)
                  if '/torch/' not in frame.filename.replace('\\', '/')
                  and Path(frame.filename).resolve() != Path(__file__).resolve()]
        where = f' at {frames[-1].filename}:{frames[-1].lineno} in {frames[-1].name}' if frames else ''
        raise ModelGraphError(f"FX capture failed{where}: {exc}") from exc
    functional = torch.nn.functional
    function_ops = {
        operator.add: "add", torch.add: "add", operator.mul: "mul", torch.mul: "mul",
        operator.sub: "sub", torch.sub: "sub", operator.truediv: "divide", torch.div: "divide",
        operator.neg: "neg", torch.neg: "neg", torch.square: "square",
        torch.sqrt: "sqrt", torch.rsqrt: "rsqrt", functional.silu: "silu",
        torch.chunk: "chunk", torch.split: "split",
        torch.relu: "relu", functional.relu: "relu", functional.linear: "linear",
        torch.sigmoid: "sigmoid", functional.sigmoid: "sigmoid",
        torch.sum: "sum", torch.mean: "mean",
        torch.flatten: "reshape", torch.reshape: "reshape", torch.transpose: "transpose",
        operator.matmul: "matmul", torch.matmul: "matmul", torch.mm: "matmul", torch.bmm: "bmm",
        torch.softmax: "softmax", functional.softmax: "softmax", functional.gelu: "gelu",
        functional.conv2d: "conv2d",
        functional.layer_norm: "layernorm",
        functional.embedding_bag: "embedding_bag", functional.embedding: "embedding", functional.scaled_dot_product_attention: "sdpa",
        torch.cat: "concat", torch.concat: "concat",
        torch.tanh: "tanh", functional.tanh: "tanh", torch.exp: "exp", torch.log: "log", torch.abs: "abs",
        torch.pow: "pow", operator.pow: "pow", torch.clamp: "clamp", torch.clip: "clamp",
        functional.hardtanh: "hardtanh", functional.relu6: "relu6", functional.leaky_relu: "leaky_relu",
        functional.softplus: "softplus", functional.hardsigmoid: "hardsigmoid", functional.hardswish: "hardswish",
        functional.dropout: "dropout", torch.dropout: "dropout",
        torch.unsqueeze: "reshape", torch.squeeze: "reshape", torch.broadcast_to: "expand",
        functional.adaptive_avg_pool2d: "adaptive_avg_pool2d",
        functional.max_pool2d: "max_pool2d", functional.avg_pool2d: "avg_pool2d",
        functional.batch_norm: "batch_norm",
        operator.lt: "lt", operator.le: "le", operator.gt: "gt", operator.ge: "ge", operator.eq: "eq",
        operator.ne: "ne", torch.lt: "lt", torch.le: "le", torch.gt: "gt", torch.ge: "ge", torch.eq: "eq",
        torch.ne: "ne", torch.where: "where", torch.masked_fill: "masked_fill", torch.logical_not: "logical_not",
        operator.invert: "logical_not", operator.and_: "logical_and", operator.or_: "logical_or",
        torch.logical_and: "logical_and", torch.logical_or: "logical_or", torch.sin: "sin", torch.cos: "cos",
        torch.zeros_like: "zeros_like", torch.ones_like: "ones_like", torch.full_like: "full_like",
        functional.group_norm: "group_norm", functional.instance_norm: "instance_norm", functional.conv1d: "conv1d",
        **({functional.rms_norm: "rms_norm"} if hasattr(functional, "rms_norm") else {}),
    }
    module_ops = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.SiLU, torch.nn.ReLU, torch.nn.Sigmoid, torch.nn.Identity, torch.nn.Flatten, torch.nn.Softmax, torch.nn.GELU, torch.nn.LayerNorm, torch.nn.Embedding, torch.nn.EmbeddingBag,
                  torch.nn.Tanh, torch.nn.LeakyReLU, torch.nn.Hardtanh, torch.nn.Softplus, torch.nn.Hardsigmoid,
                  torch.nn.Hardswish, torch.nn.modules.dropout._DropoutNd, torch.nn.AdaptiveAvgPool2d,
                  torch.nn.MaxPool2d, torch.nn.AvgPool2d, torch.nn.modules.batchnorm._BatchNorm,
                  torch.nn.GroupNorm, torch.nn.modules.instancenorm._InstanceNorm, torch.nn.Conv1d,
                  *((torch.nn.RMSNorm,) if hasattr(torch.nn, "RMSNorm") else ()))
    methods = {"sub", "div", "neg", "square", "sqrt", "rsqrt", "chunk", "split", "relu", "sigmoid", "sum", "mean", "add", "mul", "view", "reshape", "flatten", "transpose", "t", "permute", "contiguous", "clone", "size", "dim", "matmul", "bmm", "softmax",
               "tanh", "exp", "log", "abs", "pow", "clamp", "clip", "clamp_min", "clamp_max",
               "unsqueeze", "squeeze", "view_as", "reshape_as", "expand", "expand_as",
               "lt", "le", "gt", "ge", "eq", "ne", "masked_fill", "where", "logical_not", "logical_and",
               "logical_or", "sin", "cos", "float", "type_as"}
    shape_ops = {operator.getitem, getattr}
    for node in traced.graph.nodes:
        supported = node.op in ("placeholder", "get_attr", "output")
        if node.op == "call_module":
            submodule = traced.get_submodule(node.target)
            supported = isinstance(submodule, module_ops)

        elif node.op == "call_function":
            supported = node.target in function_ops or node.target in shape_ops or isinstance(node.target, CustomOp)
        elif node.op == "call_method":
            supported = node.target in methods
        if not supported:
            raise ModelGraphError(_node_error(node, f"unsupported native model node {node.format_node()}"))
    try:
        from torch.fx.passes.shape_prop import ShapeProp
        with torch.no_grad():
            ShapeProp(traced).propagate(*(x.detach().clone() for x in example_inputs))
    except Exception as exc:
        # ShapeProp retains the failing node in its error. Its stack_trace now
        # also identifies the user's call site, including call_module nodes.
        raise ModelGraphError(f"CPU model shape propagation failed: {exc}") from exc
    # Training-mode BatchNorm updates its running statistics while shapes propagate;
    # the compiled step uses batch statistics and leaves those buffers alone.
    statistics = {f"{prefix}.{stat}" if prefix else stat
                  for prefix, layer in captured.named_modules()
                  if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) and layer.training
                  for stat in ("running_mean", "running_var", "num_batches_tracked")}
    for name, value in [*captured.named_parameters(), *captured.named_buffers()]:
        if name in statistics:
            continue
        if name not in before_state or not torch.equal(value.detach(), before_state[name].to(value.dtype)):
            raise ModelGraphError(f"{name}: model state mutation during capture is unsupported")

    plan = {"schema": 1, "arch": "sm_80", "math": math_mode, "inputs": [], "parameters": [],
            "buffers": {}, "steps": [], "outputs": [],
            "contract": {"backend": "openassembler-native", "device_compute": "OA-emitted SASS only",
                         "shape_policy": "exact", "input_layout": "contiguous", "input_dtype": "f32",
                         "accumulation_dtype": "f32", "output_dtype": "f32", "fallback": "none",
                         "numerical_domain": "finite FP32 inputs and finite FP32 intermediates",
                         "exceptional_values": "NaN/Inf and overflow outside the supported contract"}}
    if math_mode == "f16_rne_f32_accum":
        plan["contract"].update({"matrix_operand_dtype": "f16", "matrix_operand_rounding": "round_to_nearest_even",
                                 "master_parameter_dtype": "f32",
                                 "matrix_backward": "straight-through input cast; dX and dW independently round both operands to FP16",
                                 "numerical_domain": "finite FP32 arithmetic; matrix operands must remain finite after FP16 rounding"})
    if any(x.dtype != torch.float32 for x in example_inputs):
        plan["contract"]["input_dtype"] = "declared per input: f32, i64 indices, bool masks"
    if autograd_functions:
        plan["autograd_functions"] = autograd_functions
    values, constants, aliases = {}, {}, {}
    trainable = set()
    reserved_names = {node.name for node in traced.graph.nodes}
    serial = 0

    def fail(node, reason):
        raise ModelGraphError(_node_error(node, f"{reason}; native model node {node.format_node()}"))

    def shape(node):
        meta = node.meta.get("tensor_meta")
        if meta is None or not hasattr(meta, "shape") or meta.dtype not in (torch.float32, torch.int64, torch.bool):
            fail(node, "expected one tensor value with declared FP32, int64 or Boolean dtype")
        result = list(meta.shape)
        if any(type(x) is not int or x <= 0 for x in result):
            fail(node, "dynamic, empty or negative shapes are unsupported")
        return result

    def buffer(name, dims, dtype="f32"):
        plan["buffers"][name] = {"shape": list(dims), "dtype": dtype}
        return name

    def fresh(stem, dims):
        nonlocal serial
        serial += 1
        while (f"_oa_{stem}_{serial}" in plan["buffers"]
               or f"_oa_{stem}_{serial}" in reserved_names):
            serial += 1
        return buffer(f"_oa_{stem}_{serial}", dims)

    def emit(kernel, inputs, output, attrs=None):
        plan["steps"].append({"kernel": kernel, "inputs": list(inputs), "output": output, "attrs": attrs or {}})
        return output

    def view(inputs, output):
        emit("copy", inputs, output)
        plan["steps"][-1]["view"] = True
        return output

    def parameter(target, node):
        try:
            tensor = _attribute(model, target)
        except AttributeError:
            constant = getattr(traced, target, None)
            if not isinstance(constant, torch.Tensor):
                fail(node, f"captured constant {target!r} is not owned by the input model")
            if constant.dtype not in (torch.float32, torch.bool) or any(d <= 0 for d in constant.shape):
                fail(node, f"a tensor created in forward ({target}) must be FP32 or Boolean, e.g. "
                           "torch.arange(n, dtype=torch.float32)")
            key = CONSTANT_PREFIX + target
            if constant.numel() > MAX_CONSTANT_ELEMENTS:
                fail(node, f"a tensor created in forward ({target}) has more than {MAX_CONSTANT_ELEMENTS} elements; "
                           "register it as a buffer instead")
            if key not in aliases:
                import base64
                value = constant.detach().to(torch.float32).contiguous().clone()
                import struct
                raw = struct.pack(f"<{value.numel()}f", *value.reshape(-1).tolist())
                plan.setdefault("constants", {})[key] = base64.b64encode(raw).decode()
                name = buffer(key, value.shape)
                aliases[key] = name
                plan["parameters"].append({"name": name, "target": key, "shape": list(value.shape),
                                           "dtype": "f32", "requires_grad": False})
            return aliases[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32 or not tensor.is_contiguous()):
            fail(node, f"state {target!r} must be contiguous CPU FP32")
        if id(tensor) in aliases:
            return aliases[id(tensor)]
        name = buffer("parameter:" + target, tensor.shape)
        aliases[id(tensor)] = name
        requires_grad = bool(isinstance(tensor, torch.nn.Parameter) and tensor.requires_grad)
        plan["parameters"].append({"name": name, "target": target, "shape": list(tensor.shape),
                                   "dtype": "f32", "requires_grad": requires_grad})
        if requires_grad:
            trainable.add(name)
        return name

    def resolve(value):
        if isinstance(value, torch.fx.Node):
            return values.get(value, constants.get(value))
        if isinstance(value, (tuple, list)):
            return type(value)(resolve(x) for x in value)
        return value

    def tensor(value, node):
        value = resolve(value)
        if not isinstance(value, str) or value not in plan["buffers"]:
            fail(node, "expected a captured tensor operand")
        return value

    def scalar(value, node):
        value = resolve(value)
        if type(value) not in (float, int) or not math.isfinite(value):
            fail(node, "scalar operands must be finite real constants")
        return float(value)

    def linear(node, x, weight, bias):
        xs, ws = plan["buffers"][x]["shape"], plan["buffers"][weight]["shape"]
        if not xs or len(ws) != 2 or xs[-1] != ws[1]:
            fail(node, "Linear requires [...,K] inputs and [N,K] weight")
        if bias is not None and plan["buffers"][bias]["shape"] != [ws[0]]:
            fail(node, "Linear bias must have shape [N]")
        m = math.prod(xs[:-1])
        if len(xs) != 2:
            x = view([x], fresh("linear_input", [m, ws[1]]))
        out_shape = shape(node)
        name = buffer(node.name, out_shape)
        out = name if len(out_shape) == 2 else fresh("linear_output", [m, ws[0]])
        emit("linear", [x, weight] + ([] if bias is None else [bias]), out,
             {"m": m, "n": ws[0], "k": ws[1]})
        if out != name:
            view([out], name)
        return name

    def structure(value):
        if isinstance(value, torch.fx.Node):
            resolved = resolve(value)
            if isinstance(resolved, (tuple, list)):
                parts = []
                for item in resolved:
                    if not isinstance(item,str) or item not in plan["buffers"]:
                        raise ModelGraphError("model output tuple must contain captured tensors")
                    if item not in plan["outputs"]:
                        plan["outputs"].append(item)
                    parts.append({"tensor": item})
                return {"tuple": parts}
            name = tensor(value, value)
            if name not in plan["outputs"]:
                plan["outputs"].append(name)
            return {"tensor": name}
        if isinstance(value, (tuple, list)):
            return {"tuple" if isinstance(value, tuple) else "list": [structure(x) for x in value]}
        if isinstance(value, dict) and all(isinstance(k, str) for k in value):
            return {"dict": {k: structure(v) for k, v in value.items()}}
        raise ModelGraphError("model outputs must contain tensors, tuples, lists or string-keyed dictionaries")

    compiled_kernels = {}

    def as_operand(value, dims, label, node):
        """A captured tensor or Python number as an FP32 buffer of exactly `dims`
        (Boolean masks become 0/1, scalars are filled, smaller shapes broadcast)."""
        resolved = resolve(value)
        if isinstance(resolved, str) and resolved in plan["buffers"]:
            name = resolved
            if plan["buffers"][name]["dtype"] == "bool":
                name = emit("from_bool", [name], fresh(label + "_mask", plan["buffers"][name]["shape"]))
            elif plan["buffers"][name]["dtype"] != "f32":
                fail(node, "comparisons, where and masked_fill need FP32 or Boolean tensors")
        else:
            if type(resolved) is bool:
                resolved = float(resolved)
            value = (("inf" if resolved > 0 else "-inf") if type(resolved) is float and math.isinf(resolved)
                     else scalar(resolved, node))
            name = emit("fill", [], fresh(label, []), {"value": value})
        if plan["buffers"][name]["shape"] != list(dims):
            name = emit("broadcast_to", [name], fresh(label + "_broadcast", dims))
        return name

    def lower_mask(op, node, dims, name):
        get = lambda index, key: node.args[index] if len(node.args) > index else node.kwargs.get(key)  # noqa: E731
        if op in ("lt", "le", "gt", "ge", "eq", "ne"):
            emit(op, [as_operand(get(0, "input"), dims, "compare_left", node),
                      as_operand(get(1, "other"), dims, "compare_right", node)], name)
        elif op == "where":
            if node.op == "call_method":                 # x.where(condition, other)
                condition, chosen, other = get(0, "condition"), node.args[0], get(1, "other")
                condition = node.args[1] if len(node.args) > 1 else node.kwargs.get("condition")
                other = node.args[2] if len(node.args) > 2 else node.kwargs.get("other")
            else:
                condition, chosen, other = get(0, "condition"), get(1, "input"), get(2, "other")
            if chosen is None or other is None:
                fail(node, "torch.where(condition) without values is unsupported")
            emit("select", [as_operand(condition, dims, "where_condition", node),
                            as_operand(chosen, dims, "where_true", node),
                            as_operand(other, dims, "where_false", node)], name)
        elif op == "masked_fill":
            emit("select", [as_operand(get(1, "mask"), dims, "fill_mask", node),
                            as_operand(get(2, "value"), dims, "fill_value", node),
                            as_operand(get(0, "input"), dims, "fill_input", node)], name)
        elif op == "logical_not":
            emit("logical_not", [as_operand(get(0, "input"), dims, "not_input", node)], name)
        elif op == "logical_and":
            emit("select", [as_operand(get(0, "input"), dims, "and_left", node),
                            as_operand(get(1, "other"), dims, "and_right", node),
                            as_operand(0.0, dims, "and_false", node)], name)
        elif op == "logical_or":
            emit("select", [as_operand(get(0, "input"), dims, "or_left", node),
                            as_operand(1.0, dims, "or_true", node),
                            as_operand(get(1, "other"), dims, "or_right", node)], name)
        elif op in ("sin", "cos"):
            emit(op, [as_operand(get(0, "input"), dims, op + "_input", node)], name)
        elif op in ("zeros_like", "ones_like", "full_like"):
            value = 0.0 if op == "zeros_like" else 1.0 if op == "ones_like" else scalar(get(1, "fill_value"), node)
            emit("fill", [], name, {"value": value})
        elif op in ("float", "type_as"):
            emit("copy", [as_operand(node.args[0], dims, "float_input", node)], name)
        return name

    def mean_to(x, kept, label):
        count = math.prod(plan["buffers"][x]["shape"]) // math.prod(kept)
        total = emit("sum_to", [x], fresh(label + "_sum", kept))
        return emit("mul", [total], fresh(label + "_mean", kept), {"scalar": 1.0 / count})

    def normalized(x, kept, eps, label, *, centre=True):
        """(x - mean) * rsqrt(mean((x - mean)^2) + eps) over the axes where kept is 1
        (RMS form when centre is False); every step has a native derivative."""
        xs = plan["buffers"][x]["shape"]
        if centre:
            shift = emit("mul", [mean_to(x, kept, label)], fresh(label + "_shift", kept), {"scalar": -1.0})
            x = emit("broadcast_add", [x, shift], fresh(label + "_centered", xs))
        variance = mean_to(emit("mul", [x, x], fresh(label + "_square", xs)), kept, label + "_variance")
        inverse = emit("rsqrt", [emit("add", [variance], fresh(label + "_eps", kept), {"scalar": float(eps)})],
                       fresh(label + "_inverse", kept))
        return emit("broadcast_mul", [x, inverse], fresh(label + "_normalized", xs))

    def affine(y, weight, bias, shape, label):
        ys = plan["buffers"][y]["shape"]
        if weight is not None:
            y = emit("broadcast_mul", [y, view([weight], fresh(label + "_weight", shape))], fresh(label + "_scaled", ys))
        if bias is not None:
            y = emit("broadcast_add", [y, view([bias], fresh(label + "_bias", shape))], fresh(label + "_shifted", ys))
        return y

    def conv2d_groups(x, weight, bias, stride, padding, dilation, groups, out, node):
        """Grouped/depthwise convolution as one dense convolution per group."""
        from .kernels_coverage import normalize_index
        xs, ws = plan["buffers"][x]["shape"], plan["buffers"][weight]["shape"]
        if xs[1] % groups or ws[0] % groups or ws[1] * groups != xs[1]:
            fail(node, "grouped Conv2d channels must divide by groups")
        cin, cout = xs[1] // groups, ws[0] // groups
        if groups > 64:
            plan.setdefault("notes", []).append(
                f"{node.name}: grouped convolution with {groups} groups runs as {groups} separate convolutions (slow)")
        def piece(source, axis, start, length, label):
            full = plan["buffers"][source]["shape"]
            key = tuple(slice(start, start + length) if i == axis else slice(None) for i in range(len(full)))
            selected, index = normalize_index(full, key)
            return emit("basic_slice", [source], fresh(label, selected), {"index": index})
        outs = []
        out_shape = plan["buffers"][out]["shape"] if out in plan["buffers"] else None
        for g in range(groups):
            parts = [piece(x, 1, g * cin, cin, "group_input"), piece(weight, 0, g * cout, cout, "group_weight")]
            if bias is not None:
                parts.append(piece(bias, 0, g * cout, cout, "group_bias"))
            shape = [xs[0], cout, *out_shape[2:]]
            outs.append(emit("conv2d", parts, fresh("group_output", shape),
                             {"stride": list(stride), "padding": list(padding), "dilation": list(dilation)}))
        return emit("concat", outs, out, {"axis": 1})

    def lower_layer(op, node, module, dims, name):
        get = lambda index, key, default=None: (node.args[index] if len(node.args) > index  # noqa: E731
                                                else node.kwargs.get(key, default))
        x = tensor(get(0, "input"), node)
        xs = plan["buffers"][x]["shape"]
        if plan["buffers"][x]["dtype"] != "f32":
            fail(node, f"{op} requires FP32 input")
        state = lambda attribute: (parameter(node.target + "." + attribute, node)  # noqa: E731
                                   if getattr(module, attribute, None) is not None else None)
        if op == "rms_norm":
            if module is not None:
                shape, weight, eps = list(module.normalized_shape), state("weight"), module.eps
            else:
                shape = resolve(get(1, "normalized_shape"))
                shape = [shape] if type(shape) is int else list(shape)
                weight = tensor(get(2, "weight"), node) if get(2, "weight") is not None else None
                eps = resolve(get(3, "eps"))
            if eps is None:
                eps = torch.finfo(torch.float32).eps
            if xs[len(xs) - len(shape):] != shape or len(xs) > 4:
                fail(node, "RMSNorm normalized_shape must match the last input dimensions (rank <= 4)")
            kept = xs[:len(xs) - len(shape)] + [1] * len(shape)
            y = normalized(x, kept, eps, "rms", centre=False)
            y = affine(y, weight, None, [1] * (len(xs) - len(shape)) + shape, "rms")
        elif op in ("group_norm", "instance_norm"):
            if len(xs) < 2 or len(xs) > 4:
                fail(node, f"{op} needs [N, C, ...] input of rank 2 to 4")
            if op == "group_norm":
                groups = module.num_groups if module is not None else resolve(get(1, "num_groups"))
                weight = state("weight") if module is not None else (tensor(get(2, "weight"), node) if get(2, "weight") is not None else None)
                bias = state("bias") if module is not None else (tensor(get(3, "bias"), node) if get(3, "bias") is not None else None)
                eps = module.eps if module is not None else resolve(get(4, "eps", 1e-5))
            else:
                if module is not None and module.track_running_stats and not module.training:
                    fail(node, "InstanceNorm with running statistics in eval mode is unsupported")
                groups = xs[1]
                weight = state("weight") if module is not None else (tensor(get(3, "weight"), node) if get(3, "weight") is not None else None)
                bias = state("bias") if module is not None else (tensor(get(4, "bias"), node) if get(4, "bias") is not None else None)
                eps = module.eps if module is not None else resolve(get(7, "eps", 1e-5))
            if type(groups) is not int or groups <= 0 or xs[1] % groups:
                fail(node, "GroupNorm groups must divide the channels")
            grouped = view([x], fresh("grouped", [xs[0], groups, math.prod(xs[1:]) // groups]))
            y = normalized(grouped, [xs[0], groups, 1], eps, op)
            y = view([y], fresh(op + "_restored", xs))
            y = affine(y, weight, bias, [1, xs[1]] + [1] * (len(xs) - 2), op)
        elif op == "batch_norm":
            if len(xs) < 2 or len(xs) > 4:
                fail(node, "training-mode BatchNorm needs [N, C, ...] input of rank 2 to 4")
            weight = state("weight") if module is not None else (tensor(get(3, "weight"), node) if get(3, "weight") is not None else None)
            bias = state("bias") if module is not None else (tensor(get(4, "bias"), node) if get(4, "bias") is not None else None)
            eps = module.eps if module is not None else resolve(get(7, "eps", 1e-5))
            plan.setdefault("notes", []).append(
                f"{node.name}: training-mode BatchNorm normalizes with batch statistics; its running mean/variance "
                "are not updated by the compiled step")
            kept = [1, xs[1]] + [1] * (len(xs) - 2)
            y = affine(normalized(x, kept, eps, "bn"), weight, bias, kept, "bn")
        else:                                                   # conv1d, grouped conv2d
            if module is not None:
                weight, bias = state("weight"), state("bias")
                stride, padding, dilation, groups = module.stride, module.padding, module.dilation, module.groups
                if module.padding_mode != "zeros":
                    fail(node, "convolution needs zero padding mode")
            else:
                weight = tensor(get(1, "weight"), node)
                bias = tensor(get(2, "bias"), node) if get(2, "bias") is not None else None
                stride, padding, dilation, groups = (resolve(get(3, "stride", 1)), resolve(get(4, "padding", 0)),
                                                     resolve(get(5, "dilation", 1)), resolve(get(6, "groups", 1)))
            if op == "conv1d":
                one = lambda v: v[0] if isinstance(v, (tuple, list)) else v  # noqa: E731
                kernel = plan["buffers"][weight]["shape"][2]
                if padding == "valid":
                    padding = 0
                elif padding == "same":
                    total = one(dilation) * (kernel - 1)
                    if total % 2:
                        fail(node, "Conv1d padding='same' with an even receptive field needs asymmetric padding")
                    padding = total // 2
                x4 = view([x], fresh("conv1d_input", [xs[0], xs[1], 1, xs[2]]))
                ws = plan["buffers"][weight]["shape"]
                w4 = view([weight], fresh("conv1d_weight", [ws[0], ws[1], 1, ws[2]]))
                out4 = fresh("conv1d_output", [dims[0], dims[1], 1, dims[2]])
                stride, padding, dilation = (1, one(stride)), (0, one(padding)), (1, one(dilation))
                if groups == 1:
                    emit("conv2d", [x4, w4] + ([] if bias is None else [bias]), out4,
                         {"stride": list(stride), "padding": list(padding), "dilation": list(dilation)})
                else:
                    conv2d_groups(x4, w4, bias, stride, padding, dilation, groups, out4, node)
                y = out4
            else:
                pair = lambda v: list(v) if isinstance(v, (tuple, list)) else [v, v]  # noqa: E731
                if isinstance(padding, str):
                    fail(node, "grouped Conv2d needs numeric padding")
                y = conv2d_groups(x, weight, bias, pair(stride), pair(padding), pair(dilation), groups,
                                  fresh("grouped_conv", dims), node)
        if plan["buffers"][y]["shape"] != list(dims):
            return view([y], name)
        emit("copy", [y], name)
        plan["steps"][-1]["view"] = True
        return name

    def lower_custom(node):
        from . import custom
        op = node.target
        if math_mode != "fp32":
            fail(node, "custom_op kernels require math='fp32'")
        try:
            signature = inspect.signature(op.reference)
            bound = signature.bind(*node.args, **node.kwargs)
            bound.apply_defaults()
        except (TypeError, ValueError) as error:
            if node.kwargs:
                fail(node, f"custom_op {op.name}: {error}")
            signature, bound = None, None
        if signature is None or any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                                    for p in signature.parameters.values()):
            if node.kwargs:
                fail(node, f"custom_op {op.name}: pass arguments positionally to a *args reference")
            arguments = list(node.args)
        else:
            arguments = [bound.arguments[name] for name in signature.parameters]
        call, inputs, input_specs = [], [], []
        for value in arguments:
            resolved = resolve(value)
            if isinstance(value, torch.fx.Node) and isinstance(resolved, str) and resolved in plan["buffers"]:
                if resolved not in inputs:
                    inputs.append(resolved)
                    input_specs.append(dict(plan["buffers"][resolved]))
                call.append(("tensor", inputs.index(resolved)))
            elif resolved is None or type(resolved) in (int, float, bool) or (
                    isinstance(resolved, (tuple, list)) and all(type(x) in (int, float, bool) for x in resolved)):
                call.append(("const", resolved))
            else:
                fail(node, f"custom_op {op.name}: arguments must be tensors or Python numbers")
        meta = node.meta.get("tensor_meta")
        metas = [meta] if hasattr(meta, "shape") else list(meta or ())
        if not metas or any(not hasattr(m, "shape") or m.dtype != torch.float32 for m in metas):
            fail(node, f"custom_op {op.name}: the reference must return one FP32 tensor or a tuple of FP32 tensors")
        output_specs = [{"shape": list(m.shape), "dtype": "f32"} for m in metas]
        if any(type(d) is not int or d <= 0 for spec in output_specs for d in spec["shape"]):
            fail(node, f"custom_op {op.name}: outputs need static positive shapes")
        try:
            if id(op) not in compiled_kernels:
                compiled_kernels[id(op)] = custom.compile_kernel(op, source_root or Path.cwd())
            kernel = compiled_kernels[id(op)]
            launch = custom.bind_launch(op, kernel, call, input_specs, output_specs)
        except custom.CustomOpError as error:
            fail(node, str(error))
        counts = [math.prod(spec["shape"]) for spec in output_specs]
        offsets, total = [], 0
        for count in counts:
            offsets.append(total)
            total += -(-count // 4) * 4                    # keep every output 16-byte aligned
        multiple = len(output_specs) > 1
        out = fresh("custom_outputs", [total]) if multiple else buffer(node.name, output_specs[0]["shape"])
        for word in launch["args"]:
            if "out" in word:
                word["out"] = offsets[word["out"]] * 4
        plan.setdefault("custom_kernels", {})[kernel["entry"]] = {
            key: kernel[key] for key in ("ptx", "source", "kernel", "language", "params")}
        attrs = {"entry": kernel["entry"], "name": op.name, **launch,
                 "call": [list(item) for item in call]}
        custom.LIVE_OPS[kernel["entry"]] = op
        try:
            attrs["backward"] = custom_backward(op, node, call, inputs, input_specs, output_specs)
        except custom.CustomOpError as error:
            fail(node, str(error))
        emit("custom", inputs, out, attrs)
        if not multiple:
            return out
        from .kernels_coverage import normalize_index
        parts = []
        for j, (spec, offset, count) in enumerate(zip(output_specs, offsets, counts)):
            selected, index = normalize_index([total], (slice(offset, offset + count),))
            flat = emit("basic_slice", [out], fresh("custom_output", selected), {"index": index})
            parts.append(view([flat], buffer(f"{node.name}_{j}", spec["shape"])) if len(spec["shape"]) != 1
                         else flat)
        return tuple(parts)

    def custom_backward(op, node, call, inputs, input_specs, output_specs):
        from . import custom
        if op.backward is None:
            return None
        if op.backward == "derive":
            if len(output_specs) != 1:
                return {"unavailable": f"custom_op {op.name}: backward='derive' supports one output; "
                                       "pass backward=<a backward custom_op>"}
            generator = torch.Generator().manual_seed(1234)
            examples = [torch.randn(spec["shape"], generator=generator) * 0.5 if spec.get("dtype", "f32") == "f32"
                        else torch.zeros(spec["shape"], dtype=torch.int64 if spec["dtype"] == "i64" else torch.bool)
                        for spec in input_specs]
            region_id = str(len(plan.get("custom_regions", {})))
            region = custom.capture_reference(op, call, examples, f"_oa_custom{region_id}_")
            clash = set(region["buffers"]) & set(plan["buffers"])
            if clash:
                raise custom.CustomOpError(f"custom_op {op.name}: internal buffer names collide: {sorted(clash)[:3]}")
            plan["buffers"].update(region["buffers"])
            plan.setdefault("custom_regions", {})[region_id] = region
            return {"derive": region_id}
        backward = op.backward
        if len(output_specs) != 1:
            return {"unavailable": f"custom_op {op.name}: backward kernels support one output for now"}
        uses_outputs = custom.backward_call(op, input_specs, output_specs)
        generator = torch.Generator().manual_seed(4321)
        def example(spec):
            if spec.get("dtype", "f32") == "f32":
                return torch.randn(spec["shape"], generator=generator)
            return torch.zeros(spec["shape"], dtype=torch.int64 if spec["dtype"] == "i64" else torch.bool)
        sample = [example(s) for s in (*output_specs, *input_specs, *(output_specs if uses_outputs else ()))]
        call_values = [sample[len(output_specs) + item[1]] if item[0] == "tensor" else item[1] for item in call]
        reference_args = sample[:len(output_specs)] + call_values + (sample[len(output_specs) + len(input_specs):]
                                                                     if uses_outputs else [])
        if len(reference_args) != len(output_specs) + len(call) + (len(output_specs) if uses_outputs else 0):
            raise custom.CustomOpError(f"custom_op {op.name}: backward call does not match the forward call")
        with torch.no_grad():
            result = backward.reference(*reference_args)
        result = list(result) if isinstance(result, (tuple, list)) else [result]
        if len(result) != len(call):
            raise custom.CustomOpError(f"custom_op {op.name}: backward {backward.name} must return one gradient "
                                       f"(or None) per forward argument ({len(call)}), got {len(result)}")
        grad_for = []
        for position, (item, gradient) in enumerate(zip(call, result)):
            if gradient is None:
                continue
            if item[0] != "tensor" or input_specs[item[1]].get("dtype", "f32") != "f32":
                raise custom.CustomOpError(f"custom_op {op.name}: backward returned a gradient for argument "
                                           f"{position}, which is not an FP32 tensor")
            if (not isinstance(gradient, torch.Tensor) or list(gradient.shape) != input_specs[item[1]]["shape"]
                    or gradient.dtype != torch.float32):
                raise custom.CustomOpError(f"custom_op {op.name}: gradient {position} must be FP32 with the "
                                           f"argument's shape {input_specs[item[1]]['shape']}")
            if item[1] not in grad_for:
                grad_for.append(item[1])
        if not grad_for:
            return None
        backward_inputs = [*output_specs, *input_specs, *(output_specs if uses_outputs else ())]
        backward_call_items = ([("tensor", j) for j in range(len(output_specs))]
                               + [("tensor", len(output_specs) + item[1]) if item[0] == "tensor" else item
                                  for item in call]
                               + ([("tensor", len(output_specs) + len(input_specs) + j)
                                   for j in range(len(output_specs))] if uses_outputs else []))
        gradient_specs = [{"shape": input_specs[i]["shape"], "dtype": "f32"} for i in grad_for]
        if id(backward) not in compiled_kernels:
            compiled_kernels[id(backward)] = custom.compile_kernel(backward, source_root or Path.cwd())
        bkernel = compiled_kernels[id(backward)]
        launch = custom.bind_launch(backward, bkernel, backward_call_items, backward_inputs, gradient_specs)
        plan.setdefault("custom_kernels", {})[bkernel["entry"]] = {
            key: bkernel[key] for key in ("ptx", "source", "kernel", "language", "params")}
        return {"kernel": {"entry": bkernel["entry"], "name": backward.name, **launch},
                "grad_for": grad_for, "uses_outputs": uses_outputs}

    input_index = 0
    for node in traced.graph.nodes:
        if node.op == "placeholder":
            if input_index >= len(example_inputs):
                fail(node, "all model arguments must be supplied tensor inputs")
            name = buffer(node.name, shape(node), {torch.float32:"f32", torch.int64:"i64", torch.bool:"bool"}[node.meta["tensor_meta"].dtype])
            plan["inputs"].append({"name": name, **plan["buffers"][name]})
            values[node] = name
            input_index += 1
            continue
        if node.op == "get_attr":
            values[node] = parameter(node.target, node)
            continue
        if node.op == "output":
            plan["output_structure"] = structure(node.args[0])
            continue
        # Shape-only nodes become CPU specialization constants, never kernels.
        if node.op == "call_method" and node.target in ("size", "dim"):
            src = tensor(node.args[0], node)
            dims = plan["buffers"][src]["shape"]
            constants[node] = (len(dims) if node.target == "dim" else
                               (tuple(dims) if len(node.args) == 1 else dims[resolve(node.args[1])]))
            continue
        if node.op == "call_function" and node.target is getattr:
            if len(node.args) != 2 or node.args[1] not in ("shape", "ndim"):
                fail(node, "only tensor shape/ndim attributes are supported")
            dims = plan["buffers"][tensor(node.args[0], node)]["shape"]
            constants[node] = tuple(dims) if node.args[1] == "shape" else len(dims)
            continue
        if node.op == "call_function" and node.target is operator.getitem:
            source = resolve(node.args[0])
            if isinstance(source, str):
                from .kernels_coverage import normalize_index
                if plan["buffers"][source]["dtype"] != "f32":
                    fail(node, "basic tensor slicing requires FP32 input")
                try:
                    selected, index = normalize_index(plan["buffers"][source]["shape"], node.args[1])
                except ValueError as error:
                    fail(node, str(error))
                name = buffer(node.name, selected)
                emit("basic_slice", [source], name, {"index": index})
                values[node] = name
                continue
            try:
                constants[node] = source[resolve(node.args[1])]
            except (TypeError, IndexError) as exc:
                fail(node, f"invalid specialized shape index: {exc}")
            continue

        module = traced.get_submodule(node.target) if node.op == "call_module" else None
        op = ("embedding_bag" if isinstance(module, torch.nn.EmbeddingBag) else
              "embedding" if isinstance(module, torch.nn.Embedding) else
              "linear" if isinstance(module, torch.nn.Linear) else
              "conv2d" if isinstance(module, torch.nn.Conv2d) else
              "conv1d" if isinstance(module, torch.nn.Conv1d) else
              "group_norm" if isinstance(module, torch.nn.GroupNorm) else
              "instance_norm" if isinstance(module, torch.nn.modules.instancenorm._InstanceNorm) else
              "rms_norm" if hasattr(torch.nn, "RMSNorm") and isinstance(module, torch.nn.RMSNorm) else
              "silu" if isinstance(module, torch.nn.SiLU) else
              "relu" if isinstance(module, torch.nn.ReLU) else
              "sigmoid" if isinstance(module, torch.nn.Sigmoid) else
              "softmax" if isinstance(module, torch.nn.Softmax) else
              "gelu" if isinstance(module, torch.nn.GELU) else
              "layernorm" if isinstance(module, torch.nn.LayerNorm) else
              "reshape" if isinstance(module, (torch.nn.Identity, torch.nn.Flatten)) else
              "tanh" if isinstance(module, torch.nn.Tanh) else
              "leaky_relu" if isinstance(module, torch.nn.LeakyReLU) else
              "hardtanh" if isinstance(module, torch.nn.Hardtanh) else
              "softplus" if isinstance(module, torch.nn.Softplus) else
              "hardsigmoid" if isinstance(module, torch.nn.Hardsigmoid) else
              "hardswish" if isinstance(module, torch.nn.Hardswish) else
              "dropout" if isinstance(module, torch.nn.modules.dropout._DropoutNd) else
              "adaptive_avg_pool2d" if isinstance(module, torch.nn.AdaptiveAvgPool2d) else
              "max_pool2d" if isinstance(module, torch.nn.MaxPool2d) else
              "avg_pool2d" if isinstance(module, torch.nn.AvgPool2d) else
              "batch_norm" if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) else
              function_ops.get(node.target) if node.op == "call_function" else node.target)
        op = {"unsqueeze": "reshape", "squeeze": "reshape", "view_as": "reshape", "reshape_as": "reshape",
              "expand_as": "expand", "clip": "clamp"}.get(op, op)
        if op == "linear":
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if module is not None:
                w = parameter(node.target + ".weight", node)
                b = parameter(node.target + ".bias", node) if module.bias is not None else None
            else:
                w = tensor(node.args[1] if len(node.args) > 1 else node.kwargs.get("weight"), node)
                raw_bias = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
                b = tensor(raw_bias, node) if raw_bias is not None else None
            values[node] = linear(node, x, w, b)
            continue
        if op in ("chunk", "split"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input", node.kwargs.get("tensor")), node)
            full = plan["buffers"][x]["shape"]
            if plan["buffers"][x]["dtype"] != "f32" or not 1 <= len(full) <= 4:
                fail(node, "chunk/split requires FP32 rank one through four")
            axis = resolve(node.args[2] if len(node.args)>2 else node.kwargs.get("dim",0))
            if type(axis) is not int or not -len(full)<=axis<len(full):
                fail(node, "chunk/split dimension must be static and in range")
            axis %= len(full)
            amount = resolve(node.args[1] if len(node.args)>1 else node.kwargs.get("chunks" if op=="chunk" else "split_size_or_sections", node.kwargs.get("split_size")))
            if op == "chunk":
                if type(amount) is not int or amount<=0:
                    fail(node, "chunks must be a positive static integer")
                size = (full[axis]+amount-1)//amount
                sizes = [min(size,full[axis]-start) for start in range(0,full[axis],size)]
            elif type(amount) is int and amount>0:
                sizes = [min(amount,full[axis]-start) for start in range(0,full[axis],amount)]
            elif isinstance(amount,(tuple,list)) and all(type(n) is int and n>0 for n in amount) and sum(amount)==full[axis]:
                sizes = amount
            else:
                fail(node, "split sizes must be positive static integers covering the dimension")
            from .kernels_coverage import normalize_index
            parts, start = [], 0
            for length in sizes:
                key = tuple(slice(start,start+length) if i==axis else slice(None) for i in range(len(full)))
                selected, index = normalize_index(full,key)
                parts.append(emit("basic_slice",[x],fresh("split",selected),{"index":index}))
                start += length
            values[node] = tuple(parts)
            continue
        if node.op == "call_function" and isinstance(node.target, CustomOp):
            values[node] = lower_custom(node)
            continue
        dims = shape(node)
        name = buffer(node.name, dims)
        if op in _MASK_OPS:
            values[node] = lower_mask(op, node, dims, name)
            continue
        if op in ("rms_norm", "group_norm", "instance_norm", "conv1d") or (
                op == "batch_norm" and (module.training if module is not None
                                        else resolve(node.args[5] if len(node.args) > 5 else node.kwargs.get("training", False)))) or (
                op == "conv2d" and (module.groups if module is not None
                                    else resolve(node.args[6] if len(node.args) > 6 else node.kwargs.get("groups", 1))) != 1):
            values[node] = lower_layer(op, node, module, dims, name)
            continue
        if op in ("neg", "square", "sqrt", "rsqrt", "silu"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if plan["buffers"][x]["dtype"]!="f32" or node.kwargs.get("out") is not None:
                fail(node, "algebra requires FP32 input without out= mutation")
            if op == "neg":
                emit("mul",[x],name,{"scalar":-1.0})
            elif op == "square":
                emit("mul",[x,x],name)
            elif op == "silu":
                if (node.kwargs.get("inplace",False) or len(node.args)>1 and node.args[1]
                        or isinstance(module,torch.nn.SiLU) and module.inplace):
                    fail(node, "in-place SiLU is unsupported")
                sigmoid = emit("sigmoid",[x],fresh("silu_sigmoid",dims))
                emit("mul",[x,sigmoid],name)
            else:
                emit(op,[x],name)
            values[node] = name
            continue
        if op in ("sub", "divide", "div"):
            if len(node.args)>2 or set(node.kwargs)-{"input","other","alpha","out","rounding_mode"}:
                fail(node, "unsupported algebra argument")
            if node.kwargs.get("out") is not None or node.kwargs.get("rounding_mode") is not None:
                fail(node, "algebra out= and rounded division are unsupported")
            lhs = resolve(node.args[0] if node.args else node.kwargs.get("input"))
            rhs = resolve(node.args[1] if len(node.args)>1 else node.kwargs.get("other"))
            def operand(value, label):
                if isinstance(value,str) and value in plan["buffers"]:
                    if plan["buffers"][value]["dtype"]!="f32":
                        fail(node, "algebra requires FP32 tensor operands")
                    return value
                return emit("fill",[],fresh(label,[]),{"value":scalar(value,node)})
            left, right = operand(lhs,"left"), operand(rhs,"right")
            if op == "sub":
                alpha = scalar(node.kwargs.get("alpha",1),node)
                right = emit("mul",[right],fresh("negative",plan["buffers"][right]["shape"]),{"scalar":-alpha})
                emit("broadcast_add",[left,right],name)
            else:
                expanded = [emit("broadcast_to",[value],fresh("divide_operand",dims)) if plan["buffers"][value]["shape"]!=dims else value for value in (left,right)]
                emit("divide",expanded,name)
            values[node] = name
            continue
        if op == "conv2d":
            get_arg = lambda index, key, default=None: node.args[index] if len(node.args) > index else node.kwargs.get(key, default)
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if module is not None:
                weight = parameter(node.target + ".weight", node)
                bias = parameter(node.target + ".bias", node) if module.bias is not None else None
                raw_stride, raw_padding, raw_dilation = module.stride, module.padding, module.dilation
                groups, padding_mode = module.groups, module.padding_mode
            else:
                weight = tensor(get_arg(1, "weight"), node)
                raw_bias = get_arg(2, "bias")
                bias = tensor(raw_bias, node) if raw_bias is not None else None
                raw_stride = resolve(get_arg(3, "stride", 1))
                raw_padding = resolve(get_arg(4, "padding", 0))
                raw_dilation = resolve(get_arg(5, "dilation", 1))
                groups = resolve(get_arg(6, "groups", 1))
                padding_mode = "zeros"
            def pair(value, label, allow_zero=False):
                if type(value) is int:
                    value = (value, value)
                if (not isinstance(value, (tuple, list)) or len(value) != 2
                        or any(type(part) is not int or part < (0 if allow_zero else 1) for part in value)):
                    fail(node, f"Conv2d {label} must be a static pair of supported integers")
                return tuple(value)
            stride = pair(resolve(raw_stride), "stride")
            padding = pair(resolve(raw_padding), "padding", allow_zero=True)
            dilation = pair(resolve(raw_dilation), "dilation")
            if type(groups) is not int or groups != 1 or padding_mode != "zeros":
                fail(node, "native Conv2d requires groups=1 and zero padding mode")
            xshape, wshape = plan["buffers"][x]["shape"], plan["buffers"][weight]["shape"]
            if len(xshape) != 4 or len(wshape) != 4 or any(
                    plan["buffers"][value]["dtype"] != "f32" for value in (x, weight, *([] if bias is None else [bias]))):
                fail(node, "native Conv2d requires contiguous FP32 NCHW/OIHW tensors")
            if xshape[1] != wshape[1]:
                fail(node, "native Conv2d input and weight channels disagree")
            expected = (xshape[0], wshape[0],
                        (xshape[2] + 2 * padding[0] - dilation[0] * (wshape[2] - 1) - 1) // stride[0] + 1,
                        (xshape[3] + 2 * padding[1] - dilation[1] * (wshape[3] - 1) - 1) // stride[1] + 1)
            if min(expected[-2:]) <= 0 or dims != list(expected):
                fail(node, "native Conv2d output shape disagrees with static stride, padding and dilation")
            if bias is not None and plan["buffers"][bias]["shape"] != [wshape[0]]:
                fail(node, "native Conv2d bias must have one value per output channel")
            emit("conv2d", [x, weight] + ([] if bias is None else [bias]), name,
                 {"stride": list(stride), "padding": list(padding), "dilation": list(dilation)})
            values[node] = name
            continue
        if op in ("sum", "mean"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            xs = plan["buffers"][x]["shape"]
            if (plan["buffers"][x]["dtype"] != "f32" or len(xs) > 4
                    or node.kwargs.get("dtype") not in (None, torch.float32)):
                fail(node, "sum/mean requires FP32 input/output of rank zero through four without dtype conversion")
            if len(node.args) > 3 or set(node.kwargs) - {"input", "dim", "keepdim", "dtype", "out"}:
                fail(node, "unsupported sum/mean argument")
            if node.kwargs.get("out") is not None:
                fail(node, "sum/mean out= mutation is unsupported")
            dim = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim"))
            keepdim = resolve(node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False))
            if type(keepdim) is not bool:
                fail(node, "sum/mean keepdim must be a static Boolean")
            rank = len(xs)
            raw_axes = (tuple(range(rank)) if dim is None else (dim,) if type(dim) is int else dim)
            if not isinstance(raw_axes, (tuple, list)) or any(type(i) is not int for i in raw_axes):
                fail(node, "sum/mean dim must be static integer axes")
            if not raw_axes:
                raw_axes = tuple(range(rank))
            if rank == 0:
                if tuple(raw_axes) not in ((), (0,), (-1,)):
                    fail(node, "invalid scalar reduction axis")
                axes = ()
            else:
                if any(not -rank <= i < rank for i in raw_axes) or len({i % rank for i in raw_axes}) != len(raw_axes):
                    fail(node, "sum/mean axes must be distinct and in range")
                axes = tuple(sorted(i % rank for i in raw_axes))
            kept = [1 if i in axes else n for i, n in enumerate(xs)]
            expected = kept if keepdim else [n for i, n in enumerate(xs) if i not in axes]
            if dims != expected:
                fail(node, "sum/mean output disagrees with normalized axes")
            reduced = emit("sum_to", [x], fresh("reduced", kept))
            if op == "mean":
                reduced = emit("mul", [reduced], fresh("mean", kept),
                               {"scalar": 1 / math.prod(xs[i] for i in axes)})
            view([reduced], name)
        elif op == "sigmoid":
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if plan["buffers"][x]["dtype"] != "f32" or node.kwargs.get("out") is not None:
                fail(node, "sigmoid requires FP32 input without out= mutation or dtype conversion")
            emit("sigmoid", [x], name)
        elif op == "embedding_bag":
            get = lambda i, k, default=None: node.args[i] if len(node.args)>i else node.kwargs.get(k, default)
            x = tensor(get(0, "input"), node)
            if module is not None:
                w = parameter(node.target + ".weight", node)
                offsets = get(1, "offsets")
                mode, last = module.mode, module.include_last_offset
                unsupported = (module.max_norm is not None or module.sparse or module.scale_grad_by_freq
                               or module.padding_idx is not None or get(2, "per_sample_weights") is not None)
            else:
                w = tensor(get(1, "weight"), node)
                offsets = get(2, "offsets")
                mode, last = get(6, "mode", "mean"), get(9, "include_last_offset", False)
                unsupported = (get(3, "max_norm") is not None or get(7, "sparse", False)
                               or get(5, "scale_grad_by_freq", False) or get(10, "padding_idx") is not None
                               or get(8, "per_sample_weights") is not None)
            if unsupported or mode not in ("sum", "mean") or type(last) is not bool or offsets is None:
                fail(node, "EmbeddingBag requires 1D int64 indices/offsets, sum/mean, dense gradients, no padding, max_norm, frequency scaling or per-sample weights")
            offsets = tensor(offsets, node)
            attrs = {"mode": mode, "include_last_offset": last}
            from .kernels_ragged import emit_ragged_kernel, ragged_domains
            try:
                emit_ragged_kernel("embedding_bag", [plan["buffers"][v] for v in (x, offsets, w)], plan["buffers"][name], attrs)
            except ValueError as error:
                fail(node, str(error))
            if x not in {v["name"] for v in plan["inputs"]} or offsets not in {v["name"] for v in plan["inputs"]}:
                fail(node, "EmbeddingBag indices and offsets must be external validated inputs")
            emit("embedding_bag", [x, offsets, w], name, attrs)
            domain = {"name": x, "lower": 0, "upper": plan["buffers"][w]["shape"][0]}
            if domain not in plan.setdefault("index_domains", []): plan["index_domains"].append(domain)
            plan["ragged_domains"] = ragged_domains(plan, plan["buffers"])
        elif op == "embedding":
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if module is not None:
                w = parameter(node.target + ".weight", node)
                padding, max_norm, sparse, frequency = module.padding_idx, module.max_norm, module.sparse, module.scale_grad_by_freq
            else:
                get = lambda i, k, default=None: node.args[i] if len(node.args)>i else node.kwargs.get(k, default)
                w = tensor(get(1, "weight"), node)
                padding, max_norm = get(2,"padding_idx"), get(3,"max_norm")
                frequency, sparse = get(5,"scale_grad_by_freq",False), get(6,"sparse",False)
            if max_norm is not None or sparse or frequency or padding is not None:
                fail(node, "embedding requires dense gradients, no padding_idx, max_norm or frequency scaling")
            emit("embedding", [x,w], name)
            domain = {"name": x, "lower": 0, "upper": plan["buffers"][w]["shape"][0]}
            if domain not in plan.setdefault("index_domains", []): plan["index_domains"].append(domain)
        elif op == "sdpa":
            get = lambda i, k, default=None: node.args[i] if len(node.args)>i else node.kwargs.get(k,default)
            q,k,v = [tensor(get(i,key),node) for i,key in enumerate(("query","key","value"))]
            mask,dropout,causal = get(3,"attn_mask"),get(4,"dropout_p",0.0),get(5,"is_causal",False)
            if dropout != 0 or type(causal) is not bool or node.kwargs.get("enable_gqa",False):
                fail(node,"SDPA requires dropout_p=0 and no GQA")
            if mask is not None and causal: fail(node,"SDPA mask and is_causal cannot both be set")
            qs,ks,vs = [plan["buffers"][x]["shape"] for x in (q,k,v)]
            if (not 3<=len(qs)<=4 or len(ks)!=len(qs) or len(vs)!=len(qs)
                    or qs[:-2]!=ks[:-2] or ks[:-2]!=vs[:-2] or qs[-1]!=ks[-1] or ks[-2]!=vs[-2]):
                fail(node,"SDPA requires rank3/4 matching batch axes and compatible head dimensions")
            batch = math.prod(qs[:-2]); length,width,head=qs[-2],ks[-2],qs[-1]
            scale=scalar(head**-0.5 if node.kwargs.get("scale") is None else node.kwargs["scale"],node)
            qv=view([q],fresh("query",[batch,length,head]))
            kv=view([k],fresh("key",[batch,width,head]))
            vv=view([v],fresh("value",[batch,width,vs[-1]]))
            kt=emit("permute",[kv],fresh("kt",[batch,head,width]),{"axes":[0,2,1]})
            scores=emit("bmm",[qv,kt],fresh("scores",[batch,length,width]))
            scaled=emit("mul",[scores],fresh("scaled",[batch,length,width]),{"scalar":scale})
            # Keep original batch rank for mask broadcasting; views never reinterpret dtype.
            sdims=[*qs[:-2],length,width]
            scored=view([scaled],fresh("attention_scores",sdims))
            args=[scored] if mask is None else [scored,tensor(mask,node)]
            probs=emit("masked_softmax",args,fresh("probabilities",sdims),{"causal":causal})
            pv=view([probs],fresh("probabilities3",[batch,length,width]))
            ov=emit("bmm",[pv,vv],fresh("attention_output",[batch,length,vs[-1]]))
            view([ov],name)
        elif op == "concat":
            raw_inputs = node.args[0] if node.args else node.kwargs.get("tensors")
            if not isinstance(raw_inputs, (tuple, list)) or len(raw_inputs) < 2:
                fail(node, "native concatenation requires at least two tensor operands")
            inputs = [tensor(x, node) for x in raw_inputs]
            axis = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0))
            if type(axis) is not int or not -len(dims) <= axis < len(dims) or not 2 <= len(dims) <= 4:
                fail(node, "native concatenation requires rank two through four and a constant valid axis")
            if node.kwargs.get("out") is not None:
                fail(node, "concatenation out= mutation is unsupported")
            emit("concat", inputs, name, {"axis": axis % len(dims)})
        elif op == "layernorm":
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if module is not None:
                normalized_shape, epsilon = tuple(module.normalized_shape), module.eps
                weight = parameter(node.target + ".weight", node) if module.weight is not None else None
                bias = parameter(node.target + ".bias", node) if module.bias is not None else None
            else:
                get_arg = lambda index, key, default=None: node.args[index] if len(node.args) > index else node.kwargs.get(key, default)
                normalized_shape = resolve(get_arg(1, "normalized_shape"))
                normalized_shape = (normalized_shape,) if type(normalized_shape) is int else tuple(normalized_shape)
                epsilon = scalar(get_arg(4, "eps", 1e-5), node)
                raw_weight, raw_bias = get_arg(2, "weight"), get_arg(3, "bias")
                weight = tensor(raw_weight, node) if raw_weight is not None else None
                bias = tensor(raw_bias, node) if raw_bias is not None else None
            if normalized_shape != (dims[-1],) or not 0 < epsilon < float("inf"):
                fail(node, "native LayerNorm normalizes the last dimension with a positive finite epsilon")
            if bias is not None and weight is None:
                fail(node, "native LayerNorm bias requires an affine weight")
            for value in (weight, bias):
                if value is not None and plan["buffers"][value]["shape"] != [dims[-1]]:
                    fail(node, "LayerNorm affine parameters must match the last dimension")
            normalized = fresh("normalized", dims) if weight is not None else name
            emit("layernorm", [x], normalized, {"epsilon": float(epsilon)})
            if weight is not None:
                emit("channel_affine", [normalized, weight] + ([] if bias is None else [bias]), name)
        elif op in ("matmul", "bmm"):
            if node.kwargs.get("out") is not None:
                fail(node, "matmul out= mutation is unsupported")
            lhs = node.args[0] if node.args else node.kwargs.get("input")
            rhs = node.args[1] if len(node.args) > 1 else node.kwargs.get("other", node.kwargs.get("mat2"))
            a, b = tensor(lhs, node), tensor(rhs, node)
            ashape, bshape = plan["buffers"][a]["shape"], plan["buffers"][b]["shape"]
            if len(ashape) < 2 or len(bshape) < 2 or ashape[-1] != bshape[-2]:
                fail(node, "native matmul requires matrix operands and matching matrix inner dimensions")
            if ashape[:-2] != bshape[:-2] and max(len(ashape), len(bshape)) > 4:
                fail(node, "batch-broadcast matmul requires rank two through four")
            if op == "bmm" and (len(ashape) != 3 or len(bshape) != 3 or ashape[0] != bshape[0]):
                fail(node, "native bmm requires rank-three operands with identical batch shapes without broadcasting")
            if len(ashape) == len(bshape) == 2:
                bt = emit("transpose2d", [b], fresh("matmul_weight", bshape[::-1]))
                emit("linear", [a, bt], name, {"m": ashape[0], "n": bshape[1], "k": ashape[1]})
            else:
                from .kernels_semantics import broadcast_shape
                if ashape[:-2] == bshape[:-2]:
                    # Preserve the existing equal-batch flattening route even
                    # when its input rank exceeds the new broadcast-copy bound.
                    batches = ashape[:-2]
                else:
                    try:
                        batches = list(broadcast_shape(ashape[:-2], bshape[:-2]))
                    except ValueError as exc:
                        fail(node, str(exc))
                batch = math.prod(batches)
                av, bv, target = a, b, name
                # Materialize only operands whose batch axes expand. The copy
                # preserves FP32 bits; no arithmetic or dtype conversion occurs.
                if ashape != [*batches, *ashape[-2:]]:
                    av = emit("broadcast_to", [a], fresh("bmm_left_expanded", [*batches, *ashape[-2:]]))
                if bshape != [*batches, *bshape[-2:]]:
                    bv = emit("broadcast_to", [b], fresh("bmm_right_expanded", [*batches, *bshape[-2:]]))
                if len(batches) != 1:
                    av = view([av], fresh("bmm_left", [batch, *ashape[-2:]]))
                    bv = view([bv], fresh("bmm_right", [batch, *bshape[-2:]]))
                    target = fresh("bmm_output", [batch, ashape[-2], bshape[-1]])
                emit("bmm", [av, bv], target)
                if target != name:
                    view([target], name)
        elif op in ("softmax", "gelu"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if op == "softmax":
                dim = (module.dim if module is not None else
                       resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")))
                dtype = node.args[2] if len(node.args) > 2 else node.kwargs.get("dtype")
                if type(dim) is not int or dim not in (-1, len(dims)-1) or dtype is not None:
                    fail(node, "native softmax requires the last dimension and unchanged FP32 dtype")
                if not dims:
                    fail(node, "native softmax needs at least one dimension")
            else:
                approximate = (module.approximate if module is not None else
                               node.args[1] if len(node.args) > 1 else node.kwargs.get("approximate", "none"))
                if approximate not in ("tanh", "none"):
                    fail(node, "GELU approximate must be 'none' or 'tanh'")
                if approximate == "none":
                    op = "gelu_erf"
            emit(op, [x], name)
        elif op in ("add", "mul"):
            if node.kwargs.get("out") is not None:
                fail(node, "out= mutation is unsupported")
            if op == "add" and node.kwargs.get("alpha", 1) != 1:
                fail(node, "add alpha other than one is unsupported")
            lhs = node.args[0] if node.args else node.kwargs.get("input")
            rhs = node.args[1] if len(node.args) > 1 else node.kwargs.get("other")
            a, b = resolve(lhs), resolve(rhs)
            tensors = [x for x in (a, b) if isinstance(x, str) and x in plan["buffers"]]
            if len(tensors) == 2:
                broadcast = any(plan["buffers"][x]["shape"] != dims for x in tensors)
                emit("broadcast_"+op if broadcast else op, tensors, name)
            elif len(tensors) == 1:
                if plan["buffers"][tensors[0]]["shape"] != dims:
                    fail(node, "scalar arithmetic must preserve the tensor shape")
                emit(op, tensors, name, {"scalar": scalar(b if a == tensors[0] else a, node)})
            else:
                fail(node, "arithmetic requires at least one tensor")
        elif op == "relu":
            positional_inplace = (node.op == "call_function" and node.target is functional.relu
                                  and len(node.args) > 1 and node.args[1])
            if (node.kwargs.get("inplace", False) or positional_inplace
                    or isinstance(module, torch.nn.ReLU) and module.inplace):
                fail(node, "in-place ReLU is unsupported")
            emit("relu", [tensor(node.args[0] if node.args else node.kwargs.get("input"), node)], name)
        elif op in ("reshape", "view", "flatten", "contiguous", "clone"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if math.prod(plan["buffers"][x]["shape"]) != math.prod(dims):
                fail(node, "reshape must preserve element count")
            if node.kwargs.get("memory_format") not in (None, torch.contiguous_format):
                fail(node, "only contiguous memory format is supported")
            emit("copy", [x], name)
            if op in ("reshape", "view", "flatten") and not isinstance(module, torch.nn.Identity):
                plan["steps"][-1]["view"] = True
        elif op in ("transpose", "t", "permute"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            before = plan["buffers"][x]["shape"]
            rank = len(before)
            if not 2 <= rank <= 4:
                fail(node, "native transpose requires tensor rank two through four")
            if op == "t":
                if rank != 2:
                    fail(node, "t() requires rank two")
                axes = (1, 0)
            elif op == "permute":
                raw = resolve(node.args[1:])
                axes = tuple(raw[0]) if len(raw) == 1 and isinstance(raw[0], (tuple, list)) else tuple(raw)
                if any(type(x) is not int or not -rank <= x < rank for x in axes):
                    fail(node, "invalid permutation axis")
                axes = tuple(x % rank for x in axes)
                if sorted(axes) != list(range(rank)):
                    fail(node, "invalid tensor permutation")
            else:
                a = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim0"))
                b = resolve(node.args[2] if len(node.args) > 2 else node.kwargs.get("dim1"))
                if type(a) is not int or type(b) is not int or not -rank <= a < rank or not -rank <= b < rank:
                    fail(node, "transpose dimensions must identify existing axes")
                axes = list(range(rank))
                axes[a % rank], axes[b % rank] = axes[b % rank], axes[a % rank]
                axes = tuple(axes)
            if axes == tuple(range(rank)):
                emit("copy", [x], name)
            elif rank == 2:
                emit("transpose2d", [x], name)
            else:
                emit("permute", [x], name, {"axes": list(axes)})
        elif op in UNARY_LOWERINGS:
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            x = tensor(get(0, "input"), node)
            if plan["buffers"][x]["dtype"] != "f32" or node.kwargs.get("out") is not None:
                fail(node, f"{op} requires FP32 input without out= mutation")
            if node.kwargs.get("inplace") or getattr(module, "inplace", False) and op != "dropout":
                fail(node, f"in-place {op} is unsupported")
            def constant(value, label):
                value = resolve(value)
                if isinstance(value, str) and value in plan["buffers"]:
                    fail(node, f"{op} {label} must be a Python scalar, not a tensor")
                return None if value is None else scalar(value, node)
            if op in ("tanh", "exp", "log", "abs"):
                emit(op, [x], name)
            elif op == "pow":
                exponent = constant(get(1, "exponent"), "exponent")
                if exponent == 1:
                    emit("copy", [x], name)
                elif exponent == 2:
                    emit("mul", [x, x], name)
                else:
                    emit("pow", [x], name, {"exponent": exponent})
            elif op in ("clamp", "clamp_min", "clamp_max", "hardtanh", "relu6"):
                if op == "clamp":
                    bounds = constant(get(1, "min"), "min"), constant(get(2, "max"), "max")
                elif op == "clamp_min":
                    bounds = constant(get(1, "min"), "min"), None
                elif op == "clamp_max":
                    bounds = None, constant(get(1, "max"), "max")
                elif op == "relu6":
                    bounds = 0.0, 6.0
                elif module is not None:
                    bounds = float(module.min_val), float(module.max_val)
                else:
                    bounds = constant(get(1, "min_val", -1.0), "min"), constant(get(2, "max_val", 1.0), "max")
                if bounds == (None, None):
                    fail(node, "clamp requires min or max")
                emit("clamp", [x], name, {k: v for k, v in zip(("min", "max"), bounds) if v is not None})
            elif op == "leaky_relu":
                slope = module.negative_slope if module is not None else constant(get(1, "negative_slope", 0.01), "slope")
                emit("leaky_relu", [x], name, {"slope": float(slope)})
            elif op == "softplus":
                beta, threshold = ((module.beta, module.threshold) if module is not None else
                                   (constant(get(1, "beta", 1.0), "beta"), constant(get(2, "threshold", 20.0), "threshold")))
                emit("softplus", [x], name, {"beta": float(beta), "threshold": float(threshold)})
            elif op in ("hardsigmoid", "hardswish"):
                # relu6(x + 3) / 6, and x * hardsigmoid(x); gradients follow by composition.
                shifted = emit("add", [x], fresh("hard_shift", dims), {"scalar": 3.0})
                clamped = emit("clamp", [shifted], fresh("hard_clamp", dims), {"min": 0.0, "max": 6.0})
                if op == "hardsigmoid":
                    emit("mul", [clamped], name, {"scalar": 1 / 6})
                else:
                    gate = emit("mul", [clamped], fresh("hard_gate", dims), {"scalar": 1 / 6})
                    emit("mul", [x, gate], name)
            elif op == "dropout":
                p = module.p if module is not None else resolve(get(1, "p", 0.5))
                training = module.training if module is not None else resolve(get(2, "training", True))
                if type(training) is not bool or not isinstance(p, (int, float)):
                    fail(node, "dropout p and training must be static")
                if training and p > 0:
                    fail(node, "dropout with p>0 in training mode needs a device RNG that matches PyTorch; "
                               "call model.eval() for inference or set p=0")
                emit("copy", [x], name)
            elif op == "expand":
                if math.prod(plan["buffers"][x]["shape"]) == math.prod(dims):
                    emit("copy", [x], name)
                    plan["steps"][-1]["view"] = True
                else:
                    emit("broadcast_to", [x], name)
            elif op in ("max_pool2d", "avg_pool2d"):
                names = ("kernel_size", "stride", "padding", "dilation" if op == "max_pool2d" else "ceil_mode")
                if module is not None:
                    kernel_size, stride, padding = module.kernel_size, module.stride, module.padding
                    ceil_mode = module.ceil_mode
                    dilation = getattr(module, "dilation", 1)
                    extra = (getattr(module, "return_indices", False) or
                             op == "avg_pool2d" and module.divisor_override is not None)
                    include = getattr(module, "count_include_pad", True)
                else:
                    kernel_size = resolve(get(1, names[0]))
                    stride, padding = resolve(get(2, "stride")), resolve(get(3, "padding", 0))
                    if op == "max_pool2d":
                        dilation, ceil_mode = resolve(get(4, "dilation", 1)), resolve(get(5, "ceil_mode", False))
                        extra, include = resolve(get(6, "return_indices", False)), True
                    else:
                        dilation, ceil_mode = 1, resolve(get(4, "ceil_mode", False))
                        include = resolve(get(5, "count_include_pad", True))
                        extra = resolve(get(6, "divisor_override")) is not None
                pair = lambda v: [v, v] if type(v) is int else list(v) if isinstance(v, (tuple, list)) else v
                kernel_size = pair(kernel_size)
                stride = kernel_size if stride in (None, [], ()) else pair(stride)
                if (ceil_mode or extra or pair(dilation) != [1, 1] or type(include) is not bool
                        or any(not isinstance(v, list) or len(v) != 2 or any(type(i) is not int for i in v)
                               for v in (kernel_size, stride, pair(padding)))):
                    fail(node, f"{op} supports static kernel/stride/padding without dilation, ceil_mode, "
                               "returned indices or divisor_override")
                attrs = {"kernel": kernel_size, "stride": stride, "padding": pair(padding)}
                if op == "avg_pool2d":
                    attrs["count_include_pad"] = include
                emit(op, [x], name, attrs)
            elif op == "batch_norm":
                # Eval-mode BatchNorm is a per-channel affine of running statistics,
                # lowered by composition (gradients reach x, weight and bias).
                xs = plan["buffers"][x]["shape"]
                if module is not None:
                    training = module.training or not module.track_running_stats
                    stats = (module.running_mean, module.running_var)
                    targets = [node.target + "." + n for n in ("running_mean", "running_var")]
                    affine = [node.target + "." + n if module.affine else None for n in ("weight", "bias")]
                    epsilon = module.eps
                    mean, var = [parameter(t, node) if s is not None else None for t, s in zip(targets, stats)]
                    weight, bias = [parameter(t, node) if t else None for t in affine]
                else:
                    mean, var = [tensor(get(i, k), node) if get(i, k) is not None else None
                                 for i, k in ((1, "running_mean"), (2, "running_var"))]
                    weight, bias = [tensor(get(i, k), node) if get(i, k) is not None else None
                                    for i, k in ((3, "weight"), (4, "bias"))]
                    training, epsilon = resolve(get(5, "training", False)), scalar(get(7, "eps", 1e-5), node)
                if training or mean is None or var is None or len(xs) < 2:
                    fail(node, "BatchNorm is supported in eval mode with running statistics "
                               "(training-mode batch statistics and running-stat updates are not lowered yet)")
                channel = [1, xs[1]] + [1] * (len(xs) - 2)
                as_channel = lambda value, stem: view([value], fresh(stem, channel))
                inverse = emit("rsqrt", [emit("add", [as_channel(var, "bn_var")], fresh("bn_var_eps", channel),
                                              {"scalar": float(epsilon)})], fresh("bn_inverse", channel))
                if weight is not None:
                    inverse = emit("mul", [inverse, as_channel(weight, "bn_weight")], fresh("bn_scale", channel))
                shift = emit("mul", [as_channel(mean, "bn_mean")], fresh("bn_negative_mean", channel), {"scalar": -1.0})
                centered = emit("broadcast_add", [x, shift], fresh("bn_centered", xs))
                if bias is None:
                    emit("broadcast_mul", [centered, inverse], name)
                else:
                    scaled = emit("broadcast_mul", [centered, inverse], fresh("bn_scaled", xs))
                    emit("broadcast_add", [scaled, as_channel(bias, "bn_bias")], name)
            elif op == "adaptive_avg_pool2d":
                size = module.output_size if module is not None else resolve(get(1, "output_size"))
                xs = plan["buffers"][x]["shape"]
                if size not in (1, (1, 1), [1, 1]) or len(xs) not in (3, 4):
                    fail(node, "adaptive_avg_pool2d supports output_size 1 (global average pooling)")
                kept = [*xs[:-2], 1, 1]
                reduced = emit("sum_to", [x], fresh("pooled", kept))
                emit("mul", [reduced], name, {"scalar": 1 / (xs[-1] * xs[-2])})
        else:
            fail(node, "unsupported native model operation")
        values[node] = name
    if input_index != len(example_inputs) or not plan["outputs"]:
        raise ModelGraphError("capture input count differs from examples or produced no tensor output")
    _differentiate(plan, trainable)
    return plan


_MASK_OPS = frozenset({"lt", "le", "gt", "ge", "eq", "ne", "where", "masked_fill", "logical_not", "logical_and",
                       "logical_or", "sin", "cos", "zeros_like", "ones_like", "full_like", "float", "type_as"})
_NO_GRADIENT = frozenset({"lt", "le", "gt", "ge", "eq", "ne", "logical_not", "from_bool"})

UNARY_LOWERINGS = frozenset({"tanh", "exp", "log", "abs", "pow", "clamp", "clamp_min", "clamp_max", "hardtanh",
                             "relu6", "leaky_relu", "softplus", "hardsigmoid", "hardswish", "dropout", "expand",
                             "adaptive_avg_pool2d", "max_pool2d", "avg_pool2d", "batch_norm"})
# Pointwise ops whose derivative kernel takes (upstream, forward input).
_INPUT_DERIVATIVES = frozenset({"abs", "clamp", "leaky_relu", "softplus", "gelu_erf", "pow"})


def _differentiate(plan, trainable):
    """Reverse the lowered native operations, with explicit sum nodes at joins."""
    grads, steps, seeds = {}, [], {}
    serial = 0

    def fresh(stem, shape):
        nonlocal serial
        serial += 1
        name = f"_oa_grad_{stem}_{serial}"
        while name in plan["buffers"]:
            serial += 1
            name = f"_oa_grad_{stem}_{serial}"
        plan["buffers"][name] = {"shape": list(shape), "dtype": "f32"}
        return name

    def emit(op, args, shape, attrs=None):
        name = fresh(op, shape)
        steps.append({"kernel": op, "inputs": list(args), "output": name, "attrs": attrs or {}})
        return name

    def accumulate(name, value):
        if name in grads:
            grads[name] = emit("add", [grads[name], value], plan["buffers"][name]["shape"])
        else:
            grads[name] = value

    for output in plan["outputs"]:
        seed = fresh("seed", plan["buffers"][output]["shape"])
        seeds[output] = seed
        accumulate(output, seed)
    for step in reversed(plan["steps"]):
        op, args, out, attrs = step["kernel"], step["inputs"], step["output"], step["attrs"]
        if out not in grads:
            continue
        dy = grads[out]
        shapes = [plan["buffers"][x]["shape"] for x in args]
        if op == "linear":
            x, w = args[:2]
            accumulate(x, emit("linear_dx", [dy, w], shapes[0], attrs))
            accumulate(w, emit("linear_dw", [dy, x], shapes[1], attrs))
            if len(args) == 3:
                accumulate(args[2], emit("bias_grad", [dy], shapes[2], attrs))
        elif op == "bmm":
            accumulate(args[0], emit("bmm_dx", [dy, args[1]], shapes[0]))
            accumulate(args[1], emit("bmm_dw", [dy, args[0]], shapes[1]))
        elif op == "conv2d":
            accumulate(args[0], emit("conv2d_dx", [dy, args[1]], shapes[0], attrs))
            from .kernels_conv import weight_gradient_splits
            splits = weight_gradient_splits(plan["buffers"][dy]["shape"], shapes[1])
            if splits > 1:
                partials = emit("conv2d_dw", [dy, args[0]], [splits, *shapes[1]], {**attrs, "splits": splits})
                accumulate(args[1], emit("sum_to", [partials], shapes[1]))
            else:
                accumulate(args[1], emit("conv2d_dw", [dy, args[0]], shapes[1], attrs))
            if len(args) == 3:
                reduced = emit("sum_to", [dy], [1, shapes[1][0], 1, 1])
                bias_gradient = emit("copy", [reduced], shapes[2])
                steps[-1]["view"] = True
                accumulate(args[2], bias_gradient)
        elif op == "relu":
            accumulate(args[0], emit("relu_backward", [dy, args[0]], shapes[0]))
        elif op == "basic_slice":
            accumulate(args[0],emit("basic_slice_backward",[dy],shapes[0],attrs))
        elif op == "divide":
            accumulate(args[0],emit("divide",[dy,args[1]],shapes[0]))
            scaled = emit("mul",[dy,out],shapes[0])
            divided = emit("divide",[scaled,args[1]],shapes[1])
            accumulate(args[1],emit("mul",[divided],shapes[1],{"scalar":-1.0}))
        elif op in ("sqrt", "rsqrt"):
            if op == "sqrt":
                divided = emit("divide",[dy,out],shapes[0])
                accumulate(args[0],emit("mul",[divided],shapes[0],{"scalar":0.5}))
            else:
                squared = emit("mul",[out,out],shapes[0])
                cubed = emit("mul",[squared,out],shapes[0])
                scaled = emit("mul",[cubed,dy],shapes[0])
                accumulate(args[0],emit("mul",[scaled],shapes[0],{"scalar":-0.5}))
        elif op == "fill":
            pass
        elif op == "copy":
            derivative = emit("copy", [dy], shapes[0])
            if step.get("view"):
                steps[-1]["view"] = True
            accumulate(args[0], derivative)
        elif op == "transpose2d":
            accumulate(args[0], emit("transpose2d", [dy], shapes[0]))
        elif op == "permute":
            axes = attrs["axes"]
            accumulate(args[0], emit("permute", [dy], shapes[0], {"axes": [axes.index(i) for i in range(len(axes))]}))
        elif op == "embedding_bag":
            accumulate(args[2], emit("embedding_bag_grad", [args[0],args[1],dy], shapes[2], attrs))
        elif op == "embedding":
            accumulate(args[1], emit("embedding_grad", [args[0],dy], shapes[1]))
        elif op == "broadcast_to":
            accumulate(args[0], emit("sum_to", [dy], shapes[0]))
        elif op == "sum_to":
            accumulate(args[0], emit("broadcast_to", [dy], shapes[0]))
        elif op in ("broadcast_add", "broadcast_mul"):
            full = plan["buffers"][out]["shape"]
            for index,arg in enumerate(args):
                g = dy if op == "broadcast_add" else emit("broadcast_mul", [dy,args[1-index]], full)
                accumulate(arg, emit("sum_to", [g], shapes[index]) if shapes[index] != full else g)
        elif op in ("softmax", "masked_softmax"):
            accumulate(args[0], emit("softmax_backward", [dy, out], shapes[0]))
        elif op == "gelu":
            accumulate(args[0], emit("gelu_backward", [dy, args[0]], shapes[0]))
        elif op in _INPUT_DERIVATIVES:
            accumulate(args[0], emit(op + "_backward", [dy, args[0]], shapes[0], attrs))
        elif op == "tanh":
            accumulate(args[0], emit("tanh_backward", [dy, out], shapes[0]))
        elif op == "exp":
            accumulate(args[0], emit("mul", [dy, out], shapes[0]))
        elif op == "log":
            accumulate(args[0], emit("divide", [dy, args[0]], shapes[0]))
        elif op == "max_pool2d":
            accumulate(args[0], emit("max_pool2d_backward", [dy, args[0]], shapes[0], attrs))
        elif op == "avg_pool2d":
            accumulate(args[0], emit("avg_pool2d_backward", [dy], shapes[0], attrs))
        elif op == "sigmoid":
            accumulate(args[0], emit("sigmoid_backward", [dy, out], shapes[0]))
        elif op == "layernorm":
            accumulate(args[0], emit("layernorm_backward", [dy, args[0]], shapes[0], attrs))
        elif op == "channel_affine":
            accumulate(args[0], emit("channel_mul", [dy, args[1]], shapes[0]))
            accumulate(args[1], emit("channel_grad", [dy, args[0]], shapes[1]))
            if len(args) == 3:
                accumulate(args[2], emit("channel_sum", [dy], shapes[2]))
        elif op == "concat":
            start, axis = 0, attrs["axis"]
            for arg, dims in zip(args, shapes):
                accumulate(arg, emit("slice_axis", [dy], dims, {"axis": axis, "start": start}))
                start += dims[axis]
        elif op == "custom":
            _custom_derivative(plan, step, dy, steps, emit, fresh, accumulate)
        elif op in _NO_GRADIENT:
            pass
        elif op == "select":
            condition, chosen, other = args
            accumulate(chosen, emit("select_true_grad", [dy, condition], shapes[1]))
            accumulate(other, emit("select_false_grad", [dy, condition], shapes[2]))
        elif op == "sin":
            accumulate(args[0], emit("mul", [dy, emit("cos", [args[0]], shapes[0])], shapes[0]))
        elif op == "cos":
            negative = emit("mul", [emit("sin", [args[0]], shapes[0])], shapes[0], {"scalar": -1.0})
            accumulate(args[0], emit("mul", [dy, negative], shapes[0]))
        elif op == "add":
            for name in args:
                accumulate(name, dy)
        elif op == "mul":
            for index, name in enumerate(args):
                inputs = [dy, args[1 - index]] if len(args) == 2 else [dy]
                accumulate(name, emit("mul", inputs, shapes[index], attrs))
        else:
            raise ModelGraphError(f"native derivative is unavailable for {op!r}")
    input_grads = {}
    parameter_grads = {}
    for spec in [*plan["inputs"], *plan["parameters"]]:
        name = spec["name"]
        if name in grads:
            if spec in plan["inputs"]:
                input_grads[name] = grads[name]
            elif name in trainable:
                parameter_grads[name] = grads[name]
    plan["backward"] = {"steps": steps, "seed_grads": seeds,
                        "grad_inputs": input_grads, "grad_parameters": parameter_grads}


def _custom_derivative(plan, step, dy, steps, emit, fresh, accumulate):
    """Backward of a custom kernel step: a backward kernel, or the recomputed and
    differentiated reference sub-plan."""
    attrs, args = step["attrs"], step["inputs"]
    mode = attrs.get("backward")
    if mode is None or "unavailable" in mode:
        reason = (mode or {}).get("unavailable") or f"custom_op {attrs['name']} has backward=None (inference only)"
        plan.setdefault("backward_unavailable", [])
        if reason not in plan["backward_unavailable"]:
            plan["backward_unavailable"].append(reason)
        return
    if "derive" in mode:
        region = plan["custom_regions"][mode["derive"]]
        mapping = dict(zip(region["inputs"], args))
        mapping.update({seed: dy for seed in region["seeds"].values()})
        name = lambda value: mapping.get(value, value)  # noqa: E731
        # Recompute only the forward values the region's backward reads.
        needed = {x for sub in region["backward"] for x in sub["inputs"]}
        recompute = []
        for sub in reversed(region["steps"]):
            if sub["output"] in needed:
                recompute.append(sub)
                needed.update(sub["inputs"])
        for sub in [*reversed(recompute), *region["backward"]]:
            steps.append({**sub, "inputs": [name(x) for x in sub["inputs"]], "output": name(sub["output"])})
        for original, gradient in region["grad_inputs"].items():
            accumulate(mapping[original], name(gradient))
        return
    kernel = mode["kernel"]
    out = step["output"]
    inputs = [dy, *args, *([out] if mode["uses_outputs"] else [])]
    shapes = [plan["buffers"][args[i]]["shape"] for i in mode["grad_for"]]
    if len(shapes) == 1:
        gradient = fresh("custom", shapes[0])
        steps.append({"kernel": "custom", "inputs": inputs, "output": gradient,
                      "attrs": {**kernel, "backward": None, "role": "backward"}})
        accumulate(args[mode["grad_for"][0]], gradient)
        return
    counts = [math.prod(shape) for shape in shapes]
    offsets, total = [], 0
    for count in counts:
        offsets.append(total)
        total += -(-count // 4) * 4
    packed = fresh("custom_packed", [total])
    words = [{**w, "out": offsets[w["out"]] * 4} if "out" in w else w for w in kernel["args"]]
    steps.append({"kernel": "custom", "inputs": inputs, "output": packed,
                  "attrs": {**kernel, "args": words, "backward": None, "role": "backward"}})
    from .kernels_coverage import normalize_index
    for index, shape, offset, count in zip(mode["grad_for"], shapes, offsets, counts):
        selected, key = normalize_index([total], (slice(offset, offset + count),))
        flat = emit("basic_slice", [packed], selected, {"index": key})
        if len(shape) != 1:
            flat = emit("copy", [flat], shape)
            steps[-1]["view"] = True
        accumulate(args[index], flat)


def append_training(plan, *, learning_rate=0.001, loss="mse"):
    """Add a complete native mean-square loss, backward and plain SGD program."""
    if loss != "mse" or type(learning_rate) not in (int, float) or not 0 < learning_rate < float("inf"):
        raise ModelGraphError("training supports MSE and a finite positive SGD learning rate")
    if len(plan.get("outputs", [])) != 1 or "training" in plan:
        raise ModelGraphError("native MSE training requires one tensor output and an unmodified graph")
    from .optimization import validate_storage, storage_layout
    reuse_storage = validate_storage(plan) is not None
    result = copy.deepcopy(plan)
    output = result["outputs"][0]
    target, loss_out, loss_seed = "_oa_target", "_oa_loss", "_oa_loss_seed"
    if any(x in result["buffers"] for x in (target, loss_out, loss_seed)):
        raise ModelGraphError("reserved native training buffer name collides with the model")
    result["buffers"][target] = copy.deepcopy(result["buffers"][output])
    result["inputs"].append({"name": target, **result["buffers"][target]})
    result["buffers"][loss_out] = {"shape": [1], "dtype": "f32"}
    result["buffers"][loss_seed] = {"shape": [1], "dtype": "f32"}
    result["steps"].append({"kernel": "mse", "inputs": [output, target], "output": loss_out, "attrs": {}})
    old_seed = result["backward"]["seed_grads"][output]
    result["backward"]["steps"].insert(0, {"kernel": "mse_grad", "inputs": [output, target, loss_seed],
                                           "output": old_seed, "attrs": {}})
    result["backward"]["seed_grads"] = {loss_out: loss_seed}
    result["outputs"].append(loss_out)
    updates = [{"kernel": "sgd", "inputs": [name, grad], "output": name, "attrs": {"lr": float(learning_rate)}}
               for name, grad in result["backward"]["grad_parameters"].items()]
    if not updates:
        raise ModelGraphError("native training requires at least one trainable parameter")
    result["training"] = {"loss": loss, "target": target, "model_output": output, "loss_output": loss_out,
                          "learning_rate": float(learning_rate), "steps": updates}
    if reuse_storage:
        result['storage'] = storage_layout(result)
    return result
