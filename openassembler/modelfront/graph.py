"""A bounded CPU Torch FX capture bridge to OA-owned model kernels.

Tracing and shape propagation happen on CPU. The resulting JSON is an explicit
forward/backward program, not an Inductor backend or a generic Python compiler.
Unsupported operations fail with their FX node instead of falling back.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
from functools import partial
import inspect
import math
import operator
from pathlib import Path

from .fx_scratch import (
    capture_scratch, collect_scratch_writes, index_sum, index_sum_like, scratch_zeros, slice_replace, stack_slice_writes,
)
from .fx_modules import decoder_forward, decoder_layer_forward, encoder_forward, encoder_layer_forward, gru_cell_forward
from .model_rng import NORMAL_OP, capture_normal, shape_propagation_normal
from .spectral import ComplexValue, transform
from .precision import BF16_MATH, MATRIX_OPERANDS, MODEL_MATH_MODES, TF32X3_MATH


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
    dtype_map = {"f32": torch.float32, "i64": torch.int64, "bool": torch.bool}
    weights = {}
    for spec in plan["parameters"]:
        expected_dtype = dtype_map.get(spec.get("dtype", "f32"))
        if expected_dtype is None:
            raise ModelGraphError(f"unsupported parameter dtype {spec.get('dtype')!r}")
        if spec["target"].startswith(CONSTANT_PREFIX):
            import base64
            data = base64.b64decode(plan["constants"][spec["target"]])
            weights[spec["name"]] = torch.frombuffer(bytearray(data), dtype=expected_dtype).reshape(spec["shape"]).clone()
            continue
        try:
            value = _attribute(model, spec["target"])
        except AttributeError as exc:
            raise ModelGraphError(f"missing captured model state {spec['target']!r}") from exc
        if "complex_shape" in spec:
            if (not isinstance(value, torch.Tensor) or value.dtype != torch.complex64
                    or list(value.shape) != spec["complex_shape"] or value.device.type != "cpu"):
                raise ModelGraphError(f"captured complex state {spec['target']!r} changed shape, dtype or CPU ownership")
            value = torch.view_as_real(value.detach().resolve_conj().resolve_neg()).reshape(spec["shape"])
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.dtype != expected_dtype or list(value.shape) != spec["shape"]):
            raise ModelGraphError(f"model state {spec['target']!r} changed shape, dtype or CPU ownership")
        weights[spec["name"]] = value.detach().contiguous().clone()
    return weights


def flatten_outputs(plan, actual):
    """Validate a real model result against the captured container structure.

    Unlike a zip over results, this rejects missing/extra outputs and preserves
    canonical names when the same tensor is returned in multiple positions.
    """
    torch = _torch()
    dtype_map = {"f32": torch.float32, "i64": torch.int64, "bool": torch.bool}
    result = {}
    logical_outputs = {}

    def visit(structure, value, location):
        if "tensor" in structure:
            name = structure["tensor"]
            spec = plan["buffers"][name]
            if "complex_shape" in structure:
                dims = structure["complex_shape"]
                if not isinstance(value, torch.Tensor) or value.dtype != torch.complex64 or list(value.shape) != dims:
                    raise ModelGraphError(f"{location}: model output differs from captured complex64 shape {dims}")
                if name in logical_outputs and logical_outputs[name] is not value:
                    raise ModelGraphError(f"{location}: captured repeated tensor output no longer aliases the same value")
                logical_outputs[name] = value
                result[name] = torch.view_as_real(value.resolve_conj().resolve_neg()).reshape(spec["shape"])
                return
            expected_dtype = dtype_map.get(spec.get("dtype", "f32"), torch.float32)
            if (not isinstance(value, torch.Tensor) or list(value.shape) != spec["shape"]
                    or value.dtype != expected_dtype):
                raise ModelGraphError(f"{location}: model output differs from captured tensor shape {spec['shape']}")
            if name in result and result[name] is not value:
                raise ModelGraphError(f"{location}: captured repeated tensor output no longer aliases the same value")
            result[name] = value
        elif structure == {"const": None}:
            if value is not None:
                raise ModelGraphError(f"{location}: model output differs from captured None")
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


def _build_concrete_args(method, num_inputs):
    sig = inspect.signature(method)
    params = [p for p in sig.parameters.values()
              if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)]
    if len(params) <= num_inputs:
        return None
    concrete = {}
    for p in params[num_inputs:]:
        if p.default is not inspect.Parameter.empty:
            concrete[p.name] = p.default
    return concrete or None


def _make_oa_tracer(torch, example_inputs, root_module, *, cpu_device_branches=False, shape_profile=None):
    from openassembler.ops import CustomOp

    module_forwards = {torch.nn.TransformerEncoder: encoder_forward,
                       torch.nn.TransformerEncoderLayer: encoder_layer_forward,
                       torch.nn.TransformerDecoder: decoder_forward,
                       torch.nn.TransformerDecoderLayer: decoder_layer_forward,
                       torch.nn.GRUCell: gru_cell_forward}

    class _OAMetaProxy(torch.fx.Proxy):
        def __init__(self, node, tracer, meta=None):
            super().__init__(node, tracer)
            self._oa_meta = meta
            self._oa_tuple_meta = None

        def size(self, dim=None):
            if self._oa_meta is not None:
                return self._oa_meta.size(dim) if dim is not None else self._oa_meta.size()
            attr = super().__getattr__("size")
            return attr(dim) if dim is not None else attr()

        def dim(self):
            if self._oa_meta is not None:
                return self._oa_meta.dim()
            return super().__getattr__("dim")()

        def item(self):
            value = self.tracer.inference_state_scalar(self.node)
            if value is None:
                return self.tracer.create_proxy("call_method", "item", (self,), {})
            return value

        @property
        def T(self):
            # Route the matrix property through the checked rank-two t() path.
            return self.t()

        @property
        def shape(self):
            if self._oa_meta is not None:
                return self._oa_meta.shape
            return super().__getattr__("shape")

        @property
        def ndim(self):
            if self._oa_meta is not None:
                return self._oa_meta.ndim
            return super().__getattr__("ndim")

        @property
        def dtype(self):
            if self._oa_meta is not None:
                return self._oa_meta.dtype
            return super().__getattr__("dtype")

        @property
        def real(self):
            return self.tracer.create_proxy("call_function", getattr, (self, "real"), {})

        @property
        def imag(self):
            return self.tracer.create_proxy("call_function", getattr, (self, "imag"), {})

        @property
        def device(self):
            return torch.device("cpu")

        @property
        def is_cuda(self):
            if cpu_device_branches:
                return False
            return super().__getattr__("is_cuda")

        def __setitem__(self, key, value):
            self.tracer.create_proxy("call_function", operator.setitem, (self, key, value), {})

    class OAFxTracer(torch.fx.Tracer):
        def __init__(self):
            super().__init__()
            self.record_stack_traces = True
            self.proxy_buffer_attributes = True
            self.scratch_results = {}
            self.needs_shape_profile = False
            self._example_inputs = example_inputs
            self._state = None if root_module.training else {
                **dict(root_module.named_parameters(remove_duplicate=False)),
                **dict(root_module.named_buffers(remove_duplicate=False)),
            }
            self._scalar_reads = {}
            self._placeholder_idx = 0
            self._meta_root = copy.deepcopy(root_module).to("meta")
            for module in self._meta_root.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.momentum is None:
                    # Cumulative normalization reads the counter as a host int.
                    # Its momentum does not affect the output shape or dtype.
                    module.momentum = 0.1

        def inference_state_scalar(self, node):
            """Evaluate a small pure expression of immutable inference state."""
            if self._state is None:
                return None
            if node in self._scalar_reads:
                return self._scalar_reads[node]

            def value_of(arg, depth):
                if depth < 0:
                    raise ValueError("inference scalar expression is too deep")
                if type(arg) in (int, float, bool) or arg is None:
                    return arg
                if not isinstance(arg, torch.fx.Node):
                    raise ValueError("inference scalar expression is not statically known")
                if arg.op == "get_attr":
                    tensor = self._state.get(arg.target)
                    if tensor is None or tensor.numel() != 1:
                        raise ValueError("inference scalar must depend on scalar model state")
                    return tensor.detach()
                if arg.op == "call_function" and arg.target in (torch.exp, torch.clamp):
                    operation = arg.target
                elif arg.op == "call_method" and arg.target in ("clamp", "exp", "detach"):
                    operation = getattr(torch.Tensor, arg.target)
                else:
                    raise ValueError("inference scalar expression depends on runtime values or unsupported operations")
                args = tuple(value_of(a, depth - 1) for a in arg.args)
                kwargs = {k: value_of(v, depth - 1) for k, v in arg.kwargs.items()}
                return operation(*args, **kwargs)

            try:
                with torch.no_grad():
                    tensor = value_of(node, 6)
                    value = tensor.item()
                if type(value) not in (bool, int, float) or not math.isfinite(value):
                    return None
            except (AttributeError, TypeError, ValueError, RuntimeError):
                return None
            self._scalar_reads[node] = value
            return value

        def create_args_for_root(self, root_fn, is_module, concrete_args=None):
            from .record_inputs import RecordForward, SequenceForward
            if is_module and self.traced_func_name == "forward":
                root_fn = module_forwards.get(type(self.root), root_fn)
            if is_module and isinstance(self.root, RecordForward):
                fields = self.root.input_fields
                arguments = self.root.input_arguments
                if concrete_args or len(fields) + len(arguments) != len(self._example_inputs):
                    raise ModelGraphError("record input count does not match the example batch")
                names = [*("batch_" + name for name in fields), *("arg_" + name for name in arguments)]
                inputs = [self.create_proxy("placeholder", name, (), {}) for name in names]
                return root_fn, [self.root, *inputs]
            if is_module and isinstance(self.root, SequenceForward):
                names = self.root.input_names
                if concrete_args or len(names) != len(self._example_inputs):
                    raise ModelGraphError("tensor input list count does not match the example batch")
                inputs = [self.create_proxy("placeholder", name, (), {}) for name in names]
                return root_fn, [self.root, *inputs]
            return super().create_args_for_root(root_fn, is_module, concrete_args)

        def _proxy_placeholder(self, name, concrete_args, signature, fn_for_analysis):
            # Optional arguments fixed by the compiler never enter the native ABI.
            # Only real batch inputs receive FX placeholders and shape metadata.
            if concrete_args and name in concrete_args:
                return concrete_args[name]
            return super()._proxy_placeholder(name, concrete_args, signature, fn_for_analysis)

        def create_arg(self, value):
            if id(value) in self.scratch_results:
                return self.scratch_results[id(value)][1].node
            return super().create_arg(value)

        def is_leaf_module(self, m, module_qualified_name):
            if type(m) in module_forwards:
                return False
            if isinstance(m, torch.nn.MultiheadAttention):
                return True
            return super().is_leaf_module(m, module_qualified_name)

        def call_module(self, m, forward, args, kwargs):
            if replacement := module_forwards.get(type(m)):
                forward = partial(replacement, m)
            return super().call_module(m, forward, args, kwargs)

        def _unwrap_meta(self, obj, *, cpu_fallback=False):
            if isinstance(obj, _OAMetaProxy):
                m = obj._oa_meta if obj._oa_meta is not None else getattr(obj, "_oa_tuple_meta", None)
                if isinstance(m, torch.Tensor):
                    if cpu_fallback:
                        return torch.empty(m.shape, dtype=m.dtype, device="cpu")
                    if m.device.type != "meta":
                        return torch.empty(m.shape, dtype=m.dtype, device="meta")
                return m
            if isinstance(obj, tuple):
                return tuple(self._unwrap_meta(x, cpu_fallback=cpu_fallback) for x in obj)
            if isinstance(obj, list):
                return [self._unwrap_meta(x, cpu_fallback=cpu_fallback) for x in obj]
            if isinstance(obj, dict):
                return {k: self._unwrap_meta(v, cpu_fallback=cpu_fallback) for k, v in obj.items()}
            if isinstance(obj, torch.Tensor):
                if cpu_fallback:
                    return torch.empty(obj.shape, dtype=obj.dtype, device="cpu") if obj.device.type != "cpu" else obj
                if obj.device.type != "meta":
                    return torch.empty(obj.shape, dtype=obj.dtype, device="meta")
            return obj

        def to_bool(self, obj):
            meta = obj._oa_meta if isinstance(obj, _OAMetaProxy) else None
            if isinstance(meta, torch.Tensor) and meta.dtype == torch.bool and meta.ndim == 0:
                self.needs_shape_profile = True
                if shape_profile is not None:
                    from .fx_shapes import guard_boolean, operation_location

                    try:
                        expected = shape_profile.branch_value(operation_location())
                    except ValueError as error:
                        raise ModelGraphError(_node_error(obj.node, str(error))) from None
                    self.create_proxy("call_function", guard_boolean, (obj, expected), {})
                    return expected
            return super().to_bool(obj)

        def create_proxy(self, kind, target, args, kwargs, name=None, type_expr=None, proxy_factory_fn=None):
            if kind == "call_method" and target == "__getitem__":
                kind, target = "call_function", operator.getitem
            if (kind == "call_function" and target is operator.getitem
                    and isinstance(args[1], tuple) and len(args[1]) == 1 and isinstance(args[1][0], _OAMetaProxy)):
                args = args[0], args[1][0]
            proxy = super().create_proxy(kind, target, args, kwargs, name=name, type_expr=type_expr, proxy_factory_fn=proxy_factory_fn)
            if kind == "call_function" and target is operator.getitem and isinstance(args[1], _OAMetaProxy):
                mask = args[1]._oa_meta
                if isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and mask.ndim > 0:
                    self.needs_shape_profile = True
                    if shape_profile is not None:
                        from .fx_shapes import operation_location

                        source = self._unwrap_meta(args[0])
                        if not isinstance(source, torch.Tensor) or source.shape[:mask.ndim] != mask.shape:
                            raise ModelGraphError("Boolean selection needs a mask for complete leading axes")
                        try:
                            length = shape_profile.selection_length(operation_location(), source.shape, mask.shape)
                        except ValueError as error:
                            raise ModelGraphError(_node_error(proxy.node, str(error))) from None
                        proxy.node.meta["oa_mask_length"] = length
                        proxy._oa_meta = torch.empty((length, *source.shape[mask.ndim:]), dtype=source.dtype, device="meta")
                        return proxy
            meta = None
            try:
                if kind == "placeholder":
                    if self._placeholder_idx < len(self._example_inputs):
                        ex = self._example_inputs[self._placeholder_idx]
                        meta = torch.empty(ex.shape, dtype=ex.dtype, device="meta")
                        self._placeholder_idx += 1
                elif kind == "get_attr":
                    attr = self._meta_root
                    for part in target.split("."):
                        attr = getattr(attr, part)
                    if isinstance(attr, torch.Tensor):
                        meta = attr
                elif kind == "call_function":
                    if target is torch.randn:
                        meta = torch.empty(args[0], dtype=torch.float32, device="meta")
                    elif isinstance(target, CustomOp):
                        ma = self._unwrap_meta(args, cpu_fallback=True)
                        mk = self._unwrap_meta(kwargs, cpu_fallback=True)
                        with torch.no_grad():
                            res = target.reference(*ma, **mk)
                        if isinstance(res, torch.Tensor):
                            meta = torch.empty(res.shape, dtype=res.dtype, device="meta")
                        elif isinstance(res, (tuple, list)):
                            meta = tuple(torch.empty(r.shape, dtype=r.dtype, device="meta") if isinstance(r, torch.Tensor) else r for r in res)
                    elif target is not operator.setitem and getattr(target, "__module__", "") != "torch.fx._symbolic_trace":
                        ma = self._unwrap_meta(args)
                        mk = self._unwrap_meta(kwargs)
                        with torch.no_grad():
                            res = target(*ma, **mk)
                        if isinstance(res, torch.Tensor) or (isinstance(res, (tuple, list)) and any(isinstance(r, torch.Tensor) for r in res)):
                            meta = res
                elif kind == "call_method":
                    ma = self._unwrap_meta(args)
                    mk = self._unwrap_meta(kwargs)
                    if target == "to":
                        device = mk.get("device", ma[1] if len(ma) > 1 else None)
                        if isinstance(device, (str, torch.device)) and str(device) == "cpu":
                            if "device" in mk:
                                mk["device"] = torch.device("meta")
                            else:
                                ma = (ma[0], torch.device("meta"), *ma[2:])
                    with torch.no_grad():
                        res = getattr(ma[0], target)(*ma[1:], **mk)
                    if isinstance(res, torch.Tensor) or (isinstance(res, (tuple, list)) and any(isinstance(r, torch.Tensor) for r in res)):
                        meta = res
                elif kind == "call_module":
                    ma = self._unwrap_meta(args)
                    mk = self._unwrap_meta(kwargs)
                    submod = self._meta_root.get_submodule(target)
                    with torch.no_grad():
                        res = submod.forward(*ma, **mk)
                    if isinstance(res, torch.Tensor) or (isinstance(res, (tuple, list)) and any(isinstance(r, torch.Tensor) for r in res)):
                        meta = res
            except Exception:
                meta = None
            if isinstance(meta, (tuple, list)):
                proxy._oa_tuple_meta = meta
            else:
                proxy._oa_meta = meta
            return proxy

        def proxy(self, node):
            return _OAMetaProxy(node, self, None)

    return OAFxTracer()


def capture_model(model, example_inputs, *, math_mode="fp32", source_root=None,
                  allow_inplace=False, dropout="error", seed=7,
                  output_key=None, output_index=None, forward_method="forward", cpu_device_branches=False,
                  mask_examples=None):
    """Capture a CPU ``nn.Module`` and emit a JSON-serializable native program.

    Supported operations include Linear, FP32 convolutions, ReLU, sigmoid, static sum/mean, tanh GELU, last-axis softmax and
    affine LayerNorm, rank-two through rank-four batch-broadcast matmul, reshape,
    rank-two through rank-four permutation and concatenation, broadcast arithmetic,
    dense int64 embeddings and Boolean, additive or causal SDPA. Linear accepts
    any positive leading dimensions; flattening is explicit in the plan.
    Storage, scalar arithmetic and gradients are FP32. The explicit FP16 and
    BF16 modes round the operands of each forward or backward matrix product.
    Branches and parameter aliases receive explicit gradient accumulation.
    """
    torch = _torch()
    if math_mode not in MODEL_MATH_MODES:
        raise ModelGraphError(f"native model capture requires one of {', '.join(MODEL_MATH_MODES)}")
    if type(allow_inplace) is not bool:
        raise ModelGraphError("allow_inplace must be Boolean")
    if dropout not in ("error", "eval", "rng"):
        raise ModelGraphError("dropout must be 'error', 'eval', or 'rng'")
    if type(seed) is not int:
        raise ModelGraphError("seed must be an integer")
    if output_key is not None and output_index is not None:
        raise ModelGraphError("specify at most one of output_key or output_index")
    if not isinstance(model, torch.nn.Module):
        raise ModelGraphError("model factory must return a torch.nn.Module")
    if type(cpu_device_branches) is not bool or (cpu_device_branches and model.training):
        raise ModelGraphError("cpu_device_branches is a Boolean option for inference capture")
    if isinstance(example_inputs, torch.Tensor):
        example_inputs = (example_inputs,)
    elif isinstance(example_inputs, (tuple, list)):
        example_inputs = tuple(example_inputs)
    else:
        raise ModelGraphError("example_inputs must be a tensor or a sequence of tensors")
    if not example_inputs:
        raise ModelGraphError("capture requires at least one tensor input")
    model_state = [*model.named_parameters(), *model.named_buffers()]
    mask_candidates = set()
    complex_inference = not model.training and math_mode == "fp32"
    for position, (label, tensor) in enumerate([*(('input', x) for x in example_inputs), *model_state]):
        is_example = position < len(example_inputs)
        is_param = not is_example and isinstance(tensor, torch.nn.Parameter)
        allowed_dtypes = (torch.float32,) if is_param else (torch.float32, torch.int64, torch.bool)
        if complex_inference:
            allowed_dtypes += (torch.complex64,)
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.dtype not in allowed_dtypes or tensor.layout != torch.strided
                or not tensor.is_contiguous() or any(dim <= 0 for dim in tensor.shape)):
            dtypes = ("FP32" if is_param else "FP32, int64 index or Boolean mask")
            if complex_inference:
                dtypes += ", or complex64 in FP32 inference"
            raise ModelGraphError(f"{label}: native model capture requires contiguous positive-shape CPU {dtypes} tensors")
        if tensor.dtype == torch.complex64 and (tensor.is_conj() or tensor.is_neg()
                or tensor.numel() > 2**27 or not bool(torch.isfinite(tensor).all())):
            raise ModelGraphError("complex64 capture requires finite, materialized values within the storage limit")
        if tensor.dtype == torch.float32 and not bool(torch.isfinite(tensor).all()):
            if not is_example or not bool((torch.isfinite(tensor) | torch.isneginf(tensor)).all()):
                raise ModelGraphError(f"{label}: FP32 capture examples and initial state must contain finite FP32 values")
            mask_candidates.add(position)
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
    raw_apply = torch.autograd.Function.__dict__.get("apply")
    original_apply = getattr(torch.autograd.Function.apply, "__func__", None)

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
        if original_apply is not None:
            return original_apply(cls, *args, **kwargs)
        return raw_apply.__get__(None, cls)(*args, **kwargs)

    if forward_method != "forward":
        if not inspect.isfunction(inspect.getattr_static(type(captured), forward_method, None)):
            raise ModelGraphError(f"selected entrypoint {forward_method!r} must be a plain instance method")
    concrete = _build_concrete_args(getattr(captured, forward_method), len(example_inputs))

    def trace_module(tracer, module):
        tracer.traced_func_name = forward_method
        torch.autograd.Function.apply = classmethod(observed_apply)
        try:
            with (capture_scratch(torch, tracer) if allow_inplace else nullcontext(),
                  capture_normal(torch, tracer, not model.training and math_mode == "fp32")):
                graph = tracer.trace(module, concrete_args=concrete)
            return torch.fx.GraphModule(module, graph)
        finally:
            torch.autograd.Function.apply = raw_apply if original_apply is None else classmethod(original_apply)

    can_profile = not model.training and mask_examples is not None
    try:
        # Never execute shape propagation against the caller's mutable state.
        tracer = _make_oa_tracer(torch, example_inputs, captured, cpu_device_branches=cpu_device_branches)
        try:
            traced = trace_module(tracer, captured)
        except Exception:
            if not (can_profile and tracer.needs_shape_profile):
                raise
        if can_profile and tracer.needs_shape_profile:
            from itertools import chain
            from .fx_shapes import observe_example_shapes

            profile = observe_example_shapes(torch, model, forward_method, chain((example_inputs,), mask_examples))
            captured = copy.deepcopy(model)
            autograd_functions.clear()
            tracer = _make_oa_tracer(torch, example_inputs, captured, cpu_device_branches=cpu_device_branches,
                                     shape_profile=profile)
            traced = trace_module(tracer, captured)
    except Exception as exc:
        import traceback
        frames = [frame for frame in traceback.extract_tb(exc.__traceback__)
                  if '/torch/' not in frame.filename.replace('\\', '/')
                  and Path(frame.filename).resolve() != Path(__file__).resolve()]
        where = f' at {frames[-1].filename}:{frames[-1].lineno} in {frames[-1].name}' if frames else ''
        raise ModelGraphError(f"FX capture failed{where}: {exc}") from exc
    functional = torch.nn.functional
    if mask_candidates:
        placeholders = [node for node in traced.graph.nodes if node.op == "placeholder"]
        for position in sorted(mask_candidates):
            node = placeholders[position]
            for user in node.users:
                if user.target != functional.scaled_dot_product_attention:
                    break
                mask = user.args[3] if len(user.args) > 3 else user.kwargs.get("attn_mask")
                if mask is not node or node in user.args[:3] or any(
                    user.kwargs.get(key) is node for key in ("query", "key", "value")
                ):
                    break
            else:
                if node.users:
                    continue
            raise ModelGraphError(f"{node.name}: capture requires finite FP32 values outside direct additive SDPA masks")
    slice_writes = collect_scratch_writes(torch, traced.graph, allow_inplace)
    from .fx_shapes import guard_boolean

    function_ops = {
        operator.add: "add", torch.add: "add", operator.mul: "mul", torch.mul: "mul",
        operator.iadd: "add", operator.isub: "sub", operator.imul: "mul", operator.itruediv: "divide",
        operator.sub: "sub", torch.sub: "sub", operator.truediv: "divide", torch.div: "divide",
        operator.xor: "xor", torch.bitwise_xor: "xor", operator.mod: "remainder", torch.remainder: "remainder",
        operator.neg: "neg", torch.neg: "neg", torch.square: "square",
        torch.sqrt: "sqrt", torch.rsqrt: "rsqrt", torch.floor: "floor", functional.silu: "silu",
        torch.chunk: "chunk", torch.split: "split", torch.unbind: "unbind",
        torch.relu: "relu", functional.relu: "relu", functional.linear: "linear",
        torch.sigmoid: "sigmoid", functional.sigmoid: "sigmoid",
        torch.sum: "sum", torch.mean: "mean", torch.prod: "prod", torch.cumprod: "cumprod", torch.any: "any",
        guard_boolean: "boolean_guard",
        torch.argmax: "argmax", torch.argmin: "argmin",
        torch.argsort: "argsort",
        torch.gather: "gather", torch.scatter_add: "scatter_add",
        torch.index_select: "index_select", index_sum: "index_sum", index_sum_like: "index_sum",
        torch.cdist: "cdist", functional.normalize: "normalize", functional.one_hot: "one_hot",
        torch.norm: "norm", torch.linalg.vector_norm: "norm", torch.linalg.norm: "norm",
        torch.linalg.inv: "inverse", torch.inverse: "inverse",
        torch.flatten: "reshape", torch.reshape: "reshape", torch.transpose: "transpose",
        operator.matmul: "matmul", torch.matmul: "matmul", torch.mm: "matmul", torch.bmm: "bmm", torch.einsum: "einsum",
        torch.softmax: "softmax", functional.softmax: "softmax", functional.gelu: "gelu",
        functional.conv2d: "conv2d", functional.conv3d: "conv3d", functional.grid_sample: "grid_sample",
        functional.conv_transpose1d: "conv_transpose1d", functional.conv_transpose2d: "conv_transpose2d",
        functional.layer_norm: "layernorm",
        functional.embedding_bag: "embedding_bag", functional.embedding: "embedding", functional.scaled_dot_product_attention: "sdpa",
        torch.cat: "concat", torch.concat: "concat", torch.stack: "stack",
        torch.diag_embed: "diag_embed",
        functional.pad: "pad", torch.tril: "tril", torch.triu: "triu",
        torch.repeat_interleave: "repeat_interleave",
        torch.arange: "arange", torch.ones: "ones", torch.zeros: "zeros", torch.full: "full",
        torch.tanh: "tanh", functional.tanh: "tanh", torch.exp: "exp", torch.log: "log", torch.abs: "abs",
        torch.log1p: "log1p", torch.log10: "log10", torch.cosh: "cosh", torch.sinh: "sinh", torch.acosh: "acosh",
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
    module_ops = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.SiLU, torch.nn.ReLU, torch.nn.Sigmoid, torch.nn.Identity, torch.nn.Flatten, torch.nn.Softmax, torch.nn.GELU, torch.nn.LayerNorm, torch.nn.Embedding, torch.nn.EmbeddingBag,
                  torch.nn.Tanh, torch.nn.LeakyReLU, torch.nn.Hardtanh, torch.nn.Softplus, torch.nn.Hardsigmoid,
                  torch.nn.Hardswish, torch.nn.modules.dropout._DropoutNd, torch.nn.AdaptiveAvgPool2d,
                  torch.nn.MaxPool2d, torch.nn.AvgPool2d, torch.nn.modules.batchnorm._BatchNorm,
                  torch.nn.GroupNorm, torch.nn.modules.instancenorm._InstanceNorm, torch.nn.Conv1d,
                  torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d,
                  torch.nn.MultiheadAttention,
                  *((torch.nn.RMSNorm,) if hasattr(torch.nn, "RMSNorm") else ()))
    methods = {"sub", "div", "neg", "square", "sqrt", "rsqrt", "floor", "bitwise_xor", "remainder", "chunk", "split", "unbind", "norm", "relu", "sigmoid", "sum", "mean", "cumprod", "add", "mul", "view", "reshape", "flatten", "transpose", "t", "permute", "contiguous", "clone", "size", "dim", "matmul", "bmm", "softmax",
               "tanh", "exp", "log", "log1p", "log10", "cosh", "sinh", "acosh", "abs", "pow", "clamp", "clip", "clamp_min", "clamp_max", "inverse",
               "unsqueeze", "squeeze", "view_as", "reshape_as", "expand", "expand_as",
               "lt", "le", "gt", "ge", "eq", "ne", "masked_fill", "where", "logical_not", "logical_and",
               "logical_or", "sin", "cos", "float", "long", "bool", "to", "type_as",
               "tril", "triu", "diag_embed", "repeat", "repeat_interleave", "gather", "scatter_add",
               "index_select", "argsort", "argmax", "argmin", "prod", "conj", "any", "int", "detach"}
    real_fft = {torch.fft.rfftn: (False, None), torch.fft.irfftn: (True, None),
                torch.fft.rfft2: (False, (-2, -1)), torch.fft.irfft2: (True, (-2, -1))}
    spectral_functions = set(real_fft) | {torch.view_as_real, torch.view_as_complex, torch.complex, torch.linalg.svd,
                                          scratch_zeros, slice_replace}
    methods.add("cfloat")
    shape_ops = {operator.getitem, operator.setitem, getattr, operator.floordiv, operator.mod, math.prod, min, max}
    for node in traced.graph.nodes:
        supported = node.op in ("placeholder", "get_attr", "output")
        if node.op == "call_module":
            submodule = traced.get_submodule(node.target)
            supported = isinstance(submodule, module_ops)

        elif node.op == "call_function":
            supported = (node.target in function_ops or node.target in shape_ops or node.target in spectral_functions
                         or node.target is torch.randn
                         or isinstance(node.target, CustomOp)
                         or getattr(node.target, "__module__", "") == "torch.fx._symbolic_trace")
        elif node.op == "call_method":
            supported = node.target in methods
        if not supported:
            reason = "unsupported native model node"
            if (node.op == "call_method" and node.target.endswith("_") and isinstance(node.args[0], torch.fx.Node)
                    and node.args[0].op == "get_attr"):
                reason = "unsupported model state mutation in native model node"
            raise ModelGraphError(_node_error(node, f"{reason} {node.format_node()}"))
    try:
        from torch.fx.passes.shape_prop import ShapeProp
        rng_shapes = (shape_propagation_normal(torch) if any(n.target is torch.randn for n in traced.graph.nodes)
                      else nullcontext())
        with torch.no_grad(), rng_shapes:
            ShapeProp(traced).propagate(*(x.detach().clone() for x in example_inputs))
    except Exception as exc:
        # ShapeProp retains the failing node in its error. Its stack_trace now
        # also identifies the user's call site, including call_module nodes.
        raise ModelGraphError(f"CPU model shape propagation failed: {exc}") from exc
    stack_slice_writes(torch, traced.graph, slice_writes)
    plan = {"schema": 1, "arch": "sm_80", "math": math_mode, "inputs": [], "parameters": [],
            "buffers": {}, "steps": [], "outputs": [],
            "contract": {"backend": "openassembler-native", "device_compute": "OA-emitted SASS only",
                         "shape_policy": "exact", "input_layout": "contiguous", "input_dtype": "f32",
                         "accumulation_dtype": "f32", "output_dtype": "f32", "fallback": "none",
                         "numerical_domain": "finite FP32 inputs and finite FP32 intermediates",
                         "exceptional_values": "NaN/Inf and overflow outside the supported contract"}}
    if math_mode in MATRIX_OPERANDS:
        dtype = MATRIX_OPERANDS[math_mode]
        precision = "FP16" if dtype == "f16" else "BF16"
        plan["contract"].update({"matrix_operand_dtype": dtype, "matrix_operand_rounding": "round_to_nearest_even",
                                 "master_parameter_dtype": "f32",
                                 "matrix_backward": f"straight-through input cast; dX and dW independently round both operands to {precision}",
                                 "numerical_domain": f"finite FP32 arithmetic; matrix operands must remain finite after {precision} rounding"})
    if math_mode == BF16_MATH:
        plan["bf16_kernel_policy"] = "tiled"
    if math_mode == TF32X3_MATH:
        plan["contract"].update({"projection_math": "three TF32 part products with FP32 accumulation",
                                 "matrix_backward": "FP32 products", "master_parameter_dtype": "f32"})
    if any(x.dtype != torch.float32 for x in example_inputs):
        plan["contract"]["input_dtype"] = "declared per input: f32, i64 indices, bool masks"
    if autograd_functions:
        plan["autograd_functions"] = autograd_functions
    if tracer._scalar_reads:
        plan["inference_scalar_reads"] = {node.name: value for node, value in tracer._scalar_reads.items()}
    values, constants, aliases = {}, {}, {}
    mask_indices = {}
    sort_orders, sorted_indices = {}, set()
    owned_buffers = dict(model.named_buffers(remove_duplicate=False))
    state_versions = {}
    trainable = set()
    reserved_names = {node.name for node in traced.graph.nodes}
    serial = 0
    rng_salt = 0

    def fail(node, reason):
        raise ModelGraphError(_node_error(node, f"{reason}; native model node {node.format_node()}"))

    def shape(node, *, complex_ok=False, int32_ok=False):
        meta = node.meta.get("tensor_meta")
        dtypes = (torch.float32, torch.int64, torch.bool)
        if complex_ok:
            dtypes += (torch.complex64,)
        if int32_ok:
            dtypes += (torch.int32,)
        if meta is None or not hasattr(meta, "shape") or meta.dtype not in dtypes:
            fail(node, "expected one tensor value with a supported dtype")
        result = list(meta.shape)
        if any(type(x) is not int or x <= 0 for x in result):
            fail(node, "dynamic, empty or negative shapes are unsupported")
        return result

    def buffer(name, dims, dtype="f32"):
        plan["buffers"][name] = {"shape": list(dims), "dtype": dtype}
        return name

    def fresh(stem, dims, dtype="f32"):
        nonlocal serial
        serial += 1
        while (f"_oa_{stem}_{serial}" in plan["buffers"]
               or f"_oa_{stem}_{serial}" in reserved_names):
            serial += 1
        return buffer(f"_oa_{stem}_{serial}", dims, dtype=dtype)

    def emit(kernel, inputs, output, attrs=None):
        if kernel == "layernorm" and not captured.training:
            shape = plan["buffers"][output]["shape"]
            if shape[-1] >= 16384 and math.prod(shape[:-1]) <= 64:
                attrs = {**(attrs or {}), "wide_row_threads": 1024}
        if kernel == "linear" and math_mode in ("fp32", TF32X3_MATH):
            m, k = plan["buffers"][inputs[0]]["shape"]
            _, n = plan["buffers"][output]["shape"]
            from .kernels_general import dense_linear_tile
            tile = dense_linear_tile(m, n, k)
            if tile is not None:
                attrs = {**(attrs or {}), "forward_tile": tile}
                if k % 16 == 0:
                    attrs["vector_loads"] = True
        plan["steps"].append({"kernel": kernel, "inputs": list(inputs), "output": output, "attrs": attrs or {}})
        return output

    def view(inputs, output):
        emit("copy", inputs, output)
        plan["steps"][-1]["view"] = True
        return output

    def require_f32(tname, node, msg="operation requires FP32 tensor operands"):
        if plan["buffers"][tname]["dtype"] != "f32":
            if tname.startswith(CONSTANT_PREFIX) and plan["buffers"][tname]["dtype"] == "i64":
                fail(node, f"a tensor created in forward ({tname}) used in arithmetic must be FP32 or Boolean, "
                           "e.g. torch.arange(n, dtype=torch.float32)")
            fail(node, msg)

    def _register_constant(constant, key, node):
        import base64
        import struct
        if constant.dtype not in (torch.float32, torch.int64, torch.bool) or any(d <= 0 for d in constant.shape):
            fail(node, f"a tensor created in forward ({key}) must be FP32, int64 or Boolean, e.g. "
                       "torch.arange(n, dtype=torch.float32)")
        if constant.numel() > MAX_CONSTANT_ELEMENTS:
            fail(node, f"a tensor created in forward ({key}) has more than {MAX_CONSTANT_ELEMENTS} elements; "
                       "register it as a buffer instead")
        if key not in aliases:
            if constant.dtype == torch.float32:
                value = constant.detach().to(torch.float32).contiguous().clone()
                if not bool(torch.isfinite(value).all()):
                    fail(node, f"a tensor created in forward ({key}) must contain finite FP32 values")
                raw = struct.pack(f"<{value.numel()}f", *value.reshape(-1).tolist())
                dtype_str = "f32"
            elif constant.dtype == torch.int64:
                value = constant.detach().to(torch.int64).contiguous().clone()
                raw = struct.pack(f"<{value.numel()}q", *value.reshape(-1).tolist())
                dtype_str = "i64"
            else:
                value = constant.detach().to(torch.bool).contiguous().clone()
                raw = bytes(1 if v else 0 for v in value.reshape(-1).tolist())
                dtype_str = "bool"
            plan.setdefault("constants", {})[key] = base64.b64encode(raw).decode()
            name = buffer(key, value.shape, dtype=dtype_str)
            aliases[key] = name
            plan["parameters"].append({"name": name, "target": key, "shape": list(value.shape),
                                       "dtype": dtype_str, "requires_grad": False})
        return aliases[key]

    def parameter(target, node):
        try:
            tensor = _attribute(model, target)
        except AttributeError:
            constant = getattr(traced, target, None)
            if not isinstance(constant, torch.Tensor):
                fail(node, f"captured constant {target!r} is not owned by the input model")
            if complex_inference and constant.dtype == torch.complex64:
                constant = torch.view_as_real(constant.resolve_conj()).reshape(-1, 2)
            key = CONSTANT_PREFIX + target
            if constant.numel() > MAX_CONSTANT_ELEMENTS and any(stride == 0 for stride in constant.stride()):
                if key not in aliases:
                    compact = constant[tuple(slice(0, 1) if stride == 0 else slice(None)
                                             for stride in constant.stride())]
                    base = _register_constant(compact, key + ":base", node)
                    aliases[key] = emit("broadcast_to", [base],
                                        fresh("expanded_constant", constant.shape, plan["buffers"][base]["dtype"]))
                return aliases[key]
            return _register_constant(constant, key, node)
        is_param = isinstance(tensor, torch.nn.Parameter)
        allowed = (torch.float32,) if is_param else (torch.float32, torch.int64, torch.bool)
        if complex_inference:
            allowed += (torch.complex64,)
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.dtype not in allowed or not tensor.is_contiguous()):
            fail(node, f"state {target!r} must be contiguous CPU {'FP32' if is_param else 'FP32, int64 or Boolean'}")
        if id(tensor) in aliases:
            return aliases[id(tensor)]
        complex_state = tensor.dtype == torch.complex64
        dtype_str = {torch.float32: "f32", torch.int64: "i64", torch.bool: "bool", torch.complex64: "f32"}[tensor.dtype]
        dims = [tensor.numel(), 2] if complex_state else list(tensor.shape)
        name = buffer("parameter:" + target, dims, dtype=dtype_str)
        aliases[id(tensor)] = name
        requires_grad = bool(is_param and tensor.requires_grad and not complex_state)
        spec = {"name": name, "target": target, "shape": dims, "dtype": dtype_str, "requires_grad": requires_grad}
        if complex_state:
            spec["complex_shape"] = list(tensor.shape)
        plan["parameters"].append(spec)
        if requires_grad:
            trainable.add(name)
        return name

    def resolve(value):
        if isinstance(value, torch.fx.Node):
            resolved = values.get(value, constants.get(value))
            if isinstance(resolved, str):
                return state_versions.get(resolved, resolved)
            return resolved
        if isinstance(value, (tuple, list)):
            return type(value)(resolve(x) for x in value)
        return value

    def tensor(value, node):
        value = resolve(value)
        if not isinstance(value, str) or value not in plan["buffers"]:
            fail(node, "expected a captured tensor operand")
        return value

    def integer_operand(arg, node):
        value = resolve(arg)
        if type(value) is int and -(1 << 63) <= value < 1 << 63:
            return _register_constant(torch.tensor(value, dtype=torch.int64),
                                      CONSTANT_PREFIX + f"int_{value}", node)
        name = tensor(arg, node)
        if plan["buffers"][name]["dtype"] != "i64":
            fail(node, "integer operation requires int64 tensors or fixed integer scalars")
        return name

    def scalar(value, node):
        value = resolve(value)
        if type(value) not in (float, int) or not math.isfinite(value):
            fail(node, "scalar operands must be finite real constants")
        return float(value)

    def euclidean_length(x, axis):
        xs = plan["buffers"][x]["shape"]
        kept = [1 if i == axis else n for i, n in enumerate(xs)]
        squares = emit("mul", [x, x], fresh("norm_squares", xs))
        total = emit("sum_to", [squares], fresh("norm_sum", kept))
        return distance_root(total)

    def distance_root(total):
        kept = plan["buffers"][total]["shape"]
        # PyTorch defines the derivative at zero to be zero. Keep the
        # inactive sqrt branch finite in both forward and backward.
        zero = emit("fill", [], fresh("zeros", kept), {"value": 0.0})
        one = emit("fill", [], fresh("ones", kept), {"value": 1.0})
        mask = emit("eq", [total, zero], fresh("empty_norm", kept))
        safe = emit("select", [mask, one, total], fresh("safe_norm", kept))
        length = emit("sqrt", [safe], fresh("norm_root", kept))
        return emit("select", [mask, zero, length], fresh("norm_value", kept))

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

    complex_outputs = {}

    def structured_complex(node, value, *, part=None):
        if model.training or math_mode != "fp32":
            fail(node, "complex64 outputs require FP32 inference")
        dims = plan["buffers"][value.real]["shape"]
        key = node, part
        if key not in complex_outputs:
            complex_outputs[key] = pack_complex(value, math.prod(dims))
            plan["outputs"].append(complex_outputs[key])
        plan["has_complex_outputs"] = True
        return {"tensor": complex_outputs[key], "complex_shape": dims}

    def structure(value):
        if value is None:
            return {"const": None}
        if isinstance(value, torch.fx.Node):
            if getattr(value.meta.get("tensor_meta"), "dtype", None) == torch.int32:
                fail(value, "int32 intermediates must be converted to a supported output dtype")
            resolved = resolve(value)
            if resolved is None:
                return {"const": None}
            if isinstance(resolved, (tuple, list)):
                parts = []
                for index, item in enumerate(resolved):
                    if item is None:
                        parts.append({"const": None})
                        continue
                    if isinstance(item, ComplexValue):
                        parts.append(structured_complex(value, item, part=index))
                        continue
                    if not isinstance(item, str) or item not in plan["buffers"]:
                        raise ModelGraphError("model output tuple must contain captured tensors")
                    if item not in plan["outputs"]:
                        plan["outputs"].append(item)
                    parts.append({"tensor": item})
                return {"tuple" if isinstance(resolved, tuple) else "list": parts}
            if isinstance(resolved, ComplexValue):
                return structured_complex(value, resolved)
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
            lhs, rhs = get(0, "input"), get(1, "other")
            if any(isinstance(value, str) and plan["buffers"].get(value, {}).get("dtype") == "i64"
                   for value in (resolve(lhs), resolve(rhs))):
                emit("i64_compare", [integer_operand(lhs, node), integer_operand(rhs, node)], name, {"relation": op})
            else:
                emit(op, [as_operand(lhs, dims, "compare_left", node),
                          as_operand(rhs, dims, "compare_right", node)], name)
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
        return name

    def mean_to(x, kept, label):
        count = math.prod(plan["buffers"][x]["shape"]) // math.prod(kept)
        total = emit("sum_to", [x], fresh(label + "_sum", kept))
        return emit("mul", [total], fresh(label + "_mean", kept), {"scalar": 1.0 / count})

    def normalized(x, kept, eps, label, *, centre=True, update_statistics=None):
        """(x - mean) * rsqrt(mean((x - mean)^2) + eps) over the axes where kept is 1
        (RMS form when centre is False); every step has a native derivative."""
        xs = plan["buffers"][x]["shape"]
        if centre:
            mean = mean_to(x, kept, label)
            shift = emit("mul", [mean], fresh(label + "_shift", kept), {"scalar": -1.0})
            x = emit("broadcast_add", [x, shift], fresh(label + "_centered", xs))
        variance = mean_to(emit("mul", [x, x], fresh(label + "_square", xs)), kept, label + "_variance")
        if update_statistics is not None:
            update_statistics(mean, variance)
        inverse = emit("rsqrt", [emit("add", [variance], fresh(label + "_eps", kept), {"scalar": float(eps)})],
                       fresh(label + "_inverse", kept))
        return emit("broadcast_mul", [x, inverse], fresh(label + "_normalized", xs))

    def affine(y, weight, bias, shape, label):
        ys = plan["buffers"][y]["shape"]
        if weight is not None and bias is not None:
            scale = view([weight], fresh(label + "_weight", shape))
            offset = view([bias], fresh(label + "_bias", shape))
            return emit("broadcast_affine", [y, scale, offset], fresh(label + "_affine", ys))
        if weight is not None:
            y = emit("broadcast_mul", [y, view([weight], fresh(label + "_weight", shape))], fresh(label + "_scaled", ys))
        if bias is not None:
            y = emit("broadcast_add", [y, view([bias], fresh(label + "_bias", shape))], fresh(label + "_shifted", ys))
        return y

    def batch_norm_updates(node, module, get, channels, samples):
        if module is not None:
            if not module.training or not module.track_running_stats:
                return None
            targets = [node.target + "." + key for key in ("running_mean", "running_var", "num_batches_tracked")]
            momentum = module.momentum
        else:
            stats = [get(i, key) for i, key in ((1, "running_mean"), (2, "running_var"))]
            if stats == [None, None]:
                return None
            if any(not isinstance(stat, torch.fx.Node) or stat.op != "get_attr" for stat in stats):
                fail(node, "training BatchNorm needs running statistics in registered model buffers")
            targets = [stat.target for stat in stats]
            momentum = resolve(get(6, "momentum", 0.1))
            if momentum is None:
                fail(node, "functional BatchNorm needs a static numeric momentum")
        if samples < 2 or not (momentum is None or type(momentum) in (float, int) and math.isfinite(momentum)):
            fail(node, "BatchNorm running updates need at least two samples per channel and finite momentum")
        specs = [([channels], "f32"), ([channels], "f32"), ([], "i64")]
        for target, (dims, dtype) in zip(targets, specs):
            value = owned_buffers.get(target)
            if (value is None or list(value.shape) != dims
                    or value.dtype != {"f32": torch.float32, "i64": torch.int64}[dtype]):
                fail(node, f"BatchNorm running state {target!r} must be a registered {dtype} buffer of shape {dims}")
        mean_state, var_state, *counter = [parameter(target, node) for target in targets]
        if len(set([mean_state, var_state, *counter])) != len(targets):
            fail(node, "BatchNorm running mean, variance and count require separate buffers")

        def update(batch_mean, batch_var):
            count = []
            if counter:
                name, = counter
                next_count = emit("batch_norm_counter", [state_versions.get(name, name)],
                                  fresh("bn_count", [], dtype="i64"))
                state_versions[name] = next_count
                if momentum is None:
                    count.append(next_count)
            for name, value, correction in ((mean_state, batch_mean, 1.0),
                                            (var_state, batch_var, samples / (samples - 1))):
                vector = view([value], fresh("bn_stat", [channels]))
                state_versions[name] = emit("batch_norm_running", [state_versions.get(name, name), vector, *count],
                                            fresh("bn_running", [channels]),
                                            {"momentum": momentum, "correction": correction})

        return update

    def lower_convolution(op, node, module, dims, name):
        rank = (1 if op.endswith("1d") else (3 if op == "conv3d" else 2))
        transposed = op.startswith("conv_transpose")

        def arg(index, key, default=None):
            return node.args[index] if len(node.args) > index else node.kwargs.get(key, default)

        def spatial(value, label, minimum):
            value = resolve(value)
            if type(value) is int:
                value = (value,) * rank
            if (not isinstance(value, (tuple, list)) or len(value) != rank
                    or any(type(i) is not int or i < minimum for i in value)):
                fail(node, f"{op} {label} needs {rank} static integers >= {minimum}")
            return tuple(value)

        x = tensor(arg(0, "input"), node)
        if module is None:
            weight = tensor(arg(1, "weight"), node)
            bias_arg = arg(2, "bias")
            bias = tensor(bias_arg, node) if bias_arg is not None else None
            stride, padding = arg(3, "stride", 1), arg(4, "padding", 0)
            dilation = arg(7 if transposed else 5, "dilation", 1)
            groups = resolve(arg(6, "groups", 1))
        else:
            if module.padding_mode != "zeros":
                fail(node, f"{op} needs zero padding mode")
            weight = parameter(node.target + ".weight", node)
            bias = parameter(node.target + ".bias", node) if module.bias is not None else None
            stride, padding, dilation, groups = module.stride, module.padding, module.dilation, module.groups

        inputs = [x, weight] + ([] if bias is None else [bias])
        xshape, wshape = [plan["buffers"][v]["shape"] for v in inputs[:2]]
        if (len(xshape) not in (rank + 1, rank + 2) or len(wshape) != rank + 2
                or any(plan["buffers"][v]["dtype"] != "f32" for v in inputs)):
            fail(node, f"{op} requires contiguous FP32 input and weights")
        unbatched = len(xshape) == rank + 1
        if unbatched:
            xshape = [1, *xshape]
        if type(groups) is not int or groups < 1:
            fail(node, f"{op} groups must be a positive static integer")
        channels, output_channels = ((wshape[0], wshape[1] * groups) if transposed
                                     else (wshape[1] * groups, wshape[0]))
        if xshape[1] != channels or wshape[0] % groups:
            fail(node, f"{op} channels must divide by groups")
        if bias is not None and plan["buffers"][bias]["shape"] != [output_channels]:
            fail(node, f"{op} bias must have one value per output channel")
        stride, dilation = spatial(stride, "stride", 1), spatial(dilation, "dilation", 1)
        padding = resolve(padding)
        if transposed:
            padding = spatial(padding, "padding", 0)
            minimum = [(length - 1) * step - 2 * pad + spacing * (size - 1) + 1
                       for length, step, pad, spacing, size in
                       zip(xshape[2:], stride, padding, dilation, wshape[2:])]
            if module is not None and resolve(arg(1, "output_size")) is not None:
                # Shape propagation resolves PyTorch's static output_size rule.
                output_padding = tuple(actual - low for actual, low in zip(dims[-rank:], minimum))
                limit = stride
            else:
                raw_padding = module.output_padding if module is not None else arg(5, "output_padding", 0)
                output_padding = spatial(raw_padding, "output_padding", 0)
                limit = tuple(max(step, spacing) for step, spacing in zip(stride, dilation))
            if any(not 0 <= pad < bound for pad, bound in zip(output_padding, limit)):
                fail(node, f"{op} output padding exceeds its static stride/dilation contract")
            spatial_output = [low + pad for low, pad in zip(minimum, output_padding)]
            # If dilation permits output_padding >= stride, the adjoint of
            # regular convolution has extra trailing input positions. Fill
            # those positions with zero before using the regular dX kernel.
            extra = [pad // step for pad, step in zip(output_padding, stride)]
        else:
            if padding == "same":
                if any(step != 1 for step in stride):
                    fail(node, f"{op} padding='same' requires unit stride")
                # The emitter handles the symmetric padding.
                total = [spacing * (size - 1) for size, spacing in zip(wshape[2:], dilation)]
                extra = [value % 2 for value in total]
                padding = tuple(value // 2 for value in total)
            else:
                extra = [0] * rank
                padding = (0,) * rank if padding == "valid" else spatial(padding, "padding", 0)
            spatial_output = [(length + right + 2 * pad - spacing * (size - 1) - 1) // step + 1
                              for length, right, pad, spacing, size, step in
                              zip(xshape[2:], extra, padding, dilation, wshape[2:], stride)]
        expected = [xshape[0], output_channels, *spatial_output]
        if min(spatial_output) <= 0 or dims != expected[int(unbatched):]:
            fail(node, f"{op} output shape disagrees with static stride, padding and dilation")

        if rank == 3:
            if groups != 1 or wshape[2:] != [1, 1, 1] or any(extra) or any(padding) or any(s != 1 for s in stride):
                fail(node, "Conv3d requires a pointwise kernel, unit stride, and no groups or padding")
            batch, in_channels = xshape[:2]
            volume = math.prod(xshape[2:])
            feature = view([x], fresh("conv3d_ncv", [batch, in_channels, volume]))
            channel_last = emit("permute", [feature], fresh("conv3d_nvc", [batch, volume, in_channels]),
                                {"axes": [0, 2, 1]})
            feature_rows = view([channel_last], fresh("conv3d_rows", [batch * volume, in_channels]))
            taps = view([weight], fresh("conv3d_weights", [output_channels, in_channels]))
            result = emit("linear", [feature_rows, taps] + ([] if bias is None else [bias]),
                          fresh("conv3d_mm", [batch * volume, output_channels]),
                          {"m": batch * volume, "n": output_channels, "k": in_channels})
            channel_last = view([result], fresh("conv3d_output_nvc", [batch, volume, output_channels]))
            out = emit("permute", [channel_last], fresh("conv3d_output_ncv", [batch, output_channels, volume]),
                       {"axes": [0, 2, 1]})
            return view([out], name)

        if any(extra):
            source_shape = plan["buffers"][x]["shape"]
            pad_attrs = [[0, 0]] * (len(source_shape) - rank) + [[0, right] for right in extra]
            padded = [size + right for size, (_, right) in zip(source_shape, pad_attrs)]
            x = emit("pad", [x], fresh("convolution_padding", padded), {"padding": pad_attrs, "value": 0.0})
            xshape = [1, *padded] if unbatched else padded
        output_shape = expected
        if rank == 1:
            x = view([x], fresh("conv1d_input", [*xshape[:2], 1, xshape[2]]))
            weight = view([weight], fresh("conv1d_weight", [*wshape[:2], 1, wshape[2]]))
            output_shape = [*expected[:2], 1, expected[2]]
            stride, padding, dilation = (1, *stride), (0, *padding), (1, *dilation)
        elif unbatched:
            x = view([x], fresh("conv2d_input", xshape))

        attrs = {"stride": list(stride), "padding": list(padding), "dilation": list(dilation)}
        if groups > 1:
            attrs["groups"] = groups
        elif not transposed:
            from .kernels_conv import dense_forward_tile
            tile = dense_forward_tile(*output_shape[:2], math.prod(output_shape[2:]), math.prod(wshape[1:]))
            if tile is not None:
                attrs["forward_tile"] = tile
        if transposed and bias is not None:
            result = emit("conv2d_dx", [x, weight], fresh("convolution_result", output_shape), attrs)
            channel_bias = view([bias], fresh("convolution_bias", [1, output_channels, 1, 1]))
            output = name if output_shape == dims else fresh("convolution_output", output_shape)
            emit("broadcast_add", [result, channel_bias], output)
        else:
            output = name if output_shape == dims else fresh("convolution_output", output_shape)
            emit("conv2d_dx" if transposed else "conv2d", [x, weight] + ([] if bias is None else [bias]), output, attrs)
        return output if output == name else view([output], name)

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
            if len(xs) < 2 or len(xs) > 5:
                fail(node, f"{op} needs [N, C, ...] input of rank 2 to 5")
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
            grouped_shape = [xs[0], groups, math.prod(xs[1:]) // groups]
            grouped = view([x], fresh("grouped", grouped_shape))
            if 0 < eps < float("inf"):
                # Both norms reduce a contiguous row per batch/group. Reuse
                # the forward/backward row kernel, then apply channel affine.
                y = emit("layernorm", [grouped], fresh("group_normalized", grouped_shape),
                         {"epsilon": float(eps)})
            else:
                y = normalized(grouped, [xs[0], groups, 1], eps, op)
            y = view([y], fresh(op + "_restored", xs))
            y = affine(y, weight, bias, [1, xs[1]] + [1] * (len(xs) - 2), op)
        elif op == "batch_norm":
            if len(xs) < 2 or len(xs) > 5:
                fail(node, "training-mode BatchNorm needs [N, C, ...] input of rank 2 to 5")
            weight = state("weight") if module is not None else (tensor(get(3, "weight"), node) if get(3, "weight") is not None else None)
            bias = state("bias") if module is not None else (tensor(get(4, "bias"), node) if get(4, "bias") is not None else None)
            eps = module.eps if module is not None else resolve(get(7, "eps", 1e-5))
            kept = [1, xs[1]] + [1] * (len(xs) - 2)
            update = batch_norm_updates(node, module, get, xs[1], math.prod(xs) // xs[1])
            y = affine(normalized(x, kept, eps, "bn", update_statistics=update), weight, bias, kept, "bn")
        if plan["buffers"][y]["shape"] != list(dims):
            return view([y], name)
        emit("copy", [y], name)
        plan["steps"][-1]["view"] = True
        return name

    def lower_custom(node):
        from . import custom
        op = node.target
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
        for count in [*counts, *launch.get("workspace_sizes", ())]:
            offsets.append(total)
            total += -(-count // 4) * 4                    # keep every output 16-byte aligned
        if total > 2**28:
            fail(node, f"custom_op {op.name}: packed kernel outputs exceed the tensor storage limit")
        packed = len(offsets) > 1
        out = fresh("custom_outputs", [total]) if packed else buffer(node.name, output_specs[0]["shape"])
        for word in launch["args"]:
            if "out" in word:
                word["out"] = offsets[word["out"]] * 4
        plan.setdefault("custom_kernels", {})[kernel["entry"]] = {
            key: kernel[key] for key in ("ptx", "source", "kernel", "language", "params")}
        attrs = {"entry": kernel["entry"], "name": op.name, **launch,
                 "call": [list(item) for item in call]}
        custom.LIVE_OPS[kernel["entry"]] = op
        try:
            attrs["backward"] = custom_backward(op, node, call, inputs, input_specs, output_specs, offsets, counts)
        except custom.CustomOpError as error:
            fail(node, str(error))
        emit("custom", inputs, out, attrs)
        if not packed:
            return out
        from .kernels_coverage import normalize_index
        parts = []
        for j, (spec, offset, count) in enumerate(zip(output_specs, offsets, counts)):
            selected, index = normalize_index([total], (slice(offset, offset + count),))
            flat = emit("basic_slice", [out], fresh("custom_output", selected), {"index": index})
            parts.append(view([flat], buffer(f"{node.name}_{j}", spec["shape"])) if len(spec["shape"]) != 1
                         else flat)
        return parts[0] if hasattr(meta, "shape") else tuple(parts)

    def custom_backward(op, node, call, inputs, input_specs, output_specs, offsets, counts):
        from . import custom
        if op.backward is None:
            return None
        if op.backward == "derive":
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
            if len(output_specs) <= 1:
                return {"derive": region_id}
            return {"derive": region_id, "outputs": output_specs, "offsets": offsets, "counts": counts}
        backward = op.backward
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
                "grad_for": grad_for, "uses_outputs": uses_outputs,
                "outputs": output_specs, "offsets": offsets, "counts": counts}

    def _resolve_slice_arg(arg):
        if isinstance(arg, slice):
            return slice(resolve(arg.start), resolve(arg.stop), resolve(arg.step))
        if isinstance(arg, tuple):
            return tuple(_resolve_slice_arg(item) for item in arg)
        return resolve(arg)

    def _has_tensor_ref(obj):
        if isinstance(obj, str) and obj in plan["buffers"]:
            return True
        if isinstance(obj, (tuple, list)):
            return any(_has_tensor_ref(x) for x in obj)
        if isinstance(obj, dict):
            return any(_has_tensor_ref(v) for v in obj.values())
        return False

    def sort_indices(node, keys, dim, descending, name):
        from .kernels_sort import sort_geometry

        dims = plan["buffers"][keys]["shape"]
        try:
            axis, width, padded, rows, _ = sort_geometry(dims, dim)
        except ValueError as error:
            fail(node, str(error))
        if padded > MAX_CONSTANT_ELEMENTS:
            fail(node, "argsort axis exceeds the index seed size limit")
        seed = _register_constant(torch.arange(padded, dtype=torch.int64),
                                  CONSTANT_PREFIX + f"argsort_seed_{padded}", node)
        index_shape = [rows, padded]
        order = fresh("sort_seed", index_shape, "i64")
        if rows == 1:
            view([seed], order)
        else:
            emit("broadcast_to", [seed], order)
        attrs = {"dim": axis, "descending": descending}
        for level in range(1, padded.bit_length()):
            span = 1 << level
            for shift in reversed(range(level)):
                stride = 1 << shift
                stage = _register_constant(torch.tensor([span, stride], dtype=torch.int64),
                                           CONSTANT_PREFIX + f"argsort_stage_{span}_{stride}", node)
                order = emit("argsort_pass", [keys, order, stage], fresh("sort_indices", index_shape, "i64"), attrs)
        if axis == len(dims) - 1 and padded == width:
            view([order], name)
        else:
            emit("argsort_layout", [order], name, {"dim": axis})
        sort_orders[name] = keys, axis, descending
        return name

    def lower_index_select(node, source, index, axis, *, wrap_negative):
        from .kernels_indexing import index_select_axis

        src, ids = plan["buffers"][source], plan["buffers"][index]
        if wrap_negative and ids["dtype"] == "bool" and len(ids["shape"]) == 1 and index in plan.get("constants", {}):
            import base64

            if not 0 <= axis < len(src["shape"]) or ids["shape"] != [src["shape"][axis]]:
                fail(node, "a static Boolean mask must cover one complete input axis")
            mask = base64.b64decode(plan["constants"][index])
            positions = [i for i, selected in enumerate(mask) if selected]
            if not positions:
                fail(node, "a static Boolean mask must select at least one element")
            index = _register_constant(torch.tensor(positions, dtype=torch.int64),
                                       CONSTANT_PREFIX + node.name + "_mask", node)
            ids, wrap_negative = plan["buffers"][index], False
        elif wrap_negative and "oa_mask_length" in node.meta:
            length = node.meta["oa_mask_length"]
            prefix_shape = ids["shape"]
            rank = len(prefix_shape)
            size = math.prod(prefix_shape)
            if (axis != 0 or prefix_shape != src["shape"][:rank] or shape(node)[0] != length
                    or ids["dtype"] not in ("bool", "f32")):
                fail(node, "Boolean selection shape differs from its example profile")
            if rank > 1:
                flat_shape = [size, *src["shape"][rank:]]
                source = view([source], fresh("flattened_selection", flat_shape, src["dtype"]))
                src = plan["buffers"][source]
            key = index, length
            if key not in mask_indices:
                dims = [size]
                mask = (index if ids["dtype"] == "bool" else
                        emit("cast", [index], fresh("normalized_mask", prefix_shape, "bool")))
                if rank > 1:
                    mask = view([mask], fresh("flattened_mask", dims, "bool"))
                prefix = emit("cast", [mask], fresh("mask_counts", dims, "i64"))
                stride = 1
                while stride < dims[0]:
                    prefix = emit("mask_prefix_step", [prefix], fresh("mask_prefix", dims, "i64"),
                                  {"stride": stride})
                    stride *= 2
                mask_indices[key] = emit("masked_indices", [prefix], fresh("mask_indices", [length], "i64"))
            index, wrap_negative = mask_indices[key], False
            ids = plan["buffers"][index]
        if ids["dtype"] != "i64":
            fail(node, "index_select requires int64 indices")
        try:
            axis = index_select_axis(src["shape"], ids["shape"], axis)
        except ValueError as exc:
            fail(node, str(exc))
        dims = shape(node, int32_ok=True)
        expected = [*src["shape"][:axis], *ids["shape"], *src["shape"][axis + 1:]]
        if dims != expected:
            fail(node, "index_select output shape differs from shape propagation")
        width = src["shape"][axis]
        if index in {item["name"] for item in plan["inputs"]}:
            domain = {"name": index, "lower": -width if wrap_negative else 0, "upper": width}
            if domain not in plan.setdefault("index_domains", []):
                plan["index_domains"].append(domain)
        result = emit("index_select", [source, index], buffer(node.name, dims, dtype=src["dtype"]),
                      {"dim": axis, "wrap_negative": wrap_negative})
        if src["dtype"] == "i64" and len(src["shape"]) == 1 and sort_orders.get(index) == (source, 0, False):
            sorted_indices.add(result)
        return result

    def lower_static_index_pair(node, source, row_ids, col_ids, axis):
        import base64
        import struct

        specs = plan["buffers"]
        src = specs[source]
        dims = src["shape"]
        constants = plan.get("constants", {})
        if (axis < 0 or axis + 1 >= len(dims) or row_ids not in constants or col_ids not in constants
                or specs[row_ids]["dtype"] != "i64" or specs[col_ids]["dtype"] != "i64"
                or len(specs[row_ids]["shape"]) != 1 or specs[row_ids]["shape"] != specs[col_ids]["shape"]):
            fail(node, "paired indices require matching compile-time int64 vectors on adjacent axes")
        rows, cols = dims[axis:axis + 2]
        row_values, col_values = [struct.iter_unpack("<q", base64.b64decode(constants[i]))
                                  for i in (row_ids, col_ids)]
        flattened = []
        for (r,), (c,) in zip(row_values, col_values, strict=True):
            if not (-rows <= r < rows and -cols <= c < cols):
                fail(node, "paired index is out of bounds")
            flattened.append((r % rows) * cols + c % cols)
        indices = _register_constant(torch.tensor(flattened, dtype=torch.int64),
                                     CONSTANT_PREFIX + node.name + "_paired", node)
        merged = [*dims[:axis], rows * cols, *dims[axis + 2:]]
        flat_source = view([source], fresh("paired_indices", merged, src["dtype"]))
        return lower_index_select(node, flat_source, indices, axis, wrap_negative=False)

    def select_slice(name, key):
        from .kernels_coverage import normalize_index
        out, index = normalize_index(plan["buffers"][name]["shape"], key)
        return emit("basic_slice", [name], fresh("spectral_slice", out), {"index": index})

    def layout_permutation(node, before):
        rank = len(before)
        if not 2 <= rank <= 5:
            fail(node, "native transpose requires tensor rank two through five")
        op = "transpose" if node.target is torch.transpose else node.target
        if op == "t":
            if rank != 2:
                fail(node, "t() requires rank two")
            return [1, 0]
        if op == "permute":
            raw = resolve(node.args[1:])
            axes = list(raw[0]) if len(raw) == 1 and isinstance(raw[0], (tuple, list)) else list(raw)
            if any(type(ax) is not int or not -rank <= ax < rank for ax in axes):
                fail(node, "invalid permutation axis")
            axes = [ax % rank for ax in axes]
            if sorted(axes) != list(range(rank)):
                fail(node, "invalid tensor permutation")
            return axes
        a = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim0"))
        b = resolve(node.args[2] if len(node.args) > 2 else node.kwargs.get("dim1"))
        if type(a) is not int or type(b) is not int or not -rank <= a < rank or not -rank <= b < rank:
            fail(node, "transpose dimensions must identify existing axes")
        axes = list(range(rank))
        axes[a % rank], axes[b % rank] = axes[b % rank], axes[a % rank]
        return axes

    def reduction_geometry(node, before, output):
        dim = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim"))
        keepdim = resolve(node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False))
        if type(keepdim) is not bool:
            fail(node, "reduction keepdim must be a static Boolean")
        rank = len(before)
        raw_axes = (tuple(range(rank)) if dim is None else (dim,) if type(dim) is int else dim)
        if not isinstance(raw_axes, (tuple, list)) or any(type(i) is not int for i in raw_axes):
            fail(node, "reduction dimensions must be static integer axes")
        if not raw_axes:
            raw_axes = tuple(range(rank))
        if rank == 0:
            if tuple(raw_axes) not in ((), (0,), (-1,)):
                fail(node, "invalid scalar reduction axis")
            axes = ()
        else:
            if any(not -rank <= i < rank for i in raw_axes) or len({i % rank for i in raw_axes}) != len(raw_axes):
                fail(node, "reduction axes must be distinct and in range")
            axes = tuple(sorted(i % rank for i in raw_axes))
        kept = [1 if i in axes else n for i, n in enumerate(before)]
        expected = kept if keepdim else [n for i, n in enumerate(before) if i not in axes]
        if output != expected:
            fail(node, "reduction output disagrees with normalized axes")
        return axes, kept

    def split_complex(packed, dims):
        flat_dims = [math.prod(dims), 2]
        if plan["buffers"][packed]["shape"] != flat_dims:
            packed = view([packed], fresh("complex_pairs", flat_dims))
        return ComplexValue(*(view([select_slice(packed, (slice(None), i))], fresh("complex_lane", dims))
                              for i in (0, 1)))

    def pack_complex(value, count):
        columns = [view([v], fresh("paired_lane", [count, 1])) for v in (value.real, value.imag)]
        return emit("concat", columns, fresh("paired_flat", [count, 2]), {"axis": 1})

    def lower_diagonal_embedding(node, source, output):
        from .kernels_diagonal import diagonal_shape

        kwargs = node.kwargs
        if len(node.args) > 4 or set(kwargs) - {"input", "offset", "dim1", "dim2"}:
            fail(node, "diagonal embedding requires static axes and offset")
        attrs = {name: resolve(node.args[i] if i < len(node.args) else kwargs.get(name, default))
                 for i, (name, default) in enumerate((("offset", 0), ("dim1", -2), ("dim2", -1)), 1)}
        try:
            declared = diagonal_shape(plan["buffers"][source]["shape"], **attrs)
        except ValueError as exc:
            fail(node, str(exc))
        if list(declared) != plan["buffers"][output]["shape"]:
            fail(node, "diagonal shape disagrees with its axes and offset")
        return emit("diagonal_embed", [source], output, attrs)

    def lower_stack(node, inputs, output):
        dims, dtype = plan["buffers"][output]["shape"], plan["buffers"][output]["dtype"]
        first_shape = plan["buffers"][inputs[0]]["shape"]
        if any(plan["buffers"][t]["shape"] != first_shape or plan["buffers"][t]["dtype"] != dtype for t in inputs):
            fail(node, "torch.stack requires matching operand shapes and dtypes")
        axis = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0))
        if type(axis) is not int or not -len(dims) <= axis < len(dims) or not 1 <= len(dims) <= 8:
            fail(node, "torch.stack requires rank 1..8 output and constant valid dim")
        axis %= len(dims)
        if len(inputs) == 1:
            return view(inputs, output)
        if len(dims) <= 5:
            single_shape = [*first_shape[:axis], 1, *first_shape[axis:]]
            expanded = [view([t], fresh("stack_item", single_shape, dtype=dtype)) for t in inputs]
            return emit("concat", expanded, output, {"axis": axis})
        leading, trailing = math.prod(first_shape[:axis]), math.prod(first_shape[axis:])
        packed = [view([t], fresh("stack_item", [leading, 1, trailing], dtype=dtype)) for t in inputs]
        joined = emit("concat", packed, fresh("stack_join", [leading, len(inputs), trailing], dtype=dtype), {"axis": 1})
        return view([joined], output)

    def lower_svd(node):
        from .kernels_svd import svd_geometry

        args, kwargs = node.args, node.kwargs
        if (model.training or math_mode != "fp32" or len(args) > 2
                or set(kwargs) - {"A", "full_matrices", "driver", "out"}
                or kwargs.get("driver") is not None or kwargs.get("out") is not None
                or type(resolve(args[1] if len(args) > 1 else kwargs.get("full_matrices", True))) is not bool):
            fail(node, "SVD requires FP32 inference, fixed options and no driver or out=")
        arg = args[0] if args else kwargs.get("A")
        operand = resolve(arg)
        complex_input = isinstance(operand, ComplexValue)
        source = operand.real if complex_input else tensor(arg, node)
        require_f32(source, node)
        dims = plan["buffers"][source]["shape"]
        try:
            width, batch, packed_width = svd_geometry(dims)
        except ValueError as error:
            fail(node, str(error))
        imag = operand.imag if complex_input else emit("fill", [], fresh("svd_zero_imag", dims), {"value": 0.0})
        packed = emit("jacobi_svd", [source, imag], fresh("svd_packed", [batch, packed_width]))
        matrix = width * width
        u_re, u_im, singular, vh_re, vh_im = [
            view([select_slice(packed, (slice(None), slice(start, start + length)))], fresh("svd_part", target))
            for start, length, target in (
                (0, matrix, dims), (matrix, matrix, dims), (2 * matrix, width, dims[:-1]),
                (2 * matrix + width, matrix, dims), (3 * matrix + width, matrix, dims))]
        return (ComplexValue(u_re, u_im), singular, ComplexValue(vh_re, vh_im)) if complex_input else (u_re, singular, vh_re)

    def lower_spectral_node(node):
        from .einsum import einsum_arguments, lower_einsum
        from .kernels_coverage import normalize_index

        target = node.target
        args = node.args
        first = resolve(args[0]) if args else None
        dims = shape(node, complex_ok=True)

        def fill(dims, value=0.0):
            return emit("fill", [], fresh("fft_fill", dims), {"value": value})

        def parts(value):
            if not isinstance(value, ComplexValue):
                fail(node, "expected a captured complex64 operand")
            return value.real, value.imag

        if target in real_fft:
            if math_mode != "fp32" or set(node.kwargs) - {"input", "s", "dim", "norm"}:
                fail(node, "real Fourier transforms require FP32 math and static arguments")
            inverse, default_axes = real_fft[target]
            first = resolve(args[0] if args else node.kwargs.get("input"))
            real_input = parts(first)[0] if inverse else first
            if not isinstance(real_input, str) or plan["buffers"][real_input]["dtype"] != "f32":
                fail(node, "Fourier transform expects FP32 or paired complex64 values")
            source = plan["buffers"][real_input]["shape"]
            sizes = resolve(args[1] if len(args) > 1 else node.kwargs.get("s"))
            axes = resolve(args[2] if len(args) > 2 else node.kwargs.get("dim", default_axes))
            norm = resolve(args[3] if len(args) > 3 else node.kwargs.get("norm")) or "backward"
            rank = len(source)
            if axes is None:
                count = len(sizes) if isinstance(sizes, (tuple, list)) else rank
                axes = list(range(rank - count, rank))
            if (not isinstance(axes, (tuple, list)) or not 1 <= len(axes) <= 3
                    or any(type(axis) is not int or not -rank <= axis < rank for axis in axes)
                    or norm not in ("backward", "forward", "ortho")):
                fail(node, "Fourier transform requires one to three fixed axes and a supported norm")
            axes = [axis % rank for axis in axes]
            full = dims if inverse else source
            if (len(set(axes)) != len(axes) or any(not 1 <= full[axis] <= 64 for axis in axes)
                    or (sizes is not None and (not isinstance(sizes, (list, tuple))
                        or len(sizes) != len(axes) or any(type(size) is not int or size not in (-1, full[axis])
                                                        for size, axis in zip(sizes, axes, strict=True))))):
                fail(node, "Fourier transform supports static lengths up to 64 without truncation or padding")
            half = list(full)
            half[axes[-1]] = half[axes[-1]] // 2 + 1
            if (source if inverse else dims) != half:
                fail(node, "Fourier spectrum shape differs from the declared real shape")
            return transform(torch, first, source, dims, axes, norm, inverse=inverse, emit=emit,
                             reshape=view, reserve=fresh, register=lambda a, k: _register_constant(
                                 a, CONSTANT_PREFIX + k, node))
        if target is scratch_zeros:
            return ComplexValue(fill(dims), fill(dims)) if len(args) > 1 and args[1] else fill(dims)
        if target is slice_replace:
            selected, index = normalize_index(dims, _resolve_slice_arg(args[2]))
            replacement = resolve(args[1])
            if any(item is None or isinstance(item, list) and item[1] != 1 for item in index):
                fail(node, "scratch updates require static indices and contiguous slices")
            spans = [(item, 1) if type(item) is int else (item[0], item[2]) for item in index]
            view_shape = [count for _, count in spans]
            padding = [[start, length - start - count] for length, (start, count) in zip(dims, spans, strict=True)]
            if isinstance(first, ComplexValue):
                before, rhs = parts(first), parts(replacement)
            else:
                before = [tensor(args[0], node)]
                require_f32(before[0], node)
                rhs = [tensor(args[1], node) if isinstance(replacement, str) else fill(selected, scalar(replacement, node))]
            if any(plan["buffers"][value]["shape"] != selected or plan["buffers"][value]["dtype"] != "f32" for value in rhs):
                fail(node, "scratch update requires an exact FP32 slice shape")
            attrs = {"padding": padding, "value": 0.0}
            mask = emit("pad", [fill(view_shape, 1.0)], fresh("write_mask", dims), attrs)
            results = []
            for previous, component in zip(before, rhs, strict=True):
                if view_shape != selected:
                    component = view([component], fresh("update_row", view_shape))
                after = emit("pad", [component], fresh("update_patch", dims), attrs)
                results.append(emit("select", [mask, after, previous], fresh("scratch_update", dims)))
            return ComplexValue(*results) if isinstance(first, ComplexValue) else results[0]
        if target is torch.complex:
            if node.kwargs.get("out") is not None:
                fail(node, "out= mutation is unsupported")
            real = tensor(args[0] if args else node.kwargs.get("real"), node)
            imag = tensor(args[1] if len(args) > 1 else node.kwargs.get("imag"), node)
            if any(plan["buffers"][part]["shape"] != dims or plan["buffers"][part]["dtype"] != "f32"
                   for part in (real, imag)):
                fail(node, "complex requires equal-shaped FP32 components")
            return ComplexValue(real, imag)
        if target is torch.view_as_complex:
            if not isinstance(first, str) or plan["buffers"][first]["dtype"] != "f32":
                fail(node, "view_as_complex expects a contiguous paired FP32 tensor")
            return split_complex(first, dims)
        if target is torch.view_as_real:
            if not isinstance(first, ComplexValue):
                fail(node, "view_as_real expects a captured complex64 operand")
            merged = pack_complex(first, math.prod(dims[:-1]))
            return view([merged], buffer(node.name, dims))
        if target is operator.getitem:
            key = _resolve_slice_arg(args[1])
            return ComplexValue(*(select_slice(name, key) for name in parts(first)))
        if target is getattr and len(args) == 2 and args[1] in ("real", "imag"):
            return parts(first)[int(args[1] == "imag")]
        if target in ("contiguous", "clone", "cfloat", "to"):
            if isinstance(first, ComplexValue):
                return first
            if target in ("cfloat", "to"):
                real = tensor(args[0], node)
                if plan["buffers"][real]["dtype"] != "f32":
                    real = emit("cast", [real], fresh("complex_real_cast", dims))
                return ComplexValue(real, fill(dims))
            fail(node, "complex copy requires a complex64 operand")
        if target is torch.zeros_like and not node.kwargs:
            return ComplexValue(fill(dims), fill(dims))
        if target in ("reshape", "view", "flatten", "unsqueeze", "squeeze", torch.reshape, torch.flatten):
            return ComplexValue(*(view([part], fresh("complex_view", dims)) for part in parts(first)))
        if target in ("transpose", "permute", "t", torch.transpose):
            axes = layout_permutation(node, plan["buffers"][parts(first)[0]]["shape"])
            return ComplexValue(*(emit("permute", [part], fresh("complex_permute", dims), {"axes": axes})
                                  for part in parts(first)))
        if target == "conj":
            real, imag = parts(first)
            neg = emit("mul", [imag], fresh("complex_conjugate", dims), {"scalar": -1.0})
            return ComplexValue(real, neg)
        if target in (operator.mul, torch.mul, "mul"):
            if node.kwargs.get("out") is not None:
                fail(node, "complex products do not support out= mutation")
            first = first if args else resolve(node.kwargs.get("input"))
            second = resolve(args[1] if len(args) > 1 else node.kwargs.get("other"))
            product = "broadcast_mul"
            if not isinstance(first, ComplexValue) or not isinstance(second, ComplexValue):
                pair, factor = (first, second) if isinstance(first, ComplexValue) else (second, first)
                re, im = parts(pair)
                factor = as_operand(factor, dims, "complex_factor", node)
                return ComplexValue(emit(product, [re, factor], fresh("complex_real", dims)),
                                    emit(product, [im, factor], fresh("complex_imag", dims)))
            ar, ai = first.real, first.imag
            br, bi = second.real, second.imag
            ac = emit(product, [ar, br], fresh("complex_ac", dims))
            bd = emit(product, [ai, bi], fresh("complex_bd", dims))
            ad = emit(product, [ar, bi], fresh("complex_ad", dims))
            bc = emit(product, [ai, br], fresh("complex_bc", dims))
            neg_bd = emit("mul", [bd], fresh("complex_neg_bd", dims), {"scalar": -1.0})
            return ComplexValue(emit("add", [ac, neg_bd], fresh("complex_real", dims)),
                                emit("add", [ad, bc], fresh("complex_imag", dims)))
        if target in ("sum", torch.sum):
            re, im = parts(first if args else resolve(node.kwargs.get("input")))
            if node.kwargs.get("dtype") not in (None, torch.complex64) or node.kwargs.get("out") is not None:
                fail(node, "complex sums require complex64 without out= mutation")
            _, kept = reduction_geometry(node, plan["buffers"][re]["shape"], dims)
            reduced = [emit("sum_to", [part], fresh("complex_sum", kept)) for part in (re, im)]
            return ComplexValue(*(view([part], fresh("complex_reduced", dims)) for part in reduced))
        if target is torch.stack:
            tensors = first if args else resolve(node.kwargs.get("tensors"))
            if not isinstance(tensors, (tuple, list)) or not tensors or node.kwargs.get("out") is not None:
                fail(node, "complex stack requires tensor operands without out= mutation")
            components = zip(*(parts(value) for value in tensors), strict=True)
            return ComplexValue(*(lower_stack(node, list(items), fresh("complex_stack", dims)) for items in components))
        if target in (torch.diag_embed, "diag_embed"):
            value = first if args else resolve(node.kwargs.get("input"))
            return ComplexValue(*(lower_diagonal_embedding(node, part, fresh("complex_diagonal", dims))
                                  for part in parts(value)))
        if target in (torch.einsum, torch.matmul, operator.matmul, torch.mm, "matmul"):
            if target is torch.einsum:
                operands, equation = einsum_arguments(args)
            else:
                if len(args) != 2 or node.kwargs:
                    fail(node, "complex matrix multiplication requires two positional matrix operands")
                operands, equation = args, "...ij,...jk->...ik"
            if len(operands) != 2:
                fail(node, "complex contraction requires two tensor operands")
            ar, ai = parts(resolve(operands[0]))
            br, bi = parts(resolve(operands[1]))

            def contract(left, right):
                out = fresh("spectral_contract", dims)
                lower_einsum(equation, [left, right], out, plan["buffers"], emit, view, fresh, math_mode=math_mode)
                return out

            neg_ii = emit("mul", [contract(ai, bi)], fresh("spectral_neg", dims), {"scalar": -1.0})
            real = emit("add", [contract(ar, br), neg_ii], fresh("spectral_real", dims))
            imag = emit("add", [contract(ar, bi), contract(ai, br)], fresh("spectral_imag", dims))
            return ComplexValue(real, imag)
        fail(node, "unsupported complex tensor operation")

    input_index = 0
    for node in traced.graph.nodes:
        if node.op == "placeholder":
            if input_index < len(example_inputs):
                dtype = node.meta["tensor_meta"].dtype
                dims = shape(node, complex_ok=True)
                if dtype == torch.complex64:
                    name = buffer(node.name, [math.prod(dims), 2])
                    plan["inputs"].append({"name": name, **plan["buffers"][name]})
                    plan.setdefault("complex_inputs", {})[name] = dims
                    values[node] = split_complex(name, dims)
                else:
                    name = buffer(node.name, dims, {torch.float32:"f32", torch.int64:"i64", torch.bool:"bool"}[dtype])
                    plan["inputs"].append({"name": name, **plan["buffers"][name]})
                    values[node] = name
                input_index += 1
            elif node.args:
                constants[node] = node.args[0]
            else:
                fail(node, "all model arguments must be supplied tensor inputs")
            continue
        if node.op == "call_function" and getattr(node.target, "__module__", "") == "torch.fx._symbolic_trace":
            continue
        if node.op == "get_attr":
            name = parameter(node.target, node)
            meta = node.meta.get("tensor_meta")
            values[node] = (split_complex(name, shape(node, complex_ok=True))
                            if getattr(meta, "dtype", None) == torch.complex64 else name)
            continue
        if node.op == "output":
            plan["output_structure"] = structure(node.args[0])
            continue
        if node.op == "call_function" and node.target is torch.randn:
            rng_salt += 1
            values[node] = emit(NORMAL_OP, [], buffer(node.name, shape(node)), {"seed": seed, "op_salt": rng_salt})
            continue
        meta = node.meta.get("tensor_meta")
        if node.target is torch.linalg.svd:
            values[node] = lower_svd(node)
            continue
        tuple_index = node.target is operator.getitem and isinstance(resolve(node.args[0]), (tuple, list))
        if not tuple_index and (node.target in spectral_functions or getattr(meta, "dtype", None) == torch.complex64
                or (node.target is getattr and isinstance(resolve(node.args[0]), ComplexValue))):
            try:
                values[node] = lower_spectral_node(node)
            except ModelGraphError:
                raise
            except ValueError as error:
                fail(node, str(error))
            continue
        # Shape-only nodes become CPU specialization constants, never kernels.
        if node.op == "call_method" and node.target in ("size", "dim"):
            src = tensor(node.args[0], node)
            dims = plan["buffers"][src]["shape"]
            constants[node] = (len(dims) if node.target == "dim" else
                               (tuple(dims) if len(node.args) == 1 else dims[resolve(node.args[1])]))
            continue
        if node.op == "call_function" and node.target is getattr:
            if len(node.args) == 2 and node.args[1] == "real":
                values[node] = tensor(node.args[0], node)
                continue
            if len(node.args) != 2 or node.args[1] not in ("shape", "ndim"):
                fail(node, "only tensor shape/ndim attributes are supported")
            dims = plan["buffers"][tensor(node.args[0], node)]["shape"]
            constants[node] = tuple(dims) if node.args[1] == "shape" else len(dims)
            continue
        if node.op == "call_function" and node.target is operator.getitem:
            source = resolve(node.args[0])
            if isinstance(source, str):
                from .kernels_coverage import normalize_index
                src_dtype = plan["buffers"][source]["dtype"]
                if src_dtype not in ("f32", "i64", "bool"):
                    fail(node, "basic tensor slicing requires FP32, int64 or Boolean input")
                key = _resolve_slice_arg(node.args[1])
                if isinstance(key, (tuple, list)):
                    parts = key if isinstance(key, tuple) else (key,)
                    key = tuple(
                        _register_constant(torch.tensor(part, dtype=torch.int64),
                                           f"{CONSTANT_PREFIX}{node.name}_indices_{i}", node)
                        if isinstance(part, list) and part and all(type(v) is int for v in part) else part
                        for i, part in enumerate(parts)
                    )
                if _has_tensor_ref(key):
                    parts = key if isinstance(key, tuple) else (key,)
                    indexed = [i for i, part in enumerate(parts) if _has_tensor_ref(part)]
                    # x[batch, ids] first selects a static prefix, then
                    # applies the ordinary checked vector selection.
                    if (len(indexed) == 1 and indexed[0] > 0 and all(type(v) is int for v in parts[:indexed[0]])):
                        prefix, parts = parts[:indexed[0]], parts[indexed[0]:]
                        try:
                            selected, spec = normalize_index(plan["buffers"][source]["shape"], prefix)
                        except ValueError as error:
                            fail(node, str(error))
                        source = emit("basic_slice", [source], fresh("indexed_prefix", selected, src_dtype),
                                      {"index": spec})
                        indexed = [0]
                    if (len(indexed) not in (1, 2) or sum(part is Ellipsis for part in parts) > 1
                            or any(i not in indexed and part is not Ellipsis and part != slice(None)
                                   for i, part in enumerate(parts))):
                        fail(node, "tensor indexing supports one integer vector with full slices and an optional ellipsis")
                    axis = indexed[0]
                    index = tensor(parts[axis], node)
                    if len(indexed) == 2:
                        if indexed[1] != indexed[0] + 1:
                            fail(node, "paired indices require adjacent axes")
                        col_ids = tensor(parts[indexed[1]], node)
                    if any(part is Ellipsis for part in parts[:axis]):
                        axis += len(plan["buffers"][source]["shape"]) - len(parts)
                    if len(indexed) == 2:
                        values[node] = lower_static_index_pair(node, source, index, col_ids, axis)
                    else:
                        values[node] = lower_index_select(node, source, index, axis, wrap_negative=True)
                    continue
                try:
                    selected, index = normalize_index(plan["buffers"][source]["shape"], key)
                except ValueError as error:
                    fail(node, str(error))
                name = buffer(node.name, selected, dtype=src_dtype)
                emit("basic_slice", [source], name, {"index": index})
                values[node] = name
                continue
            try:
                picked = source[resolve(node.args[1])]
            except (TypeError, IndexError) as exc:
                fail(node, f"invalid specialized shape index: {exc}")
            if isinstance(picked, str) and picked in plan["buffers"]:
                values[node] = picked
            else:
                constants[node] = picked
            continue
        if (node.op == "call_function"
                and node.target in (operator.add, operator.sub, operator.mul, operator.floordiv,
                                    operator.mod, operator.truediv, math.prod, min, max)
                and node.meta.get("tensor_meta") is None):
            ra = resolve(node.args)
            rk = {k: resolve(v) for k, v in node.kwargs.items()}
            if not _has_tensor_ref(ra) and not _has_tensor_ref(rk):
                try:
                    constants[node] = node.target(*ra, **rk)
                except Exception as exc:
                    fail(node, f"static shape arithmetic failed: {exc}")
                continue

        module = traced.get_submodule(node.target) if node.op == "call_module" else None
        op = ("embedding_bag" if isinstance(module, torch.nn.EmbeddingBag) else
              "embedding" if isinstance(module, torch.nn.Embedding) else
              "linear" if isinstance(module, torch.nn.Linear) else
              "conv3d" if isinstance(module, torch.nn.Conv3d) else
              "conv2d" if isinstance(module, torch.nn.Conv2d) else
              "conv1d" if isinstance(module, torch.nn.Conv1d) else
              "conv_transpose2d" if isinstance(module, torch.nn.ConvTranspose2d) else
              "conv_transpose1d" if isinstance(module, torch.nn.ConvTranspose1d) else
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
              "mha" if isinstance(module, torch.nn.MultiheadAttention) else
              function_ops.get(node.target) if node.op == "call_function" else node.target)
        op = {"unsqueeze": "reshape", "squeeze": "reshape", "view_as": "reshape", "reshape_as": "reshape",
              "expand_as": "expand", "clip": "clamp", "bitwise_xor": "xor"}.get(op, op)
        if op == "mha":
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            q_in = tensor(get(0, "query"), node)
            k_in = tensor(get(1, "key"), node)
            v_in = tensor(get(2, "value"), node)
            key_padding_mask = get(3, "key_padding_mask")
            need_weights = resolve(get(4, "need_weights", True))
            attn_mask = get(5, "attn_mask")
            average_attn_weights = resolve(get(6, "average_attn_weights", True))
            is_causal = resolve(get(7, "is_causal", False))
            if (module.bias_k is not None or module.bias_v is not None or module.add_zero_attn
                    or type(need_weights) is not bool or type(average_attn_weights) is not bool
                    or type(is_causal) is not bool):
                fail(node, "MultiheadAttention supports standard QKV projections without bias_k/bias_v/add_zero_attn")
            if attn_mask is not None and is_causal:
                fail(node, "MultiheadAttention attn_mask and is_causal cannot both be set")
            E = module.embed_dim
            H = module.num_heads
            if E % H:
                fail(node, "MultiheadAttention embed_dim must divide by num_heads")
            D = E // H
            qs_in = plan["buffers"][q_in]["shape"]
            ks_in = plan["buffers"][k_in]["shape"]
            vs_in = plan["buffers"][v_in]["shape"]
            unbatched = len(qs_in) == 2
            if unbatched:
                if len(ks_in) != 2 or len(vs_in) != 2:
                    fail(node, "MultiheadAttention inputs must share rank")
                q_b = view([q_in], fresh("mha_qb", [1, *qs_in]))
                k_b = view([k_in], fresh("mha_kb", [1, *ks_in]))
                v_b = view([v_in], fresh("mha_vb", [1, *vs_in]))
            else:
                if len(qs_in) != 3 or len(ks_in) != 3 or len(vs_in) != 3:
                    fail(node, "MultiheadAttention requires rank-2 or rank-3 inputs")
                q_b, k_b, v_b = q_in, k_in, v_in
                if not module.batch_first:
                    q_b = emit("permute", [q_b], fresh("mha_qt", [qs_in[1], qs_in[0], qs_in[2]]), {"axes": [1, 0, 2]})
                    k_b = emit("permute", [k_b], fresh("mha_kt", [ks_in[1], ks_in[0], ks_in[2]]), {"axes": [1, 0, 2]})
                    v_b = emit("permute", [v_b], fresh("mha_vt", [vs_in[1], vs_in[0], vs_in[2]]), {"axes": [1, 0, 2]})
            def _mha_linear(src, w, b, out_dim, stem):
                ss = plan["buffers"][src]["shape"]
                m = math.prod(ss[:-1])
                x2 = view([src], fresh(stem + "_in", [m, ss[-1]]))
                o2 = fresh(stem + "_out", [m, out_dim])
                emit("linear", [x2, w] + ([] if b is None else [b]), o2, {"m": m, "n": out_dim, "k": ss[-1]})
                return view([o2], fresh(stem, [*ss[:-1], out_dim]))
            from .kernels_coverage import normalize_index
            if module._qkv_same_embed_dim:
                in_w = parameter(node.target + ".in_proj_weight", node)
                in_b = parameter(node.target + ".in_proj_bias", node) if module.in_proj_bias is not None else None
                if q_b == k_b == v_b:
                    qkv = _mha_linear(q_b, in_w, in_b, 3 * E, "mha_qkv")
                    B_d, L_d, _ = plan["buffers"][qkv]["shape"]
                    S_d = L_d
                    parts = []
                    for idx_p in range(3):
                        sel, idx_spec = normalize_index([B_d, L_d, 3 * E], (slice(None), slice(None), slice(idx_p * E, (idx_p + 1) * E)))
                        parts.append(emit("basic_slice", [qkv], fresh("mha_qkv_part", sel), {"index": idx_spec}))
                    qp, kp, vp = parts
                else:
                    w_slices, b_slices = [], []
                    for idx_p in range(3):
                        sel, idx_spec = normalize_index([3 * E, E], (slice(idx_p * E, (idx_p + 1) * E), slice(None)))
                        w_slices.append(emit("basic_slice", [in_w], fresh("mha_w", sel), {"index": idx_spec}))
                        if in_b is not None:
                            bsel, bidx = normalize_index([3 * E], (slice(idx_p * E, (idx_p + 1) * E),))
                            b_slices.append(emit("basic_slice", [in_b], fresh("mha_b", bsel), {"index": bidx}))
                        else:
                            b_slices.append(None)
                    qp = _mha_linear(q_b, w_slices[0], b_slices[0], E, "mha_q")
                    kp = _mha_linear(k_b, w_slices[1], b_slices[1], E, "mha_k")
                    vp = _mha_linear(v_b, w_slices[2], b_slices[2], E, "mha_v")
            else:
                wq = parameter(node.target + ".q_proj_weight", node)
                wk = parameter(node.target + ".k_proj_weight", node)
                wv = parameter(node.target + ".v_proj_weight", node)
                in_b = parameter(node.target + ".in_proj_bias", node) if module.in_proj_bias is not None else None
                b_slices = []
                for idx_p in range(3):
                    if in_b is not None:
                        bsel, bidx = normalize_index([3 * E], (slice(idx_p * E, (idx_p + 1) * E),))
                        b_slices.append(emit("basic_slice", [in_b], fresh("mha_b", bsel), {"index": bidx}))
                    else:
                        b_slices.append(None)
                qp = _mha_linear(q_b, wq, b_slices[0], E, "mha_q")
                kp = _mha_linear(k_b, wk, b_slices[1], E, "mha_k")
                vp = _mha_linear(v_b, wv, b_slices[2], E, "mha_v")
            B_d, L_d, _ = plan["buffers"][qp]["shape"]
            S_d = plan["buffers"][kp]["shape"][1]
            qh4 = emit("permute", [view([qp], fresh("mha_q4", [B_d, L_d, H, D]))], fresh("mha_qh", [B_d, H, L_d, D]), {"axes": [0, 2, 1, 3]})
            kh4 = emit("permute", [view([kp], fresh("mha_k4", [B_d, S_d, H, D]))], fresh("mha_kh", [B_d, H, S_d, D]), {"axes": [0, 2, 1, 3]})
            vh4 = emit("permute", [view([vp], fresh("mha_v4", [B_d, S_d, H, D]))], fresh("mha_vh", [B_d, H, S_d, D]), {"axes": [0, 2, 1, 3]})
            qv = view([qh4], fresh("mha_qv", [B_d * H, L_d, D]))
            kv = view([kh4], fresh("mha_kv", [B_d * H, S_d, D]))
            vv = view([vh4], fresh("mha_vv", [B_d * H, S_d, D]))
            kt = emit("permute", [kv], fresh("mha_kt", [B_d * H, D, S_d]), {"axes": [0, 2, 1]})
            scores = emit("bmm", [qv, kt], fresh("mha_scores", [B_d * H, L_d, S_d]))
            scaled = emit("mul", [scores], fresh("mha_scaled", [B_d * H, L_d, S_d]), {"scalar": D ** -0.5})
            sdims = [B_d, H, L_d, S_d]
            scored = view([scaled], fresh("mha_attn_scores", sdims))
            neg_inf = emit("fill", [], fresh("mha_ninf", []), {"value": "-inf"})
            neg_inf_b = emit("broadcast_to", [neg_inf], fresh("mha_ninf_b", sdims))
            if attn_mask is not None:
                am = tensor(attn_mask, node)
                am_spec = plan["buffers"][am]
                if am_spec["shape"] == [B_d * H, L_d, S_d]:
                    am = view([am], fresh("mha_attn_mask", sdims, dtype=am_spec["dtype"]))
                if plan["buffers"][am]["dtype"] == "bool":
                    am_f = as_operand(am, sdims, "mha_amask", node)
                    scored = emit("select", [am_f, neg_inf_b, scored], fresh("mha_amasked", sdims))
                else:
                    if plan["buffers"][am]["shape"] != sdims:
                        am = emit("broadcast_to", [am], fresh("mha_am_b", sdims))
                    scored = emit("broadcast_add", [scored, am], fresh("mha_amasked", sdims))
            if key_padding_mask is not None:
                kpm = tensor(key_padding_mask, node)
                kpm_dtype = plan["buffers"][kpm]["dtype"]
                kpm_4 = view([kpm], fresh("mha_kpm4", [B_d, 1, 1, S_d], dtype=kpm_dtype))
                if kpm_dtype == "bool":
                    kpm_f = as_operand(kpm_4, sdims, "mha_kpm", node)
                    scored = emit("select", [kpm_f, neg_inf_b, scored], fresh("mha_kpm_masked", sdims))
                else:
                    require_f32(kpm, node, "key padding mask requires Boolean or FP32 dtype")
                    scored = emit("broadcast_add", [scored, kpm_4], fresh("mha_kpm_masked", sdims))
            probs = emit("masked_softmax", [scored], fresh("mha_probs", sdims), {"causal": is_causal})
            if module.training and module.dropout > 0:
                if dropout == "error":
                    fail(node, "dropout with p>0 in training mode needs a device RNG that matches PyTorch; "
                               "call model.eval() for inference or set p=0")
                elif dropout == "rng":
                    rng_salt += 1
                    probs = emit("dropout_rng", [probs], fresh("mha_drop", sdims),
                                 {"p": float(module.dropout), "seed": int(seed), "op_salt": rng_salt})
            pv = view([probs], fresh("mha_pv", [B_d * H, L_d, S_d]))
            ov = emit("bmm", [pv, vv], fresh("mha_ov", [B_d * H, L_d, D]))
            ov4 = emit("permute", [view([ov], fresh("mha_ov4", [B_d, H, L_d, D]))], fresh("mha_ov4p", [B_d, L_d, H, D]), {"axes": [0, 2, 1, 3]})
            attn_flat = view([ov4], fresh("mha_attn", [B_d, L_d, E]))
            out_w = parameter(node.target + ".out_proj.weight", node)
            out_b = parameter(node.target + ".out_proj.bias", node) if module.out_proj.bias is not None else None
            out = _mha_linear(attn_flat, out_w, out_b, E, "mha_out")
            if unbatched:
                out = view([out], buffer(f"{node.name}_0", [L_d, E]))
            elif not module.batch_first:
                out = emit("permute", [out], buffer(f"{node.name}_0", [L_d, B_d, E]), {"axes": [1, 0, 2]})
            else:
                out = view([out], buffer(f"{node.name}_0", [B_d, L_d, E]))
            if need_weights:
                if average_attn_weights:
                    w_sum = emit("sum_to", [probs], fresh("mha_wsum", [B_d, 1, L_d, S_d]))
                    w_mean = emit("mul", [w_sum], fresh("mha_wmean", [B_d, 1, L_d, S_d]), {"scalar": 1.0 / H})
                    w_out = view([w_mean], buffer(f"{node.name}_1", [L_d, S_d] if unbatched else [B_d, L_d, S_d]))
                else:
                    w_out = view([probs], buffer(f"{node.name}_1", [H, L_d, S_d] if unbatched else [B_d, H, L_d, S_d]))
                values[node] = (out, w_out)
            else:
                values[node] = (out, None)
            continue
        if op in ("arange", "ones", "zeros", "full"):
            ra = resolve(node.args)
            rk = {k: resolve(v) for k, v in node.kwargs.items() if k != "device"}
            if _has_tensor_ref(ra) or _has_tensor_ref(rk):
                fail(node, f"{op} requires static shape and bound arguments")
            try:
                with torch.no_grad():
                    const_val = node.target(*ra, **rk, device="cpu")
            except Exception as exc:
                fail(node, f"{op} failed: {exc}")
            values[node] = _register_constant(const_val, CONSTANT_PREFIX + node.name, node)
            continue
        if op == "linear":
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            require_f32(x, node, "Linear requires FP32 input")
            if module is not None:
                w = parameter(node.target + ".weight", node)
                b = parameter(node.target + ".bias", node) if module.bias is not None else None
            else:
                w = tensor(node.args[1] if len(node.args) > 1 else node.kwargs.get("weight"), node)
                raw_bias = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
                b = tensor(raw_bias, node) if raw_bias is not None else None
            values[node] = linear(node, x, w, b)
            continue
        if op in ("chunk", "split", "unbind"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input", node.kwargs.get("tensor")), node)
            full = plan["buffers"][x]["shape"]
            if plan["buffers"][x]["dtype"] != "f32" or not 1 <= len(full) <= 5:
                fail(node, f"{op} requires FP32 rank one through five")
            dim_arg = 1 if op == "unbind" else 2
            axis = resolve(node.args[dim_arg] if len(node.args) > dim_arg else node.kwargs.get("dim", 0))
            if type(axis) is not int or not -len(full)<=axis<len(full):
                fail(node, f"{op} dimension must be static and in range")
            axis %= len(full)
            amount = resolve(node.args[1] if len(node.args)>1 else node.kwargs.get("chunks" if op=="chunk" else "split_size_or_sections", node.kwargs.get("split_size")))
            if op == "unbind":
                if full[axis] > 256:
                    fail(node, "unbind supports at most 256 outputs")
                sizes = [1] * full[axis]
            elif op == "chunk":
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
                selector = start if op == "unbind" else slice(start, start + length)
                key = tuple(selector if i == axis else slice(None) for i in range(len(full)))
                selected, index = normalize_index(full,key)
                parts.append(emit("basic_slice",[x],fresh("split",selected),{"index":index}))
                start += length
            values[node] = tuple(parts)
            continue
        if node.op == "call_function" and isinstance(node.target, CustomOp):
            values[node] = lower_custom(node)
            continue
        if op == "index_sum":
            from .kernels_indexing import index_select_axis
            messages, index = [tensor(v, node) for v in node.args[:2]]
            require_f32(messages, node)
            dims = shape(node)
            ids = plan["buffers"][index]
            if ids["dtype"] != "i64":
                fail(node, "indexed accumulation requires an int64 vector")
            try:
                axis = index_select_axis(dims, ids["shape"], resolve(node.args[2]))
            except ValueError as error:
                fail(node, str(error))
            if plan["buffers"][messages]["shape"] != [*dims[:axis], *ids["shape"], *dims[axis + 1:]]:
                fail(node, "indexed accumulation source shape mismatch")
            external = index in {v["name"] for v in plan["inputs"]}
            if external:
                domain = {"name": index, "lower": 0, "upper": dims[axis]}
                if domain not in plan.setdefault("index_domains", []):
                    plan["index_domains"].append(domain)
            kernel = "index_sum"
            if (not external and axis == 0 and len(dims) == 2 and dims[0] * ids["shape"][0] >= 1 << 20
                    and ids["shape"][0] <= MAX_CONSTANT_ELEMENTS):
                if index not in sorted_indices:
                    order = sort_indices(node, index, 0, False, fresh("index_sum_order", ids["shape"], "i64"))
                    attrs = {"dim": 0, "wrap_negative": False}
                    index = emit("index_select", [index, order], fresh("ordered_ids", ids["shape"], "i64"), attrs)
                    messages = emit("index_select", [messages, order],
                                    fresh("ordered_messages", plan["buffers"][messages]["shape"]), attrs)
                kernel = "index_sum_sorted"
            values[node] = emit(kernel, [messages, index], buffer(node.name, dims), {"dim": axis})
            continue
        if op == "scatter_add":
            from .kernels_indexing import gather_axis

            get = lambda i, key: node.args[i] if i < len(node.args) else node.kwargs.get(key)
            base, ids, messages = [tensor(get(i, key), node) for i, key in ((0, "input"), (2, "index"), (3, "src"))]
            require_f32(base, node)
            require_f32(messages, node)
            dims = plan["buffers"][base]["shape"]
            index = plan["buffers"][ids]
            if (get(4, "out") is not None or index["dtype"] != "i64"
                    or index["shape"] != plan["buffers"][messages]["shape"]):
                fail(node, "scatter_add requires matching int64 indices and FP32 contributions")
            try:
                axis = gather_axis(dims, index["shape"], resolve(get(1, "dim")))
            except ValueError as error:
                fail(node, str(error))
            if ids in {spec["name"] for spec in plan["inputs"]}:
                domain = {"name": ids, "lower": 0, "upper": dims[axis]}
                if domain not in plan.setdefault("index_domains", []):
                    plan["index_domains"].append(domain)
            values[node] = emit("scatter_add", [messages, ids, base], buffer(node.name, dims), {"dim": axis})
            continue
        if op == "index_select":
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            if get(3, "out") is not None:
                fail(node, "index_select requires an implicit output")
            values[node] = lower_index_select(node, tensor(get(0, "input"), node), tensor(get(2, "index"), node),
                                             resolve(get(1, "dim")), wrap_negative=False)
            continue
        if op in ("cumprod", "prod"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            require_f32(x, node)
            dims = plan["buffers"][x]["shape"]
            axis = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim"))
            dtype = resolve(node.kwargs.get("dtype"))
            if (type(axis) is not int or not -len(dims) <= axis < len(dims)
                    or dtype not in (None, torch.float32) or node.kwargs.get("out") is not None):
                fail(node, f"{op} requires a fixed axis and FP32 output")
            axis %= len(dims)
            if op == "cumprod":
                values[node] = emit("cumprod", [x], buffer(node.name, dims), {"dim": axis})
            else:
                scan = emit("cumprod", [x], fresh("product_scan", dims), {"dim": axis})
                terminal = select_slice(scan, tuple(-1 if i == axis else slice(None) for i in range(len(dims))))
                values[node] = view([terminal], buffer(node.name, shape(node)))
            continue
        if op == "any":
            arg = node.args[0] if node.args else node.kwargs.get("input")
            if set(node.kwargs) - {"input", "dim", "keepdim", "out"} or node.kwargs.get("out") is not None:
                fail(node, "any requires static dimensions and no out= mutation")
            name = tensor(arg, node)
            before = plan["buffers"][name]
            dims = shape(node)
            _, kept = reduction_geometry(node, before["shape"], dims)
            mask = (name if before["dtype"] == "bool" else
                    emit("cast", [name], fresh("any_mask", before["shape"], "bool")))
            truth = emit("from_bool", [mask], fresh("any_truth", before["shape"]))
            count = emit("sum_to", [truth], fresh("any_count", kept))
            if kept != dims:
                count = view([count], fresh("any_result", dims))
            values[node] = emit("cast", [count], buffer(node.name, dims, "bool"))
            continue
        if op == "boolean_guard":
            name = tensor(node.args[0], node)
            expected = resolve(node.args[1])
            if shape(node) or plan["buffers"][name]["dtype"] != "bool" or type(expected) is not bool:
                fail(node, "a Boolean branch guard requires a scalar mask and an observed truth value")
            values[node] = emit("boolean_guard", [name], buffer(node.name, [], "bool"), {"expected": expected})
            continue
        if op == "int":
            x = tensor(node.args[0], node)
            if len(node.args) != 1 or node.kwargs:
                fail(node, "Tensor.int requires the default memory format")
            kernel = "i64_narrow" if plan["buffers"][x]["dtype"] == "i64" else "cast"
            values[node] = emit(kernel, [x], buffer(node.name, shape(node, int32_ok=True), "i64"))
            continue
        if op == "detach":
            x = tensor(node.args[0], node)
            spec = plan["buffers"][x]
            values[node] = emit("detach", [x], buffer(node.name, spec["shape"], spec["dtype"]))
            continue
        if op == "argsort":
            get = lambda i, key, default=None: node.args[i] if i < len(node.args) else node.kwargs.get(key, default)
            keys = tensor(get(0, "input"), node)
            if plan["buffers"][keys]["dtype"] not in ("f32", "i64"):
                fail(node, "argsort requires FP32 or int64 keys")
            dims = plan["buffers"][keys]["shape"]
            descending, stable = resolve(get(2, "descending", False)), resolve(get(3, "stable", False))
            if type(descending) is not bool or type(stable) is not bool or node.kwargs.get("out") is not None:
                fail(node, "argsort requires fixed Boolean options and an implicit output")
            name = buffer(node.name, dims, "i64")
            values[node] = sort_indices(node, keys, resolve(get(1, "dim", -1)), descending, name)
            continue
        dims = shape(node)
        out_dtype_meta = {torch.float32: "f32", torch.int64: "i64", torch.bool: "bool"}[node.meta["tensor_meta"].dtype]
        if out_dtype_meta == "i64" and op in ("one_hot", "sub", "add", "mul", "xor", "abs", "remainder", "clamp"):
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            if node.kwargs.get("out") is not None or node.kwargs.get("alpha", 1) != 1:
                fail(node, "integer operations require default alpha without out= mutation")
            x = integer_operand(get(0, "input"), node)
            name = buffer(node.name, dims, "i64")
            if op == "one_hot":
                classes = resolve(get(1, "num_classes"))
                if type(classes) is not int or classes <= 0 or dims[-1] != classes:
                    fail(node, "one_hot requires a positive static class count")
                if x in {v["name"] for v in plan["inputs"]}:
                    domain = {"name": x, "lower": 0, "upper": classes}
                    if domain not in plan.setdefault("index_domains", []):
                        plan["index_domains"].append(domain)
                emit("one_hot", [x], name)
            elif op == "clamp":
                bounds = {"min": resolve(get(1, "min")), "max": resolve(get(2, "max"))}
                if any(type(v) is not int or not -(1 << 63) <= v < 1 << 63 for v in bounds.values()):
                    fail(node, "integer clamp requires static integer lower and upper bounds")
                emit("i64_clamp", [x], name, bounds)
            elif op == "remainder":
                divisor = resolve(get(1, "other"))
                if type(divisor) is not int or not 1 <= divisor < 2**63 or divisor & (divisor - 1):
                    fail(node, "int64 remainder requires a positive constant power-of-two divisor")
                emit("i64_remainder", [x], name, {"divisor": divisor})
            elif op == "abs":
                emit("i64_abs", [x], name)
            else:
                emit("i64_" + op, [x, integer_operand(get(1, "other"), node)], name)
            values[node] = name
            continue
        if op in ("to", "float", "long", "bool", "type_as", "gather", "argmax", "argmin"):
            buf_dtype = out_dtype_meta
        elif op in ("reshape", "view", "flatten", "contiguous", "clone", "transpose", "t", "permute",
                    "expand", "tril", "triu", "repeat", "repeat_interleave"):
            _src0 = resolve(node.args[0] if node.args else node.kwargs.get("input"))
            buf_dtype = plan["buffers"][_src0]["dtype"] if isinstance(_src0, str) and _src0 in plan["buffers"] else out_dtype_meta
        elif op in ("concat", "stack"):
            _raw_in = node.args[0] if node.args else node.kwargs.get("tensors")
            _first = resolve(_raw_in[0]) if isinstance(_raw_in, (tuple, list)) and _raw_in else None
            buf_dtype = plan["buffers"][_first]["dtype"] if isinstance(_first, str) and _first in plan["buffers"] else out_dtype_meta
        else:
            buf_dtype = "f32"
        name = buffer(node.name, dims, dtype=buf_dtype)
        if op in _MASK_OPS:
            values[node] = lower_mask(op, node, dims, name)
            continue
        if op in ("conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d"):
            values[node] = lower_convolution(op, node, module, dims, name)
            continue
        if op in ("rms_norm", "group_norm", "instance_norm") or (
                op == "batch_norm" and ((module.training or not module.track_running_stats) if module is not None
                                        else resolve(node.args[5] if len(node.args) > 5 else node.kwargs.get("training", False)))):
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
                if (not allow_inplace
                        and (node.kwargs.get("inplace", False) or len(node.args) > 1 and node.args[1]
                             or isinstance(module, torch.nn.SiLU) and module.inplace)):
                    fail(node, "in-place SiLU is unsupported")
                sigmoid = emit("sigmoid", [x], fresh("silu_sigmoid", dims))
                emit("mul", [x, sigmoid], name)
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
        if op in ("argmax", "argmin"):
            from .kernels_arg_extreme import arg_geometry, arg_partial_shape, split_arg_reduction

            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            spec = plan["buffers"][x]
            if (spec["dtype"] != "f32" or len(node.args) > 3 or node.kwargs.get("out") is not None
                    or set(node.kwargs) - {"input", "dim", "keepdim", "out"}):
                fail(node, f"{op} requires FP32 input without out= mutation")
            dim = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim"))
            keepdim = resolve(node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False))
            try:
                fibers, width, stride, expected = arg_geometry(spec["shape"], dim, keepdim)
            except ValueError as error:
                fail(node, str(error))
            if tuple(dims) != expected or buf_dtype != "i64":
                fail(node, f"{op} output disagrees with dim and keepdim")
            attrs = {"dim": dim, "keepdim": keepdim}
            if split_arg_reduction(fibers, width, stride):
                winners = fresh("arg_tile_winners", arg_partial_shape(fibers, width), dtype="i64")
                emit(op + "_partials", [x], winners, attrs)
                emit("arg_extreme_finish", [winners], name, {"width": width})
            else:
                emit(op, [x], name, attrs)
        elif op == "norm":
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            x = tensor(get(0, "input"), node)
            require_f32(x, node)
            xs = plan["buffers"][x]["shape"]
            p = resolve(get(1, "p", node.kwargs.get("ord")))
            dim = resolve(get(2, "dim"))
            keep = resolve(get(3, "keepdim", False))
            if (len(node.args) > 4 or set(node.kwargs) - {"input", "ord", "p", "dim", "keepdim", "dtype", "out"}
                    or node.kwargs.get("out") is not None or node.kwargs.get("dtype") not in (None, torch.float32)
                    or p not in (2, "fro", None) or type(keep) is not bool or not 1 <= len(xs) <= 4
                    or dim is not None and (type(dim) is not int or not -len(xs) <= dim < len(xs))):
                fail(node, "norm requires FP32 Euclidean length of a rank 1–4 tensor, with no dim or one static axis")
            if dim is None:
                x = view([x], fresh("norm_flat", [math.prod(xs)])) if len(xs) > 1 else x
                axis = 0
            else:
                axis = dim % len(xs)
            view([euclidean_length(x, axis)], name)
        elif op == "inverse":
            from .kernels_inverse import check_matrix_shape

            x = tensor(node.args[0] if node.args else node.kwargs.get("A", node.kwargs.get("input")), node)
            require_f32(x, node)
            if len(node.args) > 1 or set(node.kwargs) - {"input", "A", "out"} or node.kwargs.get("out") is not None:
                fail(node, "matrix inversion requires one FP32 input without out= mutation")
            try:
                check_matrix_shape(dims)
            except ValueError as exc:
                fail(node, str(exc))
            emit("matrix_inverse", [x], name)
        elif op == "normalize":
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            x = tensor(get(0, "input"), node)
            require_f32(x, node)
            p, axis, eps = resolve(get(1, "p", 2)), resolve(get(2, "dim", 1)), scalar(get(3, "eps", 1e-12), node)
            if (p != 2 or type(axis) is not int or not -len(dims) <= axis < len(dims)
                    or len(dims) > 4 or eps <= 0 or get(4, "out") is not None):
                fail(node, "normalize requires FP32 p=2, a fixed axis, positive epsilon and no out=")
            length = euclidean_length(x, axis % len(dims))
            safe = emit("clamp", [length], fresh("length_floor", plan["buffers"][length]["shape"]), {"min": eps})
            divisor = emit("broadcast_to", [safe], fresh("norm_divisor", dims))
            emit("divide", [x, divisor], name)
        elif op == "cdist":
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            a, b = tensor(get(0, "x1"), node), tensor(get(1, "x2"), node)
            require_f32(a, node)
            require_f32(b, node)
            left, right = plan["buffers"][a]["shape"], plan["buffers"][b]["shape"]
            mode = get(3, "compute_mode", "use_mm_for_euclid_dist_if_necessary")
            if (resolve(get(2, "p", 2)) != 2 or not 2 <= len(left) <= 3 or not 2 <= len(right) <= 3
                    or left[-1] != right[-1] or mode not in ("use_mm_for_euclid_dist_if_necessary",
                    "use_mm_for_euclid_dist", "donot_use_mm_for_euclid_dist")):
                fail(node, "cdist requires FP32 Euclidean distance on matrices or batched matrices")
            # Match PyTorch's two paths, including cancellation on coincident
            # rows. Replacing the MM path by direct subtraction changes zeros.
            if mode == "use_mm_for_euclid_dist" or (mode == "use_mm_for_euclid_dist_if_necessary"
                                                     and max(left[-2], right[-2]) > 25):
                if math_mode != "fp32":
                    fail(node, "matrix-based cdist requires FP32 matrix math")
                batch = math.prod(dims[:-2])
                m, n, width = left[-2], right[-2], left[-1]
                def augmented(x, xs, lhs):
                    size = [batch, xs[-2], width]
                    if xs != size:
                        x = emit("broadcast_to", [x], fresh("cdist_batch", size))
                    column = [*size[:-1], 1]
                    squares = emit("mul", [x, x], fresh("squares", size))
                    total = emit("sum_to", [squares], fresh("squared_norm", column))
                    ones = emit("fill", [], fresh("cdist_one", column), {"value": 1.0})
                    if lhs:
                        x = emit("mul", [x], fresh("cdist_neg", size), {"scalar": -2.0})
                    parts = [x, total, ones] if lhs else [x, ones, total]
                    return emit("concat", parts, fresh("cdist_augmented", [*size[:-1], width + 2]), {"axis": 2})
                av = augmented(a, left, True)
                bv = augmented(b, right, False)
                bt = emit("permute", [bv], fresh("cdist_transpose", [batch, width + 2, n]), {"axes": [0, 2, 1]})
                prod = emit("bmm", [av, bt], fresh("cdist_matrix", [batch, m, n]))
                distances = emit("clamp", [prod], fresh("distance_sq", [batch, m, n]), {"min": 0.0})
                view([distance_root(distances)], name)
            else:
                shape_diff = [*dims, left[-1]]
                if math.prod(shape_diff) > 2**28:
                    fail(node, "cdist pairwise differences exceed the native element limit")
                av = view([a], fresh("left_points", [*left[:-1], 1, left[-1]]))
                bv = view([b], fresh("right_points", [*right[:-2], 1, *right[-2:]]))
                neg = emit("mul", [bv], fresh("neg_points", plan["buffers"][bv]["shape"]), {"scalar": -1.0})
                diff = emit("broadcast_add", [av, neg], fresh("point_delta", shape_diff))
                view([euclidean_length(diff, len(shape_diff) - 1)], name)
        elif op in ("sum", "mean"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            xs = plan["buffers"][x]["shape"]
            if (plan["buffers"][x]["dtype"] != "f32" or len(xs) > 8
                    or node.kwargs.get("dtype") not in (None, torch.float32)):
                fail(node, "sum/mean requires FP32 input/output of rank zero through eight without dtype conversion")
            if len(node.args) > 3 or set(node.kwargs) - {"input", "dim", "keepdim", "dtype", "out"}:
                fail(node, "unsupported sum/mean argument")
            if node.kwargs.get("out") is not None:
                fail(node, "sum/mean out= mutation is unsupported")
            axes, kept = reduction_geometry(node, xs, dims)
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
        elif op == "grid_sample":
            from .spatial import grid_sample

            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            image, grid = tensor(get(0, "input"), node), tensor(get(1, "grid"), node)
            require_f32(image, node, "grid_sample requires FP32 image and grid")
            require_f32(grid, node, "grid_sample requires FP32 image and grid")
            source, coordinates = plan["buffers"][image]["shape"], plan["buffers"][grid]["shape"]
            align = resolve(get(4, "align_corners"))
            padding = resolve(get(3, "padding_mode", "zeros"))
            if (len(source) not in (4, 5) or len(coordinates) != len(source)
                    or coordinates[0] != source[0] or coordinates[-1] != len(source) - 2
                    or dims != [*source[:2], *coordinates[1:-1]]
                    or max(source[2:]) >= 2**23
                    or resolve(get(2, "mode", "bilinear")) != "bilinear"
                    or padding not in ("zeros", "border")
                    or not (align is None or type(align) is bool)):
                fail(node, "grid_sample requires fixed FP32 2D or 3D bilinear sampling with zeros or border padding")

            def index_constant(i):
                return _register_constant(torch.tensor(i, dtype=torch.int64), CONSTANT_PREFIX + f"int_{i}", node)

            grid_sample(image, grid, name, bool(align), padding, plan["buffers"], emit, view, fresh, index_constant)
        elif op == "gather":
            from .kernels_indexing import gather_axis
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            src, idx = tensor(get(0, "input"), node), tensor(get(2, "index"), node)
            source, indices = plan["buffers"][src], plan["buffers"][idx]
            if get(3, "sparse_grad", False) is not False or get(4, "out") is not None:
                fail(node, "gather requires dense gradients and an implicit output")
            if indices["dtype"] != "i64":
                fail(node, "gather indices must be int64")
            try:
                axis = gather_axis(source["shape"], indices["shape"], resolve(get(1, "dim")))
            except ValueError as exc:
                fail(node, str(exc))
            emit("gather", [src, idx], name, {"dim": axis})
            if idx in {v["name"] for v in plan["inputs"]}:
                domain = {"name": idx, "lower": 0, "upper": source["shape"][axis]}
                if domain not in plan.setdefault("index_domains", []):
                    plan["index_domains"].append(domain)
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
            require_f32(w, node, "embedding weight must be FP32")
            if plan["buffers"][x]["dtype"] != "i64":
                fail(node, "embedding indices must be int64")
            emit("embedding", [x, w], name)
            if x in {v["name"] for v in plan["inputs"]}:
                domain = {"name": x, "lower": 0, "upper": plan["buffers"][w]["shape"][0]}
                if domain not in plan.setdefault("index_domains", []):
                    plan["index_domains"].append(domain)
        elif op == "sdpa":
            get = lambda i, k, default=None: node.args[i] if len(node.args)>i else node.kwargs.get(k,default)
            q,k,v = [tensor(get(i,key),node) for i,key in enumerate(("query","key","value"))]
            mask = get(3,"attn_mask")
            dropout_p = resolve(get(4,"dropout_p",0.0))
            causal = resolve(get(5,"is_causal",False))
            scale_arg = resolve(get(6,"scale",None))
            enable_gqa = resolve(get(7,"enable_gqa",False))
            if type(causal) is not bool or type(enable_gqa) is not bool or not isinstance(dropout_p, (int, float)):
                fail(node,"SDPA dropout_p, is_causal and enable_gqa must be static")
            if dropout_p > 0 and dropout == "error":
                fail(node,"SDPA requires dropout_p=0 when model.dropout='error'")
            if mask is not None and causal: fail(node,"SDPA mask and is_causal cannot both be set")
            qs,ks,vs = [plan["buffers"][x]["shape"] for x in (q,k,v)]
            if (not 3<=len(qs)<=4 or len(ks)!=len(qs) or len(vs)!=len(qs)
                    or qs[-1]!=ks[-1] or ks[-2]!=vs[-2]):
                fail(node,"SDPA requires rank3/4 matching batch axes and compatible head dimensions")
            if enable_gqa and qs[:-2] != ks[:-2]:
                if len(qs) < 3 or qs[:-3] != ks[:-3] or ks[:-3] != vs[:-3] or ks[-3] != vs[-3] or qs[-3] % ks[-3]:
                    fail(node,"SDPA GQA requires query heads divisible by key/value heads with matching batch axes")
                ratio = qs[-3] // ks[-3]
                kh_dim = ks[-3]
                k5 = view([k], fresh("sdpa_k5", [*ks[:-3], kh_dim, 1, ks[-2], ks[-1]]))
                v5 = view([v], fresh("sdpa_v5", [*vs[:-3], kh_dim, 1, vs[-2], vs[-1]]))
                k5b = emit("broadcast_to", [k5], fresh("sdpa_kb", [*ks[:-3], kh_dim, ratio, ks[-2], ks[-1]]))
                v5b = emit("broadcast_to", [v5], fresh("sdpa_vb", [*vs[:-3], kh_dim, ratio, vs[-2], vs[-1]]))
                k = view([k5b], fresh("sdpa_kg", [*qs[:-2], ks[-2], ks[-1]]))
                v = view([v5b], fresh("sdpa_vg", [*qs[:-2], vs[-2], vs[-1]]))
                ks, vs = plan["buffers"][k]["shape"], plan["buffers"][v]["shape"]
            elif qs[:-2]!=ks[:-2] or ks[:-2]!=vs[:-2]:
                fail(node,"SDPA requires rank3/4 matching batch axes and compatible head dimensions")
            batch = math.prod(qs[:-2]); length,width,head=qs[-2],ks[-2],qs[-1]
            scale=scalar(head**-0.5 if scale_arg is None else scale_arg,node)
            qv=view([q],fresh("query",[batch,length,head]))
            kv=view([k],fresh("key",[batch,width,head]))
            vv=view([v],fresh("value",[batch,width,vs[-1]]))
            kt=emit("permute",[kv],fresh("kt",[batch,head,width]),{"axes":[0,2,1]})
            scores=emit("bmm",[qv,kt],fresh("scores",[batch,length,width]))
            scaled=emit("mul",[scores],fresh("scaled",[batch,length,width]),{"scalar":scale})
            # Keep original batch rank for mask broadcasting; views never reinterpret dtype.
            sdims=[*qs[:-2],length,width]
            scored=view([scaled],fresh("attention_scores",sdims))
            args = [scored]
            if mask is not None:
                mask_name = tensor(mask, node)
                mask_dtype = plan["buffers"][mask_name]["dtype"]
                if mask_dtype == "f32":
                    args = [emit("broadcast_add", [scored, mask_name], fresh("attention_masked", sdims))]
                    plan["contract"]["exceptional_values"] = (
                        "Additive SDPA masks may contain negative infinity. Other NaN/Inf and overflow are outside the contract."
                    )
                elif mask_dtype == "bool":
                    args.append(mask_name)
                else:
                    fail(node, "SDPA needs a Boolean mask or an FP32 additive mask")
            probs=emit("masked_softmax",args,fresh("probabilities",sdims),{"causal":causal})
            if dropout_p > 0 and dropout == "rng":
                rng_salt += 1
                probs = emit("dropout_rng", [probs], fresh("sdpa_drop", sdims),
                             {"p": float(dropout_p), "seed": int(seed), "op_salt": rng_salt})
            pv=view([probs],fresh("probabilities3",[batch,length,width]))
            ov=emit("bmm",[pv,vv],fresh("attention_output",[batch,length,vs[-1]]))
            view([ov],name)
        elif op == "concat":
            raw_inputs = node.args[0] if node.args else node.kwargs.get("tensors")
            if not isinstance(raw_inputs, (tuple, list)) or not raw_inputs:
                fail(node, "native concatenation requires at least one tensor operand")
            inputs = [tensor(x, node) for x in raw_inputs]
            if any(plan["buffers"][t]["dtype"] != buf_dtype for t in inputs):
                fail(node, "native concatenation requires matching operand dtypes")
            axis = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0))
            if type(axis) is not int or not -len(dims) <= axis < len(dims) or not 1 <= len(dims) <= 5:
                fail(node, "native concatenation requires rank one through five and a constant valid axis")
            if node.kwargs.get("out") is not None:
                fail(node, "concatenation out= mutation is unsupported")
            if len(inputs) == 1:
                emit("copy", inputs, name)
            else:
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
        elif op == "einsum":
            from .einsum import einsum_arguments, lower_einsum

            try:
                raw_operands, equation = einsum_arguments(node.args)
                operands = [tensor(operand, node) for operand in raw_operands]
                for operand in operands:
                    require_f32(operand, node, "einsum requires FP32 tensor operands")
                lower_einsum(equation, operands, name, plan["buffers"], emit, view, fresh, math_mode=math_mode)
            except ModelGraphError:
                raise
            except ValueError as exc:
                fail(node, str(exc))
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
                if type(dim) is not int or not -len(dims) <= dim < len(dims) or dtype is not None:
                    fail(node, "native softmax requires a static axis and unchanged FP32 dtype")
                axis = dim % len(dims)
                if axis != len(dims) - 1:
                    if len(dims) > 5:
                        fail(node, "non-last-axis softmax requires rank 2–5")
                    axes = [i for i in range(len(dims)) if i != axis] + [axis]
                    moved = [dims[i] for i in axes]
                    x = emit("permute", [x], fresh("softmax_axis", moved), {"axes": axes})
                    y = emit("softmax", [x], fresh("softmax_rows", moved))
                    emit("permute", [y], name, {"axes": [axes.index(i) for i in range(len(dims))]})
                    values[node] = name
                    continue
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
            for tname in tensors:
                require_f32(tname, node)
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
            if (not allow_inplace
                    and (node.kwargs.get("inplace", False) or positional_inplace
                         or isinstance(module, torch.nn.ReLU) and module.inplace)):
                fail(node, "in-place ReLU is unsupported")
            rx = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            require_f32(rx, node)
            emit("relu", [rx], name)
        elif op in ("reshape", "view", "flatten", "contiguous", "clone"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            if plan["buffers"][x]["dtype"] != buf_dtype:
                fail(node, "reshape/view/clone cannot change tensor dtype")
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
            axes = layout_permutation(node, before)
            if axes == list(range(len(before))):
                emit("copy", [x], name)
            elif len(before) == 2 and plan["buffers"][x]["dtype"] == "f32":
                emit("transpose2d", [x], name)
            else:
                emit("permute", [x], name, {"axes": axes})
        elif op in UNARY_LOWERINGS:
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            x = tensor(get(0, "input"), node)
            if (op != "expand" and plan["buffers"][x]["dtype"] != "f32") or node.kwargs.get("out") is not None:
                fail(node, f"{op} requires FP32 input without out= mutation")
            if not allow_inplace and (node.kwargs.get("inplace") or getattr(module, "inplace", False) and op != "dropout"):
                fail(node, f"in-place {op} is unsupported")
            def constant(value, label):
                value = resolve(value)
                if isinstance(value, str) and value in plan["buffers"]:
                    fail(node, f"{op} {label} must be a Python scalar, not a tensor")
                return None if value is None else scalar(value, node)
            if op in ("tanh", "exp", "log", "log1p", "log10", "cosh", "sinh", "acosh", "abs", "floor"):
                emit(op, [x], name)
            elif op == "pow":
                exponent = resolve(get(1, "exponent"))
                if isinstance(exponent, str) and exponent in plan["buffers"]:
                    import base64

                    encoded = plan.get("constants", {}).get(x)
                    if encoded is None or plan["buffers"][exponent]["dtype"] != "f32":
                        fail(node, "tensor pow exponent requires FP32 and a positive constant base")
                    base = torch.frombuffer(bytearray(base64.b64decode(encoded)), dtype=torch.float32)
                    if not bool((base > 0).all()):
                        fail(node, "tensor pow exponent requires a strictly positive constant base")
                    log_base = _register_constant(base.log().reshape(plan["buffers"][x]["shape"]),
                                                  CONSTANT_PREFIX + node.name + "_log_base", node)
                    scaled = emit("broadcast_mul", [log_base, exponent], fresh("pow_scaled", dims))
                    emit("exp", [scaled], name)
                else:
                    exponent = scalar(exponent, node)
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
                    if dropout == "error":
                        fail(node, "dropout with p>0 in training mode needs a device RNG that matches PyTorch; "
                                   "call model.eval() for inference or set p=0")
                    if dropout == "eval":
                        emit("copy", [x], name)
                    elif dropout == "rng":
                        rng_salt += 1
                        emit("dropout_rng", [x], name,
                             {"p": float(p), "seed": int(seed), "op_salt": rng_salt})
                else:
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
                    affine_targets = [node.target + "." + n if module.affine else None for n in ("weight", "bias")]
                    epsilon = module.eps
                    mean, var = [parameter(t, node) if s is not None else None for t, s in zip(targets, stats)]
                    mean, var = [state_versions.get(stat, stat) for stat in (mean, var)]
                    weight, bias = [parameter(t, node) if t else None for t in affine_targets]
                else:
                    mean, var = [tensor(get(i, k), node) if get(i, k) is not None else None
                                 for i, k in ((1, "running_mean"), (2, "running_var"))]
                    weight, bias = [tensor(get(i, k), node) if get(i, k) is not None else None
                                    for i, k in ((3, "weight"), (4, "bias"))]
                    training, epsilon = resolve(get(5, "training", False)), scalar(get(7, "eps", 1e-5), node)
                if training or mean is None or var is None or len(xs) < 2:
                    fail(node, "eval BatchNorm needs running mean and variance and rank-two or higher input")
                channel = [1, xs[1]] + [1] * (len(xs) - 2)
                as_channel = lambda value, stem: view([value], fresh(stem, channel))
                inverse = emit("rsqrt", [emit("add", [as_channel(var, "bn_var")], fresh("bn_var_eps", channel),
                                              {"scalar": float(epsilon)})], fresh("bn_inverse", channel))
                if weight is not None:
                    inverse = emit("mul", [inverse, as_channel(weight, "bn_weight")], fresh("bn_scale", channel))
                shift = emit("mul", [as_channel(mean, "bn_mean")], fresh("bn_negative_mean", channel), {"scalar": -1.0})
                if bias is None:
                    centered = emit("broadcast_add", [x, shift], fresh("bn_centered", xs))
                    emit("broadcast_mul", [centered, inverse], name)
                else:
                    emit("broadcast_center_affine", [x, inverse, as_channel(bias, "bn_bias"), shift], name)
            elif op == "adaptive_avg_pool2d":
                size = module.output_size if module is not None else resolve(get(1, "output_size"))
                xs = plan["buffers"][x]["shape"]
                if size not in (1, (1, 1), [1, 1]) or len(xs) not in (3, 4):
                    fail(node, "adaptive_avg_pool2d supports output_size 1 (global average pooling)")
                kept = [*xs[:-2], 1, 1]
                reduced = emit("sum_to", [x], fresh("pooled", kept))
                emit("mul", [reduced], name, {"scalar": 1 / (xs[-1] * xs[-2])})
        elif op == "pad":
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            x = tensor(get(0, "input"), node)
            xs = plan["buffers"][x]["shape"]
            raw_pad = resolve(get(1, "pad"))
            mode = resolve(get(2, "mode", "constant"))
            val = resolve(get(3, "value", 0.0))
            if val is None:
                val = 0.0
            if (plan["buffers"][x]["dtype"] != "f32" or mode != "constant"
                    or not isinstance(raw_pad, (tuple, list)) or len(raw_pad) % 2 != 0
                    or len(raw_pad) > 2 * len(xs) or not 1 <= len(xs) <= 5
                    or any(type(p) is not int or p < 0 for p in raw_pad)):
                fail(node, "F.pad requires FP32 rank 1..5 input with constant nonnegative even padding")
            padding = [[0, 0] for _ in xs]
            pairs = len(raw_pad) // 2
            for idx_p in range(pairs):
                padding[len(xs) - 1 - idx_p] = [raw_pad[2 * idx_p], raw_pad[2 * idx_p + 1]]
            emit("pad", [x], name, {"padding": padding, "value": scalar(val, node)})
        elif op in ("tril", "triu"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            xs = plan["buffers"][x]["shape"]
            diagonal = resolve(node.args[1] if len(node.args) > 1 else node.kwargs.get("diagonal", 0))
            if type(diagonal) is not int or not 2 <= len(xs) <= 5 or plan["buffers"][x]["dtype"] != buf_dtype:
                fail(node, f"{op} requires rank 2..5 tensor, matching dtype, and integer diagonal")
            emit(op, [x], name, {"diagonal": int(diagonal)})
        elif op == "stack":
            raw_inputs = node.args[0] if node.args else node.kwargs.get("tensors")
            if not isinstance(raw_inputs, (tuple, list)) or not raw_inputs:
                fail(node, "torch.stack requires at least one tensor operand")
            inputs = [tensor(t, node) for t in raw_inputs]
            lower_stack(node, inputs, name)
        elif op == "diag_embed":
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            require_f32(x, node)
            lower_diagonal_embedding(node, x, name)
        elif op == "repeat":
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            xs = plan["buffers"][x]["shape"]
            raw = resolve(node.args[1:])
            repeats = list(raw[0]) if len(raw) == 1 and isinstance(raw[0], (tuple, list)) else list(raw)
            if (any(type(r) is not int or r < 1 for r in repeats)
                    or len(repeats) < len(xs) or not 1 <= len(repeats) <= 5
                    or plan["buffers"][x]["dtype"] != buf_dtype):
                fail(node, "repeat requires positive integer factors of rank 1..5")
            src = x
            if len(repeats) > len(xs):
                src = view([x], fresh("repeat_pad", [1] * (len(repeats) - len(xs)) + xs, dtype=buf_dtype))
            emit("repeat", [src], name, {"repeats": repeats})
        elif op == "repeat_interleave":
            get = lambda i, k, default=None: node.args[i] if len(node.args) > i else node.kwargs.get(k, default)
            x = tensor(get(0, "input"), node)
            xs = plan["buffers"][x]["shape"]
            repeats = resolve(get(1, "repeats"))
            dim = resolve(get(2, "dim"))
            if (type(repeats) is not int or repeats < 1 or plan["buffers"][x]["dtype"] != buf_dtype):
                fail(node, "repeat_interleave requires positive integer repeats")
            if repeats == 1 and xs == dims:
                emit("copy", [x], name)
                plan["steps"][-1]["view"] = True
            elif dim is None:
                flat = view([x], fresh("ri_flat", [math.prod(xs), 1], dtype=buf_dtype))
                rep = emit("repeat", [flat], fresh("ri_rep", [math.prod(xs), repeats], dtype=buf_dtype),
                           {"repeats": [1, repeats]})
                view([rep], name)
            else:
                if type(dim) is not int or not -len(xs) <= dim < len(xs):
                    fail(node, "repeat_interleave dim must be static and in range")
                axis = dim % len(xs)
                pre = math.prod(xs[:axis]) if axis > 0 else 1
                post = math.prod(xs[axis + 1:]) if axis + 1 < len(xs) else 1
                v4 = view([x], fresh("ri_v", [pre, xs[axis], 1, post], dtype=buf_dtype))
                rep = emit("repeat", [v4], fresh("ri_rep", [pre, xs[axis], repeats, post], dtype=buf_dtype),
                           {"repeats": [1, 1, repeats, 1]})
                view([rep], name)
        elif op in ("to", "float", "long", "bool", "type_as"):
            x = tensor(node.args[0] if node.args else node.kwargs.get("input"), node)
            in_dtype = plan["buffers"][x]["dtype"]
            if in_dtype == out_dtype_meta:
                emit("copy", [x], name)
                plan["steps"][-1]["view"] = True
                if x in sorted_indices:
                    sorted_indices.add(name)
            else:
                emit("cast", [x], name)
        else:
            fail(node, "unsupported native model operation")
        values[node] = name
    if input_index != len(example_inputs) or not plan["outputs"]:
        raise ModelGraphError("capture input count differs from examples or produced no tensor output")
    if cpu_device_branches:
        plan["cpu_device_branches"] = True
    if output_key is not None and output_index is not None:
        raise ModelGraphError("specify at most one of output_key or output_index")
    if output_key is not None:
        struct = plan["output_structure"]
        if "dict" not in struct or output_key not in struct["dict"] or "tensor" not in struct["dict"][output_key]:
            raise ModelGraphError(f"model.output_key {output_key!r} is not a tensor entry in model output dict")
        plan["loss_output"] = struct["dict"][output_key]["tensor"]
    elif output_index is not None:
        struct = plan["output_structure"]
        items = struct.get("tuple", struct.get("list"))
        if items is None or not 0 <= output_index < len(items) or "tensor" not in items[output_index]:
            raise ModelGraphError(f"model.output_index {output_index!r} is not a valid tensor entry in model outputs")
        plan["loss_output"] = items[output_index]["tensor"]
    elif len(plan["outputs"]) == 1:
        plan["loss_output"] = plan["outputs"][0]
    if state_versions:
        plan["state_updates"] = state_versions
        # A derivative may need an earlier read of a running buffer after the
        # live buffer has advanced. Preserve such reads in this forward tape.
        state_ops = {"batch_norm_running", "batch_norm_counter"}
        read = {name for step in plan["steps"] if step["kernel"] not in state_ops for name in step["inputs"]}
        snapshots, copies = {}, []
        for name in state_versions:
            if name in read:
                spec = plan["buffers"][name]
                snapshot = fresh("state_snapshot", spec["shape"], dtype=spec["dtype"])
                snapshots[name] = snapshot
                copies.append({"kernel": "copy", "inputs": [name], "output": snapshot, "attrs": {}})
        for step in plan["steps"]:
            if step["kernel"] not in state_ops:
                step["inputs"] = [snapshots.get(name, name) for name in step["inputs"]]
        plan["steps"][:0] = copies
    updated = {id(owned_buffers[spec["target"]]) for spec in plan["parameters"] if spec["name"] in state_versions}
    for name, value in [*captured.named_parameters(), *captured.named_buffers()]:
        if id(owned_buffers.get(name)) in updated:
            continue
        if name not in before_state or not torch.equal(value.detach(), before_state[name].to(value.dtype)):
            raise ModelGraphError(f"{name}: model state mutation during capture is unsupported")
    if not any(step["kernel"] == "jacobi_svd" for step in plan["steps"]):
        _differentiate(plan, trainable)
    return plan


_MASK_OPS = frozenset({"lt", "le", "gt", "ge", "eq", "ne", "where", "masked_fill", "logical_not", "logical_and",
                       "logical_or", "sin", "cos", "zeros_like", "ones_like", "full_like"})
_NO_GRADIENT = frozenset({"lt", "le", "gt", "ge", "eq", "ne", "i64_compare", "i64_narrow", "logical_not", "from_bool", "cast", "detach",
                          "batch_norm_running"})

UNARY_LOWERINGS = frozenset({"tanh", "exp", "log", "log1p", "log10", "cosh", "sinh", "acosh", "abs", "floor", "pow", "clamp", "clamp_min", "clamp_max", "hardtanh",
                             "relu6", "leaky_relu", "softplus", "hardsigmoid", "hardswish", "dropout", "expand",
                             "adaptive_avg_pool2d", "max_pool2d", "avg_pool2d", "batch_norm"})
# Pointwise ops whose derivative kernel takes (upstream, forward input).
_INPUT_DERIVATIVES = frozenset({"abs", "clamp", "leaky_relu", "softplus", "gelu_erf", "pow"})


def _differentiate(plan, trainable):
    """Reverse the lowered native operations, with explicit sum nodes at joins."""
    grads, steps, seeds = {}, [], {}
    serial = 0

    def fresh(stem, shape, dtype="f32"):
        nonlocal serial
        serial += 1
        name = f"_oa_grad_{stem}_{serial}"
        while name in plan["buffers"]:
            serial += 1
            name = f"_oa_grad_{stem}_{serial}"
        plan["buffers"][name] = {"shape": list(shape), "dtype": dtype}
        return name

    def emit(op, args, shape, attrs=None, *, dtype="f32"):
        name = fresh(op, shape, dtype)
        steps.append({"kernel": op, "inputs": list(args), "output": name, "attrs": attrs or {}})
        return name

    def accumulate(name, value):
        if name in grads:
            grads[name] = emit("add", [grads[name], value], plan["buffers"][name]["shape"])
        else:
            grads[name] = value

    def convolution_weight_gradient(gradient, image, shape, attrs):
        from .kernels_conv import weight_gradient_policy

        splits, tile = weight_gradient_policy(plan["buffers"][gradient]["shape"], shape, attrs.get("groups", 1))
        if tile is not None:
            attrs = {**attrs, "gradient_tile": tile}
        if splits == 1:
            return emit("conv2d_dw", [gradient, image], shape, attrs)
        partials = emit("conv2d_dw", [gradient, image], [splits, *shape], {**attrs, "splits": splits})
        return emit("sum_to", [partials], shape)

    for output in plan["outputs"]:
        if plan["buffers"][output]["dtype"] != "f32":
            continue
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
            attrs = {key: value for key, value in attrs.items() if key not in ("forward_tile", "vector_loads")}
            accumulate(x, emit("linear_dx", [dy, w], shapes[0], attrs))
            accumulate(w, emit("linear_dw", [dy, x], shapes[1], attrs))
            if len(args) == 3:
                accumulate(args[2], emit("bias_grad", [dy], shapes[2], attrs))
        elif op == "bmm":
            accumulate(args[0], emit("bmm_dx", [dy, args[1]], shapes[0]))
            accumulate(args[1], emit("bmm_dw", [dy, args[0]], shapes[1]))
        elif op == "bmm_tiny":
            batch, columns, depth = shapes[1]
            matrix_shape = [batch, depth, columns]
            transpose = {"axes": [0, 2, 1]}
            matrix = emit("permute", [args[1]], matrix_shape, transpose)
            accumulate(args[0], emit("bmm_dx", [dy, matrix], shapes[0]))
            weights = emit("bmm_dw", [dy, args[0]], matrix_shape)
            accumulate(args[1], emit("permute", [weights], shapes[1], transpose))
        elif op == "conv2d":
            attrs = {key: value for key, value in attrs.items() if key != "forward_tile"}
            from .kernels_conv import input_gradient_tile

            tile = input_gradient_tile(shapes[1], shapes[0], attrs)
            dx_attrs = attrs if tile is None else {**attrs, "gradient_tile": tile}
            accumulate(args[0], emit("conv2d_dx", [dy, args[1]], shapes[0], dx_attrs))
            accumulate(args[1], convolution_weight_gradient(dy, args[0], shapes[1], attrs))
            if len(args) == 3:
                reduced = emit("sum_to", [dy], [1, shapes[1][0], 1, 1])
                bias_gradient = emit("copy", [reduced], shapes[2])
                steps[-1]["view"] = True
                accumulate(args[2], bias_gradient)
        elif op == "conv2d_dx":
            # A forward transposed convolution is the input adjoint of
            # convolution. Its input gradient is the regular convolution.
            accumulate(args[0], emit("conv2d", [dy, args[1]], shapes[0], attrs))
            accumulate(args[1], convolution_weight_gradient(args[0], dy, shapes[1], attrs))
        elif op == "relu":
            accumulate(args[0], emit("relu_backward", [dy, args[0]], shapes[0]))
        elif op == "basic_slice":
            if plan["buffers"][args[0]]["dtype"] == "f32":
                accumulate(args[0], emit("basic_slice_backward", [dy], shapes[0], attrs))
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
        elif op in ("fill", NORMAL_OP):
            pass
        elif op == "copy":
            if plan["buffers"][args[0]]["dtype"] == "f32":
                derivative = emit("copy", [dy], shapes[0])
                if step.get("view"):
                    steps[-1]["view"] = True
                accumulate(args[0], derivative)
        elif op == "transpose2d":
            accumulate(args[0], emit("transpose2d", [dy], shapes[0]))
        elif op == "permute":
            if plan["buffers"][args[0]]["dtype"] == "f32":
                axes = attrs["axes"]
                accumulate(args[0], emit("permute", [dy], shapes[0], {"axes": [axes.index(i) for i in range(len(axes))]}))
        elif op == "pad":
            accumulate(args[0], emit("pad_backward", [dy], shapes[0], {"padding": attrs["padding"]}))
        elif op in ("tril", "triu"):
            if plan["buffers"][args[0]]["dtype"] == "f32":
                accumulate(args[0], emit(op, [dy], shapes[0], attrs))
        elif op == "repeat":
            if plan["buffers"][args[0]]["dtype"] == "f32":
                accumulate(args[0], emit("repeat_backward", [dy], shapes[0], attrs))
        elif op == "dropout_rng":
            accumulate(args[0], emit("dropout_rng_backward", [dy], shapes[0], attrs))
        elif op == "embedding_bag":
            accumulate(args[2], emit("embedding_bag_grad", [args[0],args[1],dy], shapes[2], attrs))
        elif op == "embedding":
            accumulate(args[1], emit("embedding_grad", [args[0],dy], shapes[1]))
        elif op == "gather":
            from .kernels_indexing import gather_backward_policy
            policy = gather_backward_policy(shapes[0], shapes[1], attrs["dim"])
            accumulate(args[0], emit("gather_backward", [dy, args[1]], shapes[0], {**attrs, **policy}))
        elif op in ("index_sum", "index_sum_sorted"):
            accumulate(args[0], emit("index_select", [dy, args[1]], shapes[0],
                                     {"dim": attrs["dim"], "wrap_negative": False}))
        elif op == "scatter_add":
            accumulate(args[0], emit("gather", [dy, args[1]], shapes[0], {"dim": attrs["dim"]}))
            accumulate(args[2], dy)
        elif op == "cumprod":
            accumulate(args[0], emit("cumprod_backward", [dy, args[0], out], shapes[0], attrs))
        elif op == "index_select":
            from .kernels_indexing import index_select_mask_shape

            axis = attrs["dim"]
            source, indices = shapes
            mask_shape = index_select_mask_shape(source, indices, axis)
            fibers = math.prod(source[:axis]) * math.prod(source[axis + 1:])
            backward_inputs = [dy, args[1]]
            if axis == len(source) - 1 and source[axis] >= 4096 and fibers >= 32 and 4 <= indices[0] <= 32:
                attrs = {**attrs, "wide_fiber": True}
            elif indices[0] >= 16 and fibers >= 32 and math.prod(mask_shape) <= 1 << 20:
                backward_inputs.append(emit("index_select_mask", [args[1]], mask_shape,
                                            {"wrap_negative": attrs["wrap_negative"]}, dtype="i64"))
            accumulate(args[0], emit("index_select_backward", backward_inputs, source, attrs))
        elif op == "broadcast_to":
            accumulate(args[0], emit("sum_to", [dy], shapes[0]))
        elif op == "sum_to":
            accumulate(args[0], emit("broadcast_to", [dy], shapes[0]))
        elif op in ("broadcast_add", "broadcast_mul"):
            full = plan["buffers"][out]["shape"]
            for index,arg in enumerate(args):
                g = dy if op == "broadcast_add" else emit("broadcast_mul", [dy,args[1-index]], full)
                accumulate(arg, emit("sum_to", [g], shapes[index]) if shapes[index] != full else g)
        elif op in ("broadcast_affine", "broadcast_center_affine"):
            full = plan["buffers"][out]["shape"]
            center = args[0]
            dx = emit("broadcast_mul", [dy, args[1]], full)
            accumulate(args[0], dx)
            if len(args) == 4:
                center = emit("broadcast_add", [center, args[3]], full)
                accumulate(args[3], emit("sum_to", [dx], shapes[3]) if shapes[3] != full else dx)
            ds = emit("broadcast_mul", [dy, center], full)
            accumulate(args[1], emit("sum_to", [ds], shapes[1]) if shapes[1] != full else ds)
            accumulate(args[2], emit("sum_to", [dy], shapes[2]) if shapes[2] != full else dy)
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
        elif op == "log10":
            fraction = emit("divide", [dy, args[0]], shapes[0])
            accumulate(args[0], emit("mul", [fraction], shapes[0], {"scalar": 1/math.log(10)}))
        elif op == "log1p":
            denom = emit("add", [args[0]], shapes[0], {"scalar": 1.0})
            accumulate(args[0], emit("divide", [dy, denom], shapes[0]))
        elif op == "matrix_inverse":
            original = shapes[0]
            batched = [math.prod(original[:-2]), *original[-2:]]
            inv = out if original == batched else emit("copy", [out], batched)
            seed = dy if original == batched else emit("copy", [dy], batched)
            transposed = emit("permute", [inv], batched, {"axes": [0, 2, 1]})
            first = emit("bmm", [transposed, seed], batched)
            product = emit("bmm", [first, transposed], batched)
            grad = product if original == batched else emit("copy", [product], original)
            accumulate(args[0], emit("mul", [grad], original, {"scalar": -1.0}))
        elif op == "diagonal_embed":
            accumulate(args[0], emit("diagonal_extract", [dy], shapes[0], attrs))
        elif op in ("cosh", "sinh"):
            derivative = emit("sinh" if op == "cosh" else "cosh", [args[0]], shapes[0])
            accumulate(args[0], emit("mul", [dy, derivative], shapes[0]))
        elif op == "acosh":
            accumulate(args[0], emit("acosh_backward", [dy, args[0]], shapes[0]))
        elif op == "max_pool2d":
            accumulate(args[0], emit("max_pool2d_backward", [dy, args[0]], shapes[0], attrs))
        elif op == "avg_pool2d":
            accumulate(args[0], emit("avg_pool2d_backward", [dy], shapes[0], attrs))
        elif op == "sigmoid":
            accumulate(args[0], emit("sigmoid_backward", [dy, out], shapes[0]))
        elif op == "layernorm":
            backward_attrs = {key: value for key, value in attrs.items() if key != "wide_row_threads"}
            accumulate(args[0], emit("layernorm_backward", [dy, args[0]], shapes[0], backward_attrs))
        elif op == "channel_affine":
            accumulate(args[0], emit("channel_mul", [dy, args[1]], shapes[0]))
            accumulate(args[1], emit("channel_grad", [dy, args[0]], shapes[1]))
            if len(args) == 3:
                accumulate(args[2], emit("channel_sum", [dy], shapes[2]))
        elif op == "concat":
            start, axis = 0, attrs["axis"]
            for arg, dims in zip(args, shapes):
                if plan["buffers"][arg]["dtype"] == "f32":
                    accumulate(arg, emit("slice_axis", [dy], dims, {"axis": axis, "start": start}))
                start += dims[axis]
        elif op == "custom":
            _custom_derivative(plan, step, dy, steps, emit, fresh, accumulate)
        elif op == "floor":
            accumulate(args[0], emit("fill", [], shapes[0], {"value": 0.0}))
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
        if len(mode.get("outputs", [])) <= 1:
            mapping.update({seed: dy for seed in region["seeds"].values()})
        else:
            from .kernels_coverage import normalize_index
            offsets, counts = mode["offsets"], mode["counts"]
            total = sum(-(-c // 4) * 4 for c in counts)
            out_bufs = list(region["seeds"].keys())
            for out_key, offset, count in zip(out_bufs, offsets, counts):
                seed_name = region["seeds"][out_key]
                spec = mode["outputs"][out_bufs.index(out_key)]
                selected, key = normalize_index([total], (slice(offset, offset + count),))
                flat = emit("basic_slice", [dy], selected, {"index": key})
                if len(spec["shape"]) != 1:
                    flat = emit("copy", [flat], spec["shape"])
                    steps[-1]["view"] = True
                mapping[seed_name] = flat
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
    out_specs = mode.get("outputs", [])
    if len(out_specs) <= 1:
        dy_inputs = [dy]
        fwd_out_inputs = [out] if mode["uses_outputs"] else []
    else:
        from .kernels_coverage import normalize_index
        offsets, counts = mode["offsets"], mode["counts"]
        total = plan["buffers"][out]["shape"][0]
        def _slice_packed(buf_name, stem):
            parts = []
            for spec, offset, count in zip(out_specs, offsets, counts):
                selected, key = normalize_index([total], (slice(offset, offset + count),))
                flat = emit("basic_slice", [buf_name], selected, {"index": key})
                if len(spec["shape"]) != 1:
                    flat = emit("copy", [flat], spec["shape"])
                    steps[-1]["view"] = True
                parts.append(flat)
            return parts
        dy_inputs = _slice_packed(dy, "custom_dy")
        fwd_out_inputs = _slice_packed(out, "custom_out") if mode["uses_outputs"] else []
    inputs = [*dy_inputs, *args, *fwd_out_inputs]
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
    from .kernels_mse import mse_partial_spec, use_parallel_mse
    from .optimization import validate_storage, storage_layout
    reuse_storage = validate_storage(plan) is not None
    if (plan.get("complex_inputs") or plan.get("has_complex_outputs")
            or any("complex_shape" in p for p in plan["parameters"])):
        raise ModelGraphError("complex64 model interfaces support inference only")
    if any(step["kernel"] == NORMAL_OP for step in plan["steps"]):
        raise ModelGraphError("torch.randn requires FP32 inference capture")
    if any(step["kernel"] == "jacobi_svd" for step in plan["steps"]):
        raise ModelGraphError("native SVD supports inference only")
    result = copy.deepcopy(plan)
    result.pop("mse_partials_for", None)
    output = result["outputs"][0]
    target, loss_out, loss_seed = "_oa_target", "_oa_loss", "_oa_loss_seed"
    if any(x in result["buffers"] for x in (target, loss_out, loss_seed)):
        raise ModelGraphError("reserved native training buffer name collides with the model")
    result["buffers"][target] = copy.deepcopy(result["buffers"][output])
    result["inputs"].append({"name": target, **result["buffers"][target]})
    result["buffers"][loss_out] = {"shape": [1], "dtype": "f32"}
    result["buffers"][loss_seed] = {"shape": [1], "dtype": "f32"}
    if use_parallel_mse(result["buffers"][output]):
        partials = "_oa_loss_partials"
        if partials in result["buffers"]:
            raise ModelGraphError("reserved native training buffer name collides with the model")
        count = math.prod(result["buffers"][output]["shape"])
        result["buffers"][partials] = {**mse_partial_spec(count), "dtype": "f32"}
        result["steps"].extend([
            {"kernel": "mse_partials", "inputs": [output, target], "output": partials, "attrs": {}},
            {"kernel": "mse_finish", "inputs": [partials], "output": loss_out, "attrs": {"count": count}},
        ])
    else:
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


def preflight_model_graph(
    model,
    example_inputs,
    *,
    allow_inplace=False,
    cpu_device_branches=False,
    dropout="error",
    autograd_functions="error",
    math_mode="fp32",
    optimizer_name="sgd",
    source_root=None, seed=7, output_key=None, output_index=None, forward_method="forward",
    mask_examples=None,
):
    """Inspect a PyTorch module and return structured compatibility diagnostics without raising on graph issues."""
    import torch

    allow_inplace = bool(allow_inplace)
    dropout = dropout or "error"
    autograd_functions = autograd_functions or "error"
    math_mode = math_mode or "fp32"
    optimizer_name = optimizer_name or "sgd"
    errors, warnings = [], []
    has_dropout = False
    has_inplace = False
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.dropout._DropoutNd) and getattr(mod, "p", 0.0) > 0 and mod.training:
            has_dropout = True
        if getattr(mod, "inplace", False) and not isinstance(mod, torch.nn.modules.dropout._DropoutNd):
            has_inplace = True

    detected_autograd = []
    seen_autograd = set()
    raw_apply = torch.autograd.Function.__dict__["apply"]

    def _recording_apply(cls, *args, **kwargs):
        name = cls.__qualname__
        if name not in seen_autograd:
            seen_autograd.add(name)
            detected_autograd.append(name)
        return raw_apply.__get__(None, cls)(*args, **kwargs)

    output_structure = None
    adam_risks = []
    try:
        torch.autograd.Function.apply = classmethod(_recording_apply)
        plan = capture_model(
            model,
            example_inputs,
            math_mode=math_mode, source_root=source_root, seed=seed,
            output_key=output_key, output_index=output_index, forward_method=forward_method,
            allow_inplace=allow_inplace,
            cpu_device_branches=cpu_device_branches,
            dropout=dropout,
            mask_examples=mask_examples,
        )
        output_structure = plan.get("output_structure")
        for step in plan.get("steps", []):
            if step.get("kernel") == "dropout_rng":
                has_dropout = True
        grad_params = set(plan.get("backward", {}).get("grad_parameters", {}))
        for param in plan.get("parameters", []):
            if param.get("requires_grad") and param["name"] not in grad_params:
                adam_risks.append(param["target"])
                if optimizer_name in ("adam", "adamw"):
                    warnings.append(
                        f"trainable parameter {param['target']!r} receives no gradient (Adam weight decay / zero-grad risk)"
                    )
        for entry in plan.get("autograd_functions", []):
            name = entry["name"] if isinstance(entry, dict) else str(entry)
            if name not in seen_autograd:
                seen_autograd.add(name)
                detected_autograd.append(name)
        if detected_autograd and autograd_functions == "error":
            warnings.append(
                f"custom torch.autograd.Function ({', '.join(detected_autograd)}) requires model.autograd_functions = 'differentiate' for training"
            )
    except ModelGraphError as exc:
        msg = str(exc)
        errors.append(msg)
        if "dropout" in msg.lower():
            has_dropout = True
        if "in-place" in msg.lower():
            has_inplace = True
    finally:
        torch.autograd.Function.apply = raw_apply

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "detected": {
            "has_dropout": has_dropout,
            "has_inplace": has_inplace,
            "autograd_functions": detected_autograd,
            "adam_zero_grad_bias_risks": adam_risks,
            "output_structure": output_structure,
        },
    }
