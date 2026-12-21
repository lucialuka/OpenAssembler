"""Lower ``openassembler.ops.custom_op`` calls into native model plan steps.

A custom step launches a user kernel compiled by OpenAssembler (no fallback) with
argument words derived at capture time from the op's launch description. Its PTX is
stored in the plan (``plan["custom_kernels"]``) under a content-derived entry name, so
two ops may use same-named kernels from different files. Gradients come either from a
second custom op (a backward kernel) or from a captured sub-plan of the PyTorch
reference ("derive"), which is recomputed during backward and differentiated by the
ordinary native rules.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import re
from pathlib import Path

MAX_DYNAMIC_SMEM = 166912          # A100 opt-in shared memory per block
_SIZE_NAMES = {"n", "numel", "size", "count", "total", "length", "num_elements", "n_elements", "elements", "num"}
_SCALAR_RANGES = {"u8": (0, 0xFF), "s8": (-0x80, 0x7F), "u16": (0, 0xFFFF), "s16": (-0x8000, 0x7FFF),
                  "u32": (0, 0xFFFFFFFF), "s32": (-0x80000000, 0x7FFFFFFF), "b32": (-0x80000000, 0xFFFFFFFF),
                  "u64": (0, (1 << 64) - 1), "s64": (-(1 << 63), (1 << 63) - 1), "b64": (-(1 << 63), (1 << 64) - 1)}


class CustomOpError(ValueError):
    pass


# entry -> op object, for per-op verification in the worker that captured them
LIVE_OPS: dict = {}


def _pyfront_ptx(path: Path, root: Path):
    from openassembler.pyfront import compile_file
    try:
        return compile_file(path, source_root=None)
    except Exception as error:                     # NotSupported names the line
        raise CustomOpError(str(error)) from None


def compile_kernel(op, root: Path) -> dict:
    """PTX for the op's kernel, restricted to that one entry and renamed uniquely."""
    from openassembler.build import c_param_names, restrict_ptx
    from openassembler.cppfront import CppFrontendError, select_kernel_entry
    from openassembler.project import language_of
    from openassembler.ptx.parse import parse_module
    root = Path(root)
    try:
        path = op.kernel_path(root)
    except FileNotFoundError as error:
        raise CustomOpError(str(error)) from None
    language = language_of(path)
    name = op.kernel_name
    source_names = {}
    if language == "python":
        ptx, _ = _pyfront_ptx(path, root)
    elif language == "cuda":
        from openassembler.cppfront import compile_to_ptx_module
        try:
            ptx, _ = compile_to_ptx_module(path, arch="sm_80", extra_flags=["-DOPENASSEMBLER=1"])
        except CppFrontendError as error:
            raise CustomOpError(f"custom_op {op.name}: {error}") from None
        source_names = c_param_names(path.read_text(errors="replace"))
    elif language == "ptx":
        ptx = path.read_text()
    else:
        raise CustomOpError(f"custom_op {op.name}: {path.name} is not a Python, CUDA or PTX kernel file")
    module = parse_module(ptx)
    try:
        entry = select_kernel_entry(module.kernels, name)
    except CppFrontendError as exc:
        raise CustomOpError(f"custom_op {op.name}: {path}: {exc}") from None
    try:
        relative = path.relative_to(root.resolve()).as_posix()
    except ValueError:
        relative = path.name
    local_cuda_entry = language == "cuda" and re.match(r"_ZN[0-9]+_GLOBAL__N__", entry)
    kept = restrict_ptx(ptx, {entry}, annotate_omissions=not local_cuda_entry)
    kept = "\n".join(line for line in kept.splitlines()
                     if not line.lstrip().startswith("// openassembler-pyfront-")) + "\n"
    entry_decl = re.compile(rf"(\.entry\s+){re.escape(entry)}(\s*\()")
    if len(entry_decl.findall(kept)) != 1:
        raise CustomOpError(f"custom_op {op.name}: could not isolate kernel {entry!r}")
    digest_text = kept
    if local_cuda_entry:
        # nvcc salts local symbols. The entry and its generated parameter names
        # have already been bound, so use their stable names in the bundle key.
        parameters = re.compile(rf"(?<![\w.$%]){re.escape(entry)}(_param_[0-9]+)(?![\w.$%])")
        digest_text = entry_decl.sub(r"\1@kernel\2", digest_text)
        digest_text = parameters.sub(r"@kernel\1", digest_text)
        digest_text = f"{relative}\0{name}\0{digest_text}"
    unique = "oa_custom_" + hashlib.sha256(digest_text.encode()).hexdigest()[:20]
    renamed = entry_decl.sub(rf"\g<1>{unique}\2", kept)
    if local_cuda_entry:
        renamed = parameters.sub(rf"{unique}\1", renamed)
    params = [[ptype, pname] for ptype, pname in parse_module(renamed).kernels[unique].params]
    names = source_names.get(name) or [pname for _, pname in params]
    if len(names) != len(params):
        names = [pname for _, pname in params]
    return {"entry": unique, "ptx": renamed, "source": relative, "kernel": name, "language": language,
            "params": params, "param_names": names}


def _meta(torch, spec):
    dtype = {"f32": torch.float32, "i64": torch.int64, "bool": torch.bool}[spec.get("dtype", "f32")]
    return torch.empty(spec["shape"], dtype=dtype, device="meta")


def _dims(value, label, op, limit):
    if callable(value):
        raise CustomOpError(f"custom_op {op.name}: {label} must evaluate to an int or a tuple")
    dims = (value,) if type(value) is int else tuple(value) if isinstance(value, (tuple, list)) else None
    if not dims or len(dims) > 3 or any(type(d) is not int or d <= 0 for d in dims):
        raise CustomOpError(f"custom_op {op.name}: {label} must be a positive int or up to three positive ints")
    dims = (*dims, *(1,) * (3 - len(dims)))
    if any(d > m for d, m in zip(dims, limit)):
        raise CustomOpError(f"custom_op {op.name}: {label} {dims} exceeds the A100 limit {limit}")
    return list(dims)


def bind_launch(op, kernel: dict, call: list, input_specs: list, output_specs: list) -> dict:
    """Evaluate grid/block/args/smem on meta tensors and map them to kernel words.

    ``call``: the reference's positional arguments, each ("tensor", i) or ("const", v).
    """
    import torch
    inputs_meta = [_meta(torch, spec) for spec in input_specs]
    outputs_meta = [_meta(torch, spec) for spec in output_specs]
    values = [inputs_meta[item[1]] if item[0] == "tensor" else item[1] for item in call]

    def evaluate(value, *extra):
        if callable(value):
            try:
                return value(*values, *extra)
            except Exception as error:
                raise CustomOpError(f"custom_op {op.name}: launch description raised {type(error).__name__}: {error}") from None
        return value

    block = _dims(evaluate(op.block), "block", op, (1024, 1024, 64))
    if math.prod(block) > 1024:
        raise CustomOpError(f"custom_op {op.name}: block {block} has more than 1024 threads")
    if op.grid is None:
        first = output_specs[0]["shape"]
        grid = [max(1, -(-math.prod(first) // math.prod(block))), 1, 1]
    else:
        grid = _dims(evaluate(op.grid), "grid", op, (2 ** 31 - 1, 65535, 65535))
    smem = evaluate(op.smem)
    if type(smem) is not int or not 0 <= smem <= MAX_DYNAMIC_SMEM:
        raise CustomOpError(f"custom_op {op.name}: smem must be an int in [0, {MAX_DYNAMIC_SMEM}]")
    params = kernel["params"]
    workspace_sizes = []
    if op.workspaces is not None:
        if op.args is None or op.backward is not None:
            raise CustomOpError(f"custom_op {op.name}: workspaces require inference-only kernels with explicit args")
        shapes = evaluate(op.workspaces)
        if not isinstance(shapes, (list, tuple)) or not 1 <= len(shapes) <= 16:
            raise CustomOpError(f"custom_op {op.name}: expected 1 to 16 workspace shapes")
        for shape in shapes:
            if (not isinstance(shape, (tuple, list)) or not 1 <= len(shape) <= 8
                    or any(type(n) is not int or n <= 0 for n in shape) or math.prod(shape) > 2**28):
                raise CustomOpError(f"custom_op {op.name}: workspace must have a fixed positive tensor shape")
            workspace_sizes.append(math.prod(shape))
            outputs_meta.append(torch.empty(shape, dtype=torch.float32, device="meta"))
    if op.args is not None:
        bound = evaluate(op.args, *outputs_meta)
        if not isinstance(bound, (tuple, list)):
            raise CustomOpError(f"custom_op {op.name}: args must return a tuple of kernel arguments")
        bound = list(bound)
    else:
        bound = _default_args(op, kernel, call, values, outputs_meta, inputs_meta)
    if len(bound) != len(params):
        raise CustomOpError(f"custom_op {op.name}: kernel {kernel['kernel']} takes {len(params)} arguments "
                            f"({', '.join(kernel['param_names'])}); args gave {len(bound)}")
    words = []
    for value, (ptype, _), pname in zip(bound, params, kernel["param_names"]):
        identity = [i for i, t in enumerate(inputs_meta) if t is value]
        produced = [j for j, t in enumerate(outputs_meta) if t is value]
        if identity or produced:
            if ptype not in ("u64", "b64", "s64"):
                raise CustomOpError(f"custom_op {op.name}: kernel parameter {pname} is .{ptype}, not a pointer")
            words.append({"in": identity[0]} if identity else {"out": produced[0]})
            continue
        if isinstance(value, torch.Tensor):
            raise CustomOpError(f"custom_op {op.name}: argument for {pname} is a tensor that is neither an "
                                "input nor an output of the op (views like x.t() are not allowed)")
        if isinstance(value, bool):
            value = int(value)
        if isinstance(value, float):
            if ptype != "f32":
                raise CustomOpError(f"custom_op {op.name}: float argument for .{ptype} parameter {pname}")
            words.append({"f32": value})
            continue
        if type(value) is not int:
            raise CustomOpError(f"custom_op {op.name}: argument for {pname} must be a tensor, int, float or bool")
        if ptype == "f32":
            words.append({"f32": float(value)})
            continue
        low, high = _SCALAR_RANGES.get(ptype, (None, None))
        if low is None or not low <= value <= high:
            raise CustomOpError(f"custom_op {op.name}: {value} does not fit kernel parameter {pname} (.{ptype})")
        words.append({"int": value, "type": ptype})
    launch = {"grid": grid, "block": block, "smem": smem, "args": words}
    if workspace_sizes:
        used = {word['out'] for word in words if 'out' in word}
        if not set(range(len(output_specs), len(outputs_meta))) <= used:
            raise CustomOpError(f"custom_op {op.name}: each workspace needs a kernel argument")
        launch["workspace_sizes"] = workspace_sizes
    if getattr(op, "zero_outputs", False):
        launch["zero_outputs"] = True
    return launch


def _default_args(op, kernel, call, values, outputs_meta, inputs_meta):
    try:
        names = list(inspect.signature(op.reference).parameters)
    except (TypeError, ValueError):
        names = []
    by_name = dict(zip(names, values))
    pending = list(outputs_meta)
    bound = []
    signature = f"{kernel['kernel']}({', '.join(kernel['param_names'])})"
    outputs_hint = ['out' if len(outputs_meta) == 1 else f'out{j}' for j in range(len(outputs_meta))]
    free = [pname for (ptype, _), pname in zip(kernel["params"], kernel["param_names"])
            if pname not in by_name and ptype in ("u64", "b64")]
    if len(free) != len(outputs_meta):
        raise CustomOpError(
            f"custom_op {op.name}: cannot infer which tensors go to {signature}: the reference's parameters "
            f"({', '.join(names)}) name {len([n for n in kernel['param_names'] if n in by_name])} "
            f"kernel parameters, leaving {len(free)} pointer parameter(s) ({', '.join(free)}) for "
            f"{len(outputs_meta)} output(s); pass args=lambda {', '.join(names + outputs_hint)}: (...)")
    ref_shape = tuple(inputs_meta[0].shape) if inputs_meta else tuple(outputs_meta[0].shape)
    out_shape = tuple(outputs_meta[0].shape)
    param_set = {p.lower() for p in kernel["param_names"]}
    for (ptype, _), pname in zip(kernel["params"], kernel["param_names"]):
        lname = pname.lower()
        if pname in by_name:
            bound.append(by_name[pname])
        elif ptype in ("u64", "b64") and pending:
            bound.append(pending.pop(0))
        elif ptype != "f32" and lname == "n" and {"m", "k"} <= param_set and len(out_shape) >= 2:
            bound.append(out_shape[-1])
        elif lname in _SIZE_NAMES and ptype != "f32":
            bound.append(math.prod(outputs_meta[0].shape))
        elif ptype != "f32" and lname == "rows" and len(ref_shape) >= 2:
            bound.append(math.prod(ref_shape[:-1]))
        elif ptype != "f32" and lname in ("cols", "hidden", "k") and len(ref_shape) >= 2:
            bound.append(ref_shape[-1])
        elif ptype != "f32" and lname == "m" and len(ref_shape) >= 2:
            bound.append(math.prod(ref_shape[:-1]))
        elif ptype != "f32" and lname == "seq_len" and len(ref_shape) >= 2:
            bound.append(ref_shape[1] if len(ref_shape) >= 3 else ref_shape[0])
        else:
            raise CustomOpError(
                f"custom_op {op.name}: cannot infer kernel argument {pname!r} of {signature}; "
                f"pass args=lambda {', '.join(names + outputs_hint)}: (...)")
    if pending:
        raise CustomOpError(f"custom_op {op.name}: kernel {kernel['kernel']} has no parameter for output "
                            f"{len(outputs_meta) - len(pending)}; pass args=")
    return bound


def _reference_module(op, call):
    """nn.Module wrapper (one positional parameter per tensor) so the reference can be
    captured like a model."""
    import torch
    count = sum(1 for item in call if item[0] == "tensor")
    names = [f"t{i}" for i in range(count)]

    def run(tensors):
        arguments = [tensors[item[1]] if item[0] == "tensor" else item[1] for item in call]
        return op.reference(*arguments)

    namespace = {"_run": run}
    exec(f"def forward(self, {', '.join(names)}):\n    return _run(({', '.join(names)}{',' if count == 1 else ''}))\n",
         namespace)
    return type("Reference", (torch.nn.Module,), {"forward": namespace["forward"]})()


def capture_reference(op, call, examples, prefix: str) -> dict:
    """Capture the reference as a sub-plan with buffer names prefixed for splicing."""
    from .graph import ModelGraphError, capture_model
    try:
        sub = capture_model(_reference_module(op, call), examples)
    except ModelGraphError as error:
        raise CustomOpError(f"custom_op {op.name}: backward='derive' needs a reference built from operations "
                            f"OpenAssembler supports, or pass backward=<a backward custom_op> "
                            f"(or backward=None for inference). Reference capture failed: {error}") from None
    if sub.get("parameters"):
        raise CustomOpError(f"custom_op {op.name}: the reference must only use its arguments, not module state")
    inputs = [spec["name"] for spec in sub["inputs"]]
    rename = {name: prefix + name for name in sub["buffers"] if name not in inputs}

    def renamed(step):
        return {**step, "inputs": [rename.get(x, x) for x in step["inputs"]], "output": rename[step["output"]]}

    return {"inputs": inputs, "outputs": [rename[x] for x in sub["outputs"]],
            "buffers": {rename[k]: v for k, v in sub["buffers"].items()
                        if k in rename and k not in sub["backward"]["seed_grads"].values()},
            "steps": [renamed(step) for step in sub["steps"]],
            "backward": [renamed(step) for step in sub["backward"]["steps"]],
            "seeds": {rename[k]: rename[v] for k, v in sub["backward"]["seed_grads"].items()},
            "grad_inputs": {k: rename.get(v, v) for k, v in sub["backward"]["grad_inputs"].items()}}


def backward_call(op, forward_specs, output_specs):
    """How a backward custom op is called: (grad outputs, inputs[, outputs])."""
    backward = op.backward
    try:
        parameters = list(inspect.signature(backward.reference).parameters)
    except (TypeError, ValueError):
        parameters = []
    grads, ins, outs = len(output_specs), len(forward_specs), len(output_specs)
    if len(parameters) == grads + ins:
        return False
    if len(parameters) == grads + ins + outs:
        return True
    raise CustomOpError(f"custom_op {op.name}: its backward {backward.name} must take (grad_output, *inputs) "
                        f"or (grad_output, *inputs, *outputs): {grads + ins} or {grads + ins + outs} parameters")
