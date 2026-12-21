"""Reusable launch plans for OA-emitted SM80 model kernels.

Torch is used only for storage, metadata and CUDA stream access. All graph
arithmetic, derivatives, loss and updates launch OA cubin functions.

The launch path is built for low host overhead: the CUDA context and stream
are bound once per public call, each function's launch geometry and ledger
record are prepared once, and kernel parameter blocks are reused while the
bound tensor addresses stay the same. Launches of one public call are
collected and issued together: when the sequence (functions, geometry and
tensor addresses) equals one seen before, it is replayed as a single CUDA
graph, with changed scalar arguments (learning rate, Adam bias corrections)
patched into their graph nodes.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import importlib
import json
import math
import struct
import threading
from pathlib import Path
from contextlib import contextmanager

from .kernels import build_bundle, canonical, emit_kernel, prepare, recipe_record, shape_of, tensor_recipes
from .kernels_inverse import SINGULAR_MATRIX
from .kernels_masked_select import BRANCH_CONDITION_MISMATCH, MASK_LENGTH_MISMATCH
from .kernels_svd import SVD_DID_NOT_CONVERGE
from .kernels_mse import mse_partial_spec
from .kernels_selected_backward import SHORTLIST_SGD_OPS, emit_shortlist_sgd
from .model_rng import RNG_OPS
from .optimization import shortlist_sgd_expansions


from .kernels_semantics import STATUS_OPS as _STATUS_OPS


def _f32_bits(value):
    """IEEE binary32 bits of a host scalar, as passed in a kernel parameter slot."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _file(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("artifact paths must be relative to the model bundle")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"missing or escaping model artifact: {relative}")
    return path


def validate_bundle(root, plan=None):
    """Validate bytes, every executable function, launch contracts and plan identity."""
    from openassembler.container.elf import Elf
    root = Path(root)
    if plan is None:
        plan = json.loads(_file(root, "plan.json").read_text())
    ledger = json.loads(_file(root, "native-ledger.json").read_text())
    if ledger.get("schema") != 1 or ledger.get("backend") != "openassembler-native" or ledger.get("arch") != "sm_80":
        raise ValueError("model bundle must use the OA native SM80 backend")
    if ledger.get("plan_sha256") != hashlib.sha256(canonical(plan)).hexdigest():
        raise ValueError("model plan identity differs from its native kernel ledger")
    specs, steps, kernels = prepare(plan)
    if ledger.get("steps") != steps or set(ledger.get("kernels", {})) != set(kernels):
        raise ValueError("native kernel inventory does not cover the complete model plan")
    # Deployment archives may omit diagnostics/PTX. Regenerate source contracts
    # from the plan so a changed source identity is rejected without needing it.
    source = ".version 8.7\n.target sm_80\n.address_size 64\n" + "\n".join(kernels[name].ptx for name in sorted(kernels))
    if hashlib.sha256(source.encode()).hexdigest() != ledger.get("source_sha256"):
        raise ValueError("native kernel source identity does not match this compiler")
    relative = ledger.get("cubin")
    if not isinstance(relative, str) or not relative.startswith("native/cubin/") or not relative.endswith(".cubin"):
        raise ValueError("native runtime cannot load references, PTX or arbitrary modules")
    raw = _file(root, relative).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ledger.get("cubin_sha256"):
        raise ValueError("native cubin integrity check failed")
    try:
        elf = Elf.parse(raw)
    except Exception as exc:
        raise ValueError("invalid native CUDA cubin") from exc
    if elf.cuda_sm != 80:
        raise ValueError("native model requires an SM80 CUDA cubin")
    sections = {s.name[6:]: s.data for s in elf.sections if s.name.startswith(".text.") and s.data}
    if set(sections) != set(kernels):
        raise ValueError("native cubin has missing or unaccounted executable functions")
    for name, kernel in kernels.items():
        record = ledger["kernels"][name]
        if (record.get("compiled_by") != "openassembler" or record.get("signature") != kernel.signature
                or record.get("launch") != kernel.launch
                or record.get("text_sha256") != hashlib.sha256(sections[name]).hexdigest()
                or type(record.get("registers")) is not int or not 1 <= record["registers"] <= 255):
            raise ValueError(f"native kernel ownership/identity mismatch: {name}")
    recipes = tensor_recipes(plan,specs)
    expected_recipes = {name:recipe_record(r) for name,r in recipes.items()}
    if ledger.get("tensor_recipes", {}) != expected_recipes:
        raise ValueError("native tensor recipe inventory does not match this model plan")
    stages = {s.name:s for r in recipes.values() for s in r.stages}
    if set(ledger.get("tensor_kernels",{})) != set(stages):
        raise ValueError("native tensor modules have missing or unknown functions")
    for name, stage in stages.items():
        record = ledger["tensor_kernels"][name]
        path = record.get("module")
        if (not isinstance(path,str) or not path.startswith("native_tensor/") or not path.endswith("/native.cubin")
                or record.get("compiled_by") != "openassembler" or record.get("entry") != name
                or record.get("signature") != stage.signature or record.get("launch") != stage.launch
                or record.get("source_sha256") != hashlib.sha256(stage.ptx.encode()).hexdigest()
                or type(record.get("registers")) is not int or not 1 <= record["registers"] <= 255):
            raise ValueError(f"native tensor function ownership/contract mismatch: {name}")
        binary = _file(root,path).read_bytes()
        if hashlib.sha256(binary).hexdigest() != record.get("cubin_sha256"):
            raise ValueError("native tensor cubin integrity check failed")
        elf = Elf.parse(binary)
        texts = {s.name[6:]:s.data for s in elf.sections if s.name.startswith(".text.") and s.data}
        if (elf.cuda_sm != 80 or set(texts) != {name}
                or hashlib.sha256(texts[name]).hexdigest() != record.get("text_sha256")):
            raise ValueError("native tensor cubin has wrong architecture or unaccounted text")
    if plan.get("custom_kernels") or ledger.get("custom_kernels"):
        from .custom_runtime import validate_custom_ledger
        validate_custom_ledger(root, plan, ledger, _file)
    return plan, ledger, raw


def _block3(threads):
    return tuple(threads) if isinstance(threads, (tuple, list)) else (threads, 1, 1)


def save_weights(weights, plan, root):
    """Store only raw little-endian bytes, never executable pickle payloads."""
    import array
    import sys
    try:
        import numpy
    except ImportError:
        numpy = None
    root = Path(root)
    metadata = {}
    storage_types = {"f32": "<f4", "i64": "<i8", "bool": "u1"}
    dtype_checks = {"f32": "torch.float32", "i64": "torch.int64", "bool": "torch.bool"}
    for spec in plan.get("parameters", []):
        name = spec["name"]
        dtype = spec.get("dtype", "f32")
        tensor = weights.get(name, weights.get(spec.get("target")))
        if tensor is None or tuple(tensor.shape) != shape_of(spec, dtypes=("f32", "i64", "bool")) or str(tensor.dtype) != dtype_checks[dtype]:
            raise ValueError(f"missing or incompatible native model weight: {name}")
        flat = tensor.detach().cpu().contiguous().reshape(-1)
        if numpy is not None:
            # The storage layout already matches the native ABI on common
            # hosts. Cast only for byte order and canonical Boolean bytes.
            encoded = flat.numpy().astype(storage_types[dtype], copy=False)
            raw = memoryview(encoded).cast("B")
        elif dtype in ("f32", "i64"):
            values = array.array("f" if dtype == "f32" else "q", flat.tolist())
            if sys.byteorder != "little":
                values.byteswap()
            raw = values.tobytes()
        else:
            raw = bytes(1 if v else 0 for v in flat.tolist())
        relative = "weights/" + hashlib.sha256(name.encode()).hexdigest() + ".bin"
        path = root / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
        metadata[name] = {"path": relative, "shape": list(spec["shape"]), "dtype": dtype,
                          "sha256": hashlib.sha256(raw).hexdigest()}
    (root / "weights.json").write_bytes(canonical(metadata))
    return metadata


def load_weights(root, plan, torch, *, device="cuda"):
    root = Path(root)
    metadata = json.loads(_file(root, "weights.json").read_text())
    if isinstance(metadata, list):
        metadata = {x["name"]: x for x in metadata}
    expected = {s["name"]: s for s in plan.get("parameters", [])}
    if set(metadata) != set(expected):
        raise ValueError("weight inventory does not match model parameters")
    weights = {}
    item_sizes = {"f32": 4, "i64": 8, "bool": 1}
    # Validate the complete inventory before allocating any GPU parameter.
    checked = {}
    for name, spec in expected.items():
        entry = metadata[name]
        dtype = spec.get("dtype", "f32")
        if shape_of(entry, dtypes=("f32", "i64", "bool")) != shape_of(spec, dtypes=("f32", "i64", "bool")) or entry.get("dtype", "f32") != dtype:
            raise ValueError(f"weight metadata mismatch: {name}")
        path = _file(root, entry.get("path"))
        size = item_sizes[dtype] * math.prod(shape_of(spec, dtypes=("f32", "i64", "bool")))
        if path.stat().st_size != size:
            raise ValueError(f"weight integrity check failed: {name}")
        raw = bytearray(size)
        with path.open("rb") as stream:
            if stream.readinto(raw) != size or stream.read(1):
                raise ValueError(f"weight integrity check failed: {name}")
        if hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
            raise ValueError(f"weight integrity check failed: {name}")
        checked[name] = (raw, dtype)
    torch_dtypes = {"f32": torch.float32, "i64": torch.int64, "bool": torch.bool}
    for name, (raw, dtype) in checked.items():
        cpu = torch.frombuffer(raw, dtype=torch_dtypes[dtype]).reshape(expected[name]["shape"])
        weights[name] = cpu.to(device=device)
    return weights


def audit_profiler_events(events, launch_ledger):
    """Compare independently observed compute events with actual launch entries.

    This conservative event-list interface treats every CUDA activity as
    compute. For traces containing DMA or GPU annotations, use
    profiling.audit_profile, which classifies activity categories explicitly.
    """
    from collections import Counter
    observed=[]
    for event in events:
        if str(getattr(event,"device_type","")).endswith("CUDA"):
            name=event.name
            observed.append(name)
    expected=Counter(record["entry"] for record in launch_ledger)
    counts=Counter(observed)
    unknown=sorted(set(counts)-set(expected))
    mismatches={name:{"expected":count,"observed":counts.get(name,0)} for name,count in expected.items() if counts.get(name,0)!=count}
    if not observed or unknown or mismatches:
        raise ValueError(f"native GPU launch audit failed: unknown={unknown}, count_mismatches={mismatches}, observed={len(observed)}")
    return {"passed":True,"observed_compute_launches":len(observed),"kernel_counts":dict(counts),
            "unknown_compute_kernels":[],"scope":"independent CUDA profiler kernel activities matched by name/count to driver launch ledger"}


class Runtime:
    def __init__(self, plan, weights, build_dir, *, torch=None):
        self.root = Path(build_dir)
        # Freeze the caller's mutable plan before deriving execution guards.
        frozen_plan = json.loads(canonical(plan))
        self.plan, self.ledger, self._cubin = validate_bundle(self.root, frozen_plan)
        self.specs, self.steps, self.kernels = prepare(self.plan)
        self._shortlist_sgd = shortlist_sgd_expansions(self.plan)
        self.recipes = tensor_recipes(self.plan,self.specs)
        self._kernel_records = {**self.ledger["kernels"], **self.ledger.get("tensor_kernels",{})}
        self.torch = torch or importlib.import_module("torch")
        self.weights = dict(weights or {})
        self.buffers = {}
        self._module = None
        self._functions = {}
        self._driver = None
        self._device = None
        self._last = None
        self._tape = None
        self._gradients = None
        self._training = {}
        self._optimizer_state = {}
        self._optimizer_step = 0
        self._checkpoint_backings = []
        self._forward_epoch = 0
        self.launches = []
        self._closed = False
        self._backward_ready = False
        self._stream_id = None
        self._stream = None
        self._allocations = []
        self._guards = []
        self._tensor_modules = []
        self._tensor_workspaces = {}
        self._context = None
        self._initialization_failed = False
        self._saved_versions = {}
        self._storage_slots = []
        self._tensor_bindings = {}
        self._packed_ready = set()
        self._tensor_schedule = None
        self._state_updates = self.plan.get("state_updates", {})
        self._external_names = [s["name"] for s in self.plan.get("inputs", []) + self.plan.get("parameters", [])
                                if s["name"] not in self._state_updates]
        self._external_names += [name for name in self.plan.get("outputs", []) if name not in self._external_names]
        self._prepared = {}
        self._checked = {}
        self._parameter_blocks = {}
        self._emitted = {}
        self._thread = threading.local()
        self._stream_handle = None
        self._graph_capable = False
        self._graphs = {}
        self._seen = {}
        self._last_graph = None
        self._fast_forward = None
        self._status = None
        self._rng_step = 0
        self._forward_rng_step = 0
        self._has_rng_steps = any(s.get("kernel") in RNG_OPS for s in self.steps)
        self._clip_scratch = {}
        if self.recipes:
            from .tensor_schedule import workspace_plan
            self._tensor_schedule = workspace_plan(self.plan,self.steps,self.recipes)

    @classmethod
    def load(cls, output_root, weights=None, *, torch=None):
        root = Path(output_root)
        plan, _, _ = validate_bundle(root)
        torch = torch or importlib.import_module("torch")
        if weights is None:
            weights = load_weights(root, plan, torch) if plan.get("parameters") else {}
        return cls(plan, weights, root, torch=torch)

    def _check(self, tensor, spec, name):
        # A tensor object that passed with the same storage and shape needs no
        # re-derivation; any rebinding (new object, storage or shape) re-checks.
        identity = (tensor.data_ptr(), tuple(tensor.shape))
        cached = self._checked.get(name)
        if cached is not None and cached[0] is tensor and cached[1] == identity:
            return cached[2]
        device = self._check_layout(tensor, spec, name)
        self._checked[name] = (tensor, identity, device)
        return device

    def _check_layout(self, tensor, spec, name):
        dtype = spec.get("dtype", "f32")
        expected = {"f32":"torch.float32", "i64":"torch.int64", "bool":"torch.bool"}.get(dtype)
        ragged_indices = {d["indices"] for d in self.plan.get("ragged_domains", [])}
        if name in ragged_indices:
            if (not getattr(tensor, "is_cuda", False) or str(tensor.dtype) != expected
                    or tensor.ndim != 1 or tensor.shape[0] >= 2**32 or not tensor.is_contiguous()
                    or tensor.data_ptr() % {"f32":4,"i64":8,"bool":1}.get(dtype,4)):
                raise ValueError(f"{name} needs a contiguous 1D CUDA {'FP32' if dtype == 'f32' else dtype} tensor")
        elif (not getattr(tensor, "is_cuda", False) or str(tensor.dtype) != expected
                or tuple(tensor.shape) != shape_of(spec, dtypes=("f32","i64","bool")) or not tensor.is_contiguous()
                or tensor.data_ptr() % {"f32":4,"i64":8,"bool":1}.get(dtype,4)):
            raise ValueError(f"{name} needs a contiguous CUDA {'FP32' if dtype == 'f32' else dtype} tensor of shape {spec['shape']}")
        device = tensor.device
        if self._device is not None and device != self._device:
            raise ValueError("all tensors in one native plan must share the same CUDA device")
        return device

    def _initialize(self, device):
        if self._closed:
            raise RuntimeError("native model runtime is closed")
        if self._initialization_failed:
            raise RuntimeError("native runtime initialization previously failed; create a new runtime")
        if self._module is not None:
            return
        torch = self.torch
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor) != (8, 0) or "A100" not in props.name:
            raise ValueError("native model execution requires an A100 (SM80)")
        self._device = device
        self._initialization_failed = True
        from openassembler.gpu.cuda_driver import Driver
        # Reuse the application's CUDA context; never create a separate one.
        with torch.cuda.device(device):
            torch.cuda.current_stream(device)
            self._stream = torch.cuda.current_stream(device)
            self._stream_id = self._stream.cuda_stream
            self._stream_handle = C.c_void_p(self._stream_id)
            self._driver = Driver()
            if hasattr(self._driver.cu,"cuCtxGetCurrent"):
                self._driver.cu.cuCtxGetCurrent.argtypes=[C.POINTER(C.c_void_p)]
                self._driver.cu.cuCtxSetCurrent.argtypes=[C.c_void_p]
                self._context=C.c_void_p()
                self._driver.ck(self._driver.cu.cuCtxGetCurrent(C.byref(self._context)),"native graph current context")
                if not self._context.value:
                    raise RuntimeError("native model requires the application's active CUDA context")
            self._graph_capable = callable(getattr(self._driver, "kernel_graph", None)) and \
                hasattr(self._driver.cu, "cuGraphCreate")
            from .kernels_semantics import STATUS_OPS
            if self.plan.get("loss") == "cross_entropy" or any(k.op in STATUS_OPS for k in self.kernels.values()):
                # Device kernels flag out-of-range indices/labels here (mapped
                # pinned memory, same address on host and device under UVA).
                self._status = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            self._module = self._driver.load(self._cubin)
            for name, kernel in self.kernels.items():
                fn = self._driver.function(self._module, name)
                actual = self._driver.func_attrs(fn)
                if actual.get("binary_version") != 80 or actual.get("num_regs") != self.ledger["kernels"][name]["registers"]:
                    raise ValueError(f"loaded native function resource mismatch: {name}")
                self._functions[name] = fn
            for name,record in self.ledger.get("tensor_kernels",{}).items():
                binary = _file(self.root,record["module"]).read_bytes()
                # validate_bundle already checked the same file; guard mutation
                # between construction and lazy loading too.
                if hashlib.sha256(binary).hexdigest() != record["cubin_sha256"]:
                    raise ValueError("native tensor module changed before loading")
                module = self._driver.load(binary)
                self._tensor_modules.append(module)
                fn = self._driver.function(module,name)
                attrs = self._driver.func_attrs(fn)
                if attrs.get("binary_version") != 80 or attrs.get("num_regs") != record["registers"]:
                    raise ValueError("loaded native tensor resources differ from their ledger")
                if record["launch"]["smem"] > 49152:
                    self._driver.ck(self._driver.cu.cuFuncSetAttribute(fn,8,record["launch"]["smem"]),"native tensor shared memory opt-in")
                self._functions[name] = fn
            for name, record in self.ledger.get("custom_kernels", {}).items():
                binary = _file(self.root, record["module"]).read_bytes()
                if hashlib.sha256(binary).hexdigest() != record["cubin_sha256"]:
                    raise ValueError("custom kernel module changed before loading")
                module = self._driver.load(binary)
                self._tensor_modules.append(module)
                fn = self._driver.function(module, name)
                attrs = self._driver.func_attrs(fn)
                if attrs.get("binary_version") != 80 or attrs.get("num_regs") != record["registers"]:
                    raise ValueError("loaded custom kernel resources differ from their ledger")
                smem = max((s["attrs"]["smem"] for s in self.steps if s.get("custom") and s["entry"] == name), default=0)
                if smem > 49152:
                    self._driver.ck(self._driver.cu.cuFuncSetAttribute(fn, 8, smem), "custom kernel shared memory opt-in")
                self._functions[name] = fn
                self._kernel_records[name] = {**record, "signature": {"op": "custom", "kernel": record["kernel"],
                                                                      "source": record["source"]},
                                              "launch": {"smem": smem}}
            external = {s["name"] for s in self.plan.get("inputs", []) + self.plan.get("parameters", [])}
            layout = self.plan.get('storage')
            if layout is None:
                self.buffers = {name: self._allocate(spec['shape'], dtype=spec.get("dtype","f32"))
                                for name, spec in self.plan.get('buffers', {}).items()
                                if name not in external and name not in self.plan.get('aliases', {})}
            else:
                self._storage_slots = [self._allocate([slot['elements']], dtype=slot.get('dtype', 'f32')) for slot in layout['slots']]
                self.buffers = {
                    name: self._storage_slots[index].narrow(0, 0, math.prod(self.specs[name]['shape'])).view(self.specs[name]['shape'])
                    for name, index in layout['assignments'].items()
                }
            for output in self.plan.get("outputs", []):
                spec = self.specs[output]
                if spec.get("dtype", "f32") != "f32":
                    continue
                self._training[output] = {"loss": self._allocate([]), "seed": self._allocate(spec["shape"])}
                if self.plan.get("loss") == "cross_entropy":
                    self._training[output]["rows"] = self._allocate(list(spec["shape"][:-1]))
                    if self.plan.get("ignore_index") is not None:
                        self._training[output]["inv_valid"] = self._allocate([])
                elif output == self.plan.get("mse_partials_for"):
                    self._training[output]["partials"] = self._allocate(mse_partial_spec(math.prod(spec["shape"]))["shape"])
            if self.plan.get("clip_grad_norm") is not None:
                grad_params = list(self.plan.get("backward", {}).get("grad_parameters", {}))
                if grad_params:
                    partials = self._allocate([len(grad_params)])
                    self._clip_scratch = {
                        "partials": partials,
                        "slots": [partials.narrow(0, i, 1).view([]) for i in range(len(grad_params))],
                        "coef": self._allocate([]),
                    }
            if self._tensor_schedule is not None:
                for name,spec in self._tensor_schedule['allocations'].items():
                    self._tensor_workspaces[name] = self._allocate(spec['shape'],dtype=spec['dtype'])
                for output,bindings in self._tensor_schedule['bindings'].items():
                    self._tensor_bindings[output] = {
                        name:self._tensor_workspaces[spec['allocation']].view(-1).narrow(
                            0,spec['offset'],math.prod(spec['shape'])).view(spec['shape'])
                        for name,spec in bindings.items()}
            else:
                for recipe in self.recipes.values():
                    for name,spec in recipe.workspaces.items():
                        self._tensor_workspaces[name] = self._allocate(spec["shape"], dtype=spec["dtype"])
        self._initialization_failed = False

    def _allocate(self, shape, *, dtype="f32"):
        count = math.prod(shape)
        torch_dtype = getattr(self.torch, {"f32":"float32", "f16":"float16", "bf16":"bfloat16", "i64":"int64", "bool":"bool"}[dtype])
        itemsize = {"f32":4,"f16":2,"bf16":2,"i64":8,"bool":1}[dtype]
        pad = 16 // itemsize
        backing = self.torch.empty([count+2*pad], dtype=torch_dtype,
                                   device=self._device)
        tensor = backing.narrow(0, pad, count).view(shape)
        self._allocations.append(backing)
        start, end = backing.data_ptr(), backing.data_ptr()+16+count*itemsize
        self._driver.memset_async(start, 0xA5, 16, self._stream_id)
        self._driver.memset_async(end, 0xA5, 16, self._stream_id)
        self._guards.append((start,end))
        return tensor

    def poison_workspace(self):
        """Poison every intermediate with NaN bits before independent replay proof."""
        if self._module is None:
            raise RuntimeError("initialize native runtime with forward before poisoning workspace")
        self.synchronize()
        with self._context_scope():
            for tensor in [*self.buffers.values(), *(v for x in self._training.values() for v in x.values())]:
                self._driver.memset_async(tensor.data_ptr(), 0xFF, tensor.numel()*tensor.element_size(), self._stream_id)
            for tensor in self._tensor_workspaces.values():
                self._driver.memset_async(tensor.data_ptr(),0xFF,tensor.numel()*tensor.element_size(),self._stream_id)
            for key in ("partials", "coef"):
                tensor = getattr(self, "_clip_scratch", {}).get(key)
                if tensor is not None:
                    self._driver.memset_async(tensor.data_ptr(), 0xFF, tensor.numel() * tensor.element_size(), self._stream_id)

    def check_canaries(self):
        """Synchronize and verify both ends of every private workspace allocation."""
        self.synchronize()
        with self._context_scope():
            bad = [i for i,(start,end) in enumerate(self._guards)
                   if self._driver.dtoh(start,16) != b"\xa5"*16 or self._driver.dtoh(end,16) != b"\xa5"*16]
        if bad:
            raise RuntimeError(f"native model workspace canary corruption: {bad}")
        return {"passed":True,"allocations":len(self._guards)}

    def _prepare(self, kernel):
        record = self._kernel_records[kernel.name]
        launch = kernel.launch
        prepared = (self._functions[kernel.name], *launch["grid"], launch["threads"], launch["smem"],
                    {"entry": kernel.name, "compiled_by": "openassembler",
                     "cubin_sha256": record.get("cubin_sha256", self.ledger["cubin_sha256"]),
                     "text_sha256": record["text_sha256"], "launch": launch})
        self._prepared[kernel.name] = prepared
        return prepared

    def _launch(self, kernel, inputs, output, *, lr=None, correction=None):
        if not getattr(self._thread, "bound", False):
            with self._launching():
                return self._launch(kernel, inputs, output, lr=lr, correction=correction)
        prepared = self._prepared.get(kernel.name) or self._prepare(kernel)
        function, gx, gy, gz, threads, smem, record = prepared
        words = [t.data_ptr() for t in inputs]
        words.append(output.data_ptr())
        if kernel.op in _STATUS_OPS:
            words.append(self._status.data_ptr())
        pointers = len(words)
        if kernel.op in ("sgd", "sgd_update") or kernel.op in SHORTLIST_SGD_OPS:
            words.append(_f32_bits(kernel.attrs.get("lr", 0.01) if lr is None else lr))
        elif kernel.op in ("adam_update", "adam_fused"):
            words.extend(_f32_bits(x) for x in (lr, *correction))
        elif kernel.op in RNG_OPS:
            words.append(self._forward_rng_step & 0xFFFFFFFFFFFFFFFF)
        elif kernel.op in ("embedding_bag", "embedding_bag_grad"):
            words.append(int(inputs[0].shape[0]))
        key = (kernel.name, *words)
        block = self._parameter_blocks.get(key)
        if block is None:
            if len(self._parameter_blocks) >= 4096:
                self._parameter_blocks.clear()
            values = (C.c_uint64 * len(words))(*words)
            base = C.addressof(values)
            block = ((C.c_void_p * len(words))(*range(base, base + 8 * len(words), 8)), values)
            self._parameter_blocks[key] = block
        self.launches.append(record)
        pending = getattr(self._thread, "pending", None)
        if pending is not None:
            pending.append((key[:pointers + 1], prepared, block))
            return
        self._driver.ck(self._driver.cu.cuLaunchKernel(function, gx, gy, gz, threads, 1, 1, smem,
                                                       self._stream_handle, block[0], None), "native model launch")

    def _launch_custom(self, step, values):
        if not getattr(self._thread, "bound", False):
            with self._launching():
                return self._launch_custom(step, values)
        from .custom_runtime import words as custom_words
        attrs = step["attrs"]
        output = values[step["output"]]
        words = custom_words(step, values, output)
        launch = {"grid": attrs["grid"], "threads": attrs["block"], "smem": attrs["smem"]}
        record = self._kernel_records[step["entry"]]
        prepared = (self._functions[step["entry"]], *attrs["grid"], tuple(attrs["block"]), attrs["smem"],
                    {"entry": step["entry"], "compiled_by": "openassembler", "custom_op": attrs.get("name"),
                     "cubin_sha256": record["cubin_sha256"], "text_sha256": record["text_sha256"],
                     "launch": launch})
        key = (step["entry"], *words)
        block = self._parameter_blocks.get(key)
        if block is None:
            if len(self._parameter_blocks) >= 4096:
                self._parameter_blocks.clear()
            values_array = (C.c_uint64 * len(words))(*words)
            base = C.addressof(values_array)
            block = ((C.c_void_p * len(words))(*range(base, base + 8 * len(words), 8)), values_array)
            self._parameter_blocks[key] = block
        self.launches.append(prepared[-1])
        pending = getattr(self._thread, "pending", None)
        if pending is not None:
            pending.append((key, prepared, block))
            return
        bx, by, bz = _block3(prepared[4])
        self._driver.ck(self._driver.cu.cuLaunchKernel(prepared[0], *attrs["grid"], bx, by, bz, attrs["smem"],
                                                       self._stream_handle, block[0], None), "custom kernel launch")

    def _issue(self, pending):
        for _, (function, gx, gy, gz, threads, smem, _), block in pending:
            bx, by, bz = _block3(threads)
            self._driver.ck(self._driver.cu.cuLaunchKernel(function, gx, gy, gz, bx, by, bz, smem,
                                                           self._stream_handle, block[0], None), "native model launch")

    def _drain(self):
        """Issue collected launches now (before a direct stream operation)."""
        pending = getattr(self._thread, "pending", None)
        if pending:
            self._issue(pending)
            pending.clear()
            self._thread.phase = None  # a split sequence is not replayed as one graph

    def _flush(self, phase):
        pending = self._thread.pending
        self._thread.pending = None
        self._last_graph = None
        if not pending:
            return
        signature = tuple(item[0] for item in pending)
        graph = self._graphs.get(phase)
        if phase is not None and graph is not None and graph["signature"] == signature:
            self._last_graph = graph
            for index in graph["scalars"]:
                block = pending[index][2]
                if block is not graph["blocks"][index]:
                    function, gx, gy, gz, threads, smem, _ = pending[index][1]
                    self._driver.set_kernel_node(graph["exec"], graph["nodes"][index], function, (gx, gy, gz),
                                                 threads, smem, block[0])
                    graph["blocks"][index] = block
            self._driver.launch_graph(graph["exec"], self._stream_handle)
            return
        self._issue(pending)
        if phase is None or not self._graph_capable:
            return
        if self._seen.get(phase) == signature:
            if graph is not None:
                self._driver.destroy_graph(graph["graph"], graph["exec"])
            handle, executable, nodes = self._driver.kernel_graph(
                [(function, (gx, gy, gz), threads, smem, block[0])
                 for _, (function, gx, gy, gz, threads, smem, _), block in pending])
            self._graphs[phase] = {"signature": signature, "graph": handle, "exec": executable, "nodes": nodes,
                                   "blocks": [item[2] for item in pending],
                                   "scalars": [i for i, item in enumerate(pending)
                                               if len(item[2][1]) > len(item[0]) - 1]}
            self._last_graph = self._graphs[phase]
        self._seen[phase] = signature

    def _emit(self, key, op, inputs, output, attrs=None):
        """Memoized host-side kernel construction for runtime-issued steps."""
        kernel = self._emitted.get(key)
        if kernel is None:
            kernel = self._emitted[key] = emit_kernel(op, inputs, output, attrs)
        return kernel

    @contextmanager
    def _context_scope(self):
        # Autograd may call backward on another CPU thread; driver current
        # contexts are thread local even when torch's device index is unchanged.
        # Nested scopes reuse the outer binding.
        if self._context is None or getattr(self._thread, "context", False):
            yield
            return
        previous = C.c_void_p()
        self._driver.ck(self._driver.cu.cuCtxGetCurrent(C.byref(previous)), "save CUDA context")
        self._driver.ck(self._driver.cu.cuCtxSetCurrent(self._context), "bind native graph context")
        self._thread.context = True
        try:
            yield
        finally:
            self._thread.context = False
            self._driver.ck(self._driver.cu.cuCtxSetCurrent(previous), "restore CUDA context")

    @contextmanager
    def _launching(self, phase=None):
        """Bind device, context and stream once for a sequence of launches.

        Launches inside the outermost scope are collected and issued when it
        closes, as one CUDA graph when ``phase`` repeats a known sequence.
        """
        if getattr(self._thread, "bound", False):
            yield
            return
        if self.torch.cuda.current_stream(self._device).cuda_stream != self._stream_id:
            raise ValueError("native runtime workspace is bound to its initialization CUDA stream")
        if self._stream_handle.value != (self._stream_id or None):
            self._stream_handle = C.c_void_p(self._stream_id)
        self.check_status()
        with self.torch.cuda.device(self._device), self._context_scope():
            self._thread.bound = True
            self._thread.pending, self._thread.phase = [], phase
            try:
                yield
            except BaseException:
                pending, self._thread.pending = self._thread.pending, None
                if pending:
                    self._issue(pending)
                raise
            else:
                self._flush(self._thread.phase)
            finally:
                self._thread.bound = False
                self._thread.pending = None

    def _run(self, phase, values, deferred=None):
        for step in self.steps:
            if step["phase"] == phase:
                if deferred is not None and step["output"] in deferred:
                    deferred[step["output"]] = [values[x] for x in step["inputs"]]
                elif step.get('alias'):
                    values[step['output']] = values[step['inputs'][0]].view(self.specs[step['output']]['shape'])
                elif step.get("custom"):
                    if step.get("zero_entry"):
                        self._launch(self.kernels[step["zero_entry"]], [], values[step["output"]])
                    self._launch_custom(step, values)
                elif step.get("tensor"):
                    recipe = self.recipes[step["entry"]]
                    bindings = {f"a{i}":values[name] for i,name in enumerate(step["inputs"])}
                    bindings.update(self._tensor_bindings[step['output']] if self._tensor_schedule is not None else self._tensor_workspaces)
                    bindings["output"] = values[step["output"]]
                    pack_slots = self._tensor_schedule['pack_slots'][step['output']] if self._tensor_schedule is not None else {}
                    for stage in recipe.stages:
                        key = pack_slots.get(stage.output)
                        if key is not None:
                            if key in self._packed_ready:
                                continue
                            self._packed_ready.add(key)
                        self._launch(stage,[bindings[x] for x in stage.inputs],bindings[stage.output])
                else:
                    self._launch(self.kernels[step["entry"]], [values[x] for x in step["inputs"]], values[step["output"]])

    def _commit_state(self, values):
        if not self._state_updates:
            return
        with self._launching("state"):
            self._run("state", values)
        for name in self._state_updates:
            self.torch.autograd.graph.increment_version(values[name])

    def forward(self, inputs, parameters=None, *, require_tape=False, _commit_state=True):
        if self._tape is not None:
            raise RuntimeError("native runtime has an outstanding backward tape; finish backward or discard_tape first")
        if require_tape and (self.plan.get("complex_inputs") or self.plan.get("has_complex_outputs")):
            raise ValueError("complex64 model interfaces support inference only")
        if parameters is not None:
            self.weights = dict(parameters)
        if isinstance(inputs, (list, tuple)):
            if len(inputs) != len(self.plan.get("inputs", [])):
                raise ValueError("native model input count mismatch")
            inputs = dict(zip((s["name"] for s in self.plan["inputs"]), inputs))
        if set(inputs) != {s["name"] for s in self.plan.get("inputs", [])}:
            raise ValueError("native model input names mismatch")
        if self.plan.get("complex_inputs"):
            from .spectral import physical_inputs
            values = physical_inputs(self.plan, inputs, self.torch)
        else:
            values = dict(inputs)
        for spec in self.plan.get("parameters", []):
            name = spec["name"]
            if name not in self.weights and spec.get("target") in self.weights:
                self.weights[name] = self.weights[spec["target"]]
            if name not in self.weights:
                raise ValueError(f"missing native model parameter {name}")
            values[name] = self.weights[name]
        devices = {self._check(values[s["name"]], s, s["name"]) for s in self.plan.get("inputs", []) + self.plan.get("parameters", [])}
        if len(devices) != 1:
            raise ValueError("native graph needs tensors on exactly one CUDA device")
        # Dense embedding and gather indices are range-checked on the device.
        # EmbeddingBag indices and offsets have no device check yet, so ragged
        # plans validate them on the host before any launch or state mutation.
        if self.plan.get("ragged_domains"):
            from .kernels_ragged import validate_offsets
            bag_indices = {domain["indices"] for domain in self.plan["ragged_domains"]}
            for domain in self.plan.get("index_domains", []):
                if domain["name"] in bag_indices:
                    indices = values[domain["name"]].detach().cpu()
                    if bool(((indices < domain["lower"]) | (indices >= domain["upper"])).any()):
                        raise ValueError(f"{domain['name']}: embedding index outside [{domain['lower']}, {domain['upper']})")
            validate_offsets(self.plan, values)
        self._initialize(next(iter(devices)))
        # Fast path: when every input/parameter address matches the run that
        # recorded the current forward graph, every launch word is identical
        # (forward has no scalar words), so replay it without re-deriving them.
        if self._has_rng_steps:
            self._forward_rng_step = self._rng_step
            self._rng_step += 1
        ragged_indices = {d["indices"] for d in self.plan.get("ragged_domains", [])}
        key = tuple(
            (values[s["name"]].data_ptr(), tuple(values[s["name"]].shape))
            if s["name"] in ragged_indices
            else values[s["name"]].data_ptr()
            for s in self.plan.get("inputs", []) + self.plan.get("parameters", [])
        )
        fast = self._fast_forward
        if not self._has_rng_steps and fast is not None and fast[0] == key and self._graphs.get("forward") is fast[1]:
            with self._launching():
                self._driver.launch_graph(fast[1]["exec"], self._stream_handle)
            values = {**fast[2], **values}
            self.launches = list(fast[3])
        else:
            # The fixed captured graph includes all first uses every iteration.
            # No validity decision survives an SGD update or a changed external input.
            self._packed_ready.clear()
            values.update(self.buffers)
            self.launches = []
            with self._launching("forward"):
                self._run("forward", values)
            graph = self._last_graph
            externals = {s["name"] for s in self.plan.get("inputs", []) + self.plan.get("parameters", [])}
            self._fast_forward = (key, graph, {k: v for k, v in values.items() if k not in externals},
                                  list(self.launches)) if (graph is not None and not self._has_rng_steps) else None
        if _commit_state:
            self._commit_state(values)
        self._last = values
        self._forward_epoch += 1
        # Inputs, weights and returned outputs are the tensors user code can
        # touch between forward and backward; an in-place edit of any of them
        # would silently change the derivative.
        self._saved_versions = {name: (values[name].data_ptr(), getattr(values[name], "_version", 0))
                                for name in self._external_names}
        self._backward_ready = True
        self._gradients = None
        if require_tape:
            self._tape = dict(self._saved_versions)
        return {name: values[name] for name in self.plan.get("outputs", [])}

    def discard_tape(self):
        self._tape = None
        self._backward_ready = False

    @property
    def launch_ledger(self):
        return self.launches

    def kernel_resources(self):
        """Return loaded driver resources and saved identities without launching work."""
        if self._module is None or self._closed:
            raise RuntimeError('initialize a live native runtime before inspecting kernel resources')
        from openassembler.container.elf import Elf
        result, modules = {}, {}
        with self._context_scope():
            for name, function in self._functions.items():
                record = self._kernel_records[name]
                relative = record.get('module', self.ledger['cubin'])
                if relative not in modules:
                    binary = _file(self.root, relative).read_bytes()
                    sections = {section.name[6:]:len(section.data) for section in Elf.parse(binary).sections
                                if section.name.startswith('.text.')}
                    listing = self.root / (relative.replace('/cubin/', '/sass/'))
                    listing = listing.with_suffix('.sass')
                    modules[relative] = (len(binary), sections, listing.stat().st_size if listing.is_file() else None)
                size, sections, listing_size = modules[relative]
                result[name] = {'signature':record['signature'],'module':relative,
                                'module_cubin_bytes':size,'kernel_text_bytes':sections[name],
                                'module_sass_bytes':listing_size,
                                'driver':self._driver.func_attrs(function),
                                'dynamic_shared_bytes':record['launch']['smem']}
        return result

    def synchronize(self):
        if self._device is not None:
            self._stream.synchronize()
            self.check_status()

    def check_status(self):
        """Raise for invalid operands detected by a checked device kernel.

        Kernels set a status word on the device without a host round trip. The error surfaces
        at the next runtime call or ``synchronize()`` after that kernel ran,
        like an asynchronous CUDA device assertion.
        """
        status = self._status[0].item() if self._status is not None else 0
        if status:
            self._status.zero_()
            if status == SINGULAR_MATRIX:
                raise ValueError("matrix inverse has a singular pivot (checked on the device)")
            if status == MASK_LENGTH_MISMATCH:
                raise ValueError("Boolean selection length differs from the compiled example shape (checked on the device)")
            if status == BRANCH_CONDITION_MISMATCH:
                raise ValueError("Boolean branch condition differs from the compiled example (checked on the device)")
            if status == SVD_DID_NOT_CONVERGE:
                raise ValueError("Jacobi SVD did not converge within the fixed sweep budget (checked on the device)")
            raise ValueError("gather index, index_select index, indexed accumulation destination, sort index or stage, "
                             "one_hot class, embedding index or cross_entropy label outside its valid range "
                             "(checked on the device)")

    def backward(self, seeds=None, *, zero_missing=False):
        return self._backward(seeds, zero_missing=zero_missing)

    def _backward(self, seeds, *, zero_missing=False, deferred=None):
        if self._last is None or not self._backward_ready:
            raise RuntimeError("native backward requires a completed forward")
        for name, identity in self._saved_versions.items():
            tensor = self._last[name]
            if (tensor.data_ptr(), getattr(tensor, "_version", 0)) != identity:
                raise RuntimeError("a saved native graph input/parameter was modified before backward")
        spec = self.plan.get("backward", {})
        if not spec.get("seed_grads"):
            raise ValueError("native model plan has no backward graph")
        if seeds is None:
            seeds = {}
        elif isinstance(seeds, (list, tuple)):
            if len(seeds) != len(spec["seed_grads"]):
                raise ValueError("native gradient seed count mismatch")
            seeds = dict(zip(spec["seed_grads"], seeds))
        if set(seeds) - set(spec["seed_grads"]):
            raise ValueError("unknown native gradient output seed")
        values = dict(self._last)
        with self._launching("backward"):
            for output, seed in spec["seed_grads"].items():
                if output in seeds:
                    self._check(seeds[output], self.specs[seed], seed)
                    values[seed] = seeds[output]
                elif zero_missing or math.prod(shape_of(self.specs[output])) == 1:
                    value = 0.0 if zero_missing else 1.0
                    self._launch(self._emit(("fill", seed, value), "fill", [], self.specs[seed], {"value": value}),
                                 [], values[seed])
                else:
                    raise ValueError("non-scalar native outputs require explicit gradient seeds")
            self._run("backward", values, deferred)
        self._tape = None
        self._backward_ready = False
        self._gradients = {"inputs": {name: values[g] for name, g in spec.get("grad_inputs", {}).items()},
                           "parameters": {name: values[g] for name, g in spec.get("grad_parameters", {}).items()}}
        return self._gradients

    def optimizer_state_dict(self):
        """CPU snapshot of all moments and step; no borrowed device storage."""
        from .optimizer import optimizer_options
        self.synchronize()
        return {"schema":1, "options":optimizer_options(self.plan.get("optimizer",{})),
                "step":self._optimizer_step,
                "moments":{n:{k:v.detach().cpu().clone() for k,v in pair.items()}
                           for n,pair in self._optimizer_state.items()}}

    def _validate_optimizer_state_dict(self, state, *, allow_nonfinite=False):
        from .optimizer import optimizer_options,optimizer_state_keys
        options=optimizer_options(self.plan.get("optimizer",{}))
        if (not isinstance(state,dict) or set(state)!={"schema","options","step","moments"} or state["schema"]!=1
                or state["options"]!=options or type(state["step"]) is not int or state["step"]<0):
            raise ValueError("optimizer checkpoint policy or step mismatch")
        keys=optimizer_state_keys(options)
        expected=set(self.plan["backward"]["grad_parameters"]) if state["step"] and keys else set()
        if not isinstance(state["moments"],dict) or set(state["moments"])!=expected:raise ValueError("optimizer checkpoint parameter names mismatch")
        for n,pair in state["moments"].items():
            if not isinstance(pair,dict) or set(pair)!=set(keys):raise ValueError("optimizer checkpoint needs complete policy state")
            for k,v in pair.items():
                if (not isinstance(v,self.torch.Tensor) or v.device.type!="cpu" or v.dtype!=self.torch.float32 or list(v.shape)!=self.specs[n]["shape"]
                        or not allow_nonfinite and not bool(self.torch.isfinite(v).all())
                        or k in ("v","max_v") and bool((v<0).any())):
                    raise ValueError("invalid optimizer checkpoint moment")
            if "max_v" in pair and bool((pair["max_v"]<pair["v"]).any()):
                raise ValueError("AMSGrad maximum must dominate the second moment")

    def load_optimizer_state_dict(self, state):
        if self._device is None or self._tape is not None or self._gradients is not None:
            raise ValueError("initialize forward and discard its tape before loading optimizer state")
        self._validate_optimizer_state_dict(state)
        previous={v.data_ptr() for pair in self._optimizer_state.values() for v in pair.values()}
        # All validation precedes replacement. Copies are host-to-device transfers.
        staged={}
        with self.torch.cuda.device(self._device),self.torch.cuda.stream(self._stream):
            for name,pair in state["moments"].items():
                staged[name]={}
                for key,value in pair.items():
                    tensor=self._allocate(self.specs[name]["shape"])
                    tensor.copy_(value.contiguous())
                    staged[name][key]=tensor
            self._stream.synchronize()
        retained=[(a,g) for a,g in zip(self._allocations,self._guards) if a.data_ptr()+16 not in previous]
        self._allocations=[a for a,_ in retained];self._guards=[g for _,g in retained]
        self._checkpoint_backings=[a for a in getattr(self,'_checkpoint_backings',[]) if a.data_ptr()+16 not in previous]
        self._optimizer_state,self._optimizer_step=staged,state["step"]

    def save_checkpoint(self, path, *, application=None, include_rng=True):
        """Atomically save all owned model/optimizer state and explicit host state."""
        from .checkpoint import save_checkpoint
        return save_checkpoint(self,path,application=application,include_rng=include_rng)

    def load_checkpoint(self, path, *, device=None, restore_rng=True):
        """Restore a complete checkpoint into new owned bindings at a boundary.

        Returned application metadata is data, not executable host orchestration.
        Old external tensor bindings are replaced and must be obtained again
        from ``weights``. Existing exposed outputs are invalidated.
        """
        from .checkpoint import stage_checkpoint,commit_checkpoint
        staged=stage_checkpoint(self,path,device=device,restore_rng=restore_rng)
        return commit_checkpoint(self,staged)

    def update(self, lr=0.01):
        self._update(lr)

    def _update(self, lr, *, deferred=None):
        from .optimizer import optimizer_options,optimizer_state_keys
        from .kernels import _float
        options=optimizer_options(self.plan.get("optimizer",{}))
        if type(lr) not in (int,float) or not math.isfinite(lr) or lr<0:raise ValueError("learning rate must be finite and nonnegative")
        _float(lr)
        if self._gradients is None:raise RuntimeError("native optimizer requires backward gradients")
        # Preflight the whole parameter set before updating any member.
        for name in self._gradients["parameters"]:
            w=self.weights[name]
            if (w.data_ptr(),getattr(w,"_version",0))!=self._saved_versions[name]:
                raise RuntimeError("a native parameter was replaced or modified before optimizer update")
        step=self._optimizer_step+1
        with self._launching("update"):
            clip_norm = self.plan.get("clip_grad_norm")
            if clip_norm is not None and self._gradients["parameters"]:
                grad_items = list(self._gradients["parameters"].items())
                scalar = {"shape": []}
                for idx, (name, gradient) in enumerate(grad_items):
                    spec = self.specs[name]
                    self._launch(self._emit(("grad_norm_sq", name), "grad_norm_sq", [spec], scalar),
                                 [gradient], self._clip_scratch["slots"][idx])
                self._launch(self._emit(("clip_grad_coef", len(grad_items)), "clip_grad_coef",
                                        [{"shape": [len(grad_items)]}], scalar, {"max_norm": float(clip_norm)}),
                             [self._clip_scratch["partials"]], self._clip_scratch["coef"])
                for name, gradient in grad_items:
                    spec = self.specs[name]
                    self._launch(self._emit(("clip_grad_scale", name), "clip_grad_scale", [spec, scalar], spec),
                                 [gradient, self._clip_scratch["coef"]], gradient)
            for name,gradient in self._gradients["parameters"].items():
                weight=self.weights[name];spec=self.specs[name]
                kernel=lambda op,arity:self._emit((op,name),op,[spec]*arity,spec,options)
                if options["name"]=="sgd":
                    if options=={"name":"sgd"}:
                        if deferred and name in self._shortlist_sgd:
                            expansion = self._shortlist_sgd[name]
                            input_specs = [self.specs[x] for x in expansion["inputs"]]
                            output_name = expansion["output"]
                            key = ("shortlist_sgd", name)
                            fused = self._emitted.get(key)
                            if fused is None:
                                fused = emit_shortlist_sgd(expansion["kernel"], input_specs, self.specs[output_name], spec)
                                self._emitted[key] = fused
                            self._launch(fused, [*deferred[output_name], weight], gradient, lr=lr)
                        else:
                            self._launch(self._emit(("sgd",name),"sgd",[spec]*2,spec),[weight,gradient],weight,lr=lr)
                    else:
                        args=[weight,gradient]
                        if options.get("momentum",0):
                            if name not in self._optimizer_state:
                                self._drain()
                                buffer=self._allocate(spec["shape"])
                                self._launch(kernel("sgd_buffer_init",2),[gradient,weight],buffer)
                                self._optimizer_state[name]={"momentum":buffer}
                            else:
                                buffer=self._optimizer_state[name]["momentum"]
                                self._launch(kernel("sgd_buffer",3),[buffer,gradient,weight],buffer)
                            args.append(buffer)
                        self._launch(kernel("sgd_update",len(args)),args,weight,lr=lr)
                else:
                    if name not in self._optimizer_state:
                        self._drain()
                        pair={k:self._allocate(spec["shape"]) for k in optimizer_state_keys(options)}
                        for value in pair.values():self._driver.memset_async(value.data_ptr(),0,value.numel()*4,self._stream_id)
                        self._optimizer_state[name]=pair
                    pair=self._optimizer_state[name]
                    correction=(lr/(1-options["beta1"]**step),math.sqrt(1-options["beta2"]**step))
                    if self.plan.get("optimizer_fusion", False):
                        self._launch(kernel("adam_fused",4),[weight,pair["m"],pair["v"],gradient],weight,
                                     lr=lr,correction=correction)
                    else:
                        for suffix in ("m","v"):
                            self._launch(kernel("adam_"+suffix,3),[pair[suffix],gradient,weight],pair[suffix])
                        second=pair["v"]
                        if options.get("amsgrad",False):
                            self._launch(kernel("adam_max",2),[pair["max_v"],second],pair["max_v"])
                            second=pair["max_v"]
                        self._launch(kernel("adam_update",4),[weight,pair["m"],second,gradient],weight,
                                     lr=lr,correction=correction)
                increment=getattr(getattr(self.torch.autograd,"graph",None),"increment_version",None)
                if increment:increment(weight)
        self._optimizer_step=step
        self._gradients=None

    def _deferred_shortlist_gradients(self):
        if not self._shortlist_sgd:
            return None
        expansion_buffers = {name for step in self._shortlist_sgd.values()
                             for name in (*step["inputs"], step["output"])}

        def span(tensor):
            ptr = tensor.data_ptr()
            return ptr, ptr + tensor.numel() * tensor.element_size()

        spans = [span(self._last[name]) for name in expansion_buffers]
        # A caller can bind a parameter to borrowed storage. Retain the
        # original expansion/update order if a parameter overlaps a buffer
        # that an expansion reads or writes.
        for weight in self.weights.values():
            start, stop = span(weight)
            if any(start < end and begin < stop for begin, end in spans):
                return None
        return {step["output"]: None for step in self._shortlist_sgd.values()}

    def train_step(self, inputs, target, lr=None):
        """One fused training step; repeated steps replay as one CUDA graph."""
        if self._module is None:
            return self._train_step(inputs, target, lr)
        with self._launching("train_step"):
            return self._train_step(inputs, target, lr)

    def _train_step(self, inputs, target, lr=None):
        if self.plan.get("inference_only"):
            raise ValueError("native model bundle was compiled for inference")
        if lr is not None:
            from .kernels import _float
            if type(lr) not in (int,float) or not math.isfinite(lr) or lr<0:
                raise ValueError("learning rate must be finite and nonnegative")
            _float(lr)
        training = self.plan.get("training")
        if training:
            values = dict(inputs)
            values[training["target"]] = target
            outputs = self.forward(values, require_tape=True, _commit_state=False)
            loss_name = training["loss_output"]
            # A model output can remain exposed for diagnostics, but only the
            # scalar loss seeds its compiled backward graph.
            deferred = self._deferred_shortlist_gradients()
            gradients = self._backward({}, deferred=deferred)
            loss = outputs[loss_name]
            prediction = outputs[training["model_output"]]
            rate = training.get("learning_rate", 0.01) if lr is None else lr
        else:
            name = self.plan.get("loss_output") or (
                self.plan["outputs"][0] if len(self.plan.get("outputs", [])) == 1 else None
            )
            if name is None:
                raise ValueError("native MSE training requires a single model output")
            logits_spec = self.specs[name]
            ce = self.plan.get("loss", "mse") == "cross_entropy"
            target_spec = {"shape": list(logits_spec["shape"][:-1]), "dtype": "i64"} if ce else logits_spec
            self._check(target, target_spec, "target")
            input_values=inputs.values() if isinstance(inputs,dict) else inputs
            if any(value.device != target.device for value in input_values):
                raise ValueError("target and model inputs must share the CUDA device")
            outputs = self.forward(inputs, require_tape=True, _commit_state=False)
            prediction = outputs[name]
            scratch = self._training[name]
            with self._launching():
                if ce:
                    ign = self.plan.get("ignore_index")
                    ls = float(self.plan.get("label_smoothing", 0.0))
                    ce_attrs = {k: v for k, v in (("ignore_index", ign), ("label_smoothing", ls if ls > 0.0 else None)) if v is not None}
                    row_spec = {"shape": list(logits_spec["shape"][:-1])}
                    if ign is not None:
                        inv_spec = {"shape": []}
                        self._launch(self._emit(("inv_valid", name, ign), "inv_valid", [target_spec], inv_spec, {"ignore_index": ign}),
                                     [target], scratch["inv_valid"])
                        self._launch(self._emit(("ce_rows", name), "ce_rows", [logits_spec, target_spec], row_spec, ce_attrs),
                                     [prediction, target], scratch["rows"])
                        self._launch(self._emit(("ce_mean", name), "ce_mean", [row_spec, inv_spec], {"shape": []}),
                                     [scratch["rows"], scratch["inv_valid"]], scratch["loss"])
                        self._launch(self._emit(("ce_grad", name), "ce_grad", [logits_spec, target_spec, inv_spec], logits_spec, ce_attrs),
                                     [prediction, target, scratch["inv_valid"]], scratch["seed"])
                    else:
                        self._launch(self._emit(("ce_rows", name), "ce_rows", [logits_spec, target_spec], row_spec, ce_attrs),
                                     [prediction, target], scratch["rows"])
                        self._launch(self._emit(("mean", name), "mean", [row_spec], {"shape": []}),
                                     [scratch["rows"]], scratch["loss"])
                        self._launch(self._emit(("ce_grad", name), "ce_grad", [logits_spec, target_spec], logits_spec, ce_attrs),
                                     [prediction, target], scratch["seed"])
                else:
                    if "partials" in scratch:
                        count = math.prod(logits_spec["shape"])
                        partials = mse_partial_spec(count)
                        self._launch(self._emit(("mse_partials", name), "mse_partials", [logits_spec] * 2, partials),
                                     [prediction, target], scratch["partials"])
                        self._launch(self._emit(("mse_finish", name), "mse_finish", [partials], {"shape": []}, {"count": count}),
                                     [scratch["partials"]], scratch["loss"])
                    else:
                        self._launch(self._emit(("mse",name),"mse",[logits_spec]*2,{"shape":[]}),
                                     [prediction,target],scratch["loss"])
                    self._launch(self._emit(("mse_grad",name),"mse_grad",[self.specs[name]]*2,self.specs[name]),
                                 [prediction,target],scratch["seed"])
            deferred = self._deferred_shortlist_gradients()
            gradients = self._backward({name: scratch["seed"]}, zero_missing=(len(self.plan.get("outputs", [])) > 1),
                                       deferred=deferred)
            loss, rate = scratch["loss"], 0.01 if lr is None else lr
        try:
            self._update(rate, deferred=deferred)
        except BaseException:
            if deferred:
                self._gradients = None
            raise
        self._commit_state(self._last)
        return {"loss": loss, "outputs": outputs, "prediction": prediction, "gradients": gradients}

    def close(self):
        if self._module is not None:
            with self.torch.cuda.device(self._device):
                self._stream.synchronize()
                with self._context_scope():
                    for graph in self._graphs.values():
                        self._driver.destroy_graph(graph["graph"], graph["exec"])
                    self._graphs = {}
                    self._fast_forward = self._last_graph = None
                    for module in self._tensor_modules:
                        self._driver.unload(module)
                    self._tensor_modules = []
                    self._driver.unload(self._module)
            self._module = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            # Destructors cannot report asynchronous device errors safely.
            # Explicit close()/context-manager calls retain normal diagnostics.
            pass


NativeRuntime = Runtime
