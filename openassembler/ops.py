"""Call your own GPU kernels from a PyTorch model that OpenAssembler compiles.

    from openassembler.ops import custom_op

    @custom_op("kernels/activations.py:bias_gelu",
               args=lambda x, bias, out: (x, bias, out, x.shape[0], x.shape[1]))
    def bias_gelu(x, bias):                       # the PyTorch reference
        return torch.nn.functional.gelu(x + bias, approximate="tanh")

    class Block(nn.Module):
        def forward(self, x):
            return bias_gelu(self.fc(x), self.bias)

Outside OpenAssembler (your own training script, CPU tests) ``bias_gelu(...)`` simply
runs the reference. When OpenAssembler captures the model, the call becomes one graph
operation that launches the OA-compiled kernel, and ``--verify`` compares its output
(and gradients) with the reference on the CPU.

The kernel may be a Python ``@kernel``, a CUDA C/C++ ``__global__`` function or a PTX
``.entry``; its path is relative to the file that declares the op (or the repository
root). Output shapes and dtypes come from running the reference once on the CPU.

Launch description (all optional, each a value or a function of the op's inputs):

* ``block``  threads per block, int or (x, y, z); default 256.
* ``grid``   blocks, int or (x, y, z); default: enough blocks of ``block`` threads to
  cover the first output's elements.
* ``args``   ``lambda *inputs, *outputs: (...)``, the kernel's arguments in order:
  tensors become pointers, Python ints/floats become scalars of the kernel's declared
  parameter type. Default: kernel parameters named like the op's parameters take that
  input; the remaining array parameters take the outputs in order; a remaining
  integer parameter called n/numel/size/count/total/length takes the first output's
  element count.
* ``smem``   dynamic shared memory in bytes (``extern __shared__``), default 0.
* ``zero_outputs``  set the outputs to zero before each launch (for kernels that
  accumulate with atomics), default False.

Gradients (training): ``backward="derive"`` (default) differentiates the reference with
OpenAssembler's own kernels (the reference must use supported operations; it is
recomputed during backward). ``backward=<another custom_op>`` launches your backward
kernel; it is called as ``backward(grad_output, *inputs)`` (or with the op's outputs
appended, if its reference takes them) and returns one gradient per input (``None`` for
inputs without one). ``backward=None`` makes the op inference-only.

``custom_op`` can also decorate a ``torch.autograd.Function`` subclass: its ``apply`` is
intercepted during capture. Give ``reference=`` when the Function's own forward does
not run on the CPU (for example because it calls a CUDA extension).
"""
from __future__ import annotations

import inspect
from pathlib import Path
import weakref

__all__ = ["custom_op", "CustomOp"]


class CustomOp:
    """A PyTorch reference function paired with an OA-compiled kernel."""

    def __init__(self, reference, kernel, *, grid=None, block=256, args=None, smem=0,
                 backward="derive", name=None, defined_in=None, zero_outputs=False,
                 workspaces=None, _bind_self: bool = False, _pass_self_to_reference: bool = True):
        if not callable(reference):
            raise TypeError("custom_op needs a callable PyTorch reference")
        if not isinstance(kernel, str) or ":" not in kernel:
            raise ValueError("custom_op kernel must be 'path/to/file:kernel_name'")
        if backward not in ("derive", None) and not isinstance(backward, CustomOp):
            raise TypeError("backward must be 'derive', None or another custom_op")
        self.reference = reference
        self.kernel = kernel
        self.grid, self.block, self.args, self.smem = grid, block, args, smem
        self.workspaces = workspaces
        self.backward = backward
        self.zero_outputs = bool(zero_outputs)
        self.name = name or getattr(reference, "__name__", "custom_op")
        self.defined_in = defined_in
        self._bind_self = bool(_bind_self)
        self._pass_self_to_reference = bool(_pass_self_to_reference)
        self._bound_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self.__name__ = self.name
        self.__qualname__ = getattr(reference, "__qualname__", self.name)
        self.__doc__ = getattr(reference, "__doc__", None)
        self.__wrapped__ = reference

    def __get__(self, instance, owner=None):
        if instance is None or not self._bind_self:
            return self
        try:
            cached = self._bound_cache.get(instance)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        orig_ref = self.reference
        if self._pass_self_to_reference:
            def bound_reference(*args, **kwargs):
                return orig_ref(instance, *args, **kwargs)
            bound_reference.__name__ = self.name
            try:
                sig = inspect.signature(orig_ref)
                params = list(sig.parameters.values())[1:]
                bound_reference.__signature__ = sig.replace(parameters=params)
            except (TypeError, ValueError):
                pass
        else:
            bound_reference = orig_ref
        bound = CustomOp(
            bound_reference,
            self.kernel,
            grid=self.grid,
            block=self.block,
            args=self.args,
            smem=self.smem,
            backward=self.backward,
            name=self.name,
            defined_in=self.defined_in,
            zero_outputs=self.zero_outputs,
            workspaces=self.workspaces,
            _bind_self=False,
        )
        try:
            self._bound_cache[instance] = bound
        except TypeError:
            pass
        return bound

    def __repr__(self):
        return f"<custom_op {self.name} -> {self.kernel}>"

    def __call__(self, *args, **kwargs):
        proxy = _proxy_in(args, kwargs)
        if proxy is not None:
            return proxy.tracer.create_proxy("call_function", self, args, kwargs)
        return self.reference(*args, **kwargs)

    # Kernel files are resolved next to the declaring module first, then from the root.
    def kernel_path(self, root: Path) -> Path:
        relative = self.kernel.rsplit(":", 1)[0]
        candidates = []
        if self.defined_in:
            candidates.append(Path(self.defined_in).resolve().parent / relative)
        candidates.append(Path(root) / relative)
        for path in candidates:
            if path.is_file():
                return path.resolve()
        raise FileNotFoundError(f"custom_op {self.name}: kernel file {relative!r} not found next to "
                                f"{self.defined_in or 'the model'} or in the repository root")

    @property
    def kernel_name(self) -> str:
        return self.kernel.rsplit(":", 1)[1]


def _proxy_in(args, kwargs):
    try:
        from torch.fx import Proxy
    except ImportError:            # PyTorch absent: nothing can be tracing
        return None
    for value in [*args, *kwargs.values()]:
        if isinstance(value, Proxy):
            return value
        if isinstance(value, (tuple, list)):
            for item in value:
                if isinstance(item, Proxy):
                    return item
    return None


def custom_op(kernel, *, grid=None, block=256, args=None, smem=0, backward="derive",
              reference=None, name=None, zero_outputs=False):
    """Decorator: see the module documentation."""

    def decorate(target):
        frame_file = None
        try:
            frame_file = inspect.getsourcefile(target)
        except TypeError:
            pass
        if isinstance(target, type):
            return _decorate_function_class(target, kernel, grid=grid, block=block, args=args, smem=smem,
                                            backward=backward, reference=reference, name=name,
                                            defined_in=frame_file, zero_outputs=zero_outputs)
        op = CustomOp(reference or target, kernel, grid=grid, block=block, args=args, smem=smem,
                      backward=backward, name=name or getattr(target, "__name__", None),
                      defined_in=frame_file, zero_outputs=zero_outputs)
        return op

    return decorate


def _decorate_function_class(cls, kernel, *, reference, defined_in, **options):
    """Intercept an autograd.Function's apply during capture; keep it intact otherwise."""
    try:
        import torch
    except ImportError as error:
        raise TypeError("custom_op on a class needs PyTorch") from error
    if not issubclass(cls, torch.autograd.Function):
        raise TypeError("custom_op decorates functions or torch.autograd.Function subclasses")
    original = cls.apply

    def run_reference(*args, **kwargs):
        return original(*args, **kwargs)

    run_reference.__name__ = cls.__name__
    try:                                     # forward(ctx, x, ...) -> reference(x, ...)
        signature = inspect.signature(cls.forward)
        run_reference.__signature__ = signature.replace(parameters=list(signature.parameters.values())[1:])
    except (TypeError, ValueError):
        pass
    op = CustomOp(reference or run_reference, kernel, defined_in=defined_in,
                  name=options.pop("name") or cls.__name__, **options)

    def apply(*args, **kwargs):
        if _proxy_in(args, kwargs) is not None:
            return op(*args, **kwargs)
        return original(*args, **kwargs)

    cls.apply = staticmethod(apply)
    cls._openassembler_custom_op = op
    return cls
