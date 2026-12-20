"""Capture fixed normal draws and replay their CPU reference during verification."""
from __future__ import annotations

from contextlib import contextmanager


NORMAL_OP = "randn"
RNG_OPS = frozenset({NORMAL_OP, "dropout_rng", "dropout_rng_backward"})


def _normal_shape(torch, args, kwargs):
    from .graph import ModelGraphError
    from .kernels import shape_of

    size = kwargs.get("size", args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args)
    dtype = kwargs.get("dtype") or torch.get_default_dtype()
    device = kwargs.get("device")
    device = torch.get_default_device() if device is None else device
    if (set(kwargs) - {"size", "dtype", "device"} or args and "size" in kwargs
            or dtype != torch.float32 or device not in ("cpu", torch.device("cpu"))
            or not isinstance(size, (tuple, list)) or len(size) > 8):
        raise ModelGraphError("torch.randn requires a fixed FP32 CPU shape and the model RNG")
    try:
        return shape_of({"shape": size})
    except ValueError as exc:
        raise ModelGraphError(f"torch.randn requires fixed dimensions: {exc}") from exc


def _normal_mode(torch, normal):
    from .graph import ModelGraphError

    unsupported = {
        torch.rand, torch.rand_like, torch.randn_like, torch.randint, torch.randint_like,
        torch.randperm, torch.normal, torch.bernoulli, torch.multinomial,
        torch.Tensor.bernoulli_, torch.Tensor.normal_, torch.Tensor.uniform_,
        torch.Tensor.random_, torch.Tensor.exponential_, torch.Tensor.log_normal_,
    }

    class NormalMode(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.randn:
                return normal(_normal_shape(torch, args, kwargs))
            if func in unsupported:
                raise ModelGraphError(f"unsupported stochastic model operation {func.__name__}")
            return func(*args, **kwargs)

    return NormalMode()


@contextmanager
def capture_normal(torch, tracer, enabled):
    from .graph import ModelGraphError

    def lower(shape):
        if not enabled:
            raise ModelGraphError("torch.randn requires FP32 inference capture")
        return tracer.create_proxy("call_function", torch.randn, (shape,), {"dtype": torch.float32, "device": "cpu"})

    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        with _normal_mode(torch, lower):
            yield
        if not torch.equal(state, torch.get_rng_state()):
            raise ModelGraphError("the model changed the CPU random state during capture")


def shape_propagation_normal(torch):
    generator = torch.Generator(device="cpu").manual_seed(0)
    return _normal_mode(torch, lambda shape: torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu"))


@contextmanager
def replay_normal(torch, draws, rng_step):
    from .graph import ModelGraphError
    from .reference import _philox_normal

    pending = iter(draws)

    def reference(shape):
        draw = next(pending, None)
        if draw is None or tuple(draw[0]) != shape:
            raise ModelGraphError("eager torch.randn calls differ from the captured draws")
        return _philox_normal(shape, draw[1], rng_step, torch)

    with _normal_mode(torch, reference):
        yield
    if next(pending, None) is not None:
        raise ModelGraphError("eager torch.randn calls differ from the captured draws")
