"""Independent NumPy reference for launch/fused_ops.json, used by `run --spec`.

`run` regenerates the exact initial contents of every buffer, calls fused_ops with them
(name -> NumPy array) and compares the returned buffers with what the kernels produced
on the GPU, within the spec's "tolerance"."""
import numpy as np


def fused_ops(b):
    x = b["x"].astype(np.float64).reshape(32, 128)
    v = x + b["bias"].astype(np.float64)
    act = 0.5 * v * (1.0 + np.tanh(0.7978846 * (v + 0.044715 * v ** 3)))
    mixed = b["resid"] + 0.5 * act.reshape(-1)
    g = b["grad"] + 0.0001 * b["param"]
    velocity = 0.9 * b["velocity"] + g
    param = b["param"] - 0.01 * velocity
    loss = np.mean((mixed - b["target"]) ** 2)
    return {"mixed": mixed, "param": param, "loss": [loss]}
