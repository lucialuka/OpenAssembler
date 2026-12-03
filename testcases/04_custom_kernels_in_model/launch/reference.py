"""NumPy references for the launch specs in this folder (used by `run --spec`)."""
import numpy as np


def softmax_rows(b):
    x = b["x"].astype(np.float64).reshape(32, 10)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return {"out": (e / e.sum(axis=1, keepdims=True)).reshape(-1)}
