"""Classifier-head kernels: per-row cross-entropy and arg-max (integer labels / predictions)."""
from openassembler.pyfront import Array, f32, i32, kernel
from openassembler.pyfront import ctaid_x, exp, log, ntid_x, tid_x


@kernel
def softmax_xent_rows(logits: Array(f32), labels: Array(i32), loss: Array(f32), rows: i32, classes: i32):
    """loss[r] = logsumexp(logits[r, :]) - logits[r, labels[r]]  (one thread per row)."""
    r = ctaid_x() * ntid_x() + tid_x()
    if r < rows:
        base = r * classes
        top = logits[base]
        for k in range(1, classes):
            top = max(top, logits[base + k])
        total = 0.0
        for k in range(0, classes):
            total = total + exp(logits[base + k] - top)
        loss[r] = top + log(total) - logits[base + labels[r]]


@kernel
def argmax_rows(logits: Array(f32), pred: Array(i32), rows: i32, classes: i32):
    """pred[r] = index of the largest logit in row r (first one wins ties)."""
    r = ctaid_x() * ntid_x() + tid_x()
    if r < rows:
        base = r * classes
        best = 0
        best_value = logits[base]
        for k in range(1, classes):
            v = logits[base + k]
            if v > best_value:
                best_value = v
                best = k
        pred[r] = best
