"""SGD with momentum and weight decay as a single fused update kernel."""
from openassembler.pyfront import Array, f32, i32, kernel
from openassembler.pyfront import ctaid_x, ntid_x, tid_x


@kernel
def sgd_momentum(param: Array(f32), grad: Array(f32), velocity: Array(f32), n: i32,
                 lr: f32, momentum: f32, weight_decay: f32):
    """PyTorch SGD semantics: g = grad + wd * p;  v = momentum * v + g;  p = p - lr * v."""
    i = ctaid_x() * ntid_x() + tid_x()
    if i < n:
        g = grad[i] + weight_decay * param[i]
        v = momentum * velocity[i] + g
        velocity[i] = v
        param[i] = param[i] - lr * v
