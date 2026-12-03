"""A small MLP whose forward calls four custom GPU kernels.

Three are registered here with openassembler.ops.custom_op; the fourth (swiglu) is a
plain function registered only in openassembler.toml, so this file would not need to
change for it. In ordinary PyTorch every op runs its reference implementation.
"""
import torch
from torch import nn

try:
    from openassembler.ops import custom_op
except ImportError:                      # training without OpenAssembler installed
    def custom_op(*args, **kwargs):
        return lambda function: function

ROWS, WIDTH = 32, 64


@custom_op("kernels/rows.cu:rmsnorm_rows", grid=lambda x, w: x.shape[0], block=32,
           args=lambda x, w, out: (x, w, out, x.shape[0], x.shape[1], 1e-6))
def rmsnorm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w


@custom_op("kernels/act.py:bias_gelu_backward", zero_outputs=True,
           args=lambda grad, x, bias, gx, gb: (grad, x, bias, gx, gb, x.shape[0], x.shape[1]))
def bias_gelu_backward(grad, x, bias):
    v = x + bias
    t = torch.tanh(0.7978846 * (v + 0.044715 * v ** 3))
    d = 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * 0.7978846 * (1 + 3 * 0.044715 * v * v)
    gx = grad * d
    return gx, gx.sum(0)


@custom_op("kernels/act.py:bias_gelu", backward=bias_gelu_backward,
           args=lambda x, bias, out: (x, bias, out, x.shape[0], x.shape[1]))
def bias_gelu(x, bias):
    return torch.nn.functional.gelu(x + bias, approximate="tanh")


@custom_op("kernels/rows.cu:softmax_rows", grid=lambda x: x.shape[0], block=128, smem=128 * 4,
           args=lambda x, out: (x, out, x.shape[0], x.shape[1]))
def softmax(x):
    return torch.softmax(x, dim=-1)


def swiglu(gate, up):                    # registered in openassembler.toml
    return torch.nn.functional.silu(gate) * up


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(16, WIDTH)
        self.norm = nn.Parameter(torch.ones(WIDTH))
        self.bias = nn.Parameter(torch.randn(WIDTH) * 0.1)
        self.gate = nn.Linear(WIDTH, WIDTH)
        self.up = nn.Linear(WIDTH, WIDTH)
        self.out = nn.Linear(WIDTH, 10)

    def forward(self, x):
        h = bias_gelu(rmsnorm(self.inp(x), self.norm), self.bias)
        h = swiglu(self.gate(h), self.up(h))
        return softmax(self.out(h))


def create_model():
    return Net()
