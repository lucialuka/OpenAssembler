import torch
import torch.nn as nn


class ScaleShiftFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift):
        ctx.save_for_backward(x, scale)
        return x * scale + shift

    @staticmethod
    def backward(ctx, grad_out):
        x, scale = ctx.saved_tensors
        grad_x = grad_out * scale
        grad_scale = (grad_out * x).sum(dim=0)
        grad_shift = grad_out.sum(dim=0)
        return grad_x, grad_scale, grad_shift


class SplitActFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        pos_out = torch.relu(x)
        neg_out = torch.relu(-x)
        return pos_out, neg_out

    @staticmethod
    def backward(ctx, dpos, dneg):
        (x,) = ctx.saved_tensors
        dx = torch.where(x > 0, dpos, torch.where(x < 0, -dneg, torch.zeros_like(x)))
        return dx


def scale_shift(x, scale, shift):
    return ScaleShiftFunction.apply(x, scale, shift)


def split_act(x):
    return SplitActFunction.apply(x)


class CustomExtNet(nn.Module):
    def __init__(self, in_dim: int = 16, hidden: int = 32, out_dim: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.scale = nn.Parameter(torch.ones(hidden))
        self.shift = nn.Parameter(torch.zeros(hidden))
        self.fc_pos = nn.Linear(hidden, hidden)
        self.fc_neg = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = self.fc1(x)
        h = scale_shift(h, self.scale, self.shift)
        pos, neg = split_act(h)
        combined = self.fc_pos(pos) + self.fc_neg(neg)
        return self.head(combined)
