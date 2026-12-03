"""A small sequence model that uses layers the native route lowers by composition:
Conv1d, depthwise Conv2d, GroupNorm, training-mode BatchNorm, InstanceNorm, RMSNorm,
comparisons, torch.where, masked_fill(-inf) with softmax, and sin/cos position terms.
No custom kernels and no OpenAssembler imports: the repository is used as it is."""
import torch
from torch import nn

BATCH, CHANNELS, LENGTH = 4, 8, 16


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(3, CHANNELS, 3, padding=1)
        self.group = nn.GroupNorm(2, CHANNELS)
        self.depthwise = nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1, groups=CHANNELS)
        self.batch = nn.BatchNorm2d(CHANNELS)
        self.instance = nn.InstanceNorm2d(CHANNELS, affine=True)
        self.norm = nn.RMSNorm(LENGTH)
        self.score = nn.Linear(LENGTH, LENGTH)
        self.head = nn.Linear(LENGTH, 4)

    def forward(self, x, keep):
        h = self.group(self.conv(x))                                   # [B, C, L]
        h = h.reshape(BATCH, CHANNELS, 4, 4)
        h = self.instance(self.batch(self.depthwise(h))).reshape(BATCH, CHANNELS, LENGTH)
        positions = torch.arange(LENGTH, dtype=torch.float32)
        h = self.norm(h + 0.1 * torch.sin(positions) + 0.1 * torch.cos(0.5 * positions))
        h = torch.where(h > 0, h, 0.2 * h)                             # leaky activation via where
        scores = self.score(h).masked_fill(~keep, float("-inf"))      # [B, C, L]
        return self.head(torch.softmax(scores, dim=-1))


def create_model():
    return Net()
