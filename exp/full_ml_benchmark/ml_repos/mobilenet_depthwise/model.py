"""MobileNet-style depthwise-separable CNN classifier.

Zero-TOML OpenAssembler ML repository testcase:
- Depthwise Conv2d (groups=C) + Pointwise 1x1 Conv2d
- BatchNorm2d (batch stats in training mode) + GroupNorm
- Hardswish and ReLU6 activations
- AdaptiveAvgPool2d(1) + Linear classifier head
"""
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class MobileNetConfig:
    in_channels: int = 3
    num_classes: int = 10
    base_channels: int = 16
    img_size: int = 32


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups_gn: int = 4, use_hardswish: bool = False):
        super().__init__()
        act_cls = nn.Hardswish if use_hardswish else nn.ReLU6
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.dw_norm = nn.BatchNorm2d(in_ch)
        self.dw_act = act_cls()
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pw_norm = nn.GroupNorm(groups_gn, out_ch)
        self.pw_act = act_cls()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw_act(self.dw_norm(self.depthwise(x)))
        return self.pw_act(self.pw_norm(self.pointwise(h)))


class MobileNetDepthwise(nn.Module):
    def __init__(self, cfg: MobileNetConfig | None = None):
        super().__init__()
        cfg = cfg or MobileNetConfig()
        c1 = cfg.base_channels
        c2 = cfg.base_channels * 2
        c3 = cfg.base_channels * 4
        self.stem = nn.Sequential(
            nn.Conv2d(cfg.in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.Hardswish(),
        )
        self.stage1 = DepthwiseSeparableBlock(c1, c2, stride=1, groups_gn=4, use_hardswish=False)
        self.stage2 = DepthwiseSeparableBlock(c2, c3, stride=2, groups_gn=8, use_hardswish=True)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(c3, cfg.num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        h = self.stem(images)
        h = self.stage1(h)
        h = self.stage2(h)
        return self.classifier(torch.flatten(self.pool(h), 1))
