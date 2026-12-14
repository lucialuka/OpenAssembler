"""Vision Transformer (ViT) encoder classifier.

Zero-TOML OpenAssembler ML repository testcase:
- Patch embedding via Conv2d(kernel_size=patch, stride=patch)
- Learnable positional embeddings (nn.Parameter)
- nn.MultiheadAttention (batch_first=True, dropout=0.1, bias=False)
- LayerNorm + tanh-GELU MLP + Philox Dropout (dropout="rng")
- Mean pooling + Linear classification head + CrossEntropyLoss + AdamW
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ViTConfig:
    img_size: int = 32
    patch_size: int = 8
    in_channels: int = 3
    num_classes: int = 10
    embed_dim: int = 64
    num_heads: int = 4
    mlp_ratio: int = 2
    num_layers: int = 2
    dropout: float = 0.1


class ViTBlock(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.embed_dim)
        self.attn = nn.MultiheadAttention(
            cfg.embed_dim,
            cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
            bias=False,
        )
        self.drop1 = nn.Dropout(cfg.dropout)
        self.norm2 = nn.LayerNorm(cfg.embed_dim)
        mlp_dim = cfg.embed_dim * cfg.mlp_ratio
        self.fc1 = nn.Linear(cfg.embed_dim, mlp_dim)
        self.drop_mid = nn.Dropout(cfg.dropout)
        self.fc2 = nn.Linear(mlp_dim, cfg.embed_dim)
        self.drop2 = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        ff = self.fc2(self.drop_mid(F.gelu(self.fc1(self.norm2(x)), approximate="tanh")))
        return x + self.drop2(ff)


class ViTEncoder(nn.Module):
    def __init__(self, cfg: ViTConfig | None = None):
        super().__init__()
        cfg = cfg or ViTConfig()
        if cfg.img_size % cfg.patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size")
        num_patches = (cfg.img_size // cfg.patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            cfg.in_channels,
            cfg.embed_dim,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, cfg.embed_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([ViTBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, cfg.num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(images).flatten(2).transpose(1, 2)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))
