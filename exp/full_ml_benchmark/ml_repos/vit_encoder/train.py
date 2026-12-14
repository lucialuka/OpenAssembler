"""Training script for vit_encoder (read statically by OA zero-TOML discovery)."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import ViTConfig, ViTEncoder


def main():
    torch.manual_seed(13)
    cfg = ViTConfig()
    images = torch.randn(16, 3, 32, 32)
    labels = torch.randint(0, 10, (16,), dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=True)

    model = ViTEncoder(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    for step, (x, y) in enumerate(loader):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        print(f"step {step:02d} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
