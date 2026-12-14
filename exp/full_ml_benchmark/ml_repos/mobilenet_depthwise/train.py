"""Training script for mobilenet_depthwise (read statically by OA zero-TOML discovery)."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MobileNetConfig, MobileNetDepthwise


def main():
    torch.manual_seed(11)
    cfg = MobileNetConfig()
    images = torch.randn(16, 3, 32, 32)
    labels = torch.randint(0, 10, (16,), dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=True)

    model = MobileNetDepthwise(cfg)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for step, (x, y) in enumerate(loader):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        print(f"step {step:02d} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
