"""Training script for custom_kernel_hybrid (read statically by OA discovery)."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import HybridConfig, HybridCustomNet


def main():
    torch.manual_seed(17)
    cfg = HybridConfig()
    inputs = torch.randn(64, 32)
    labels = torch.randint(0, 8, (64,), dtype=torch.long)
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=32, shuffle=True)

    model = HybridCustomNet(cfg)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    for step, (x, y) in enumerate(loader):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        print(f"step {step:02d} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
