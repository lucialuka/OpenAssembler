import torch
import torch.nn as nn
from model import CustomExtNet


def main():
    torch.manual_seed(23)
    model = CustomExtNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for step in range(3):
        x = torch.randn(8, 16)
        target = torch.randn(8, 8)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, target)
        loss.backward()
        optimizer.step()
        print(f"step={step} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
