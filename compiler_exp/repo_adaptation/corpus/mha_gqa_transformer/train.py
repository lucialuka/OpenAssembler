from types import SimpleNamespace
import torch
import torch.nn as nn
from model import DualAttnTransformer


def main():
    torch.manual_seed(13)
    cfg = SimpleNamespace(dim=32, num_heads=4, num_kv_heads=2, hidden=64)
    model = DualAttnTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for step in range(3):
        x = torch.randn(4, 12, 32)
        target = torch.randn(4, 12, 8)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, target)
        loss.backward()
        optimizer.step()
        print(f"step={step} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
