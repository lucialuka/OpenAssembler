import torch
import torch.nn as nn
from model import ResNetTiny


def main():
    torch.manual_seed(11)
    model = ResNetTiny(num_classes=10)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for step in range(3):
        x = torch.randn(4, 3, 16, 16)
        y = torch.randint(0, 10, (4,), dtype=torch.long)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        print(f"step={step} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
