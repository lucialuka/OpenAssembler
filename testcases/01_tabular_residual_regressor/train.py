"""Ordinary PyTorch training script (host code).

OpenAssembler does NOT compile or run this file: it compiles the model in ``model.py`` plus
the loss/optimizer named in ``openassembler.toml``. The script is here because real
repositories have one, and to give you a CPU baseline to compare against.

    python train.py --steps 20
"""
import argparse

import torch

from model import BATCH, FEATURES, create_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(7)
    model = create_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    x = torch.randn(BATCH, FEATURES)
    y = x[:, :1] * 0.5 - x[:, 1:2] * 0.25          # a learnable synthetic target
    for step in range(args.steps):
        loss = torch.nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"step {step:3d}  loss {loss.item():.5f}")


if __name__ == "__main__":
    main()
