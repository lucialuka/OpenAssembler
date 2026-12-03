"""Ordinary PyTorch training script (host code, not compiled by OpenAssembler).

    python train.py --steps 20
"""
import argparse

import torch

from model import BATCH, SEQ, VOCAB, create_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(5)
    model = create_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
    tokens = torch.randint(0, VOCAB, (BATCH, SEQ + 1))      # next-token prediction on random text
    inputs, labels = tokens[:, :-1], tokens[:, 1:].reshape(-1)
    for step in range(args.steps):
        loss = torch.nn.functional.cross_entropy(model(inputs), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"step {step:3d}  loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
