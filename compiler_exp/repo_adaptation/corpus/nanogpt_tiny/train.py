import torch
from model import GPT, GPTConfig


def main():
    torch.manual_seed(7)
    cfg = GPTConfig()
    model = GPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-4)

    for step in range(3):
        idx = torch.randint(0, cfg.vocab_size, (4, cfg.block_size), dtype=torch.long)
        targets = torch.randint(0, cfg.vocab_size, (4, cfg.block_size), dtype=torch.long)
        targets[:, -1] = -1
        optimizer.zero_grad()
        logits, loss = model(idx, targets)
        loss.backward()
        optimizer.step()
        scheduler.step()
        print(f"step={step} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
