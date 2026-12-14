"""Training script for llama_mini_lm (read statically by OA zero-TOML discovery)."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import LlamaConfig, LlamaMiniLM


def train_step(model, input_ids, labels, optimizer, criterion):
    optimizer.zero_grad()
    logits = model(input_ids)
    loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return loss


def main():
    torch.manual_seed(7)
    cfg = LlamaConfig()
    tokens = torch.randint(0, 512, (16, 32), dtype=torch.long)
    targets = torch.randint(0, 512, (16, 32), dtype=torch.long)
    loader = DataLoader(TensorDataset(tokens, targets), batch_size=4, shuffle=True)

    model = LlamaMiniLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    for step, (input_ids, labels) in enumerate(loader):
        loss = train_step(model, input_ids, labels, optimizer, criterion)
        scheduler.step()
        print(f"step {step:02d} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
