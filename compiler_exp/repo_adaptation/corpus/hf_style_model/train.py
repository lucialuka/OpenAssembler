import torch
import torch.nn.functional as F
from model import HFStyleModel, MiniLMConfig


def main():
    torch.manual_seed(17)
    cfg = MiniLMConfig()
    model = HFStyleModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)

    for step in range(3):
        input_ids = torch.randint(0, cfg.vocab_size, (4, 16), dtype=torch.long)
        attention_mask = torch.ones((4, 16), dtype=torch.bool)
        attention_mask[:, -2:] = False
        labels = torch.randint(0, cfg.vocab_size, (4, 16), dtype=torch.long)
        labels[:, -2:] = -100
        optimizer.zero_grad()
        out = model(input_ids, attention_mask=attention_mask)
        logits = out["logits"]
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
            label_smoothing=0.1,
        )
        loss.backward()
        optimizer.step()
        print(f"step={step} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
