from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiniLMConfig:
    vocab_size: int = 64
    hidden_size: int = 32
    num_heads: int = 4
    max_position_embeddings: int = 16
    intermediate_size: int = 64


class HFStyleModel(nn.Module):
    def __init__(self, config: MiniLMConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_positions = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None):
        B, T = input_ids.size()
        pos = torch.arange(0, T, dtype=torch.long, device=input_ids.device)
        x = self.embed_tokens(input_ids) + self.embed_positions(pos)

        h = self.norm1(x)
        H = self.config.num_heads
        D = self.config.hidden_size // H
        q = self.q_proj(h).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(h).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(h).view(B, T, H, D).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
        causal = torch.triu(torch.ones(T, T, device=input_ids.device), diagonal=1).bool()
        scores = scores.masked_fill(causal, -1e9)
        if attention_mask is not None:
            pad_mask = (~attention_mask).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(pad_mask, -1e9)
        probs = F.softmax(scores, dim=-1)
        attn_out = (probs @ v).transpose(1, 2).contiguous().view(B, T, H * D)
        x = x + self.o_proj(attn_out)

        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        logits = self.lm_head(x)
        return {"logits": logits}
