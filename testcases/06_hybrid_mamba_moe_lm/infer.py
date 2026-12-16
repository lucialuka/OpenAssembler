"""Hybrid KV-cache + Recurrent SSM-state batched inference engine for 06_hybrid_mamba_moe_lm."""

from __future__ import annotations

import argparse
from typing import List

import torch
import torch.nn.functional as F
import yaml

from models.hybrid_mamba_moe import HybridInferenceCache, HybridMambaMoELM


def sample_top_p(logits: torch.Tensor, temperature: float = 0.8, top_p: float = 0.9) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    probs = F.softmax(logits.float() / temperature, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    cutoff = cum_probs - sorted_probs > top_p
    sorted_probs[cutoff] = 0.0
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    next_idx = torch.multinomial(sorted_probs, num_samples=1)
    return torch.gather(sorted_indices, -1, next_idx)


@torch.inference_mode()
def generate_batch(
    model: HybridMambaMoELM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    eos_token_id: int = 2,
) -> torch.Tensor:
    device = prompt_ids.device
    cache = HybridInferenceCache()
    generated = [prompt_ids]

    # Prefill phase: populates both GQA KV-cache and Mamba-2 recurrent/conv states
    out = model(prompt_ids, cache=cache, return_mtp=False)
    next_token = sample_top_p(out["logits"][:, -1, :], temperature=temperature, top_p=top_p)
    generated.append(next_token)
    finished = (next_token.squeeze(-1) == eos_token_id)

    # Decode phase: O(1) memory per Mamba layer + cached KV for 1-in-4 GQA layers
    for _ in range(max_new_tokens - 1):
        if bool(finished.all()):
            break
        out = model(next_token, cache=cache, return_mtp=False)
        next_token = sample_top_p(out["logits"][:, -1, :], temperature=temperature, top_p=top_p)
        next_token = torch.where(
            finished.unsqueeze(-1),
            torch.full_like(next_token, eos_token_id),
            next_token,
        )
        generated.append(next_token)
        finished = finished | (next_token.squeeze(-1) == eos_token_id)

    return torch.cat(generated, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Mamba-2 + MoE Inference")
    parser.add_argument("--config", type=str, default="configs/train_7b_hybrid.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--prompts", nargs="+", default=["Explain associative scan in CUDA:"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridMambaMoELM(cfg["model"]).to(device).eval()

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state.get("model", state), strict=False)

    # Byte-level demo tokenization fallback when external BPE tokenizer is not mounted
    encoded: List[List[int]] = [[min(b + 3, cfg["model"]["vocab_size"] - 1) for b in p.encode("utf-8")] for p in args.prompts]
    max_len = max(len(seq) for seq in encoded)
    padded = [seq + [cfg["data"]["eos_token_id"]] * (max_len - len(seq)) for seq in encoded]
    prompt_tensor = torch.tensor(padded, dtype=torch.long, device=device)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output_ids = generate_batch(
            model,
            prompt_tensor,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            eos_token_id=cfg["data"]["eos_token_id"],
        )

    for idx, seq in enumerate(output_ids.tolist()):
        print(f"[Prompt {idx}] generated_tokens={len(seq)} head={seq[:16]}")


if __name__ == "__main__":
    main()
