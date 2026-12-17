from __future__ import annotations

import argparse
import json

import torch

from data.distributed_loader import CausalTickReplayDataset
from models.architecture import HierarchicalLOBStochasticController


class LowLatencyExecutionEngine:
    """Deterministic risk-guarded optimal execution policy engine."""

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.model = HierarchicalLOBStochasticController(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    @torch.inference_mode()
    def compute_execution_plan(self, batch, target_shares: int) -> dict:
        for field in batch.__dataclass_fields__:
            v = getattr(batch, field)
            if isinstance(v, torch.Tensor):
                setattr(batch, field, v[:1].to(self.device))

        out = self.model(batch)
        raw_slices = out["slice_schedule"][0].cpu()
        raw_slices = raw_slices / raw_slices.sum().clamp(min=1e-6)
        max_rate = self.cfg["infer"]["max_participation_rate"]

        # Risk guardrail: cap per-slice participation rate and redistribute excess
        clipped = raw_slices.clamp(max=max_rate)
        clipped = clipped / clipped.sum().clamp(min=1e-6)
        share_schedule = [int(round(float(w) * target_shares)) for w in clipped]
        share_schedule[-1] += target_shares - sum(share_schedule)

        return {
            "target_shares": target_shares,
            "share_schedule": share_schedule,
            "market_order_ratio": [round(float(x), 3) for x in out["market_mix"][0].cpu()],
            "estimated_cost_bps": round(float(out["value_est"][0].item()) * 1e4, 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--target_shares", type=int, default=50000)
    args = parser.parse_args()

    engine = LowLatencyExecutionEngine(args.checkpoint)
    ds = CausalTickReplayDataset(engine.cfg, split="val")
    sample_batch = next(iter(ds))
    plan = engine.compute_execution_plan(sample_batch, args.target_shares)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
