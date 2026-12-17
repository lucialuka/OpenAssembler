from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, List

import torch
import yaml

from data.distributed_loader import TemporalEdgeBatch
from kernels.lorentz_ext import lorentz_pairwise_distance
from models.architecture import DualCurvatureTemporalKGForecaster


@dataclass
class ForecastResult:
    src: int
    rel: int
    predicted_dt_seconds: float
    top_entities: List[int]
    geodesic_scores: List[float]


class StreamingTKGForecaster:
    """
    Incremental streaming inference engine with per-entity hyperbolic cache
    and batched candidate geodesic scoring.
    """

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.model = DualCurvatureTemporalKGForecaster(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.k_neighbors = self.cfg["data"]["max_neighbors"]
        self.history: Dict[int, List[tuple[int, int, float]]] = {}

    @torch.inference_mode()
    def forecast_event(self, src: int, rel: int, timestamp: float, candidate_pool: torch.Tensor, top_k: int = 10) -> ForecastResult:
        hist = self.history.get(src, [])[-self.k_neighbors :]
        nbr_nodes = torch.zeros((1, self.k_neighbors), dtype=torch.long, device=self.device)
        nbr_rels = torch.zeros((1, self.k_neighbors), dtype=torch.long, device=self.device)
        nbr_dt = torch.zeros((1, self.k_neighbors), dtype=torch.float32, device=self.device)
        nbr_mask = torch.zeros((1, self.k_neighbors), dtype=torch.bool, device=self.device)

        last_dt = 60.0
        for idx, (nb_v, nb_r, nb_t) in enumerate(hist):
            nbr_nodes[0, idx] = nb_v
            nbr_rels[0, idx] = nb_r
            nbr_dt[0, idx] = max(1e-3, timestamp - nb_t)
            nbr_mask[0, idx] = True
            last_dt = max(1e-3, timestamp - nb_t)

        batch = TemporalEdgeBatch(
            src=torch.tensor([src], dtype=torch.long, device=self.device),
            dst=torch.tensor([0], dtype=torch.long, device=self.device),
            rel=torch.tensor([rel], dtype=torch.long, device=self.device),
            timestamps=torch.tensor([timestamp], dtype=torch.float64, device=self.device),
            delta_t=torch.tensor([last_dt], dtype=torch.float32, device=self.device),
            nbr_nodes=nbr_nodes,
            nbr_rels=nbr_rels,
            nbr_dt=nbr_dt,
            nbr_mask=nbr_mask,
            neg_dst=candidate_pool[:64].unsqueeze(0).to(self.device),
            halo_node_ids=torch.tensor([src], dtype=torch.long, device=self.device),
        )
        out = self.model(batch)
        query_hyp = out["query_hyp"]  # [1, D]

        # Score entire candidate pool in chunks via fused Lorentzian CUDA kernel
        cand_hyp = self.model.encode_entities_hyperbolic(candidate_pool.to(self.device)).unsqueeze(0)
        dists = lorentz_pairwise_distance(query_hyp, cand_hyp, self.model.curvature_abs).squeeze(0)
        best_vals, best_idx = torch.topk(-dists, k=min(top_k, candidate_pool.numel()))
        pred_dt = float(torch.expm1(out["pred_log_dt"].clamp(-5.0, 14.0)).item())

        top_entities = candidate_pool[best_idx.cpu()].tolist()
        if top_entities:
            self.history.setdefault(src, []).append((top_entities[0], rel, timestamp))

        return ForecastResult(
            src=src,
            rel=rel,
            predicted_dt_seconds=pred_dt,
            top_entities=top_entities,
            geodesic_scores=(-best_vals).cpu().tolist(),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--stream", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    engine = StreamingTKGForecaster(args.checkpoint)
    candidate_pool = torch.arange(0, min(4096, engine.cfg["data"]["num_entities"]), dtype=torch.long)

    with open(args.stream, "r", encoding="utf-8") as f:
        for line in f:
            event = json.loads(line)
            res = engine.forecast_event(event["src"], event["rel"], float(event["timestamp"]), candidate_pool, args.top_k)
            print(json.dumps(res.__dict__))


if __name__ == "__main__":
    main()
