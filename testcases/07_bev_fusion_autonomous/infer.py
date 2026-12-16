"""Streaming temporal BEV inference engine with ego-motion ring buffer and 3D BEV NMS."""

from __future__ import annotations

import argparse
from collections import deque
from typing import Deque, Dict, List

import torch
import yaml

from data.distributed_multimodal_loader import MultiModalBEVDataset
from models.bev_fusion_net import BEVFusionNet


def bev_box_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    score_thresh: float = 0.35,
    iou_thresh: float = 0.2,
    max_dets: int = 100,
) -> Dict[str, torch.Tensor]:
    """Axis-aligned BEV NMS filter over predicted 3D detections."""
    keep_mask = scores >= score_thresh
    boxes, scores, labels = boxes[keep_mask], scores[keep_mask], labels[keep_mask]
    if boxes.numel() == 0:
        return {"boxes": boxes, "scores": scores, "labels": labels}

    order = torch.argsort(scores, descending=True)
    selected: List[int] = []
    for idx in order.tolist():
        if len(selected) >= max_dets:
            break
        cand = boxes[idx]
        suppressed = False
        for s_idx in selected:
            ref = boxes[s_idx]
            dx = max(0.0, min(cand[0] + cand[3] * 0.5, ref[0] + ref[3] * 0.5) - max(cand[0] - cand[3] * 0.5, ref[0] - ref[3] * 0.5))
            dy = max(0.0, min(cand[1] + cand[4] * 0.5, ref[1] + ref[4] * 0.5) - max(cand[1] - cand[4] * 0.5, ref[1] - ref[4] * 0.5))
            inter = float(dx * dy)
            union = float(cand[3] * cand[4] + ref[3] * ref[4]) - inter
            if inter / max(union, 1e-6) > iou_thresh:
                suppressed = True
                break
        if not suppressed:
            selected.append(idx)

    sel = torch.tensor(selected, dtype=torch.long, device=boxes.device)
    return {"boxes": boxes[sel], "scores": scores[sel], "labels": labels[sel]}


class StreamingBEVInferencer:
    def __init__(self, model: BEVFusionNet, queue_len: int = 4) -> None:
        self.model = model.eval()
        self.bev_ring_buffer: Deque[torch.Tensor] = deque(maxlen=queue_len)

    @torch.inference_mode()
    def step(
        self,
        frame: Dict[str, torch.Tensor],
        device: torch.device,
        score_thresh: float = 0.35,
        nms_iou: float = 0.2,
    ) -> Dict[str, torch.Tensor]:
        prev_bev = self.bev_ring_buffer[-1] if self.bev_ring_buffer else None
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = self.model(
                images=frame["images"].unsqueeze(0).to(device),
                points=[frame["points"].to(device)],
                cam2ego=frame["cam2ego"].unsqueeze(0).to(device),
                intrinsics=frame["intrinsics"].unsqueeze(0).to(device),
                ego_delta=frame["ego_delta"].unsqueeze(0).to(device),
                prev_bev=prev_bev,
            )
        self.bev_ring_buffer.append(out["bev_features"])
        probs = out["pred_logits"][0].sigmoid()
        scores, labels = probs.max(dim=-1)
        return bev_box_nms(
            out["pred_boxes"][0],
            scores,
            labels,
            score_thresh=score_thresh,
            nms_iou=nms_iou,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming BEVFusion Inference")
    parser.add_argument("--config", type=str, default="configs/bev_fusion_large.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--score-thresh", type=float, default=0.35)
    parser.add_argument("--nms-iou", type=float, default=0.2)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BEVFusionNet(cfg).to(device).eval()
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("ema_model", ckpt), strict=False)

    dataset = MultiModalBEVDataset(
        data_root="./nuscenes_processed",
        num_samples=args.num_frames,
        num_cameras=cfg["sensor_rig"]["num_cameras"],
        image_size=tuple(cfg["sensor_rig"]["image_size"]),
        augment=False,
    )
    runner = StreamingBEVInferencer(model, queue_len=cfg["model"]["temporal_queue_len"])
    for idx in range(args.num_frames):
        dets = runner.step(dataset[idx], device, args.score_thresh, args.nms_iou)
        print(f"frame={idx:03d} detections={dets['boxes'].size(0)}")


if __name__ == "__main__":
    main()
