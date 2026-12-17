from __future__ import annotations

import argparse
from typing import Tuple

import torch

from data.distributed_loader import MultimodalBCIBatch, SubjectStratifiedBCIDataset
from models.architecture import RiemannianEEGfNIRSBCIDecoder


class StreamingBCIDecoder:
    """
    Low-latency online BCI inference engine featuring unsupervised Riemannian
    whitening (Euclidean-to-SPD alignment) for rapid new-subject adaptation.
    """

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.model = RiemannianEEGfNIRSBCIDecoder(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.ref_inv_sqrt: torch.Tensor | None = None

    @torch.inference_mode()
    def calibrate_subject(self, calibration_covs: torch.Tensor) -> None:
        """Computes inverse square root of subject resting covariance R^{-1/2} for Riemannian recentering."""
        mean_cov = calibration_covs.to(self.device).mean(dim=0)
        evals, evecs = torch.linalg.eigh(mean_cov)
        inv_sqrt = evecs @ torch.diag(evals.clamp(min=1e-4).rsqrt()) @ evecs.T
        self.ref_inv_sqrt = inv_sqrt

    @torch.inference_mode()
    def decode_window(self, eeg: torch.Tensor, fnirs: torch.Tensor) -> Tuple[int, torch.Tensor]:
        eeg_cov = SubjectStratifiedBCIDataset._shrinkage_spd_cov(eeg.cpu()).to(self.device)
        if self.ref_inv_sqrt is not None:
            eeg_cov = self.ref_inv_sqrt @ eeg_cov @ self.ref_inv_sqrt

        batch = MultimodalBCIBatch(
            eeg=eeg.unsqueeze(0).to(self.device),
            eeg_cov=eeg_cov.unsqueeze(0),
            fnirs=fnirs.unsqueeze(0).to(self.device),
            fnirs_times=torch.linspace(0.0, 4.0, fnirs.shape[-1], device=self.device),
            label=torch.zeros(1, dtype=torch.long, device=self.device),
            subject_id=torch.zeros(1, dtype=torch.long, device=self.device),
            channel_mask=torch.ones(1, eeg.shape[0], dtype=torch.bool, device=self.device),
        )
        probs = torch.softmax(self.model(batch, grl_lambda=0.0)["logits"], dim=-1).squeeze(0)
        return int(probs.argmax().item()), probs.cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--calibrate_trials", type=int, default=12)
    args = parser.parse_args()

    decoder = StreamingBCIDecoder(args.checkpoint)
    dcfg = decoder.cfg["data"]
    cal_covs = torch.stack(
        [
            SubjectStratifiedBCIDataset._shrinkage_spd_cov(torch.randn(dcfg["eeg_channels"], dcfg["eeg_samples"]))
            for _ in range(args.calibrate_trials)
        ]
    )
    decoder.calibrate_subject(cal_covs)
    pred, probs = decoder.decode_window(
        torch.randn(dcfg["eeg_channels"], dcfg["eeg_samples"]),
        torch.randn(2, dcfg["fnirs_channels"], dcfg["fnirs_samples"]),
    )
    print(f"Decoded BCI Intent Class: {pred} | Confidence: {probs[pred].item():.3f}")


if __name__ == "__main__":
    main()
