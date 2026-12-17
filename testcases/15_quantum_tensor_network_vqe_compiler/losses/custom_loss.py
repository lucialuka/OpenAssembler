from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class VariationalEnergyFidelityLoss(nn.Module):
    """
    Hardware-aware VQE compilation objective:
      1. Variational Rayleigh-Ritz ground-state energy gap <H> - E_ref
      2. Hamiltonian variance penalty Var_H(psi) enforcing eigenstate convergence
      3. Superconducting T1/T2 decoherence-weighted gate depth penalty
      4. Von Neumann entanglement entropy bottleneck regularizer (keeps MPS bond truncation exact)
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        lcfg = cfg["loss"]
        self.w_e = lcfg["energy_weight"]
        self.w_var = lcfg["variance_weight"]
        self.w_noise = lcfg["noise_cost_weight"]
        self.w_ent = lcfg["entanglement_reg_weight"]

    def forward(self, out: Dict[str, torch.Tensor], batch) -> Dict[str, torch.Tensor]:
        energy_gap = (out["energy"] - batch.ref_ground_energy).mean()
        variance_term = torch.sqrt(out["energy_var"].clamp(min=1e-6)).mean()
        noise_term = out["noise_cost"].mean()
        ent_reg = out["entanglement_entropy"].mean()

        total = self.w_e * energy_gap + self.w_var * variance_term + self.w_noise * noise_term + self.w_ent * ent_reg
        return {
            "total": total,
            "energy": out["energy"].mean().detach(),
            "variance": variance_term.detach(),
            "noise_cost": noise_term.detach(),
        }
