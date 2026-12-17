from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.mps_triton_ops import local_pauli_expectations, mps_two_site_gate_step


def build_su4_gate_from_angles(angles: torch.Tensor) -> torch.Tensor:
    """
    Constructs a hardware-native parameterized 2-qubit entangling gate:
      U(theta) = (RY(a0) x RY(a1)) * exp(-i * a2 * ZZ/2) * (RZ(a3) x RZ(a4))
    angles: [B, 5] -> U: [B, 4, 4] complex64
    """
    b = angles.shape[0]
    device = angles.device
    a0, a1, a2, a3, a4 = angles.unbind(dim=-1)

    def ry(t):
        c, s = torch.cos(0.5 * t), torch.sin(0.5 * t)
        return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2).to(torch.complex64)

    def rz(t):
        em = torch.complex(torch.cos(-0.5 * t), torch.sin(-0.5 * t))
        ep = torch.complex(torch.cos(0.5 * t), torch.sin(0.5 * t))
        z = torch.zeros_like(em)
        return torch.stack([torch.stack([em, z], dim=-1), torch.stack([z, ep], dim=-1)], dim=-2)

    def kron2(m1, m2):
        return torch.einsum("bij,bkl->bikjl", m1, m2).reshape(b, 4, 4)

    u_ry = kron2(ry(a0), ry(a1))
    u_rz = kron2(rz(a3), rz(a4))
    zz_phase = torch.stack(
        [
            torch.complex(torch.cos(-0.5 * a2), torch.sin(-0.5 * a2)),
            torch.complex(torch.cos(0.5 * a2), torch.sin(0.5 * a2)),
            torch.complex(torch.cos(0.5 * a2), torch.sin(0.5 * a2)),
            torch.complex(torch.cos(-0.5 * a2), torch.sin(-0.5 * a2)),
        ],
        dim=-1,
    )
    u_zz = torch.diag_embed(zz_phase)
    return u_ry @ u_zz @ u_rz


class HardwareAwareHamiltonianTransformer(nn.Module):
    """Encodes Pauli-string Hamiltonians + hardware qubit noise/connectivity into circuit parameters."""

    def __init__(self, num_qubits: int, d_model: int, num_heads: int, num_layers: int, depth: int, dropout: float) -> None:
        super().__init__()
        self.num_qubits = num_qubits
        self.depth = depth
        self.pauli_emb = nn.Embedding(4, d_model)
        self.coeff_proj = nn.Linear(1, d_model)
        self.noise_proj = nn.Linear(3, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, num_qubits, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        # Predict 5 continuous angles + 1 gate-active soft gate per bond pair per circuit layer
        self.angle_head = nn.Linear(d_model * 2, depth * 5)
        self.gate_gate_head = nn.Linear(d_model * 2, depth)

    def forward(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        # Aggregate Pauli terms weighted by coefficients into per-qubit tokens [B, Q, D]
        p_tok = self.pauli_emb(batch.pauli_ops)  # [B, K, Q, D]
        c_w = self.coeff_proj(batch.pauli_coeffs.unsqueeze(-1)).unsqueeze(2)  # [B, K, 1, D]
        q_tokens = (p_tok * torch.tanh(c_w)).mean(dim=1)
        q_tokens = q_tokens + self.noise_proj(batch.qubit_noise) + self.pos_emb

        # Hardware topology message mixing via normalized adjacency
        deg = batch.coupling_adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        q_tokens = q_tokens + torch.bmm(batch.coupling_adj / deg, q_tokens)
        h = self.encoder(q_tokens)  # [B, Q, D]

        # Build pairwise bond representations for adjacent qubits (i, i+1)
        pair_h = torch.cat([h[:, :-1], h[:, 1:]], dim=-1)  # [B, Q-1, 2D]
        b, n_bonds, _ = pair_h.shape
        angles = math.pi * torch.tanh(self.angle_head(pair_h)).view(b, n_bonds, self.depth, 5)
        gate_probs = torch.sigmoid(self.gate_gate_head(pair_h)).view(b, n_bonds, self.depth)
        return angles, gate_probs


class QuantumTensorNetworkVQECompiler(nn.Module):
    """
    End-to-end Neural Quantum Circuit Synthesizer & Differentiable MPS Simulator:
      1. Pauli-Hamiltonian + Hardware-Noise Graph Transformer
      2. Brick-wall Two-Qubit SU(4) Gate Synthesizer
      3. Differentiable CUDA MPS Tensor Network State Evolution + Pauli Expectation Head
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        dcfg, mcfg = cfg["data"], cfg["model"]
        self.num_qubits = dcfg["num_qubits"]
        self.depth = mcfg["circuit_depth"]
        self.bond_dim = mcfg["mps_bond_dim"]
        self.compiler = HardwareAwareHamiltonianTransformer(
            num_qubits=self.num_qubits,
            d_model=mcfg["d_model"],
            num_heads=mcfg["num_heads"],
            num_layers=mcfg["num_layers"],
            depth=self.depth,
            dropout=mcfg["dropout"],
        )

    def _init_zero_mps(self, batch_size: int, device: torch.device) -> List[torch.Tensor]:
        """Initializes |00...0> product state as list of [B, 2, chi, chi] complex64 tensors."""
        sites = []
        for _ in range(self.num_qubits):
            t = torch.zeros((batch_size, 2, self.bond_dim, self.bond_dim), device=device, dtype=torch.complex64)
            t[:, 0, 0, 0] = 1.0 + 0.0j
            sites.append(t)
        return sites

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        b = batch.pauli_ops.shape[0]
        device = batch.pauli_ops.device
        angles, gate_probs = self.compiler(batch)  # [B, Q-1, D, 5], [B, Q-1, D]

        sites = self._init_zero_mps(b, device)
        entanglement_entropies = []

        # Brick-wall entangling sweep across circuit depth using custom CUDA MPS contraction
        for layer in range(self.depth):
            offset = layer % 2
            for q in range(offset, self.num_qubits - 1, 2):
                # Modulate gate angles by learned gate activation probability
                eff_angles = angles[:, q, layer, :] * gate_probs[:, q, layer : layer + 1]
                u_gate = build_su4_gate_from_angles(eff_angles)
                sites[q], sites[q + 1], s_vals = mps_two_site_gate_step(sites[q], sites[q + 1], u_gate, self.bond_dim)
                p = (s_vals ** 2).clamp(min=1e-7)
                entanglement_entropies.append(-(p * torch.log(p)).sum(dim=-1))

        # Evaluate per-qubit local Pauli Bloch vector expectations (<I>=1, <X>, <Y>, <Z>)
        bloch_list = []
        for q in range(self.num_qubits):
            ex, ey, ez = local_pauli_expectations(sites[q])
            ones = torch.ones_like(ex)
            bloch_list.append(torch.stack([ones, ex, ey, ez], dim=-1))  # [B, 4]
        bloch = torch.stack(bloch_list, dim=1)  # [B, Q, 4]

        # Factorized expectation value <H> = sum_k c_k prod_q <P_{k,q}>
        gathered = bloch.unsqueeze(1).expand(-1, batch.pauli_ops.shape[1], -1, -1).gather(
            3, batch.pauli_ops.unsqueeze(-1)
        ).squeeze(-1)  # [B, K, Q]
        term_exp = gathered.prod(dim=-1)  # [B, K]
        energy = (batch.pauli_coeffs * term_exp).sum(dim=-1)  # [B]
        energy_var = ((batch.pauli_coeffs ** 2) * (1.0 - term_exp ** 2).clamp(min=0.0)).sum(dim=-1)

        # Hardware decoherence noise cost weighted by active 2-qubit gates
        bond_noise = 0.5 * (batch.qubit_noise[:, :-1].sum(dim=-1) + batch.qubit_noise[:, 1:].sum(dim=-1))  # [B, Q-1]
        noise_cost = (gate_probs.sum(dim=-1) * bond_noise).sum(dim=-1)
        mean_entropy = torch.stack(entanglement_entropies, dim=1).mean(dim=-1)

        return {
            "energy": energy,
            "energy_var": energy_var,
            "noise_cost": noise_cost,
            "entanglement_entropy": mean_entropy,
            "angles": angles,
            "gate_probs": gate_probs,
        }
