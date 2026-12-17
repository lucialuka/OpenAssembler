from __future__ import annotations

import argparse

import torch

from data.distributed_loader import StratifiedHamiltonianDataset, collate_hamiltonians
from models.architecture import QuantumTensorNetworkVQECompiler


class OpenQASM3CircuitCompiler:
    """Synthesizes hardware-native OpenQASM 3.0 circuits from trained MPS-VQE compiler."""

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.model = QuantumTensorNetworkVQECompiler(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    @torch.inference_mode()
    def compile_to_qasm3(self, batch, gate_threshold: float = 0.35) -> tuple[str, float]:
        for field in batch.__dataclass_fields__:
            v = getattr(batch, field)
            if isinstance(v, torch.Tensor):
                setattr(batch, field, v.to(self.device))

        out = self.model(batch)
        angles = out["angles"][0].cpu()      # [Q-1, D, 5]
        probs = out["gate_probs"][0].cpu()   # [Q-1, D]
        n_qubits = self.cfg["data"]["num_qubits"]
        depth = self.cfg["model"]["circuit_depth"]

        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            f"qubit[{n_qubits}] q;",
            f"bit[{n_qubits}] c;",
        ]
        for layer in range(depth):
            offset = layer % 2
            for q in range(offset, n_qubits - 1, 2):
                if float(probs[q, layer]) < gate_threshold:
                    continue
                a0, a1, a2, a3, a4 = [float(x) for x in angles[q, layer]]
                lines.append(f"rz({a3:.5f}) q[{q}];")
                lines.append(f"rz({a4:.5f}) q[{q + 1}];")
                lines.append(f"cx q[{q}], q[{q + 1}];")
                lines.append(f"rz({a2:.5f}) q[{q + 1}];")
                lines.append(f"cx q[{q}], q[{q + 1}];")
                lines.append(f"ry({a0:.5f}) q[{q}];")
                lines.append(f"ry({a1:.5f}) q[{q + 1}];")

        lines.append("c = measure q;")
        return "\n".join(lines) + "\n", float(out["energy"][0].item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out", type=str, default="circuit.qasm")
    args = parser.parse_args()

    compiler = OpenQASM3CircuitCompiler(args.checkpoint)
    ds = StratifiedHamiltonianDataset(compiler.cfg, split="val")
    batch = collate_hamiltonians([ds[0]])
    qasm_str, energy = compiler.compile_to_qasm3(batch)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(qasm_str)
    print(f"Compiled OpenQASM 3.0 circuit to {args.out} | Predicted Energy={energy:.4f} Ha")


if __name__ == "__main__":
    main()
