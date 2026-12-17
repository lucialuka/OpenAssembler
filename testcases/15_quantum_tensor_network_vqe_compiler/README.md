# 15_quantum_tensor_network_vqe_compiler

Heterogeneous **Sparse Pauli-Hamiltonian Graph Transformer + Hardware-Topology Qubit Router + Differentiable Matrix Product State (MPS) Tensor Network Simulator** for neural variational quantum circuit synthesis and compilation.

## Architecture Highlights

- **Pauli-String Hamiltonian Encoder**: Encodes Jordan-Wigner molecular Hamiltonians $H = \sum_k c_k P_k$ as sparse hypergraphs over qubits and Pauli operators $\{I, X, Y, Z\}$.
- **Hardware-Topology Routing Transformer**: Conditions circuit synthesis on superconducting qubit coupling graphs, $T_1/T_2$ decoherence rates, and two-qubit CZ/CNOT error profiles.
- **Differentiable MPS Tensor Network Layer**: Evolves complex-valued Matrix Product State tensors $A^{[i]}_{s_i, \alpha, \beta} \in \mathbb{C}^{2 \times \chi \times \chi}$ via a custom **CUDA C++** complex two-site gate contraction kernel (`kernels/mps_bond_contract.cu`) and **Triton** local Pauli expectation evaluator (`kernels/mps_triton_ops.py`).

## Quickstart

```bash
torchrun --nproc_per_node=4 train.py --config configs/default.yaml
python infer.py --checkpoint checkpoints/vqe_compiler_best.pt --molecule H2O --out circuit.qasm
```
