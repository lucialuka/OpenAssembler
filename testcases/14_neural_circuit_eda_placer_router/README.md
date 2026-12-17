# 14_neural_circuit_eda_placer_router

Heterogeneous **Bipartite Hypergraph Attention Network + 2D Fourier U-Net Congestion Field + Conditional Score-Based Diffusion Macro Placer** for VLSI/ASIC physical design and global routing.

## Architecture Highlights

- **Bipartite Pin-Cell-Net Hypergraph Encoder**: Performs bidirectional message passing between standard-cell/macro pins and variable-degree hypernets carrying static timing analysis (STA) slack weights.
- **2D Spectral Fourier U-Net**: Operates on the die-bin grid to predict Rudimentary Routing Congestion (RUDY) and electrostatic density gradients.
- **Conditional Diffusion Coordinate Refiner**: Jointly denoises macro $(x, y)$ coordinates guided by differentiable electrostatic repulsion and Weighted-Average HPWL forces.
- **Custom CUDA Kernel (`kernels/wa_hpwl_electrostatic.cu`)**: Variable-degree CSR hyperedge Weighted-Average HPWL forward/backward kernel with numerically stable log-sum-exp warp shuffles + atomic 2D density bin splatting.

## Quickstart

```bash
torchrun --nproc_per_node=8 train.py --config configs/default.yaml
python infer.py --checkpoint checkpoints/eda_placer_best.pt --netlist data/riscv_soc.pt --out def_placement.json
```
