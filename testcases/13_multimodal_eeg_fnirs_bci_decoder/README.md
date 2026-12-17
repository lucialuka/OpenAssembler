# 13_multimodal_eeg_fnirs_bci_decoder

Heterogeneous **Complex Morlet Wavelet ConvNet + Riemannian SPD Manifold Network (BiMap / ReEig / LogEig) + Continuous-Time Hemodynamic Neural ODE** for cross-subject EEG + fNIRS Brain-Computer Interface decoding.

## Architecture Highlights

- **1000 Hz EEG Temporal-Spectral Branch**: Learnable complex Morlet wavelet filterbank executed via a custom **Triton** fused kernel (`kernels/triton_morlet_conv.py`).
- **Riemannian SPD Spatial Covariance Branch**: Maps windowed EEG spatial covariance matrices $C \in \mathcal{S}_{++}^C$ through bilinear Stiefel projections and a custom **CUDA C++** batched Jacobi symmetric eigendecomposition + matrix logarithm kernel (`kernels/spd_logm_eigh.cu`) with Daleckii-Krein analytical Fréchet derivatives.
- **10 Hz fNIRS Hemodynamic Neural ODE Branch**: Models slow HbO/HbR neurovascular coupling lags before asynchronous event-aligned cross-attention fusion with domain-adversarial subject invariance.

## Quickstart

```bash
torchrun --nproc_per_node=4 train.py --config configs/default.yaml
python infer.py --checkpoint checkpoints/bci_best.pt --calibrate_trials 12
```
