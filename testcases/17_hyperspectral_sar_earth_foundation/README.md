# 17_hyperspectral_sar_earth_foundation

Cross-sensor **Wavelength-Conditioned 3D Spectral Swin + Complex-Valued Polarimetric SAR ConvNeXt + Deformable Multi-Scale Mask2Former** Earth Observation Foundation Model for all-weather land-cover segmentation, flood/wildfire mapping, and cross-modal reflectance reconstruction.

## Architecture Highlights

- **Hyperspectral Optical Branch**: Continuous physical-wavelength ($\lambda \in [400\text{nm}, 2500\text{nm}]$) Fourier basis conditioning with factorized spectral-spatial attention that adapts to arbitrary sensor band configurations (PRISMA, EnMAP, Sentinel-2).
- **Complex-Valued Polarimetric SAR Branch**: Preserves interferometric amplitude and phase using Wirtinger-differentiable complex convolutions and a custom **CUDA C++** complex deformable multi-scale attention kernel (`kernels/complex_sar_deform_attn.cu`).
- **Triton Spectral Angle Mapper (`kernels/spectral_sam_triton.py`)**: Fused GPU kernel evaluating angular reflectance discrepancy across 64–224 spectral bands without materializing intermediate norm tensors.
- **Sensor-Availability Routing**: Dynamically drops optical inputs during heavy cloud cover and falls back cleanly to SAR + DEM topography embeddings.

## Quickstart

```bash
torchrun --nproc_per_node=8 train.py --config configs/default.yaml
python infer.py --checkpoint checkpoints/eo_foundation_best.pt --tile_size 128 --stride 96 --out_mask flood_map.pt
```
