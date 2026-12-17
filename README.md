# A Controlled Study of Denoising Diffusion and Flow Matching for Image Generation
This is a course project for ECE598 and ECE515. I've trained a diffusion model and a flow matching model on CIFAR-100 dataset. The two models share the same u-net.

## Download weights
Due to the weights is larger than 100MB. It is released on this reposity. There are two different .pt files. One is for Diffusion Model and another is for Flow Matching Model.
After downloads please move these two files under "Configs"

A controlled empirical comparison of **Denoising Diffusion Models** (linear-$\beta$ $\epsilon$-prediction with DDPM and DDIM samplers) and **Flow Matching** (linear interpolation, first-order Euler ODE) on class-conditional **CIFAR-100** ($32 \times 32$, 100 classes), sharing an identical conditional U-Net backbone, training budget, and EMA evaluation protocol.

## Repository Structure

```text
.
├── configs/
│   ├── diffusion.yaml          # Diffusion model, schedule, and training config
│   └── flow_matching.yaml      # Flow Matching model and training config
├── scripts/
│   ├── __init__.py             # Algorithm registry (build_algorithm)
│   ├── train.py                # Training entry point
│   ├── sample.py               # Sampling entry point
│   ├── evaluate.py             # FID/KID evaluation utilities (RealImages)
│   └── requirements-evaluate.txt
├── src/
│   ├── dataset.py              # CIFAR-100 loading and stratified train/val/test split
│   ├── diffusion.py            # Linear-beta VP-Diffusion (DDPM & DDIM samplers)
│   ├── flow_matching.py        # Linear-interpolation Flow Matching (Euler ODE sampler)
│   ├── trainer.py              # Shared training loop (AdamW, warmup, grad clip, EMA)
│   ├── unet.py                 # Shared 4-stage conditional U-Net with AdaGN & attention
│   └── utils.py                # Seeding and helper utilities
├── colab.ipynb                 # Google Colab training workflow
├── sam_eva.ipynb               # Interactive sampling, paper grid generation, and FID/KID sweep
└── README.md
```

## Shared Architecture & Training Setup

| Component | Configuration |
| :--- | :--- |
| **Dataset** | CIFAR-100 ($32 \times 32$, 100 classes), normalized to $[-1, 1]$, stratified split (`45,000` train / `5,000` val / `10,000` official test, `split_seed=42`, `random_flip=False`) |
| **Backbone (`src/unet.py`)** | 4-stage conditional U-Net (`base_channels=64`, `channel_multiplier=(1, 2, 2, 2)`, 2 ResBlocks/stage, AdaGN time + class conditioning, 4-head SDPA self-attention at $16 \times 16$, `dropout=0.1`) |
| **Optimization (`src/trainer.py`)** | 100,000 optimizer steps, effective batch size 128, AdamW (`lr=2e-4`, `betas=(0.9, 0.999)`, `wd=0.0`), 1,000-step linear warmup, gradient clipping `1.0`, EMA `decay=0.9999` |
| **Diffusion (`src/diffusion.py`)** | $T=1000$ linear $\beta \in [10^{-4}, 0.02]$, $\epsilon$-prediction, DDPM (1,000 steps) and DDIM ($\eta \in [0, 1]$) |
| **Flow Matching (`src/flow_matching.py`)** | Linear conditional path $x_t = (1-t)\epsilon + t x_1$ ($\sigma_{\min}=0$), velocity regression $v_\theta(x_t, t, y)$, first-order Euler ODE |

## Quick Start

### 1. Environment Setup

Install PyTorch (with CUDA for GPU acceleration) and core dependencies, setting up the experiment environment, plus `torch-fidelity` for FID/KID evaluation:

```bash
pip install torch torchvision pyyaml pillow matplotlib
pip install -r scripts/requirements-evaluate.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Training

- **Google Colab**: Open `colab.ipynb` to train both models using `configs/diffusion.yaml` and `configs/flow_matching.yaml`.
- **Local / CLI**: Run the training module from the repository root:

```bash
python -m scripts.train --config configs/diffusion.yaml
python -m scripts.train --config configs/flow_matching.yaml
```

### 3. Sampling & FID/KID Evaluation

Open `sam_eva.ipynb` to:
1. Change the file path to your local file path.
2. Generate class-conditional preview grids and publication-style sample grids (`15×10` or custom layouts) from trained EMA checkpoints (`diffusion.pt`, `flow_matching.pt`).
3. Sweep sampling steps (NFE) and evaluate **FID** and **KID** against the official 10,000-image CIFAR-100 test set via `torch-fidelity`.
4. Plot and export publication-ready FID/KID comparison curves (`.png` and `.pdf`).

## Main Results (CIFAR-100 Test, 10,000 EMA Samples)

All metrics are computed against the official 10,000-image CIFAR-100 test set (`SEED=100`, `KID_SUBSET_SIZE=1000`, lower is better $\downarrow$):

| Steps (NFE) | Diffusion (DDIM, $\eta=1.0$) FID $\downarrow$ | Diffusion (DDIM, $\eta=1.0$) KID $\downarrow$ | Flow Matching (Euler) FID $\downarrow$ | Flow Matching (Euler) KID $\downarrow$ |
| ---: | :---: | :---: | :---: | :---: |
| 8 | 51.51 | $0.0388 \pm 0.0017$ | **29.39** | **0.0209 ± 0.0014** |
| 16 | 38.93 | $0.0292 \pm 0.0015$ | **24.95** | **0.0184 ± 0.0012** |
| 32 | 32.83 | $0.0251 \pm 0.0015$ | **22.61** | **0.0158 ± 0.0011** |
| 64 | 28.37 | $0.0219 \pm 0.0014$ | **21.26** | **0.0136 ± 0.0010** |
| 128 | 24.33 | $0.0180 \pm 0.0013$ | **20.52** | **0.0119 ± 0.0009** |
| 256 | 22.55 | $0.0163 \pm 0.0013$ | **20.14** | **0.0109 ± 0.0009** |
| 512 | 20.65 | $0.0141 \pm 0.0011$ | **19.98** | **0.0104 ± 0.0008** |
| 1000 | **19.82** | $0.0129 \pm 0.0011$ | 19.93 | **0.0102 ± 0.0008** |

> **DDPM Reference Baseline (1,000 steps):** FID = **19.82**, KID = **0.0129 ± 0.0011** (matching 1,000-step DDIM at $\eta=1.0$).

### Key Takeaways

- **~8× Low-NFE Speedup:** 32-step Euler Flow Matching (`FID 22.61`, `KID 0.0158`) matches 256-step stochastic DDIM (`FID 22.55`, `KID 0.0163`).
- **Exact DDIM–DDPM Equivalence:** At $N = T = 1000$ with $\eta = 1.0$, DDIM reproduces the exact DDPM baseline metrics (`FID 19.82`, `KID 0.0129 ± 0.0011`).
- **Consistent KID Advantage:** While both models converge to nearly identical FID at 1,000 steps (`19.82` vs. `19.93`), Flow Matching achieves lower KID across every evaluated step count and surpasses 1,000-step DDPM in just 128 steps.

## References

- Ho et al., *Denoising Diffusion Probabilistic Models* (NeurIPS 2020)
- Song et al., *Denoising Diffusion Implicit Models* (ICLR 2021)
- Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations* (ICLR 2021)
- Lipman et al., *Flow Matching for Generative Modeling* (ICLR 2023)
- Liu et al., *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow* (ICLR 2023)
- Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (CIFAR-100, 2009)
