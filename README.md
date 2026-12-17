# A Controlled Study of Denoising Diffusion and Flow Matching for Image Generation
This is a course project for ECE598 and ECE515. I've trained a diffusion model and a flow matching model on CIFAR-100 dataset. The two models share the same u-net.

## Download weights
Due to the weights is larger than 100MB. It is released on this reposity. There are two different .pt files. One is for Diffusion Model and another is for Flow Matching Model.
After downloads please move these two files under "Configs"

A controlled empirical comparison of **Denoising Diffusion Models** (linear-$\beta$ $\epsilon$-prediction with DDPM and DDIM samplers) and **Flow Matching** (linear interpolation, first-order Euler ODE) on class-conditional **CIFAR-100** ($32 \times 32$, 100 classes), sharing an identical conditional U-Net backbone, training budget, and EMA evaluation protocol.

---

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

Shared Architecture & Training SetupComponentConfigurationDatasetCIFAR-100 ($32 \times 32$, 100 classes), normalized to $[-1, 1]$, stratified split (45,000 train / 5,000 val / 10,000 official test, split_seed=42, random_flip=False)Backbone (src/unet.py)4-stage conditional U-Net (base_channels=64, channel_multiplier=(1, 2, 2, 2), 2 ResBlocks/stage, AdaGN time + class conditioning, 4-head SDPA self-attention at $16 \times 16$, dropout=0.1)Optimization (src/trainer.py)100,000 optimizer steps, effective batch size 128, AdamW (lr=2e-4, betas=(0.9, 0.999), wd=0.0), 1,000-step linear warmup, gradient clipping 1.0, EMA decay=0.9999Diffusion (src/diffusion.py)$T=1000$ linear $\beta \in [10^{-4}, 0.02]$, $\epsilon$-prediction, DDPM (1,000 steps) and DDIM ($\eta \in [0, 1]$)Flow Matching (src/flow_matching.py)Linear conditional path $x_t = (1-t)\epsilon + t x_1$ ($\sigma_{\min}=0$), velocity regression $v_\theta(x_t, t, y)$, first-order Euler ODEQuick Start1. Environment SetupInstall PyTorch (with CUDA for GPU acceleration) and core dependencies, plus torch-fidelity for FID/KID evaluation:Bashpip install torch torchvision pyyaml pillow matplotlib
pip install -r scripts/requirements-evaluate.txt
2. TrainingGoogle Colab: Open colab.ipynb to train both models using configs/diffusion.yaml and configs/flow_matching.yaml.Local / CLI: Run the training module from the repository root:Bashpython -m scripts.train --config configs/diffusion.yaml
python -m scripts.train --config configs/flow_matching.yaml
3. Sampling & FID/KID EvaluationOpen sam_eva.ipynb to:Generate class-conditional preview grids and publication-style sample grids (15×10 or custom layouts) from trained EMA checkpoints (diffusion.pt, flow_matching.pt).Sweep sampling steps (NFE) and evaluate FID and KID against the official 10,000-image CIFAR-100 test set via torch-fidelity.Plot and export publication-ready FID/KID comparison curves (.png and .pdf).

