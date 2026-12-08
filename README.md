# BRANQEL: Counterfactual Branch Residuals and Certified Shortlist Calibration for Latent World Models

[![Hugging Face Checkpoints & Splits](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-tinnel123%2FBRANQEL-teal)](https://huggingface.co/tinnel123/BRANQEL)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation, episode-disjoint evaluation benchmarks, and pre-trained adapter checkpoints for **BRANQEL** (*BRANQEL: Counterfactual Branch Residuals and Certified Shortlist Calibration for Latent World Models*).

- **Paper PDF**: [`paper/BRANQEL_Paper.pdf`](paper/BRANQEL_Paper.pdf)
- **Checkpoints, Base Backbones & Episode-Disjoint Splits**: [`https://huggingface.co/tinnel123/BRANQEL`](https://huggingface.co/tinnel123/BRANQEL)

---

## Overview

Pre-trained latent world models built on Joint-Embedding Predictive Architectures (JEPAs) enable fast visual model-predictive control (MPC) without pixel reconstruction, yet struggle on contact-rich manipulation and tight-horizon control due to two coupled planning bottlenecks:
1. **Contact-Gated Action Blindness**: Single-trajectory factual pre-training never contrasts alternative action blocks launched from the identical physical state, causing grazing and contact rollouts to collapse into nearly indistinguishable latent endpoints.
2. **Uncalibrated Post-Selection Swap Risk**: Greedy learned reranking over Cross-Entropy Method (CEM) elites incurs 8%–48% harmful swaps when noisy utility estimates over-optimistically score out-of-distribution rollouts.

Keeping the visual encoder $E$ and base dynamics predictor $P_0$ **100% frozen**, **BRANQEL** introduces three lightweight modules (+0.75%–0.78% trainable parameters, +4.1% planning latency, zero online simulator queries):
1. **Counterfactual Branch Residual (CBR, $r_\theta$)**: A zero-initialized low-rank ($d_r = 48$) action-modulated FiLM residual trained inside a Protect-deflated orthonormal object-effect subspace $U_P \in \mathbb{R}^{d_z \times 8}$ ($\lambda_0 = 10^{-2}$), enforcing exact Identity Canary preservation at initialization ($\max|\hat{z}_{1:H}(\theta_0) - \hat{z}_{1:H}^{(0)}| = 0.0$) while aligning contact-changing deltas and suppressing spurious drift inside an empirical 85th-percentile Protect dead-zone.
2. **Pairwise Goal-Utility Calibrator (PGUC, $f_\phi$)**: A 3-head latent-only utility ensemble consuming rollout differences, trajectory geometry, remaining budget ratio $\rho_t$, and $U_P$-projected distance/progress scalars.
3. **Shortlist-Level Conformal Swap Certificate (CSC, $q_\alpha$)**: An incumbent-anchored group-maximum split-conformal gate over $K = 8$ diverse CEM elites proving finite-sample post-selection wrong-swap risk $\Pr(\hat{a}(x') \neq b_{x'} \land D(i^*, b_{x'}) > 0) \le \alpha$ and simultaneous $2 q_\alpha$ shortlist oracle regret (Theorem 3.1).

---

## Main Closed-Loop Planning Results ($B = 50$, 100 Episode-Disjoint Test Tasks / Domain)

| Backbone Group | Method | Params | Push-T SR (%) | OGB-Cube SR (%) | Reacher SR (%) | Macro SR (%) | Mean Cost $\downarrow$ | Max Wrong-Swap (%) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Compact JEPA** | Forward-only JEPA | 18.0M | 1.0 | 60.0 | 17.0 | 26.0 | 0.264 | **0.0** |
| **Compact JEPA** | PLDM | 18.0M | 72.0 | 74.0 | 14.0 | 53.3 | 0.198 | **0.0** |
| **Compact JEPA** | DMA | 18.1M | 70.0 | 80.0 | 23.0 | 57.7 | 0.148 | **0.0** |
| **Compact JEPA** | Rate-Matched CEM | 18.0M | 79.0 | 85.0 | 19.0 | 61.0 | 0.151 | **0.0** |
| **Compact JEPA** | Base JEPA CEM (LeWM / SMWM) | 18.0M | 87.0 | 81.0 | 23.0 | 63.7 | 0.138 | **0.0** |
| **Compact JEPA** | RC-aux | 18.1M | 87.0 | 85.0 | 22.0 | 64.7 | 0.136 | **0.0** |
| **Compact JEPA** | Round-Trip Check | 18.0M | 89.0 | 82.0 | 21.0 | 64.0 | 0.142 | 10.0 |
| **Compact JEPA** | **BRANQEL (Ours)** | **18.1M** | **91.0** | **86.0** | **35.0** | **70.7** | **0.103** | **0.0** |
| **Frozen DINO-WM** | Base DINO-WM | 41.6M | 62.0 | 69.0 | 57.0 | 62.7 | 0.092 | **0.0** |
| **Frozen DINO-WM** | Round-Trip Check | 41.6M | 62.0 | 67.0 | 62.0 | 63.7 | 0.100 | 12.0 |
| **Frozen DINO-WM** | **BRANQEL-DINO (Ours)** | **41.9M** | **61.0** | **76.0** | **64.0** | **67.0** | **0.089** | **0.0** |

---

## Repository Structure

```text
BRANQEL/
├── branqel/
│   ├── models.py               # ObjectSubspaceProjector (U_P), BranchResidualAdapter (CBR), PairwiseUtilityHead (PGUC), ConformalShortlistCalibrator (CSC)
│   ├── envs.py                 # Push-T, OGBench-Cube, and Reacher wrappers, deterministic state restores, official task costs
│   ├── backbones/              # Self-contained loaders for frozen LeWM (sigreg), SMWM, PLDM, Forward-only, and DINO-WM checkpoints
│   ├── data_pipeline.py        # Four-layer episode-disjoint split builder & M=8 counterfactual branch / K=8 shortlist simulator
│   ├── trainer.py              # Offline CBR, PGUC, RC-aux, DMA training and split-conformal calibration
│   └── planner.py              # Online certified receding-horizon CEM planner & G1 selectivity diagnostics
├── configs/
│   ├── compact_jepa.yaml       # Frozen hyperparameters for ~18M compact JEPA world models (Table 7)
│   └── frozen_dinowm.yaml      # Frozen hyperparameters for 41.55M frozen-encoder DINO-WM (Table 7)
├── scripts/
│   ├── download_assets.py      # One-command downloader from Hugging Face (tinnel123/BRANQEL)
│   ├── generate_branches.py    # Generate episode-disjoint splits & counterfactual branch caches from raw trajectories
│   ├── train.py                # Train CBR + PGUC + Conformal Swap Certificate (Algorithm 1)
│   ├── evaluate.py             # Closed-loop MPC evaluation & G1/shortlist diagnostics (Algorithm 2)
│   ├── reproduce_tables.py     # Verify & reproduce Paper Tables 1-6 + live PyTorch Identity Canary & G1 audits
│   └── generate_figures.py     # Regenerate publication vector PDF plots
├── results/
│   └── ALL_METRICS_VERIFIED.json
└── paper/
    ├── BRANQEL_Paper.pdf
    └── figures/
```

---

## Installation & Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/tinnel123666888/BRANQEL.git
cd BRANQEL
pip install -r requirements.txt
```

For headless Linux rendering with MuJoCo / `dm_control`, ensure OSMesa or EGL is available (`export MUJOCO_GL=osmesa` or `export MUJOCO_GL=egl`).

### 2. Download Released Checkpoints, Base Backbones & Episode-Disjoint Splits

All 15 trained BRANQEL adapter bundles (including multi-seed `s42/s43/s44`), all 15 frozen base world-model checkpoints (`seed0`), four-layer episode-disjoint benchmark splits (`splits.pt` with verified zero episode/state-hash overlap), compact branch caches, and evaluation logs are hosted on Hugging Face at [`tinnel123/BRANQEL`](https://huggingface.co/tinnel123/BRANQEL):

```bash
python scripts/download_assets.py --repo-id tinnel123/BRANQEL --local-dir .
```

### 3. Verify Paper Tables, Conformal Quantiles & Live G1 Selectivity

```bash
python scripts/reproduce_tables.py \
  --results-dir ./results \
  --ckpt-dir ./checkpoints/adapters \
  --data-dir ./data \
  --base-ckpt-dir ./checkpoints/base_backbones \
  --live-g1-check
```

### 4. Run Closed-Loop MPC Evaluation (Algorithm 2)

Evaluate BRANQEL (and peer baselines or ablations) on the 100 episode-disjoint test tasks per environment. CEM population schedules automatically match the paper protocol (`300 x 30` top-30 for compact JEPA; `64 x 10` top-12 for DINO-WM):

```bash
# Push-T on LeWM (sigreg, B=50 -> 91.0% SR, 0.0% wrong-swap)
python scripts/evaluate.py \
  --env pusht \
  --backbone sigreg \
  --modes base_cem rc_aux branqel_nocal branqel \
  --eval-budget 50 \
  --data-dir ./data \
  --ckpt-dir ./checkpoints/adapters \
  --base-ckpt-dir ./checkpoints/base_backbones \
  --out-dir ./results \
  --run-g1-audit

# OGBench-Cube on SMWM (B=50 -> 86.0% SR, tight budget B=25 -> 84.0% SR)
python scripts/evaluate.py \
  --env ogbcube \
  --backbone smwm \
  --modes base_cem branqel \
  --eval-budget 50 \
  --data-dir ./data \
  --ckpt-dir ./checkpoints/adapters \
  --base-ckpt-dir ./checkpoints/base_backbones \
  --out-dir ./results

# Cross-architecture transfer on 41.55M frozen-encoder DINO-WM
python scripts/evaluate.py \
  --env reacher \
  --backbone dino_wm \
  --modes base_cem branqel \
  --eval-budget 50 \
  --data-dir ./data \
  --ckpt-dir ./checkpoints/adapters \
  --base-ckpt-dir ./checkpoints/base_backbones \
  --out-dir ./results
```

### 5. Train BRANQEL From Scratch (Algorithm 1)

Using the pre-encoded counterfactual branch and shortlist caches downloaded into `./data`:

```bash
python scripts/train.py \
  --env pusht \
  --backbone sigreg \
  --data-dir ./data \
  --base-ckpt-dir ./checkpoints/base_backbones \
  --ckpt-dir ./checkpoints/adapters \
  --alpha 0.10 \
  --seed 42
```

To regenerate episode-disjoint splits and counterfactual branches directly in the physics simulator from raw HDF5 trajectories:

```bash
python scripts/generate_branches.py \
  --env pusht \
  --backbone sigreg \
  --raw-data-dir ./data/raw \
  --base-ckpt-dir ./checkpoints/base_backbones \
  --data-dir ./data \
  --seed 2027
```

---

## Citation

```bibtex
@inproceedings{branqel2027,
  title     = {BRANQEL: Counterfactual Branch Residuals and Certified Shortlist Calibration for Latent World Models},
  author    = {Anonymous Authors},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream world-model backbone attributions.
