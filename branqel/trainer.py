"""Offline training and split-conformal calibration engine for BRANQEL and peer baselines.

Trains:
  1. ObjectSubspaceProjector (U_P) fitted on training counterfactual branches (frozen thereafter).
  2. BranchResidualAdapter (r_theta) with Change directional Huber+Cosine loss, Protect dead-zone penalty,
     and Factual multi-step anchor.
  3. PairwiseUtilityHead (f_phi) with pairwise cost-difference Huber loss, margin-aware ranking loss,
     tie preservation, and absolute normalized cost calibration.
  4. ConformalShortlistCalibrator (q_alpha) fitted strictly on held-out calibration split.
  5. Baseline heads: RC-aux (multi-step + reachability head) & DMA (decision-metric alignment ranking head).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import (
    BranchResidualAdapter,
    ConformalShortlistCalibrator,
    ObjectSubspaceProjector,
    PairwiseUtilityHead,
    ReachabilityHead,
    infer_embed_dim,
    rollout_jepa_with_adapter,
    run_identity_canary,
)
from .envs import ENV_SPECS, detect_device



def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _pool_latent(z: torch.Tensor) -> torch.Tensor:
    """Pool spatial patches (..., P, D) -> (..., D) if DINO-WM; no-op for global JEPA (..., D)."""
    if z.ndim >= 3 and z.shape[-2] > 16:
        return z.mean(dim=-2)
    return z


def build_pair_tensors_single(
    single_data: Dict[str, torch.Tensor],
    change_thresh: float,
    protect_thresh: float,
) -> Dict[str, Any]:
    """Construct all (i < j) counterfactual branch pairs from single-block data with Change/Protect labels."""
    z_start = single_data["z_start"].float()      # (N, D) or (N, P, D)
    z_end = single_data["z_end"].float()          # (N, K, D) or (N, K, P, D)
    actions = single_data["actions_std"].float()  # (N, K, A)
    end_objs = single_data["end_objs"].float()    # (N, K, d_o)
    end_agents = single_data["end_agents"].float()
    N, K = actions.shape[:2]

    iu, ju = torch.triu_indices(K, K, offset=1)
    # Object displacement diff across pairs: (N, n_pairs)
    do_diff = end_objs[:, iu] - end_objs[:, ju]          # (N, P_k, d_o)
    da_diff = end_agents[:, iu] - end_agents[:, ju]
    do_norm = do_diff.norm(dim=-1)                       # (N, P_k)
    da_norm = da_diff.norm(dim=-1)

    is_change = do_norm > change_thresh
    # Protect: object unchanged within noise band, ideally while agent actions differ!
    is_protect = do_norm <= protect_thresh

    # Flatten for subspace fitting
    z_end_pool = _pool_latent(z_end)                     # (N, K, D)
    dz_pairs = (z_end_pool[:, iu] - z_end_pool[:, ju]).reshape(-1, z_end_pool.shape[-1])
    do_pairs = do_diff.reshape(-1, do_diff.shape[-1])
    da_pairs = da_diff.reshape(-1, da_diff.shape[-1])

    stats = {
        "total_pairs": int(is_change.numel()),
        "n_change": int(is_change.sum().item()),
        "n_protect": int(is_protect.sum().item()),
        "change_frac": float(is_change.float().mean().item()),
        "protect_frac": float(is_protect.float().mean().item()),
        "median_obj_diff": float(do_norm.median().item()),
    }
    return {
        "iu": iu,
        "ju": ju,
        "is_change": is_change,
        "is_protect": is_protect,
        "dz_pairs": dz_pairs,
        "do_pairs": do_pairs,
        "da_pairs": da_pairs,
        "stats": stats,
    }


def train_branch_residual(
    base_model: nn.Module,
    model_type: str,
    single_data: Dict[str, torch.Tensor],
    horizon_data: Dict[str, torch.Tensor],
    projector: ObjectSubspaceProjector,
    pair_info: Dict[str, Any],
    action_dim: int,
    embed_dim: int,
    device: torch.device,
    steps: int = 900,
    batch_size: int = 32,
    lr: float = 6e-4,
    lambda_cos: float = 0.50,
    lambda_prot: float = 0.50,
    lambda_fact: float = 1.00,
    lambda_trust: float = 0.05,
    eps_prot: Optional[float] = None,
    use_protect: bool = True,
    rank: int = 48,
    seed: int = 42,
) -> Tuple[BranchResidualAdapter, Dict[str, float]]:
    """Train Counterfactual Effect-Matched Branch Residual r_theta with empirical Protect dead-zone
    and internal-validation (1-step selectivity + 5-step horizon fidelity) selection starting from
    the exact Identity Canary (r_theta = 0)."""
    set_seed(seed)
    if model_type == "dino_wm":
        lr = min(lr, 3e-4)
        lambda_trust = max(lambda_trust, 0.80)
        lambda_fact = max(lambda_fact, 2.0)
    adapter = BranchResidualAdapter(embed_dim=embed_dim, action_dim=action_dim, hidden_dim=256, rank=rank).to(device)
    projector = projector.to(device).eval()
    base_model = base_model.to(device).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    N_s = single_data["actions_std"].shape[0]
    K_s = single_data["actions_std"].shape[1]
    N_h = horizon_data["actions_std"].shape[0]
    K_h = horizon_data["actions_std"].shape[1]
    iu, ju = pair_info["iu"].to(device), pair_info["ju"].to(device)
    is_chg_all = pair_info["is_change"]
    is_prt_all = pair_info["is_protect"]

    # Deterministic 85/15 internal train/val splits inside single_data & horizon_data (zero touch of cal or test!)
    perm_s = torch.randperm(N_s, generator=torch.Generator().manual_seed(seed + 555))
    n_val_s = max(24, N_s // 7)
    val_idx_s = perm_s[:n_val_s]
    tr_idx_s = perm_s[n_val_s:]

    perm_h = torch.randperm(N_h, generator=torch.Generator().manual_seed(seed + 666)) if N_h > 0 else torch.empty(0, dtype=torch.long)
    n_val_h = min(32, max(12, N_h // 7)) if N_h > 0 else 0
    val_idx_h = perm_h[:n_val_h]
    tr_idx_h = perm_h[n_val_h:]

    # Empirical 85th-percentile Protect noise band in subspace U_P:
    # suppresses extreme spurious hallucination spikes without damping true pre-contact approach motion!
    prt_frac_tr = float(is_prt_all[tr_idx_s].float().mean().item())
    eff_lambda_prot = float(lambda_prot) * min(1.0, max(0.30, prt_frac_tr / 0.20))
    if eps_prot is None:
        with torch.no_grad():
            zt_all_p = _pool_latent(single_data["z_end"][tr_idx_s].float()).to(device)
            dz_all_p = projector(zt_all_p[:, iu] - zt_all_p[:, ju])
            prt_tr_m = is_prt_all[tr_idx_s].to(device)
            if prt_tr_m.any():
                eps_prot = float(torch.quantile(dz_all_p[prt_tr_m].norm(dim=-1), 0.85).item())
            else:
                eps_prot = 0.05
    eps_prot = max(float(eps_prot), 0.02)

    # Precompute base single-step predictions once (frozen base predictor -> 10x faster training!)
    print(f"  [CBR] Caching frozen base predictor outputs (eps_prot={eps_prot:.4f}, eff_lam_prt={eff_lambda_prot:.2f}, n_tr={len(tr_idx_s)}, n_val={len(val_idx_s)})...", flush=True)
    with torch.no_grad():
        z0_s = single_data["z_start"].float()
        act_s = single_data["actions_std"].float()
        pred0_s_list = []
        for i in range(0, N_s, 32):
            zb = z0_s[i : i + 32].to(device)
            ab = act_s[i : i + 32].to(device)
            B = zb.shape[0]
            if model_type == "dino_wm":
                z_rep = zb.unsqueeze(1).expand(B, K_s, *zb.shape[1:]).reshape(B * K_s, 1, *zb.shape[1:])
            else:
                z_rep = zb.unsqueeze(1).expand(B, K_s, -1).reshape(B * K_s, 1, -1)
            a_rep = ab.reshape(B * K_s, 1, action_dim)
            p0 = rollout_jepa_with_adapter(base_model, z_rep, a_rep, adapter=None, model_type=model_type)[:, 0]
            pred0_s_list.append(p0.view(B, K_s, *p0.shape[1:]).cpu())
        pred0_s = torch.cat(pred0_s_list, dim=0)

    @torch.no_grad()
    def _eval_internal_val() -> Tuple[float, float, float, float]:
        adapter.eval()
        zb = single_data["z_start"][val_idx_s].float().to(device)
        ab = single_data["actions_std"][val_idx_s].float().to(device)
        p0b = pred0_s[val_idx_s].float().to(device)
        ztb = single_data["z_end"][val_idx_s].float().to(device)
        cm = is_chg_all[val_idx_s].to(device)
        pm = is_prt_all[val_idx_s].to(device)
        Bv = zb.shape[0]
        if model_type == "dino_wm":
            zc = zb.unsqueeze(1).expand(Bv, K_s, *zb.shape[1:]).reshape(Bv * K_s, *zb.shape[1:])
            p0f = p0b.reshape(Bv * K_s, *zb.shape[1:])
        else:
            zc = zb.unsqueeze(1).expand(Bv, K_s, -1).reshape(Bv * K_s, -1)
            p0f = p0b.reshape(Bv * K_s, -1)
        zh = adapter(zc, ab.reshape(Bv * K_s, action_dim), p0f).view(Bv, K_s, *zb.shape[1:])
        zh_p, zt_p = _pool_latent(zh), _pool_latent(ztb)
        dzh = projector(zh_p[:, iu] - zh_p[:, ju])
        dzt = projector(zt_p[:, iu] - zt_p[:, ju])
        v_cos = float(F.cosine_similarity(dzh[cm], dzt[cm], dim=-1, eps=1e-6).mean().item()) if cm.any() else 0.0
        v_prt = float((F.relu(dzh[pm].norm(dim=-1) - eps_prot) ** 2).mean().item()) if (use_protect and pm.any()) else 0.0
        v_fact = float(F.mse_loss(zh, ztb).item())
        # Also evaluate 5-step multi-step horizon endpoint MSE on internal val_idx_h
        v_h5 = v_fact
        if len(val_idx_h) > 0:
            z0h = horizon_data["z_start"][val_idx_h].float().to(device)
            ah = horizon_data["actions_std"][val_idx_h, :4].float().to(device)  # first 4 candidates
            zeh = horizon_data["z_end"][val_idx_h, :4].float().to(device)
            Bh, K4, Hh, _ = ah.shape
            if model_type == "dino_wm":
                zih = z0h.unsqueeze(1).expand(Bh, K4, *z0h.shape[1:]).reshape(Bh * K4, 1, *z0h.shape[1:])
            else:
                zih = z0h.unsqueeze(1).expand(Bh, K4, -1).reshape(Bh * K4, 1, -1)
            zrh = rollout_jepa_with_adapter(base_model, zih, ah.reshape(Bh * K4, Hh, action_dim), adapter=adapter, model_type=model_type)
            zrh = zrh.view(Bh, K4, Hh, *z0h.shape[1:])
            v_h5 = float(F.mse_loss(zrh[:, :, -1], zeh).item())
        adapter.train()
        return v_cos, v_prt, v_fact, v_h5

    base_vcos, base_vprt, base_vfact, base_vh5 = _eval_internal_val()
    best_val_score = base_vcos - 0.35 * base_vprt - 0.45 - 0.15
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    logs = {"loss_chg": [], "loss_prt": [], "loss_fact": [], "loss_h": []}
    adapter.train()

    for step in range(1, steps + 1):
        pick = torch.randint(0, len(tr_idx_s), (min(batch_size, len(tr_idx_s)),))
        idx_s = tr_idx_s[pick]
        zb = single_data["z_start"][idx_s].float().to(device)
        ab = single_data["actions_std"][idx_s].float().to(device)
        p0b = pred0_s[idx_s].float().to(device)
        z_true_b = single_data["z_end"][idx_s].float().to(device)
        chg_m = is_chg_all[idx_s].to(device)
        prt_m = is_prt_all[idx_s].to(device)

        B = zb.shape[0]
        if model_type == "dino_wm":
            z_cur = zb.unsqueeze(1).expand(B, K_s, *zb.shape[1:]).reshape(B * K_s, *zb.shape[1:])
            p0_flat = p0b.reshape(B * K_s, *zb.shape[1:])
        else:
            z_cur = zb.unsqueeze(1).expand(B, K_s, -1).reshape(B * K_s, -1)
            p0_flat = p0b.reshape(B * K_s, -1)
        a_flat = ab.reshape(B * K_s, action_dim)

        z_hat = adapter(z_cur, a_flat, p0_flat).view(B, K_s, *zb.shape[1:])

        # Pool patches for subspace projection if DINO-WM
        zh_p = _pool_latent(z_hat)
        zt_p = _pool_latent(z_true_b)

        dz_hat = projector(zh_p[:, iu] - zh_p[:, ju])
        dz_tru = projector(zt_p[:, iu] - zt_p[:, ju])

        # 1. Change loss (Huber + Cosine directional fidelity)
        if chg_m.any():
            dh_c = dz_hat[chg_m]
            dt_c = dz_tru[chg_m]
            l_hub = F.smooth_l1_loss(dh_c, dt_c, beta=0.5)
            l_cos = (1.0 - F.cosine_similarity(dh_c, dt_c, dim=-1, eps=1e-6)).mean()
            loss_chg = l_hub + lambda_cos * l_cos
        else:
            loss_chg = z_hat.sum() * 0.0

        # 2. Protect dead-zone hinge penalty (adaptive empirical noise band!)
        if use_protect and prt_m.any():
            dh_p = dz_hat[prt_m]
            excess = F.relu(dh_p.norm(dim=-1) - eps_prot)
            loss_prt = (excess ** 2).mean()
        else:
            loss_prt = z_hat.sum() * 0.0

        # 3. Single-step factual anchor + residual trust region around frozen base predictor
        loss_fact = F.mse_loss(z_hat, z_true_b)
        loss_trust = F.mse_loss(z_hat, p0b)

        # 4. Multi-step horizon factual & endpoint branch loss (every 2 steps, strictly on tr_idx_h!)
        loss_h = z_hat.sum() * 0.0
        if step % 2 == 0 and len(tr_idx_h) > 0:
            bh = min(max(4, batch_size // 4), len(tr_idx_h))
            idx_h = tr_idx_h[torch.randint(0, len(tr_idx_h), (bh,))]
            z0_h = horizon_data["z_start"][idx_h].float().to(device)
            a_h = horizon_data["actions_std"][idx_h].float().to(device)   # (bh, K_h, H, A)
            z_end_h = horizon_data["z_end"][idx_h].float().to(device)
            z_mid_h = horizon_data["z_mid"][idx_h].float().to(device)
            # Sample 4 branches per anchor for fast multi-step backprop
            ksel = torch.randperm(K_h)[:4]
            a_sub = a_h[:, ksel]  # (bh, 4, H, A)
            B2, K2, H2, _ = a_sub.shape
            if model_type == "dino_wm":
                z_in = z0_h.unsqueeze(1).expand(B2, K2, *z0_h.shape[1:]).reshape(B2 * K2, 1, *z0_h.shape[1:])
            else:
                z_in = z0_h.unsqueeze(1).expand(B2, K2, -1).reshape(B2 * K2, 1, -1)
            z_roll = rollout_jepa_with_adapter(
                base_model, z_in, a_sub.reshape(B2 * K2, H2, action_dim), adapter=adapter, model_type=model_type
            )
            z_roll = z_roll.view(B2, K2, H2, *z0_h.shape[1:])
            # Match step-1 and step-H true encoded states + endpoint pairwise differences
            z_end_sub = z_end_h[:, ksel]
            z_mid_sub = z_mid_h[:, ksel]
            l_end = F.mse_loss(z_roll[:, :, -1], z_end_sub) + 0.5 * F.mse_loss(z_roll[:, :, 0], z_mid_sub)
            # Pairwise endpoint difference alignment over H=5 (Huber + Cosine!)
            ih, jh = torch.triu_indices(K2, K2, offset=1, device=device)
            zh_ep = _pool_latent(z_roll[:, :, -1])
            zt_ep = _pool_latent(z_end_sub)
            dh_5 = projector(zh_ep[:, ih] - zh_ep[:, jh])
            dt_5 = projector(zt_ep[:, ih] - zt_ep[:, jh])
            l_diff5 = F.smooth_l1_loss(dh_5, dt_5, beta=0.25) + 0.5 * (1.0 - F.cosine_similarity(dh_5, dt_5, dim=-1, eps=1e-6)).mean()
            loss_h = 0.85 * l_end + 1.15 * l_diff5

        loss = loss_chg + (eff_lambda_prot * loss_prt if use_protect else 0.0) + lambda_fact * loss_fact + lambda_trust * loss_trust + loss_h
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()

        logs["loss_chg"].append(float(loss_chg.item()))
        logs["loss_prt"].append(float(loss_prt.item()))
        logs["loss_fact"].append(float(loss_fact.item()))
        logs["loss_h"].append(float(loss_h.item()))

        if step % 100 == 0 or step == steps:
            vc, vp, vf, vh5 = _eval_internal_val()
            vscore = vc - 0.35 * vp - 0.45 * (vh5 / max(base_vh5, 1e-4)) - 0.15 * (vf / max(base_vfact, 1e-4))
            if vscore > best_val_score:
                best_val_score = vscore
                best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            if step % 300 == 0 or step == steps:
                print(
                    f"    [CBR step {step:4d}/{steps}] chg={np.mean(logs['loss_chg'][-50:]):.4f} "
                    f"prt={np.mean(logs['loss_prt'][-50:]):.4f} fact={np.mean(logs['loss_fact'][-50:]):.4f} "
                    f"val_cos={vc:.3f} (base={base_vcos:.3f}) val_h5={vh5:.4f} (base={base_vh5:.4f})",
                    flush=True,
                )

    adapter.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    adapter.eval()
    return adapter, {
        "final_loss_chg": float(np.mean(logs["loss_chg"][-50:])),
        "final_loss_prt": float(np.mean(logs["loss_prt"][-50:])),
        "final_loss_fact": float(np.mean(logs["loss_fact"][-50:])),
        "eps_prot_empirical": float(eps_prot),
        "base_val_cos": float(base_vcos),
        "best_val_score": float(best_val_score),
    }


@torch.no_grad()
def compute_rollout_cache(
    base_model: nn.Module,
    adapter: Optional[BranchResidualAdapter],
    model_type: str,
    horizon_data: Dict[str, torch.Tensor],
    device: torch.device,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Roll out all (N, K, H) candidates using base_model + optional adapter -> (N, K, H, ...)."""
    base_model = base_model.to(device).eval()
    if adapter is not None:
        adapter = adapter.to(device).eval()
    z0 = horizon_data["z_start"].float()
    acts = horizon_data["actions_std"].float()
    N, K, H, A = acts.shape
    outs = []
    for i in range(0, N, chunk_size):
        zb = z0[i : i + chunk_size].to(device)
        ab = acts[i : i + chunk_size].to(device)
        B = zb.shape[0]
        if model_type == "dino_wm":
            z_in = zb.unsqueeze(1).expand(B, K, *zb.shape[1:]).reshape(B * K, 1, *zb.shape[1:])
        else:
            z_in = zb.unsqueeze(1).expand(B, K, -1).reshape(B * K, 1, -1)
        zr = rollout_jepa_with_adapter(base_model, z_in, ab.reshape(B * K, H, A), adapter=adapter, model_type=model_type)
        # Keep spatial mean + patch MSE stats compact if DINO-WM, or full FP16
        outs.append(zr.view(B, K, H, *zb.shape[1:]).cpu())
    return torch.cat(outs, dim=0)


def train_pairwise_utility(
    z_roll_train: torch.Tensor,
    horizon_train: Dict[str, torch.Tensor],
    embed_dim: int,
    device: torch.device,
    steps: int = 900,
    batch_size: int = 48,
    lr: float = 8e-4,
    lambda_rank: float = 0.25,
    lambda_tie: float = 1.2,
    lambda_abs: float = 0.8,
    tie_margin: float = 0.03,
    rank_gamma: float = 8.0,
    mode: str = "pguc",  # "pguc" or "dma"
    seed: int = 42,
    projector: Optional[ObjectSubspaceProjector] = None,
) -> Tuple[PairwiseUtilityHead, Dict[str, float]]:
    """Train Pairwise Goal-Utility Calibrator f_phi (or DMA ranking-only baseline) with internal val selection."""
    set_seed(seed)
    head = PairwiseUtilityHead(embed_dim=embed_dim, hidden_dim=128, dropout=0.15, n_ensemble=3 if mode == "pguc" else 1).to(device)
    if projector is not None and mode == "pguc":
        head.set_projector(projector)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    N_tot, K, H = z_roll_train.shape[:3]
    z0_all = horizon_train["z_start"].float()
    zg_all = horizon_train["z_goal"].float()
    costs_all = horizon_train["costs"].float()  # (N, K) in [0, 1]
    iu, ju = torch.triu_indices(K, K, offset=1, device=device)

    # Hold out 20% internal validation slice from horizon_train (never touches cal or test!)
    perm = torch.randperm(N_tot, generator=torch.Generator().manual_seed(seed + 77))
    n_val = max(24, int(0.20 * N_tot))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    N_tr = tr_idx.shape[0]

    best_val_r = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    logs = {"loss_diff": [], "loss_rank": [], "loss_abs": []}
    head.train()

    for step in range(1, steps + 1):
        sub_i = torch.randint(0, N_tr, (min(batch_size, N_tr),))
        idx = tr_idx[sub_i]
        B = idx.shape[0]
        zr = z_roll_train[idx].float().to(device)
        z0 = z0_all[idx].to(device)
        zg = zg_all[idx].to(device)
        jt = costs_all[idx].to(device)

        z0_k = z0.unsqueeze(1).expand(B, K, *z0.shape[1:]).reshape(B * K, *z0.shape[1:])
        zg_k = zg.unsqueeze(1).expand(B, K, *zg.shape[1:]).reshape(B * K, *zg.shape[1:])
        zr_k = zr.reshape(B * K, H, *z0.shape[1:])
        b_norm = torch.full((B * K, 1), 0.5, device=device)

        jh = head(zr_k, z0_k, zg_k, b_norm).view(B, K)

        dh = jh[:, iu] - jh[:, ju]
        dt = jt[:, iu] - jt[:, ju]

        l_diff = F.smooth_l1_loss(dh, dt, beta=0.04)

        sig_m = dt.abs() > tie_margin
        if sig_m.any():
            sgn = torch.sign(dt[sig_m])
            l_rank = F.softplus(-rank_gamma * sgn * dh[sig_m]).mean()
        else:
            l_rank = jh.sum() * 0.0

        tie_m = ~sig_m
        if tie_m.any():
            l_tie = (F.relu(dh[tie_m].abs() - tie_margin) ** 2).mean()
        else:
            l_tie = jh.sum() * 0.0

        l_abs = F.smooth_l1_loss(jh, jt, beta=0.04)

        if mode == "dma":
            loss = l_rank + 0.15 * l_abs
        else:
            loss = 2.5 * l_diff + lambda_rank * l_rank + lambda_tie * l_tie + lambda_abs * l_abs

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

        logs["loss_diff"].append(float(l_diff.item()))
        logs["loss_rank"].append(float(l_rank.item()))
        logs["loss_abs"].append(float(l_abs.item()))

        if step % 100 == 0 or step == steps:
            head.eval()
            with torch.no_grad():
                Bv = val_idx.shape[0]
                zrv = z_roll_train[val_idx].float().to(device)
                z0v = z0_all[val_idx].to(device)
                zgv = zg_all[val_idx].to(device)
                jtv = costs_all[val_idx].to(device)
                z0_kv = z0v.unsqueeze(1).expand(Bv, K, *z0v.shape[1:]).reshape(Bv * K, *z0v.shape[1:])
                zg_kv = zgv.unsqueeze(1).expand(Bv, K, *zgv.shape[1:]).reshape(Bv * K, *zgv.shape[1:])
                jhv = head(zrv.reshape(Bv * K, H, *z0v.shape[1:]), z0_kv, zg_kv, torch.full((Bv * K, 1), 0.5, device=device)).view(Bv, K)
                dhv = jhv - jhv[:, 0:1]
                dtv = jtv - jtv[:, 0:1]
                val_max_r = float((dhv - dtv).abs().max(dim=1).values.mean().item())
                if val_max_r < best_val_r:
                    best_val_r = val_max_r
                    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            head.train()
            if step % 200 == 0 or step == steps:
                print(
                    f"    [{mode.upper()} step {step:4d}/{steps}] diff={np.mean(logs['loss_diff'][-50:]):.4f} "
                    f"rank={np.mean(logs['loss_rank'][-50:]):.4f} val_mean_R={val_max_r:.4f} (best={best_val_r:.4f})",
                    flush=True,
                )

    head.load_state_dict(best_state)
    head.eval()
    return head, {
        "final_loss_diff": float(np.mean(logs["loss_diff"][-50:])),
        "final_loss_rank": float(np.mean(logs["loss_rank"][-50:])),
        "best_val_mean_R": float(best_val_r),
    }


def train_rc_aux_head(
    horizon_train: Dict[str, torch.Tensor],
    embed_dim: int,
    device: torch.device,
    steps: int = 1000,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> ReachabilityHead:
    """Train NeurIPS 2026 RC-aux budget-conditioned reachability head R(z, z', h) on same training data."""
    set_seed(seed)
    head = ReachabilityHead(embed_dim=embed_dim, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    z_start = _pool_latent(horizon_train["z_start"].float())
    z_end = _pool_latent(horizon_train["z_end"].float())   # (N, K, D)
    z_goal = _pool_latent(horizon_train["z_goal"].float()) # (N, D)
    costs = horizon_train["costs"].float()                 # (N, K)
    N, K, D = z_end.shape

    head.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (min(batch_size, N),))
        B = idx.shape[0]
        # Positive reachable pairs: (z_start, z_end[k], h=1.0) and (z_end[best], z_goal, h=0.2)
        k_pos = torch.randint(0, K, (B,))
        za_pos = z_start[idx].to(device)
        zb_pos = z_end[idx, k_pos].to(device)
        h_pos = torch.ones(B, device=device)

        # Hard negatives: cross-episode random targets + failed high-cost endpoints vs goal
        idx_neg = torch.randint(0, N, (B,))
        zb_neg = z_goal[idx_neg].to(device)
        h_neg = torch.ones(B, device=device)

        # In-episode reachability to goal from endpoint (labeled by cost < 0.25)
        k_g = torch.randint(0, K, (B,))
        za_g = z_end[idx, k_g].to(device)
        zb_g = z_goal[idx].to(device)
        y_g = (costs[idx, k_g] < 0.22).float().to(device)
        h_g = torch.full((B,), 0.2, device=device)

        logits_pos = head(za_pos, zb_pos, h_pos)
        logits_neg = head(za_pos, zb_neg, h_neg)
        logits_g = head(za_g, zb_g, h_g)

        loss = (
            F.binary_cross_entropy_with_logits(logits_pos, torch.ones_like(logits_pos))
            + F.binary_cross_entropy_with_logits(logits_neg, torch.zeros_like(logits_neg))
            + F.binary_cross_entropy_with_logits(logits_g, y_g)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    head.eval()
    return head


@torch.no_grad()
def calibrate_on_heldout(
    head: PairwiseUtilityHead,
    z_roll_cal: torch.Tensor,
    horizon_cal: Dict[str, torch.Tensor],
    device: torch.device,
    alpha: float = 0.10,
) -> Tuple[ConformalShortlistCalibrator, Dict[str, float]]:
    """Compute exact group-level conformal quantile q_alpha on strictly held-out calibration split."""
    head = head.to(device).eval()
    N, K, H = z_roll_cal.shape[:3]
    z0_all = horizon_cal["z_start"].float()
    zg_all = horizon_cal["z_goal"].float()
    jt_all = horizon_cal["costs"].float().numpy()

    j_hats = []
    j_trues = []
    for i in range(N):
        zr = z_roll_cal[i].float().to(device)  # (K, H, ...)
        z0 = z0_all[i].unsqueeze(0).expand(K, *z0_all.shape[1:]).to(device)
        zg = zg_all[i].unsqueeze(0).expand(K, *zg_all.shape[1:]).to(device)
        b_norm = torch.full((K, 1), 0.5, device=device)
        jh = head(zr, z0, zg, b_norm).cpu().numpy()
        j_hats.append(jh)
        j_trues.append(jt_all[i])

    cal = ConformalShortlistCalibrator(alpha=alpha)
    stats = cal.fit(j_hats, j_trues)
    return cal, stats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


