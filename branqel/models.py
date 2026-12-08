"""BRANQEL Core Architecture:
  1. BranchResidualAdapter (Counterfactual Effect-Matched Branch Residual, r_theta)
     - Strictly zero-initialized output layer -> exact identity canary at initialization.
  2. ObjectSubspaceProjector (U_P)
     - Frozen orthonormal basis learned on training-split counterfactual branches.
  3. PairwiseUtilityHead (Pairwise Goal-Utility Calibrator, f_phi)
     - Latent-only scalar task-cost estimator calibrated for pairwise differences.
  4. ConformalShortlistCalibrator (Shortlist-Level Conformal Swap Certificate, q_alpha)
     - Finite-sample post-selection safety guarantee over entire candidate shortlist S_x.
  5. Baseline auxiliary heads (RC-aux ReachabilityHead, DMA DecisionMetricHead) for fair comparisons.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ObjectSubspaceProjector(nn.Module):
    """Frozen orthonormal projector U_P in R^{d_p x D} aligned strictly with physical object effects.

    Avoids padding with orthogonal noise PCA dimensions: learns a compact supervised subspace
    via ridge-regularized PLS/CCA from counterfactual latent differences to physical object effects,
    deflating agent-only motion covariance on Protect pairs.
    """

    def __init__(self, embed_dim: int, proj_dim: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj_dim = min(proj_dim, embed_dim)
        basis = torch.eye(embed_dim, dtype=torch.float32)[: self.proj_dim]
        self.register_buffer("basis", basis)  # (d_p, D)

    @torch.no_grad()
    def fit_from_branches(
        self,
        delta_z: torch.Tensor,
        delta_obj: torch.Tensor,
        delta_agent: Optional[torch.Tensor] = None,
        ridge: float = 1e-2,
        agent_suppress: float = 1.5,
    ) -> Dict[str, float]:
        """Fit orthonormal basis U_P maximizing alignment with object effect while suppressing agent-only drift."""
        dz = delta_z.float().cpu()  # (N, D)
        do = delta_obj.float().cpu()  # (N, d_o)
        dz_c = dz - dz.mean(dim=0, keepdim=True)
        do_c = do - do.mean(dim=0, keepdim=True)
        do_std = do_c.std(dim=0, keepdim=True).clamp(min=1e-6)
        do_n = do_c / do_std

        N, D = dz_c.shape
        cov_z = (dz_c.T @ dz_c) / max(N, 1) + ridge * torch.eye(D)

        # Deflate directions where object did not move (Protect pairs)
        obj_mag = do.norm(dim=-1)
        prot_mask = obj_mag <= torch.quantile(obj_mag, 0.45)
        chg_mask = obj_mag >= torch.quantile(obj_mag, 0.55)
        if prot_mask.sum() > 20 and agent_suppress > 0:
            dz_p = dz_c[prot_mask]
            cov_prot = (dz_p.T @ dz_p) / max(int(prot_mask.sum()), 1)
            cov_total = cov_z + agent_suppress * cov_prot
        else:
            cov_total = cov_z

        # Supervised object-effect directions (order-1 + nonlinear magnitude/cross terms)
        targets = [do_n]
        if do_n.shape[1] >= 2:
            # Add squared norm & pairwise interaction targets to capture curved contact geometry
            targets.append((do_n ** 2 - (do_n ** 2).mean(dim=0, keepdim=True)) / (do_n ** 2).std(dim=0, keepdim=True).clamp(min=1e-6))
        Y = torch.cat(targets, dim=1)  # (N, d_y)
        cross = (dz_c.T @ Y) / max(N, 1)
        w_obj = torch.linalg.solve(cov_total, cross)  # (D, d_y)

        # Orthonormalize supervised directions; fill remaining slots only with Change-vs-Protect discriminant directions
        q_obj, _ = torch.linalg.qr(w_obj, mode="reduced")
        r_obj = min(q_obj.shape[1], self.proj_dim)
        basis_cols = q_obj[:, :r_obj]

        if self.proj_dim > r_obj and chg_mask.sum() > 20:
            dz_chg = dz_c[chg_mask]
            proj_perp = dz_chg - (dz_chg @ basis_cols) @ basis_cols.T
            _, _, vh = torch.linalg.svd(proj_perp, full_matrices=False)
            extra = vh[: self.proj_dim - r_obj].T
            basis_cols = torch.cat([basis_cols, extra], dim=1)

        q_final, _ = torch.linalg.qr(basis_cols, mode="reduced")
        self.basis.copy_(q_final.T[: self.proj_dim].to(self.basis.device))

        # Direction fidelity R^2 diagnostic on input branches
        proj = dz_c @ self.basis.cpu().T  # (N, d_p)
        sol = torch.linalg.lstsq(proj, do_n).solution
        pred_o = proj @ sol
        r2 = 1.0 - float(((pred_o - do_n) ** 2).sum() / (do_n ** 2).sum().clamp(min=1e-8))
        # Also compute Change-to-Protect signal energy ratio in U_P
        chg_e = float((proj[chg_mask].norm(dim=-1).mean().item())) if chg_mask.any() else 0.0
        prt_e = float((proj[prot_mask].norm(dim=-1).mean().item())) if prot_mask.any() else 1e-6
        return {
            "subspace_obj_r2": round(r2, 4),
            "proj_dim": int(self.proj_dim),
            "r_obj_direct": int(r_obj),
            "chg_prt_energy_ratio": round(chg_e / max(prt_e, 1e-6), 3),
        }

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear(z.float(), self.basis.float())


class BranchResidualAdapter(nn.Module):
    """Low-rank action-conditioned residual adapter r_theta(z_t, a_t, z_hat_{t+1}^{(0)}).

    Guaranteed exact identity at initialization: output projection weight & bias are zero.
    Supports both global CLS latent vectors (B, D) and patch-token latents (B, P, D) via pooling+broadcast.
    """

    def __init__(
        self,
        embed_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        rank: int = 48,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.rank = rank

        # Action-modulated FiLM gate + residual bottleneck
        self.act_proj = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        in_dim = embed_dim * 3  # [z_t, z_pred0, z_pred0 - z_t]
        self.state_in = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mid = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, rank),
            nn.SiLU(),
            nn.Linear(rank, hidden_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(hidden_dim, embed_dim)
        # Strict zero init -> exact Identity Canary at step 0!
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_t: torch.Tensor, act_block: torch.Tensor, z_pred0: torch.Tensor) -> torch.Tensor:
        """
        z_t: (B, D) or (B, P, D)
        act_block: (B, A)
        z_pred0: same shape as z_t
        Returns: z_pred0 + delta_r (exact same shape & dtype as z_pred0)
        """
        orig_dtype = z_pred0.dtype
        is_patch = z_t.ndim == 3
        if is_patch:
            # Operate on spatial mean + per-patch modulation cleanly in FP32
            z_cur = z_t.float()
            z_p0 = z_pred0.float()
            B, P, D = z_cur.shape
            feat = torch.cat([z_cur, z_p0, z_p0 - z_cur], dim=-1)  # (B, P, 3D)
            h = self.state_in(feat)  # (B, P, H)
            gamma, beta = self.act_proj(act_block.float()).chunk(2, dim=-1)  # (B, H)
            h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            delta = self.out_proj(self.mid(h))
            return (z_p0 + delta).to(orig_dtype)
        else:
            z_cur = z_t.float()
            z_p0 = z_pred0.float()
            feat = torch.cat([z_cur, z_p0, z_p0 - z_cur], dim=-1)
            h = self.state_in(feat)
            gamma, beta = self.act_proj(act_block.float()).chunk(2, dim=-1)
            h = h * (1.0 + gamma) + beta
            delta = self.out_proj(self.mid(h))
            return (z_p0 + delta).to(orig_dtype)


class PairwiseUtilityHead(nn.Module):
    """Calibrated scalar task-cost estimator f_phi(z_hat_{1:H}, z_0, z_g, budget_h) -> J_hat in [0, 1].

    Uses low-variance bottlenecked latent-goal interaction features + object-subspace metrics
    for tight conformal residuals R_x and strong out-of-sample generalization.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        n_ensemble: int = 3,
        proj_dim: int = 8,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_ensemble = n_ensemble
        self.proj_dim = min(proj_dim, embed_dim)
        # Optional frozen object-subspace basis U_P (zeros until set_projector is called)
        self.register_buffer("proj_basis", torch.zeros(self.proj_dim, embed_dim, dtype=torch.float32))
        self.register_buffer("has_proj", torch.tensor(0.0, dtype=torch.float32))
        # Compact bilinear/difference encoder (avoids high-dim overfitting on small calibration budgets)
        self.diff_enc = nn.Sequential(
            nn.LayerNorm(embed_dim * 3),
            nn.Linear(embed_dim * 3, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # 64 bottleneck + 11 invariant geometric scalars (8 global + 3 U_P object-subspace metrics)
        in_dim = 64 + 11
        self.in_norm = nn.LayerNorm(in_dim)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            for _ in range(n_ensemble)
        ])
        self.alpha_base = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))
        self.beta_head = nn.Parameter(torch.tensor(0.70, dtype=torch.float32))

    @torch.no_grad()
    def set_projector(self, projector: Optional["ObjectSubspaceProjector"]):
        if projector is not None:
            b = projector.basis.detach().float().to(self.proj_basis.device)
            r = min(b.shape[0], self.proj_basis.shape[0])
            self.proj_basis.zero_()
            self.proj_basis[:r].copy_(b[:r])
            self.has_proj.fill_(1.0)

    def build_features(
        self,
        z_rollout: torch.Tensor,
        z_0: torch.Tensor,
        z_g: torch.Tensor,
        budget_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zr = z_rollout.float()
        if zr.ndim == 4:
            z0_p, zg_p = z_0.float(), z_g.float()
            end_mse = ((zr[:, -1] - zg_p) ** 2).mean(dim=(-2, -1)).unsqueeze(-1)
            init_mse = ((z0_p - zg_p) ** 2).mean(dim=(-2, -1)).unsqueeze(-1)
            mean_mse = ((zr - zg_p.unsqueeze(1)) ** 2).mean(dim=(-3, -2, -1)).unsqueeze(-1)
            min_mse = ((zr - zg_p.unsqueeze(1)) ** 2).mean(dim=(-2, -1)).min(dim=1).values.unsqueeze(-1)
            disp_norm = ((zr[:, -1] - z0_p) ** 2).mean(dim=(-2, -1)).sqrt().unsqueeze(-1)
            zr_pool = zr.mean(dim=-2)  # (B, H, D)
            z_H = zr_pool[:, -1]
            z0 = z0_p.mean(dim=-2)
            zg = zg_p.mean(dim=-2)
        else:
            z0, zg = z_0.float(), z_g.float()
            zr_pool = zr  # (B, H, D)
            z_H = zr[:, -1]
            end_mse = ((z_H - zg) ** 2).mean(dim=-1, keepdim=True)
            init_mse = ((z0 - zg) ** 2).mean(dim=-1, keepdim=True)
            mean_mse = ((zr - zg.unsqueeze(1)) ** 2).mean(dim=(-2, -1)).unsqueeze(-1)
            min_mse = ((zr - zg.unsqueeze(1)) ** 2).mean(dim=-1).min(dim=1).values.unsqueeze(-1)
            disp_norm = ((z_H - z0) ** 2).mean(dim=-1, keepdim=True).sqrt()

        cos_end = F.cosine_similarity(z_H, zg, dim=-1, eps=1e-6).unsqueeze(-1)
        cos_disp = F.cosine_similarity(z_H - z0, zg - z0, dim=-1, eps=1e-6).unsqueeze(-1)

        s_end = torch.log1p(end_mse.clamp(min=0.0))
        s_min = torch.log1p(min_mse.clamp(min=0.0))
        s_prog = torch.log1p(end_mse.clamp(min=0.0)) - torch.log1p(init_mse.clamp(min=0.0))
        s_mean = torch.log1p(mean_mse.clamp(min=0.0))
        s_disp = torch.log1p(disp_norm.clamp(min=0.0))
        b_col = budget_norm.float().view(-1, 1)

        # Frozen object-subspace U_P goal-distance & progress scalars (zero extra parameters!)
        pb = self.proj_basis.float()
        u_end = F.linear(z_H - zg, pb).norm(dim=-1, keepdim=True)
        u_init = F.linear(z0 - zg, pb).norm(dim=-1, keepdim=True)
        u_all = F.linear(zr_pool - zg.unsqueeze(1), pb).norm(dim=-1).min(dim=1).values.unsqueeze(-1)
        s_u_end = torch.log1p(u_end.clamp(min=0.0)) * self.has_proj
        s_u_min = torch.log1p(u_all.clamp(min=0.0)) * self.has_proj
        s_u_prog = (torch.log1p(u_end.clamp(min=0.0)) - torch.log1p(u_init.clamp(min=0.0))) * self.has_proj

        h_vec = self.diff_enc(torch.cat([z_H - zg, (z_H - zg).abs(), z_H - z0], dim=-1))
        scalars = torch.cat(
            [s_end, s_min, s_prog, s_mean, s_disp, cos_end, cos_disp, b_col, s_u_end, s_u_min, s_u_prog],
            dim=-1,
        )
        feats = torch.cat([h_vec, scalars], dim=-1)
        base_cost_norm = torch.sigmoid(s_end - 1.0)
        return feats, base_cost_norm.squeeze(-1)

    def forward(
        self,
        z_rollout: torch.Tensor,
        z_0: torch.Tensor,
        z_g: torch.Tensor,
        budget_norm: torch.Tensor,
        return_std: bool = False,
    ):
        feats, base_norm = self.build_features(z_rollout, z_0, z_g, budget_norm)
        x = self.in_norm(feats)
        preds = torch.stack([torch.sigmoid(h(x).squeeze(-1)) for h in self.heads], dim=0)
        mean_head = preds.mean(dim=0)
        w = torch.softmax(torch.stack([self.alpha_base, self.beta_head]), dim=0)
        j_hat = w[0] * base_norm + w[1] * mean_head
        if return_std:
            return j_hat, preds.std(dim=0)
        return j_hat


class ReachabilityHead(nn.Module):
    """RC-aux (NeurIPS 2026) budget-conditioned reachability baseline head R(z, z', h) in (0, 1)."""

    def __init__(self, embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim * 3 + 1),
            nn.Linear(embed_dim * 3 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor, h_norm: torch.Tensor) -> torch.Tensor:
        za = z_a.float().mean(dim=-2) if z_a.ndim == 3 else z_a.float()
        zb = z_b.float().mean(dim=-2) if z_b.ndim == 3 else z_b.float()
        x = torch.cat([za, zb, (za - zb).abs(), h_norm.float().view(-1, 1)], dim=-1)
        return self.net(x).squeeze(-1)


class ConformalShortlistCalibrator:
    """Shortlist-level split-conformal swap certificate (Theorem 1).

    For each calibration group x with shortlist S_x and incumbent b_x in S_x:
        R_x = max_{i in S_x} | (J_hat(i) - J_hat(b_x)) - (J(i) - J(b_x)) |
        q_alpha = OrderStat_{ceil((n + 1)(1 - alpha))}({R_x})
    At test time, let i* = argmin_{i in S_x} J_hat(i).
    Replace b_x with i* iff J_hat(i*) - J_hat(b_x) < -q_alpha.
    """

    def __init__(self, alpha: float = 0.10):
        self.alpha = float(alpha)
        self.q: float = float("inf")
        self.cal_residuals: List[float] = []
        self.n_cal: int = 0

    def fit(self, group_j_hat: List[np.ndarray], group_j_true: List[np.ndarray], incumbent_idx: int = 0) -> Dict[str, float]:
        residuals: List[float] = []
        for jh, jt in zip(group_j_hat, group_j_true):
            jh = np.asarray(jh, dtype=np.float64).ravel()
            jt = np.asarray(jt, dtype=np.float64).ravel()
            assert jh.shape == jt.shape and jh.size >= 2
            # Incumbent-anchored shortlist residual R_x = max_{i in S_x} |D_hat(i, b_x) - D(i, b_x)|
            # Exact finite-sample post-selection validity (Theorem 1) while avoiding irrelevant outlier pairs.
            dh = jh - jh[incumbent_idx]
            dt = jt - jt[incumbent_idx]
            r_x = float(np.max(np.abs(dh - dt)))
            residuals.append(r_x)

        self.cal_residuals = sorted(residuals)
        self.n_cal = len(self.cal_residuals)
        k = int(math.ceil((self.n_cal + 1) * (1.0 - self.alpha)))
        if k > self.n_cal:
            self.q = float("inf")
        else:
            self.q = float(self.cal_residuals[max(0, k - 1)])
        return {
            "alpha": self.alpha,
            "n_cal": self.n_cal,
            "q": self.q,
            "median_R": float(np.median(self.cal_residuals)) if self.cal_residuals else float("nan"),
            "mean_R": float(np.mean(self.cal_residuals)) if self.cal_residuals else float("nan"),
            "p90_R": float(np.quantile(self.cal_residuals, 0.90)) if self.cal_residuals else float("nan"),
        }

    def quantile_for_alpha(self, alpha: float) -> float:
        if not self.cal_residuals:
            return float("inf")
        k = int(math.ceil((self.n_cal + 1) * (1.0 - float(alpha))))
        if k > self.n_cal:
            return float("inf")
        return float(self.cal_residuals[max(0, k - 1)])

    def decide(self, j_hat: np.ndarray, incumbent_idx: int = 0, q_override: Optional[float] = None) -> Dict[str, Any]:
        jh = np.asarray(j_hat, dtype=np.float64).ravel()
        q_use = self.q if q_override is None else float(q_override)
        best_idx = int(np.argmin(jh))
        pred_adv = float(jh[best_idx] - jh[incumbent_idx])  # negative means best_idx is predicted better
        accept = bool(best_idx != incumbent_idx and pred_adv < -q_use)
        chosen = best_idx if accept else incumbent_idx
        return {
            "chosen_idx": int(chosen),
            "best_idx": int(best_idx),
            "incumbent_idx": int(incumbent_idx),
            "pred_adv": pred_adv,
            "q": q_use,
            "accept": accept,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "q": self.q,
            "n_cal": self.n_cal,
            "cal_residuals": self.cal_residuals,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConformalShortlistCalibrator":
        obj = cls(alpha=float(d["alpha"]))
        obj.q = float(d["q"])
        obj.n_cal = int(d["n_cal"])
        obj.cal_residuals = [float(x) for x in d.get("cal_residuals", [])]
        return obj


def rollout_jepa_with_adapter(
    base_model: nn.Module,
    z_init: torch.Tensor,
    actions_seq: torch.Tensor,
    adapter: Optional[BranchResidualAdapter] = None,
    model_type: str = "jepa",
) -> torch.Tensor:
    """Differentiable autoregressive rollout over H steps using frozen base predictor + optional BranchResidualAdapter.

    z_init:
      - jepa (LeWM/SMWM/PLDM): (B, 1, D)
      - dino_wm (PreJEPA): (B, 1, P, D_vis)
    actions_seq: (B, H, A_eff) standardized action blocks
    Returns: z_pred_seq of shape (B, H, D) or (B, H, P, D_vis)
    """
    B, H, A_eff = actions_seq.shape
    preds: List[torch.Tensor] = []

    if model_type == "dino_wm":
        # PreJEPA: z_init is (B, 1, P, D_vis); history_size = base_model.history_size
        hist_size = int(getattr(base_model, "history_size", 1))
        z_hist = z_init  # (B, T0, P, D_vis)
        act_enc = base_model.extra_encoders["action"]
        act_dim_emb = act_enc(actions_seq[:, 0:1]).shape[-1]
        for t in range(H):
            z_ctx = z_hist[:, -hist_size:]  # (B, L, P, D_vis)
            L = z_ctx.shape[1]
            a_ctx = actions_seq[:, max(0, t - L + 1) : t + 1]
            if a_ctx.shape[1] < L:
                pad = a_ctx[:, :1].expand(B, L - a_ctx.shape[1], A_eff)
                a_ctx = torch.cat([pad, a_ctx], dim=1)
            a_emb = act_enc(a_ctx)  # (B, L, D_a)
            P = z_ctx.shape[2]
            a_exp = a_emb.unsqueeze(2).expand(B, L, P, act_dim_emb)
            inp = torch.cat([z_ctx, a_exp], dim=-1)  # (B, L, P, D_vis + D_a)
            out_full = base_model.predict(inp)  # (B, L, P, D_vis + D_a)
            z_next0 = out_full[:, -1, :, : z_ctx.shape[-1]]  # (B, P, D_vis)
            if adapter is not None:
                z_next = adapter(z_ctx[:, -1], actions_seq[:, t], z_next0)
            else:
                z_next = z_next0
            preds.append(z_next)
            z_hist = torch.cat([z_hist, z_next.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)  # (B, H, P, D_vis)
    else:
        # Standard JEPA (LeWM / SMWM / PLDM): z_init is (B, 1, D)
        hist_size = int(getattr(base_model.predictor, "num_frames", 1))
        z_hist = z_init  # (B, T0, D)
        for t in range(H):
            z_ctx = z_hist[:, -hist_size:]  # (B, L, D)
            L = z_ctx.shape[1]
            a_ctx = actions_seq[:, max(0, t - L + 1) : t + 1]
            if a_ctx.shape[1] < L:
                pad = a_ctx[:, :1].expand(B, L - a_ctx.shape[1], A_eff)
                a_ctx = torch.cat([pad, a_ctx], dim=1)
            a_emb = base_model.action_encoder(a_ctx)  # (B, L, D_a)
            z_next0 = base_model.predict(z_ctx, a_emb)[:, -1]  # (B, D)
            if adapter is not None:
                z_next = adapter(z_ctx[:, -1], actions_seq[:, t], z_next0)
            else:
                z_next = z_next0
            preds.append(z_next)
            z_hist = torch.cat([z_hist, z_next.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)  # (B, H, D)


@torch.no_grad()
def encode_frames_batch(
    base_model: nn.Module,
    pixels: torch.Tensor,
    model_type: str = "jepa",
    batch_size: int = 128,
) -> torch.Tensor:
    """Encode (N, 3, 224, 224) float32 tensor into latent embeddings (N, D) or (N, P, D)."""
    device = next(base_model.parameters()).device
    outs = []
    for i in range(0, pixels.shape[0], batch_size):
        chunk = pixels[i : i + batch_size].to(device, non_blocking=True)
        if model_type == "dino_wm":
            # PreJEPA backbone (Dinov2Model) returns patch tokens (B, P, D)
            enc = getattr(base_model, "backbone", getattr(base_model, "encoder", None))
            out = enc(chunk, interpolate_pos_encoding=True)
            # Exclude CLS token (index 0) matching stable_worldmodel PreJEPA
            z = out.last_hidden_state[:, 1:]
        else:
            info = base_model.encode({"pixels": chunk.unsqueeze(1)})
            z = info["emb"].squeeze(1)
        outs.append(z.cpu())
    return torch.cat(outs, dim=0)


def infer_embed_dim(base_model: nn.Module, model_type: str) -> int:
    if model_type == "dino_wm":
        enc = getattr(base_model, "backbone", getattr(base_model, "encoder", None))
        return int(enc.config.hidden_size)
    if hasattr(base_model, "predictor") and hasattr(base_model.predictor, "pos_embedding"):
        return int(base_model.predictor.pos_embedding.shape[-1])
    for m in reversed(list(base_model.projector.modules())):
        if isinstance(m, nn.Linear):
            return int(m.out_features)
    return int(base_model.encoder.config.hidden_size)


def run_identity_canary(base_model: nn.Module, model_type: str, action_dim: int, device: torch.device) -> float:
    """Verify exact delta=0 identity canary before training step 0."""
    base_model.eval()
    B, H = 4, 5
    embed_dim = infer_embed_dim(base_model, model_type)
    if model_type == "dino_wm":
        z0 = torch.randn(B, 1, 256, embed_dim, device=device)
    else:
        z0 = torch.randn(B, 1, embed_dim, device=device)
    acts = torch.randn(B, H, action_dim, device=device)
    adapter = BranchResidualAdapter(embed_dim=embed_dim, action_dim=action_dim).to(device).eval()
    with torch.no_grad():
        y_base = rollout_jepa_with_adapter(base_model, z0, acts, adapter=None, model_type=model_type)
        y_adap = rollout_jepa_with_adapter(base_model, z0, acts, adapter=adapter, model_type=model_type)
    max_diff = float((y_base - y_adap).abs().max().item())
    assert max_diff == 0.0, f"Identity canary FAILED! max_diff={max_diff}"
    return max_diff
