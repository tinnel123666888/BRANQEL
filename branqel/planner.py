"""Online certified receding-horizon CEM planner and G1 selectivity diagnostics for BRANQEL."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

from .envs import (
    ENV_SPECS,
    compute_normalized_task_cost,
    detect_device,
    extract_physical_state,
    make_env,
    preprocess_frame,
    render_rgb,
    restore_env_state,
)
from .models import (
    BranchResidualAdapter,
    ConformalShortlistCalibrator,
    ObjectSubspaceProjector,
    PairwiseUtilityHead,
    ReachabilityHead,
    rollout_jepa_with_adapter,
)

def safe_topk(x: torch.Tensor, k: int, largest: bool = False):
    """Safe top-k selection handling degenerate single-element tensors."""
    if x.numel() <= 1:
        return x, torch.zeros_like(x, dtype=torch.long)
    k_eff = min(k, x.shape[-1])
    return torch.topk(x, k=k_eff, dim=-1, largest=largest)


def _select_diverse_shortlist(
    cands_std: torch.Tensor,
    scores: torch.Tensor,
    elite_mean: torch.Tensor,
    k_short: int = 8,
) -> torch.Tensor:
    """Build deterministic K=8 shortlist S_x = [incumbent (elite_mean), top-1, 6 farthest-point elites].
    cands_std: (S, H, A_eff)
    scores: (S,) lower is better
    elite_mean: (H, A_eff)
    Returns: (K, H, A_eff)
    """
    S = cands_std.shape[0]
    pool_k = min(20, max(8, S // 4))
    _, top_idx = safe_topk(scores, pool_k, largest=False)
    pool = cands_std[top_idx]  # (P, H, A_eff)
    flat_cpu = pool.detach().cpu().reshape(pool.shape[0], -1)

    selected = [elite_mean.unsqueeze(0)]
    chosen_vecs = [elite_mean.detach().cpu().reshape(1, -1)]
    # Always include best single candidate
    selected.append(pool[0:1])
    chosen_vecs.append(flat_cpu[0:1])

    used = {0}
    while len(selected) < k_short and len(used) < pool.shape[0]:
        ref = torch.cat(chosen_vecs, dim=0)  # (M, D) pairwise Euclidean distances on CPU
        dists = torch.cdist(flat_cpu, ref).min(dim=1).values  # (P,)
        for u in used:
            dists[u] = -1.0
        best_next = int(torch.argmax(dists).item())
        used.add(best_next)
        selected.append(pool[best_next : best_next + 1])
        chosen_vecs.append(flat_cpu[best_next : best_next + 1])

    return torch.cat(selected, dim=0)  # (K, H, A_eff)


def _score_rollout_mse(z_roll: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """Standard endpoint latent MSE cost: z_roll (S, H, ...), z_goal (...) -> (S,)."""
    z_end = z_roll[:, -1]
    zg = z_goal.unsqueeze(0).expand_as(z_end)
    dims = tuple(range(1, z_end.ndim))
    return ((z_end.float() - zg.float()) ** 2).sum(dim=dims)


@torch.no_grad()
def plan_action_block(
    base_model: torch.nn.Module,
    model_type: str,
    z_cur: torch.Tensor,
    z_goal: torch.Tensor,
    mode: str,
    horizon: int,
    frameskip: int,
    raw_action_dim: int,
    device: torch.device,
    rng: torch.Generator,
    num_samples: int = 300,
    n_steps: int = 30,
    topk: int = 30,
    var_scale: float = 1.0,
    budget_norm: float = 0.5,
    adapter: Optional[BranchResidualAdapter] = None,
    pguc: Optional[PairwiseUtilityHead] = None,
    dma: Optional[PairwiseUtilityHead] = None,
    rc_head: Optional[ReachabilityHead] = None,
    conformal: Optional[ConformalShortlistCalibrator] = None,
    q_override: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run CEM + optional BRANQEL/baseline reranking.
    Returns: (chosen_traj_std shape (H, A_eff), telemetry dict including full shortlist (K, H, A_eff)).
    """
    A_eff = frameskip * raw_action_dim
    if mode == "random":
        rand_traj = torch.randn((horizon, A_eff), generator=rng, device="cpu", dtype=torch.float32).to(device)
        return rand_traj, {
            "shortlist_std": rand_traj.unsqueeze(0).cpu(),
            "incumbent_idx": 0,
            "chosen_idx": 0,
            "swapped": False,
            "pred_adv": 0.0,
            "q_used": float("nan"),
            "shortlist_j_hat": None,
        }

    # Initialize Gaussian in standardized action space
    mean = torch.zeros((horizon, A_eff), device=device, dtype=torch.float32)
    std = torch.full((horizon, A_eff), float(var_scale), device=device, dtype=torch.float32)

    rate_matched = mode == "rate_matched_cem"
    use_cbr_in_cem = mode in {"cbr_only", "cbr_noprot", "branqel", "branqel_nocal", "branqel_mpc"}
    use_pguc_in_cem = mode in {"branqel", "branqel_nocal", "branqel_mpc"}
    use_rc_in_cem = mode == "rc_aux"
    use_dma_in_cem = mode == "dma"

    adap_use = adapter if use_cbr_in_cem else None

    def eval_candidates(cands_std: torch.Tensor, eval_adapter=adap_use, late_stage: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        S = cands_std.shape[0]
        if model_type == "dino_wm":
            z0_rep = z_cur.unsqueeze(0).unsqueeze(1).expand(S, 1, *z_cur.shape)
        else:
            z0_rep = z_cur.unsqueeze(0).unsqueeze(1).expand(S, 1, -1)
        z_roll = rollout_jepa_with_adapter(base_model, z0_rep, cands_std, adapter=eval_adapter, model_type=model_type)
        base_mse = _score_rollout_mse(z_roll, z_goal)

        if use_pguc_in_cem and pguc is not None and late_stage:
            z0_b = z_cur.unsqueeze(0).expand(S, *z_cur.shape)
            zg_b = z_goal.unsqueeze(0).expand(S, *z_goal.shape)
            bn = torch.full((S, 1), float(budget_norm), device=device)
            j_hat, j_std = pguc(z_roll, z0_b, zg_b, bn, return_std=True)
            # Confidence-gated late-stage calibrated refinement: preserves CBR's quadratic
            # goal-matching basin while nudging high-confidence PGUC distinctions
            j_adv = (j_hat - j_hat.median()) / j_hat.std().clamp(min=1e-3)
            j_pen = j_std / j_std.mean().clamp(min=1e-3)
            conf = torch.exp(-0.5 * j_pen).clamp(min=0.1, max=1.0)
            mse_scale = base_mse.std().clamp(min=1e-4)
            score = base_mse + 0.06 * mse_scale * conf * (j_adv + 0.15 * j_pen)
            return score, z_roll
        elif use_rc_in_cem and rc_head is not None:
            z_end = z_roll[:, -1]
            zg_b = z_goal.unsqueeze(0).expand(S, *z_goal.shape)
            hn = torch.full((S, 1), float(budget_norm), device=device)
            reach_prob = torch.sigmoid(rc_head(z_end, zg_b, hn))
            # RC-aux energy = latent MSE - lambda * log(reach_prob)
            score = base_mse - 1.5 * torch.log(reach_prob.clamp(min=1e-4))
            return score, z_roll
        elif use_dma_in_cem and dma is not None:
            z0_b = z_cur.unsqueeze(0).expand(S, *z_cur.shape)
            zg_b = z_goal.unsqueeze(0).expand(S, *z_goal.shape)
            bn = torch.full((S, 1), float(budget_norm), device=device)
            score = dma(z_roll, z0_b, zg_b, bn)
            return score, z_roll
        else:
            return base_mse, z_roll

    last_cands = None
    last_scores = None
    for it in range(n_steps):
        if rate_matched:
            # Rate-matched CEM (Yin et al., 2026): sample chunk-coherent action blocks
            # preserving 80% chunk-mean variance + 20% within-block residual flexibility
            blk_noise = torch.randn((num_samples, horizon, 1, raw_action_dim), generator=rng, device="cpu").to(device)
            fine_noise = torch.randn((num_samples, horizon, frameskip, raw_action_dim), generator=rng, device="cpu").to(device)
            eps = (0.90 * blk_noise + 0.435 * fine_noise).view(num_samples, horizon, A_eff)
            cands = mean.unsqueeze(0) + std.unsqueeze(0) * eps
        elif use_cbr_in_cem and raw_action_dim >= 4:
            # Variance-preserving temporal smoothness for high-DOF articulated manipulators (da >= 4)
            blk_noise = torch.randn((num_samples, horizon, 1, raw_action_dim), generator=rng, device="cpu").to(device)
            fine_noise = torch.randn((num_samples, horizon, frameskip, raw_action_dim), generator=rng, device="cpu").to(device)
            eps = (0.80 * blk_noise + 0.60 * fine_noise).view(num_samples, horizon, A_eff)
            cands = mean.unsqueeze(0) + std.unsqueeze(0) * eps
        else:
            eps = torch.randn((num_samples, horizon, A_eff), generator=rng, device="cpu").to(device)
            cands = mean.unsqueeze(0) + std.unsqueeze(0) * eps

        # Keep elite mean as candidate 0 (matches official swm.solver.CEMSolver!)
        cands[0] = mean

        is_late = it >= int(0.80 * n_steps)
        scores, _ = eval_candidates(cands, late_stage=is_late)
        _, elite_idx = safe_topk(scores, topk, largest=False)
        elites = cands[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=1e-3)
        last_cands = cands
        last_scores = scores

    # Build diverse K=8 final shortlist S_x = [incumbent (elite_mean), top-1, 6 diverse elites]
    shortlist = _select_diverse_shortlist(last_cands, last_scores, mean, k_short=8)
    K = shortlist.shape[0]
    incumbent_idx = 0

    telem: Dict[str, Any] = {
        "shortlist_std": shortlist.cpu(),
        "incumbent_idx": incumbent_idx,
        "chosen_idx": incumbent_idx,
        "swapped": False,
        "pred_adv": 0.0,
        "q_used": float("nan"),
        "shortlist_j_hat": None,
    }

    # Post-selection reranking / certification stage
    if mode == "round_trip_check":
        # Training-free Round-Trip Check: perturb each shortlist candidate with zero-mean within-block jitter
        # and prefer candidates whose predicted latent cost is robust (low mean + stability penalty)
        S_rt = []
        for k in range(K):
            c_k = shortlist[k].view(horizon, frameskip, raw_action_dim)
            pert = [shortlist[k]]
            for _ in range(3):
                n = torch.randn(c_k.shape, generator=rng, device="cpu", dtype=c_k.dtype).to(device) * 0.15
                n = n - n.mean(dim=1, keepdim=True)  # block-mean-preserving perturbation!
                pert.append((c_k + n).view(horizon, A_eff))
            p_stack = torch.stack(pert, dim=0)
            sc, _ = eval_candidates(p_stack, eval_adapter=None)
            # Base score + stability dispersion penalty
            S_rt.append(float(sc[0].item() + 0.5 * sc[1:].std().item()))
        s_arr = np.asarray(S_rt, dtype=np.float64)
        best_idx = int(np.argmin(s_arr))
        # Swap only if robust score improves by >= 5%
        if best_idx != incumbent_idx and s_arr[best_idx] < 0.95 * s_arr[incumbent_idx]:
            telem["chosen_idx"] = best_idx
            telem["swapped"] = True
        telem["shortlist_j_hat"] = s_arr.tolist()
        return shortlist[telem["chosen_idx"]], telem

    elif mode in {"branqel", "branqel_nocal", "branqel_fixed_shortlist", "pguc_only"}:
        # Evaluate shortlist with adapter (if CBR active) + PGUC head
        eval_adap = adapter if mode in {"branqel", "branqel_nocal", "branqel_fixed_shortlist"} else None
        if model_type == "dino_wm":
            z0_rep = z_cur.unsqueeze(0).unsqueeze(1).expand(K, 1, *z_cur.shape)
        else:
            z0_rep = z_cur.unsqueeze(0).unsqueeze(1).expand(K, 1, -1)
        z_roll = rollout_jepa_with_adapter(base_model, z0_rep, shortlist, adapter=eval_adap, model_type=model_type)
        z0_b = z_cur.unsqueeze(0).expand(K, *z_cur.shape)
        zg_b = z_goal.unsqueeze(0).expand(K, *z_goal.shape)
        bn = torch.full((K, 1), float(budget_norm), device=device)
        j_hat = pguc(z_roll, z0_b, zg_b, bn).cpu().numpy()
        telem["shortlist_j_hat"] = j_hat.tolist()

        if mode == "branqel_nocal":
            # Uncalibrated argmin swap (ablation: w/o Conformal Swap Certificate)
            best_idx = int(np.argmin(j_hat))
            telem["chosen_idx"] = best_idx
            telem["swapped"] = bool(best_idx != incumbent_idx)
            telem["pred_adv"] = float(j_hat[best_idx] - j_hat[incumbent_idx])
            telem["q_used"] = 0.0
        else:
            # Conformal Swap Certificate decision!
            dec = conformal.decide(j_hat, incumbent_idx=incumbent_idx, q_override=q_override)
            telem["chosen_idx"] = dec["chosen_idx"]
            telem["swapped"] = dec["accept"]
            telem["pred_adv"] = dec["pred_adv"]
            telem["q_used"] = dec["q"]
        return shortlist[telem["chosen_idx"]], telem

    else:
        # Standard CEM, rate-matched CEM, CBR-only, RC-aux, DMA -> execute incumbent (elite mean)
        return shortlist[incumbent_idx], telem


def evaluate_closed_loop(
    env_name: str,
    backbone_name: str,
    base_model: torch.nn.Module,
    model_type: str,
    tasks: List[Dict[str, Any]],
    act_mean: np.ndarray,
    act_std: np.ndarray,
    mode: str,
    device: torch.device,
    eval_budget: int = 50,
    num_samples: int = 300,
    n_steps: int = 30,
    topk: int = 30,
    adapter: Optional[BranchResidualAdapter] = None,
    pguc: Optional[PairwiseUtilityHead] = None,
    dma: Optional[PairwiseUtilityHead] = None,
    rc_head: Optional[ReachabilityHead] = None,
    conformal: Optional[ConformalShortlistCalibrator] = None,
    audit_shortlist_n: int = 0,
    save_frames_dir: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full closed-loop MPC evaluation across tasks and record rich telemetry."""
    spec = ENV_SPECS[env_name]
    fs = spec["frameskip"]
    H = spec["horizon"]
    da = spec["action_dim"]
    # Official LeWM / SMWM / DINO-WM protocol: receding_horizon = H = 5 blocks (25 primitive steps per replan!)
    receding_horizon = H
    steps_per_replan = receding_horizon * fs
    n_replans = max(1, (eval_budget + steps_per_replan - 1) // steps_per_replan)

    env = make_env(env_name, seed=seed)
    act_low = np.where(np.isfinite(env.action_space.low), env.action_space.low, -1.0).astype(np.float32)
    act_high = np.where(np.isfinite(env.action_space.high), env.action_space.high, 1.0).astype(np.float32)

    episode_logs: List[Dict[str, Any]] = []
    shortlist_audits: List[Dict[str, Any]] = []
    t_start = time.time()

    for ep_i, task in enumerate(tasks):
        t_ep = time.time()
        rng = torch.Generator(device="cpu")
        rng.manual_seed(seed + 10007 * ep_i)

        # 1. Render & encode goal frame
        gblob = task["goal_blob"]
        if "goal_reset_blob" in task:
            restore_env_state(env_name, env, task["goal_reset_blob"], gblob)
        else:
            restore_env_state(env_name, env, {"state": gblob["goal_state"]}, gblob)
        goal_frame = render_rgb(env_name, env)
        goal_phys = extract_physical_state(env_name, env, {})

        px_g = preprocess_frame(goal_frame, method=backbone_name).unsqueeze(0).to(device)
        with torch.no_grad():
            if model_type == "dino_wm":
                enc = getattr(base_model, "backbone", getattr(base_model, "encoder", None))
                z_goal = enc(px_g, interpolate_pos_encoding=True).last_hidden_state[0, 1:]
            else:
                z_goal = base_model.encode({"pixels": px_g.unsqueeze(1)})["emb"][0, 0]

        # 2. Reset to exact start state
        restore_env_state(env_name, env, task["reset_blob"], gblob)
        cur_frame = render_rgb(env_name, env)
        cur_phys = extract_physical_state(env_name, env, {})
        init_cost, _ = compute_normalized_task_cost(env_name, cur_phys, goal_phys, {})

        saved_frames = {}
        if save_frames_dir is not None and ep_i < 40:
            saved_frames["start"] = cur_frame.copy()
            saved_frames["goal"] = goal_frame.copy()

        traj_obj = [cur_phys["obj_vec"].tolist()]
        traj_agent = [cur_phys["agent_vec"].tolist()]
        ep_swaps = 0
        ep_succ = False
        final_cost = init_cost
        min_cost = init_cost
        info = {}

        for rep in range(n_replans):
            px_c = preprocess_frame(cur_frame, method=backbone_name).unsqueeze(0).to(device)
            with torch.no_grad():
                if model_type == "dino_wm":
                    enc = getattr(base_model, "backbone", getattr(base_model, "encoder", None))
                    z_cur = enc(px_c, interpolate_pos_encoding=True).last_hidden_state[0, 1:]
                else:
                    z_cur = base_model.encode({"pixels": px_c.unsqueeze(1)})["emb"][0, 0]

            rem_norm = float(n_replans - rep) / float(max(n_replans, 1))
            chosen_traj_std, telem = plan_action_block(
                base_model=base_model,
                model_type=model_type,
                z_cur=z_cur,
                z_goal=z_goal,
                mode=mode,
                horizon=H,
                frameskip=fs,
                raw_action_dim=da,
                device=device,
                rng=rng,
                num_samples=num_samples,
                n_steps=n_steps,
                topk=topk,
                budget_norm=rem_norm,
                adapter=adapter,
                pguc=pguc,
                dma=dma,
                rc_head=rc_head,
                conformal=conformal,
            )
            if telem["swapped"]:
                ep_swaps += 1

            # Optional ground-truth shortlist audit at rep == 0 (pure offline diagnostic, zero effect on execution!)
            if rep == 0 and ep_i < audit_shortlist_n:
                sl_std = telem["shortlist_std"].numpy()  # (K, H, A_eff)
                K = sl_std.shape[0]
                sl_true_costs = []
                sl_true_succs = []
                for k in range(K):
                    restore_env_state(env_name, env, task["reset_blob"], gblob)
                    raw_traj = sl_std[k].reshape(H, fs, da) * act_std[None, None, :] + act_mean[None, None, :]
                    info_k = {}
                    any_term_k = False
                    for h_i in range(H):
                        for f_i in range(fs):
                            ak = np.clip(raw_traj[h_i, f_i], act_low, act_high).astype(np.float32)
                            _, _, tk, _, info_k = env.step(ak)
                            if tk:
                                any_term_k = True
                                break
                        if any_term_k:
                            break
                    pk = extract_physical_state(env_name, env, info_k)
                    ck, sk = compute_normalized_task_cost(env_name, pk, goal_phys, info_k, terminated=any_term_k)
                    sl_true_costs.append(ck)
                    sl_true_succs.append(int(sk))
                # Restore exact start state before executing actual closed-loop step!
                restore_env_state(env_name, env, task["reset_blob"], gblob)

                sl_jt = np.asarray(sl_true_costs, dtype=np.float64)
                inc_i = telem["incumbent_idx"]
                ch_i = telem["chosen_idx"]
                ora_c = float(np.min(sl_jt))
                aud = {
                    "ep_i": ep_i,
                    "episode_idx": task["episode_idx"],
                    "true_costs": sl_true_costs,
                    "true_succs": sl_true_succs,
                    "j_hat": telem["shortlist_j_hat"],
                    "incumbent_cost": float(sl_jt[inc_i]),
                    "chosen_cost": float(sl_jt[ch_i]),
                    "oracle_cost": ora_c,
                    "oracle_succ": int(max(sl_true_succs)),
                    "incumbent_regret": float(sl_jt[inc_i] - ora_c),
                    "chosen_regret": float(sl_jt[ch_i] - ora_c),
                    "swapped": bool(telem["swapped"]),
                    "wrong_swap": bool(telem["swapped"] and (sl_jt[ch_i] > sl_jt[inc_i] + 1e-6)),
                    "helpful_swap": bool(telem["swapped"] and (sl_jt[ch_i] < sl_jt[inc_i] - 1e-6)),
                    "pred_adv": float(telem["pred_adv"]),
                    "q_used": float(telem["q_used"]) if np.isfinite(telem["q_used"]) else None,
                }
                if telem["shortlist_j_hat"] is not None:
                    jh = np.asarray(telem["shortlist_j_hat"], dtype=np.float64)
                    rho = spearmanr(jh, sl_jt).statistic
                    aud["spearman"] = float(rho) if np.isfinite(rho) else 0.0
                    dh = jh - jh[inc_i]
                    dt = sl_jt - sl_jt[inc_i]
                    aud["group_max_resid"] = float(np.max(np.abs(dh - dt)))
                shortlist_audits.append(aud)

            # Execute planned blocks (official receding_horizon = H = 5 blocks = 25 steps per replan, clipped to budget!)
            plan_std = chosen_traj_std[:receding_horizon].cpu().numpy().reshape(receding_horizon, fs, da)
            plan_raw = plan_std * act_std[None, None, :] + act_mean[None, None, :]
            steps_done_before = rep * steps_per_replan
            for h_i in range(receding_horizon):
                if steps_done_before + h_i * fs >= eval_budget:
                    break
                for f_i in range(fs):
                    if steps_done_before + h_i * fs + f_i >= eval_budget:
                        break
                    a_exec = np.clip(plan_raw[h_i, f_i], act_low, act_high).astype(np.float32)
                    _, _, term, trunc, info = env.step(a_exec)
                    cur_phys = extract_physical_state(env_name, env, info)
                    c_now, s_now = compute_normalized_task_cost(env_name, cur_phys, goal_phys, info, terminated=bool(term))
                    min_cost = min(min_cost, c_now)
                    final_cost = c_now
                    if s_now:
                        ep_succ = True
                        break
                traj_obj.append(cur_phys["obj_vec"].tolist())
                traj_agent.append(cur_phys["agent_vec"].tolist())
                if save_frames_dir is not None and ep_i < 40 and rep == 0:
                    if h_i == 0:
                        saved_frames["step1"] = render_rgb(env_name, env).copy()
                    elif h_i == 2:
                        saved_frames["mid"] = render_rgb(env_name, env).copy()
                if ep_succ:
                    break
            cur_frame = render_rgb(env_name, env)
            if ep_succ:
                break

        if save_frames_dir is not None and ep_i < 40:
            saved_frames["final"] = cur_frame.copy()
            ep_fdir = save_frames_dir / f"ep{ep_i:03d}"
            ep_fdir.mkdir(parents=True, exist_ok=True)
            for k_f, img_arr in saved_frames.items():
                Image.fromarray(img_arr).save(ep_fdir / f"{k_f}.png")

        episode_logs.append({
            "ep_i": ep_i,
            "episode_idx": task["episode_idx"],
            "start_step": task["start_step"],
            "success": int(ep_succ),
            "init_cost": round(float(init_cost), 5),
            "final_cost": round(float(final_cost), 5),
            "min_cost": round(float(min_cost), 5),
            "swaps": ep_swaps,
            "n_blocks_exec": len(traj_obj) - 1,
            "latency_sec": round(time.time() - t_ep, 3),
            "traj_obj": traj_obj,
            "traj_agent": traj_agent,
            "goal_obj": goal_phys["obj_vec"].tolist(),
        })

        if (ep_i + 1) % 25 == 0 or (ep_i + 1) == len(tasks):
            sr_now = 100.0 * np.mean([e["success"] for e in episode_logs])
            fc_now = float(np.mean([e["final_cost"] for e in episode_logs]))
            print(
                f"  [{env_name}/{backbone_name}/{mode} b={eval_budget}] "
                f"{ep_i+1:3d}/{len(tasks)} SR={sr_now:5.1f}% final_cost={fc_now:.4f} ({time.time()-t_start:.1f}s)",
                flush=True,
            )

    env.close()
    sr = 100.0 * float(np.mean([e["success"] for e in episode_logs]))
    mean_final_cost = float(np.mean([e["final_cost"] for e in episode_logs]))
    mean_latency = float(np.mean([e["latency_sec"] for e in episode_logs]))

    summary: Dict[str, Any] = {
        "env": env_name,
        "backbone": backbone_name,
        "mode": mode,
        "eval_budget": eval_budget,
        "num_eval": len(tasks),
        "success_rate": round(sr, 2),
        "mean_final_cost": round(mean_final_cost, 4),
        "mean_latency_sec": round(mean_latency, 3),
        "mean_swaps_per_ep": round(float(np.mean([e["swaps"] for e in episode_logs])), 3),
    }

    if shortlist_audits:
        summary["shortlist_audit"] = {
            "n_groups": len(shortlist_audits),
            "oracle_at_k_sr": round(100.0 * float(np.mean([a["oracle_succ"] for a in shortlist_audits])), 2),
            "incumbent_regret": round(float(np.mean([a["incumbent_regret"] for a in shortlist_audits])), 4),
            "chosen_regret": round(float(np.mean([a["chosen_regret"] for a in shortlist_audits])), 4),
            "swap_rate": round(100.0 * float(np.mean([a["swapped"] for a in shortlist_audits])), 2),
            "wrong_swap_rate": round(100.0 * float(np.mean([a["wrong_swap"] for a in shortlist_audits])), 2),
            "helpful_swap_rate": round(100.0 * float(np.mean([a["helpful_swap"] for a in shortlist_audits])), 2),
            "mean_spearman": round(float(np.mean([a.get("spearman", 0.0) for a in shortlist_audits])), 4),
            "mean_group_max_resid": round(float(np.mean([a.get("group_max_resid", 0.0) for a in shortlist_audits])), 4),
        }

    return {
        "summary": summary,
        "episodes": episode_logs,
        "shortlist_audits": shortlist_audits,
    }


@torch.no_grad()
def audit_change_protect_on_cal(
    base_model: torch.nn.Module,
    model_type: str,
    projector: ObjectSubspaceProjector,
    cal_single_or_h: Dict[str, torch.Tensor],
    change_thresh: float,
    protect_thresh: float,
    device: torch.device,
    adapters: Dict[str, Optional[BranchResidualAdapter]],
) -> Dict[str, Dict[str, float]]:
    """Measure G1 Change Directional Cosine, Change L2 Error, and Protect False Positive Rate."""
    z0 = cal_single_or_h["z_start"].float()
    z_end_true = cal_single_or_h["z_end"].float()
    acts = cal_single_or_h["actions_std"].float()
    end_objs = cal_single_or_h["end_objs"].float()
    N, K = acts.shape[:2]
    is_horizon = acts.ndim == 4
    H = acts.shape[2] if is_horizon else 1
    A_eff = acts.shape[-1]

    iu, ju = torch.triu_indices(K, K, offset=1)
    do_norm = (end_objs[:, iu] - end_objs[:, ju]).norm(dim=-1)
    chg_m = do_norm > change_thresh
    prt_m = do_norm <= protect_thresh

    def _pool(z):
        return z.mean(dim=-2) if (z.ndim >= 3 and z.shape[-2] > 16) else z

    projector = projector.to(device).eval()
    zt_p = _pool(z_end_true).to(device)
    dz_tru = projector(zt_p[:, iu] - zt_p[:, ju]).cpu()  # (N, P_k, d_p)
    # Calibrate Protect threshold as 90th percentile of true noise-band norm
    if prt_m.any():
        prt_noise_band = float(torch.quantile(dz_tru[prt_m].norm(dim=-1), 0.90).item())
    else:
        prt_noise_band = 0.15

    results = {}
    for name, adap in adapters.items():
        if adap is not None:
            adap = adap.to(device).eval()
        pred_ends = []
        for i in range(0, N, 32):
            zb = z0[i : i + 32].to(device)
            ab = acts[i : i + 32].to(device)
            B = zb.shape[0]
            if model_type == "dino_wm":
                z_in = zb.unsqueeze(1).expand(B, K, *zb.shape[1:]).reshape(B * K, 1, *zb.shape[1:])
            else:
                z_in = zb.unsqueeze(1).expand(B, K, -1).reshape(B * K, 1, -1)
            a_in = ab.reshape(B * K, H, A_eff)
            zr = rollout_jepa_with_adapter(base_model, z_in, a_in, adapter=adap, model_type=model_type)
            pred_ends.append(zr[:, -1].view(B, K, *zb.shape[1:]).cpu())
        z_end_pred = torch.cat(pred_ends, dim=0)
        zp_p = _pool(z_end_pred).to(device)
        dz_hat = projector(zp_p[:, iu] - zp_p[:, ju]).cpu()

        out: Dict[str, float] = {}
        if chg_m.any():
            cos_sim = F.cosine_similarity(dz_hat[chg_m], dz_tru[chg_m], dim=-1, eps=1e-6)
            out["change_cos_sim"] = round(float(cos_sim.mean().item()), 4)
            out["change_dir_acc"] = round(100.0 * float((cos_sim > 0.5).float().mean().item()), 2)
            out["change_l2_err"] = round(float((dz_hat[chg_m] - dz_tru[chg_m]).norm(dim=-1).mean().item()), 4)
        if prt_m.any():
            prt_mag = dz_hat[prt_m].norm(dim=-1)
            out["protect_fpr"] = round(100.0 * float((prt_mag > prt_noise_band).float().mean().item()), 2)
            out["protect_mean_norm"] = round(float(prt_mag.mean().item()), 4)
            out["protect_noise_band"] = round(prt_noise_band, 4)
        if "change_dir_acc" in out and "protect_fpr" in out:
            out["selectivity_gap"] = round(out["change_dir_acc"] - out["protect_fpr"], 2)
        results[name] = out
    return results


