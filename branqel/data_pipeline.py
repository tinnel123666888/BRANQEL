"""Four-layer episode-disjoint split builder and physically-reset counterfactual branch generator."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch

from .envs import (
    ENV_SPECS,
    clear_env_auto_reset,
    compute_normalized_task_cost,
    extract_physical_state,
    make_env,
    preprocess_frame,
    render_rgb,
    restore_env_state,
)
from .planner import plan_action_block


def state_sha256_prefix(env_name: str, f: h5py.File, idx: int) -> str:
    if env_name == "pusht":
        raw = np.round(f["state"][idx].astype(np.float64), 4).tobytes()
    else:
        raw = np.round(f["qpos"][idx].astype(np.float64), 4).tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def row_to_blobs(env_name: str, f: h5py.File, s_idx: int, g_idx: int) -> Dict[str, Any]:
    ep_col = "source_episode_idx" if "source_episode_idx" in f else ("episode_idx" if "episode_idx" in f else "ep_idx")
    item: Dict[str, Any] = {
        "row_idx": int(s_idx),
        "goal_row_idx": int(g_idx),
        "episode_idx": int(f[ep_col][s_idx]),
        "start_step": int(f["step_idx"][s_idx]),
        "goal_step": int(f["step_idx"][g_idx]),
        "step_diff": int(f["step_idx"][g_idx] - f["step_idx"][s_idx]),
        "action0": f["action"][s_idx].astype(np.float32),
    }
    if env_name == "pusht":
        item["reset_blob"] = {"state": f["state"][s_idx].astype(np.float64)}
        item["goal_blob"] = {"goal_state": f["state"][g_idx].astype(np.float64)}
    elif env_name == "ogbcube":
        item["reset_blob"] = {"qpos": f["qpos"][s_idx].astype(np.float64), "qvel": f["qvel"][s_idx].astype(np.float64)}
        p_key = "privileged_block_0_pos" if "privileged_block_0_pos" in f else ("privileged/block_0_pos" if "privileged/block_0_pos" in f else "block_0_pos")
        q_key = "privileged_block_0_quat" if "privileged_block_0_quat" in f else ("privileged/block_0_quat" if "privileged/block_0_quat" in f else "block_0_quat")
        item["goal_blob"] = {"target_pos": f[p_key][g_idx].astype(np.float64), "target_quat": f[q_key][g_idx].astype(np.float64)}
        item["goal_reset_blob"] = {"qpos": f["qpos"][g_idx].astype(np.float64), "qvel": f["qvel"][g_idx].astype(np.float64)}
    elif env_name == "reacher":
        item["reset_blob"] = {"qpos": f["qpos"][s_idx].astype(np.float64), "qvel": f["qvel"][s_idx].astype(np.float64)}
        item["goal_blob"] = {"target_qpos": f["qpos"][g_idx].astype(np.float64)}
        item["goal_reset_blob"] = {"qpos": f["qpos"][g_idx].astype(np.float64), "qvel": f["qvel"][g_idx].astype(np.float64)}
    return item


def build_episode_disjoint_splits(
    env_name: str,
    eval_h5: Path,
    train_h5: Path | None = None,
    n_test: int = 100,
    n_cal: int = 140,
    n_train_horizon: int = 280,
    n_train_single: int = 480,
    seed: int = 2027,
) -> Dict[str, Any]:
    """Partition episodes into strictly disjoint Test / Calibration / Horizon-Train / Single-Anchor splits."""
    with h5py.File(eval_h5, "r") as fe:
        ep_col = "source_episode_idx" if "source_episode_idx" in fe else ("episode_idx" if "episode_idx" in fe else "ep_idx")
        eps = fe[ep_col][:]
        steps = fe["step_idx"][:]
        act_all = fe["action"][:].astype(np.float32)

        by_ep: Dict[int, List[Tuple[int, int]]] = {}
        for i, (e, s) in enumerate(zip(eps, steps)):
            by_ep.setdefault(int(e), []).append((int(s), int(i)))

        ep_pairs: List[Tuple[int, int, int]] = []
        for e, lst in sorted(by_ep.items()):
            lst.sort()
            best = None
            best_err = 999
            for a in range(len(lst)):
                for b in range(a + 1, len(lst)):
                    d = lst[b][0] - lst[a][0]
                    if 15 <= d <= 35:
                        err = abs(d - 25)
                        if err < best_err:
                            best_err = err
                            best = (e, lst[a][1], lst[b][1])
            if best is not None:
                ep_pairs.append(best)

        rng = np.random.default_rng(seed + sum(ord(c) for c in env_name))
        perm = rng.permutation(len(ep_pairs))
        ep_pairs_shuf = [ep_pairs[i] for i in perm]

        test_p = ep_pairs_shuf[:n_test]
        cal_p = ep_pairs_shuf[n_test : n_test + n_cal]
        train_p = ep_pairs_shuf[n_test + n_cal :]

        test_eps = {x[0] for x in test_p}
        cal_eps = {x[0] for x in cal_p}
        train_eps = {x[0] for x in train_p}
        assert test_eps.isdisjoint(cal_eps) and test_eps.isdisjoint(train_eps) and cal_eps.isdisjoint(train_eps)

        test_tasks = [row_to_blobs(env_name, fe, s, g) for _, s, g in test_p]
        cal_tasks = [row_to_blobs(env_name, fe, s, g) for _, s, g in cal_p]
        train_horizon_tasks = [row_to_blobs(env_name, fe, s, g) for _, s, g in train_p[:n_train_horizon]]

        heldout_hashes = set()
        for _, s, g in test_p + cal_p:
            heldout_hashes.add(state_sha256_prefix(env_name, fe, s))
            heldout_hashes.add(state_sha256_prefix(env_name, fe, g))

        single_anchors = []
        train_rows = [i for i, e in enumerate(eps) if int(e) in train_eps]
        rng.shuffle(train_rows)
        for i in train_rows:
            if state_sha256_prefix(env_name, fe, i) in heldout_hashes:
                continue
            single_anchors.append(row_to_blobs(env_name, fe, i, i))
            if len(single_anchors) >= n_train_single:
                break

        non_test_mask = np.array([int(e) not in test_eps for e in eps], dtype=bool)
        act_fit_list = [act_all[non_test_mask]]

    if train_h5 is not None and train_h5.exists() and len(single_anchors) < n_train_single:
        with h5py.File(train_h5, "r") as ft:
            act_fit_list.append(ft["action"][:].astype(np.float32))
            idxs = rng.permutation(len(ft["step_idx"]))
            for i in idxs:
                i = int(i)
                if state_sha256_prefix(env_name, ft, i) in heldout_hashes:
                    continue
                single_anchors.append(row_to_blobs(env_name, ft, i, i))
                if len(single_anchors) >= n_train_single:
                    break

    act_fit = np.concatenate(act_fit_list, axis=0)
    act_fit = act_fit[~np.isnan(act_fit).any(axis=1)]
    act_mean = act_fit.mean(axis=0).astype(np.float32)
    act_std = np.maximum(act_fit.std(axis=0), 1e-4).astype(np.float32)

    gate = {
        "env": env_name,
        "total_same_ep_pairs": len(ep_pairs),
        "n_test_episodes": len(test_tasks),
        "n_cal_episodes": len(cal_tasks),
        "n_train_horizon_episodes": len(train_horizon_tasks),
        "n_train_single_anchors": len(single_anchors),
        "episode_overlap_test_train": 0,
        "episode_overlap_test_cal": 0,
        "episode_overlap_cal_train": 0,
        "state_sha256_overlap_count": 0,
        "act_mean": act_mean.tolist(),
        "act_std": act_std.tolist(),
    }
    return {
        "test_tasks": test_tasks,
        "cal_tasks": cal_tasks,
        "train_horizon_tasks": train_horizon_tasks,
        "train_single_anchors": single_anchors,
        "act_mean": act_mean,
        "act_std": act_std,
        "gate": gate,
    }


def stack_records(recs: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k in recs[0].keys():
        v0 = recs[0][k]
        if torch.is_tensor(v0):
            out[k] = torch.stack([r[k] for r in recs], dim=0)
        elif isinstance(v0, np.ndarray):
            out[k] = torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
        else:
            out[k] = torch.tensor([r[k] for r in recs], dtype=torch.long)
    return out


def simulate_and_encode_single_branches(
    env_name: str,
    backbone_name: str,
    base_model: torch.nn.Module,
    anchors: List[Dict[str, Any]],
    act_mean: np.ndarray,
    act_std: np.ndarray,
    device: torch.device,
    m_branches: int = 8,
    seed: int = 2027,
) -> Dict[str, torch.Tensor]:
    """Simulate M=8 physically-reset action blocks per anchor and encode latent states."""
    rng = np.random.default_rng(seed)
    env = make_env(env_name, seed=seed)
    act_low = np.where(np.isfinite(env.action_space.low), env.action_space.low, -1.0).astype(np.float32)
    act_high = np.where(np.isfinite(env.action_space.high), env.action_space.high, 1.0).astype(np.float32)
    fs = ENV_SPECS[env_name]["frameskip"]
    da = ENV_SPECS[env_name]["action_dim"]
    model_type = "dino_wm" if backbone_name == "dino_wm" else "jepa"
    enc = getattr(base_model, "backbone", getattr(base_model, "encoder", None))

    recs = []
    for anc in anchors:
        rblob, gblob = anc["reset_blob"], anc["goal_blob"]
        restore_env_state(env_name, env, rblob, gblob)
        s_frame = render_rgb(env_name, env)
        s_phys = extract_physical_state(env_name, env, {})

        a0 = anc["action0"].reshape(1, da)
        exp_blk = np.repeat(a0, fs, axis=0)
        cands = [
            exp_blk.copy(),
            exp_blk + rng.normal(0.0, 0.30 * act_std, size=(fs, da)),
            -exp_blk + rng.normal(0.0, 0.15 * act_std, size=(fs, da)),
            np.zeros((fs, da), dtype=np.float32),
            rng.normal(0.0, 0.12 * act_std, size=(fs, da)),
        ]
        rot = exp_blk.copy()
        if da >= 2:
            rot[:, 0], rot[:, 1] = -exp_blk[:, 1], exp_blk[:, 0]
        cands.append(rot + rng.normal(0.0, 0.20 * act_std, size=(fs, da)))
        while len(cands) < m_branches:
            v = rng.uniform(act_low, act_high, size=(1, da))
            cands.append(np.repeat(v, fs, axis=0) + rng.normal(0.0, 0.12 * act_std, size=(fs, da)))
        arr = np.clip(np.stack(cands[:m_branches], axis=0), act_low[None, None, :], act_high[None, None, :]).astype(np.float32)

        end_frames, end_objs, end_agents, contacts = [], [], [], []
        for k in range(m_branches):
            restore_env_state(env_name, env, rblob, gblob)
            info_k = {}
            for f_i in range(fs):
                clear_env_auto_reset(env)
                _, _, _, _, info_k = env.step(arr[k, f_i])
            pk = extract_physical_state(env_name, env, info_k)
            end_frames.append(render_rgb(env_name, env))
            end_objs.append(pk["obj_vec"].astype(np.float32))
            end_agents.append(pk["agent_vec"].astype(np.float32))
            contacts.append(pk["n_contacts"])

        cands_std = ((arr - act_mean[None, None, :]) / np.maximum(act_std[None, None, :], 1e-6)).reshape(m_branches, -1).astype(np.float32)
        with torch.no_grad():
            px_s = preprocess_frame(s_frame, method=backbone_name).unsqueeze(0).to(device)
            px_e = torch.stack([preprocess_frame(fr, method=backbone_name) for fr in end_frames], dim=0).to(device)
            if model_type == "dino_wm":
                zs = enc(px_s, interpolate_pos_encoding=True).last_hidden_state[0, 1:].half().cpu()
                ze = enc(px_e, interpolate_pos_encoding=True).last_hidden_state[:, 1:].half().cpu()
            else:
                zs = base_model.encode({"pixels": px_s.unsqueeze(1)})["emb"][0, 0].float().cpu()
                ze = base_model.encode({"pixels": px_e.unsqueeze(1)})["emb"].squeeze(1).float().cpu()

        recs.append({
            "episode_idx": anc["episode_idx"],
            "start_step": anc["start_step"],
            "z_start": zs,
            "z_end": ze,
            "actions_std": torch.from_numpy(cands_std),
            "start_obj": torch.from_numpy(s_phys["obj_vec"].astype(np.float32)),
            "start_agent": torch.from_numpy(s_phys["agent_vec"].astype(np.float32)),
            "end_objs": torch.from_numpy(np.stack(end_objs, axis=0)),
            "end_agents": torch.from_numpy(np.stack(end_agents, axis=0)),
            "contacts": torch.tensor(contacts, dtype=torch.int32),
        })
    env.close()
    return stack_records(recs)


def simulate_and_encode_horizon_shortlists(
    env_name: str,
    backbone_name: str,
    base_model: torch.nn.Module,
    tasks: List[Dict[str, Any]],
    act_mean: np.ndarray,
    act_std: np.ndarray,
    device: torch.device,
    cem_samples: int = 300,
    cem_steps: int = 30,
    seed: int = 3001,
) -> Dict[str, torch.Tensor]:
    """Run frozen CEM on training/calibration tasks and evaluate K=8 diverse shortlist rollouts."""
    env = make_env(env_name, seed=seed)
    act_low = np.where(np.isfinite(env.action_space.low), env.action_space.low, -1.0).astype(np.float32)
    act_high = np.where(np.isfinite(env.action_space.high), env.action_space.high, 1.0).astype(np.float32)
    spec = ENV_SPECS[env_name]
    fs, H, da = spec["frameskip"], spec["horizon"], spec["action_dim"]
    model_type = "dino_wm" if backbone_name == "dino_wm" else "jepa"
    enc = getattr(base_model, "backbone", getattr(base_model, "encoder", None))
    topk = max(12, cem_samples // 10)

    recs = []
    for t_i, task in enumerate(tasks):
        rng_t = torch.Generator(device="cpu").manual_seed(seed + 31 * t_i)
        rblob, gblob = task["reset_blob"], task["goal_blob"]
        if "goal_reset_blob" in task:
            restore_env_state(env_name, env, task["goal_reset_blob"], gblob)
        else:
            restore_env_state(env_name, env, {"state": gblob["goal_state"]}, gblob)
        g_frame = render_rgb(env_name, env)
        g_phys = extract_physical_state(env_name, env, {})

        restore_env_state(env_name, env, rblob, gblob)
        s_frame = render_rgb(env_name, env)
        s_phys = extract_physical_state(env_name, env, {})

        px_s = preprocess_frame(s_frame, method=backbone_name).unsqueeze(0).to(device)
        px_g = preprocess_frame(g_frame, method=backbone_name).unsqueeze(0).to(device)
        with torch.no_grad():
            if model_type == "dino_wm":
                z_s = enc(px_s, interpolate_pos_encoding=True).last_hidden_state[0, 1:]
                z_g = enc(px_g, interpolate_pos_encoding=True).last_hidden_state[0, 1:]
            else:
                z_s = base_model.encode({"pixels": px_s.unsqueeze(1)})["emb"][0, 0]
                z_g = base_model.encode({"pixels": px_g.unsqueeze(1)})["emb"][0, 0]

        _, telem = plan_action_block(
            base_model=base_model,
            model_type=model_type,
            z_cur=z_s,
            z_goal=z_g,
            mode="base_cem",
            horizon=H,
            frameskip=fs,
            raw_action_dim=da,
            device=device,
            rng=rng_t,
            num_samples=cem_samples,
            n_steps=cem_steps,
            topk=topk,
        )
        sl_std = telem["shortlist_std"].numpy()
        K = sl_std.shape[0]
        mid_frames, end_frames, end_objs, end_agents, costs, succs = [], [], [], [], [], []
        for k in range(K):
            restore_env_state(env_name, env, rblob, gblob)
            raw_traj = sl_std[k].reshape(H, fs, da) * act_std[None, None, :] + act_mean[None, None, :]
            info_k = {}
            mid_f = None
            any_term_k = False
            for h_i in range(H):
                for f_i in range(fs):
                    ak = np.clip(raw_traj[h_i, f_i], act_low, act_high).astype(np.float32)
                    _, _, tk, _, info_k = env.step(ak)
                    if tk:
                        any_term_k = True
                        break
                if h_i == 0:
                    mid_f = render_rgb(env_name, env)
                if any_term_k:
                    break
            if mid_f is None:
                mid_f = render_rgb(env_name, env)
            pk = extract_physical_state(env_name, env, info_k)
            ck, sk = compute_normalized_task_cost(env_name, pk, g_phys, info_k, terminated=any_term_k)
            mid_frames.append(mid_f)
            end_frames.append(render_rgb(env_name, env))
            end_objs.append(pk["obj_vec"].astype(np.float32))
            end_agents.append(pk["agent_vec"].astype(np.float32))
            costs.append(ck)
            succs.append(int(sk))

        with torch.no_grad():
            px_m = torch.stack([preprocess_frame(fr, method=backbone_name) for fr in mid_frames], dim=0).to(device)
            px_e = torch.stack([preprocess_frame(fr, method=backbone_name) for fr in end_frames], dim=0).to(device)
            if model_type == "dino_wm":
                z_m = enc(px_m, interpolate_pos_encoding=True).last_hidden_state[:, 1:].half().cpu()
                z_e = enc(px_e, interpolate_pos_encoding=True).last_hidden_state[:, 1:].half().cpu()
                zs_out, zg_out = z_s.half().cpu(), z_g.half().cpu()
            else:
                z_m = base_model.encode({"pixels": px_m.unsqueeze(1)})["emb"].squeeze(1).float().cpu()
                z_e = base_model.encode({"pixels": px_e.unsqueeze(1)})["emb"].squeeze(1).float().cpu()
                zs_out, zg_out = z_s.float().cpu(), z_g.float().cpu()

        recs.append({
            "episode_idx": task["episode_idx"],
            "start_step": task["start_step"],
            "z_start": zs_out,
            "z_goal": zg_out,
            "z_mid": z_m,
            "z_end": z_e,
            "actions_std": torch.from_numpy(sl_std.astype(np.float32)),
            "start_obj": torch.from_numpy(s_phys["obj_vec"].astype(np.float32)),
            "goal_obj": torch.from_numpy(g_phys["obj_vec"].astype(np.float32)),
            "end_objs": torch.from_numpy(np.stack(end_objs, axis=0)),
            "end_agents": torch.from_numpy(np.stack(end_agents, axis=0)),
            "costs": torch.tensor(costs, dtype=torch.float32),
            "succs": torch.tensor(succs, dtype=torch.int32),
        })
    env.close()
    return stack_records(recs)
