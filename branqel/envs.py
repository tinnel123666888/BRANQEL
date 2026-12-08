"""Unified environment wrapper, deterministic state reset, physical cost, and dataset loader
for Push-T, OGBench-Cube, and Reacher under the exact LeWM / SMWM / DINO-WM protocol.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym
import h5py
import numpy as np
import torch
from PIL import Image
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

import stable_worldmodel as swm

ENV_SPECS: Dict[str, Dict[str, Any]] = {
    "pusht": {
        "env_id": "swm/PushT-v1",
        "env_kwargs": {"render_mode": "rgb_array"},
        "label": "Push-T",
        "action_dim": 2,
        "frameskip": 5,
        "horizon": 5,
        "goal_offset": 25,
        "eval_budget": 50,
        "task_seed": 44025,
        "seed": 54025,
        "train_h5": "pusht_expert_train.h5",
        "eval_h5": "pusht_expert_eval.h5",
        "source_h5": "pusht_expert.h5",
        "change_thresh": 12.0,   # px / deg-weighted object displacement
        "protect_thresh": 2.5,   # noise band for unchanged T-block
    },
    "ogbcube": {
        "env_id": "swm/OGBCube-v0",
        "env_kwargs": {
            "env_type": "single",
            "ob_type": "states",
            "multiview": False,
            "width": 224,
            "height": 224,
            "visualize_info": False,
            "terminate_at_goal": True,
        },
        "label": "OGBench-Cube",
        "action_dim": 5,
        "frameskip": 5,
        "horizon": 5,
        "goal_offset": 25,
        "eval_budget": 50,
        "task_seed": 45025,
        "seed": 55025,
        "train_h5": "cube_single_expert_train.h5",
        "eval_h5": "cube_single_expert_eval.h5",
        "source_h5": "cube_single_expert.h5",
        "change_thresh": 0.025,  # meters 3D cube displacement
        "protect_thresh": 0.005, # meters noise band
    },
    "reacher": {
        "env_id": "swm/ReacherDMControl-v0",
        "env_kwargs": {"task": "qpos_match"},
        "label": "Reacher",
        "action_dim": 2,
        "frameskip": 5,
        "horizon": 5,
        "goal_offset": 25,
        "eval_budget": 50,
        "task_seed": 43025,
        "seed": 53025,
        "train_h5": "reacher_train.h5",
        "eval_h5": "reacher_eval.h5",
        "source_h5": "reacher.h5",
        "change_thresh": 0.035,  # meters finger displacement
        "protect_thresh": 0.008, # meters noise band
    },
}


def detect_device(pref: str = "auto") -> torch.device:
    """Standard automatic CUDA / CPU device detection."""
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_env(env_name: str, seed: int = 42):
    spec = ENV_SPECS[env_name]
    env = gym.make(spec["env_id"], **spec["env_kwargs"])
    env.reset(seed=seed)
    return env


def get_img_transform(img_size: int = 224, method: str = "smwm"):
    steps = [transforms.ToImage()]
    if method in {"pldm", "dino_wm"}:
        steps.extend([
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    steps.append(transforms.Resize(size=(img_size, img_size), antialias=True))
    return transforms.Compose(steps)


def preprocess_frame(frame: np.ndarray, method: str = "smwm", img_size: int = 224) -> torch.Tensor:
    """Convert HxWx3 uint8 RGB numpy frame to (3, img_size, img_size) float32 tensor matching official eval."""
    frame = np.ascontiguousarray(frame)
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.shape[0] != img_size or frame.shape[1] != img_size:
        frame = np.ascontiguousarray(Image.fromarray(frame).resize((img_size, img_size), Image.BILINEAR))
    t = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float() / 255.0  # (3, H, W) in [0.0, 1.0]
    if method in {"pldm", "dino_wm"}:
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
        t = (t - mean) / std
    return t


def fit_action_scaler_from_h5(h5_path: Path) -> preprocessing.StandardScaler:
    """Fit exact StandardScaler on the action column matching SMWM/LeWM eval.py."""
    with h5py.File(h5_path, "r") as f:
        act = f["action"][:]
    act = act[~np.isnan(act).any(axis=1)]
    scaler = preprocessing.StandardScaler()
    scaler.fit(act)
    return scaler


def fit_action_scaler_from_env(env_name: str, n_samples: int = 20000, seed: int = 0) -> preprocessing.StandardScaler:
    """Fallback scaler if dataset is not yet extracted (only for smoke/canary tests)."""
    rng = np.random.default_rng(seed)
    env = make_env(env_name, seed=seed)
    low = np.where(np.isfinite(env.action_space.low), env.action_space.low, -1.0)
    high = np.where(np.isfinite(env.action_space.high), env.action_space.high, 1.0)
    env.close()
    samples = rng.uniform(low, high, size=(n_samples, low.shape[0])).astype(np.float32)
    scaler = preprocessing.StandardScaler()
    scaler.fit(samples)
    return scaler


def extract_physical_state(env_name: str, env, info: Dict[str, Any]) -> Dict[str, Any]:
    """Extract full resettable simulator snapshot + separate object vs. protected agent state."""
    unwrapped = env.unwrapped
    if env_name == "pusht":
        # PushT state = [agent_x, agent_y, block_x, block_y, block_angle, vx, vy] or 5D [ax,ay,bx,by,ba]
        pos_agent = np.asarray(info.get("pos_agent", unwrapped.agent.position), dtype=np.float64)
        block_pose = np.asarray(
            info.get("block_pose", [unwrapped.block.position.x, unwrapped.block.position.y, unwrapped.block.angle]),
            dtype=np.float64,
        )
        goal_pose = np.asarray(info.get("goal_pose", getattr(unwrapped, "goal_pose", [256, 256, 0])), dtype=np.float64)
        full_state = np.array([
            float(pos_agent[0]), float(pos_agent[1]),
            float(block_pose[0]), float(block_pose[1]), float(block_pose[2]),
            float(getattr(unwrapped.agent, "velocity", (0.0, 0.0))[0]),
            float(getattr(unwrapped.agent, "velocity", (0.0, 0.0))[1]),
        ], dtype=np.float64)
        obj_vec = np.array([
            block_pose[0], block_pose[1],
            50.0 * np.cos(block_pose[2]), 50.0 * np.sin(block_pose[2]),
        ], dtype=np.float64)
        agent_vec = pos_agent[:2].copy()
        n_contacts = int(info.get("n_contacts", 0))
        return {
            "reset_blob": {"state": full_state[:5].copy(), "goal_state": goal_pose.copy()},
            "obj_vec": obj_vec,
            "agent_vec": agent_vec,
            "goal_obj": np.array([goal_pose[0], goal_pose[1], 50.0 * np.cos(goal_pose[2]), 50.0 * np.sin(goal_pose[2])], dtype=np.float64),
            "n_contacts": n_contacts,
        }
    elif env_name == "ogbcube":
        if (not info or "privileged/block_0_pos" not in info) and hasattr(unwrapped, "compute_ob_info"):
            try:
                info = {**unwrapped.compute_ob_info(), **(info or {})}
            except Exception:
                pass
        data_obj = getattr(unwrapped, "_data", getattr(unwrapped, "data", None))
        qpos = data_obj.qpos.copy()
        qvel = data_obj.qvel.copy()
        blk_pos = np.asarray(info.get("privileged/block_0_pos", qpos[-7:-4]), dtype=np.float64)
        eff_pos = np.asarray(info.get("proprio/effector_pos", np.zeros(3)), dtype=np.float64)
        grip = float(np.asarray(info.get("proprio/gripper_opening", [0.0])).ravel()[0])
        contact = float(np.asarray(info.get("proprio/gripper_contact", [0.0])).ravel()[0])
        goal_pos = blk_pos.copy()
        if hasattr(unwrapped, "_cube_target_mocap_ids") and len(unwrapped._cube_target_mocap_ids) > 0:
            try:
                goal_pos = np.asarray(data_obj.mocap_pos[unwrapped._cube_target_mocap_ids[0]], dtype=np.float64).copy()
            except Exception:
                pass
        return {
            "reset_blob": {"qpos": qpos, "qvel": qvel},
            "obj_vec": blk_pos.copy(),
            "agent_vec": np.concatenate([eff_pos, [grip]]),
            "goal_obj": goal_pos.copy() if goal_pos.shape == (3,) else blk_pos.copy(),
            "n_contacts": int(contact > 0.1),
        }
    elif env_name == "reacher":
        phys = unwrapped.env.physics if hasattr(unwrapped, "env") and hasattr(unwrapped.env, "physics") else getattr(unwrapped, "physics", None)
        qpos = np.asarray(info.get("qpos", phys.data.qpos.copy()), dtype=np.float64)
        qvel = np.asarray(info.get("qvel", phys.data.qvel.copy()), dtype=np.float64)
        if "finger_pos" in info:
            finger = np.asarray(info["finger_pos"], dtype=np.float64)
        else:
            finger = np.asarray(phys.named.data.geom_xpos["finger", :2], dtype=np.float64).copy()
        if "target_pos" in info:
            target = np.asarray(info["target_pos"], dtype=np.float64)
        else:
            target = np.asarray(phys.named.data.geom_xpos["target", :2], dtype=np.float64).copy()
        return {
            "reset_blob": {"qpos": qpos.copy(), "qvel": qvel.copy()},
            "obj_vec": finger.copy(),
            "agent_vec": qpos.copy(),
            "goal_obj": target.copy(),
            "n_contacts": 0,
        }
    raise ValueError(f"Unsupported env_name: {env_name}")


def clear_env_auto_reset(env) -> None:
    """Clear internal auto-reset flags and step counters on MuJoCo / dm_control wrappers
    so deterministic state restores and single-block counterfactual branches never trigger
    a spurious inner env.reset() teleport."""
    unwrapped = getattr(env, "unwrapped", env)
    if hasattr(unwrapped, "_reset_next_step"):
        unwrapped._reset_next_step = False
    if hasattr(unwrapped, "_success"):
        unwrapped._success = False
    cur = getattr(unwrapped, "env", None)
    depth = 0
    while cur is not None and depth < 6:
        if hasattr(cur, "_reset_next_step"):
            cur._reset_next_step = False
        if hasattr(cur, "_step_count"):
            cur._step_count = 0
        nxt = getattr(cur, "_env", getattr(cur, "env", None))
        if nxt is cur:
            break
        cur = nxt
        depth += 1


def restore_env_state(env_name: str, env, reset_blob: Dict[str, Any], goal_blob: Optional[Dict[str, Any]] = None):
    """Deterministically reset simulator physics to exact saved state & goal."""
    unwrapped = env.unwrapped
    clear_env_auto_reset(env)
    if env_name == "pusht":
        st = np.asarray(reset_blob["state"], dtype=np.float64)
        if hasattr(unwrapped, "_set_state"):
            unwrapped._set_state(st)
        else:
            env.reset(options={"state": st})
        if goal_blob is not None and "goal_state" in goal_blob and hasattr(unwrapped, "_set_goal_state"):
            unwrapped._set_goal_state(np.asarray(goal_blob["goal_state"], dtype=np.float64))
    elif env_name == "ogbcube":
        import mujoco
        unwrapped.set_state(
            np.asarray(reset_blob["qpos"], dtype=np.float64),
            np.asarray(reset_blob["qvel"], dtype=np.float64),
        )
        if goal_blob is not None and "target_pos" in goal_blob:
            unwrapped.set_target_pos(
                cube_id=0,
                target_pos=np.asarray(goal_blob["target_pos"], dtype=np.float64),
                target_quat=np.asarray(goal_blob["target_quat"], dtype=np.float64),
            )
        mujoco.mj_forward(unwrapped._model, unwrapped._data)
    elif env_name == "reacher":
        unwrapped.set_state(
            np.asarray(reset_blob["qpos"], dtype=np.float64),
            np.asarray(reset_blob["qvel"], dtype=np.float64),
        )
        if goal_blob is not None and "target_qpos" in goal_blob:
            unwrapped.set_target_qpos(np.asarray(goal_blob["target_qpos"], dtype=np.float64))
    else:
        raise ValueError(f"Unsupported env_name: {env_name}")


def compute_normalized_task_cost(
    env_name: str,
    phys: Dict[str, Any],
    goal_phys: Dict[str, Any],
    info: Dict[str, Any],
    terminated: bool = False,
) -> Tuple[float, bool]:
    """Compute fixed lower-is-better normalized true task cost J in [0, 1] and EXACT official boolean success.

    Official stable_worldmodel.World.evaluate_from_dataset defines episode success via `terminated`:
      - Push-T: ||goal_state[:4] - cur_state[:4]|| < 20 and wrapped_angle_diff < pi/9
      - OGBench-Cube: cube within 0.04m of target (info['success'] / terminated)
      - Reacher (qpos_match): max|qpos - target_qpos| < 0.05 (NOTE: DMControl info['success'] is float('nan')!)
    """
    if env_name == "pusht":
        b = phys["obj_vec"]
        g = goal_phys["obj_vec"] if "obj_vec" in goal_phys else phys["goal_obj"]
        a = phys["agent_vec"]
        ga = goal_phys["agent_vec"] if "agent_vec" in goal_phys else a
        # Exact PushT.eval_state check as fallback when terminated not passed (e.g. init_cost)
        pos4_err = float(np.linalg.norm(np.concatenate([a[:2] - ga[:2], b[:2] - g[:2]])))
        b_ang = float(np.arctan2(b[3], b[2]))
        g_ang = float(np.arctan2(g[3], g[2]))
        ang_diff = abs((b_ang - g_ang + np.pi) % (2.0 * np.pi) - np.pi)
        succ = bool(terminated) or (pos4_err < 20.0 and ang_diff < (np.pi / 9.0))
        blk_err = float(np.linalg.norm(b[:2] - g[:2])) / 256.0
        ag_err = float(np.linalg.norm(a[:2] - ga[:2])) / 256.0
        ang_err = ang_diff / np.pi
        cost = 0.50 * np.clip(blk_err, 0.0, 1.0) + 0.25 * np.clip(ag_err, 0.0, 1.0) + 0.25 * np.clip(ang_err, 0.0, 1.0)
        if succ:
            cost = min(cost, 0.03)
        return float(np.clip(cost, 0.0, 1.0)), succ
    elif env_name == "ogbcube":
        raw_s = info.get("success", False)
        info_succ = bool(raw_s) if isinstance(raw_s, (bool, np.bool_)) else False
        b = phys["obj_vec"]
        g = goal_phys["obj_vec"]
        dist = float(np.linalg.norm(b - g))
        succ = bool(terminated) or info_succ or (dist < 0.04)
        cost = float(np.clip(dist / 0.35, 0.0, 1.0))
        if succ:
            cost = min(cost, 0.03)
        return cost, succ
    elif env_name == "reacher":
        f_pos = phys["obj_vec"]
        g_pos = goal_phys["obj_vec"]
        dist = float(np.linalg.norm(f_pos - g_pos))
        q = phys["agent_vec"]
        gq = goal_phys["agent_vec"]
        q_abs = np.abs(q - gq)
        succ = bool(terminated) or bool(np.all(q_abs < 0.05))
        q_diff = np.arctan2(np.sin(q - gq), np.cos(q - gq))
        q_err = float(np.linalg.norm(q_diff)) / np.pi
        cost = 0.45 * float(np.clip(dist / 0.25, 0.0, 1.0)) + 0.55 * float(np.clip(q_err, 0.0, 1.0))
        if succ:
            cost = min(cost, 0.03)
        return float(np.clip(cost, 0.0, 1.0)), succ
    raise ValueError(f"Unsupported env_name: {env_name}")


def render_rgb(env_name: str, env) -> np.ndarray:
    frame = env.render()
    if frame is None:
        raise RuntimeError(f"Renderer returned None for {env_name}")
    return np.ascontiguousarray(frame, dtype=np.uint8)


def load_h5_eval_tasks(
    env_name: str,
    h5_path: Path,
    num_eval: int = 100,
    goal_offset: int = 25,
    task_seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Exact replica of SMWM/LeWM `sample_start_indices` returning list of task dicts."""
    if task_seed is None:
        task_seed = ENV_SPECS[env_name]["task_seed"]
    with h5py.File(h5_path, "r") as f:
        col_name = "episode_idx" if "episode_idx" in f else "ep_idx"
        ep_ids_all = f[col_name][:]
        step_idx = f["step_idx"][:]
        ep_len_arr = f["ep_len"][:]
        ep_offset_arr = f["ep_offset"][:]
        max_start_per_row = ep_len_arr[ep_ids_all] - goal_offset - 1
        valid = np.nonzero(step_idx <= max_start_per_row)[0]
        rng = np.random.default_rng(task_seed)
        picks = rng.choice(len(valid) - 1, size=min(num_eval, len(valid) - 1), replace=False)
        picks = np.sort(valid[picks])

        tasks: List[Dict[str, Any]] = []
        for idx in picks:
            ep_id = int(ep_ids_all[idx])
            st_step = int(step_idx[idx])
            g_idx = int(idx + goal_offset)
            item: Dict[str, Any] = {
                "row_idx": int(idx),
                "goal_row_idx": g_idx,
                "episode_idx": ep_id,
                "start_step": st_step,
                "goal_offset": goal_offset,
            }
            if env_name == "pusht":
                item["reset_blob"] = {"state": f["state"][idx].astype(np.float64)}
                item["goal_blob"] = {"goal_state": f["state"][g_idx].astype(np.float64)}
                item["expert_actions"] = f["action"][idx : idx + goal_offset].astype(np.float32)
            elif env_name == "ogbcube":
                item["reset_blob"] = {
                    "qpos": f["qpos"][idx].astype(np.float64),
                    "qvel": f["qvel"][idx].astype(np.float64),
                }
                item["goal_blob"] = {
                    "target_pos": f["privileged/block_0_pos"][g_idx].astype(np.float64)
                    if "privileged/block_0_pos" in f
                    else f["block_0_pos"][g_idx].astype(np.float64),
                    "target_quat": f["privileged/block_0_quat"][g_idx].astype(np.float64)
                    if "privileged/block_0_quat" in f
                    else f["block_0_quat"][g_idx].astype(np.float64),
                }
                item["goal_reset_blob"] = {
                    "qpos": f["qpos"][g_idx].astype(np.float64),
                    "qvel": f["qvel"][g_idx].astype(np.float64),
                }
                item["expert_actions"] = f["action"][idx : idx + goal_offset].astype(np.float32)
            elif env_name == "reacher":
                item["reset_blob"] = {
                    "qpos": f["qpos"][idx].astype(np.float64),
                    "qvel": f["qvel"][idx].astype(np.float64),
                }
                item["goal_blob"] = {"target_qpos": f["qpos"][g_idx].astype(np.float64)}
                item["goal_reset_blob"] = {
                    "qpos": f["qpos"][g_idx].astype(np.float64),
                    "qvel": f["qvel"][g_idx].astype(np.float64),
                }
                item["expert_actions"] = f["action"][idx : idx + goal_offset].astype(np.float32)
            tasks.append(item)
    return tasks
