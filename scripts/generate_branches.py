#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate four-layer episode-disjoint splits, M=8 counterfactual single-block branches, and K=8 CEM horizon shortlists."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from branqel.backbones import load_backbone_from_run
from branqel.data_pipeline import (
    build_episode_disjoint_splits,
    simulate_and_encode_horizon_shortlists,
    simulate_and_encode_single_branches,
)
from branqel.envs import ENV_SPECS, detect_device


def main() -> int:
    ap = argparse.ArgumentParser(description="Build episode-disjoint splits and counterfactual branch datasets.")
    ap.add_argument("--env", required=True, choices=["pusht", "ogbcube", "reacher"])
    ap.add_argument("--backbone", required=True, choices=["sigreg", "smwm", "dino_wm"])
    ap.add_argument("--raw-data-dir", default="./data/raw", help="Directory containing raw HDF5 trajectory datasets.")
    ap.add_argument("--base-ckpt-dir", default="./checkpoints/base_backbones", help="Directory containing frozen base world-model checkpoints.")
    ap.add_argument("--data-dir", default="./data", help="Output directory for splits.pt and encoded branch tensors.")
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--n-cal", type=int, default=140)
    ap.add_argument("--n-train-horizon", type=int, default=280)
    ap.add_argument("--n-train-single", type=int, default=480)
    ap.add_argument("--m-branches", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = detect_device(args.device)
    spec = ENV_SPECS[args.env]
    env_out = Path(args.data_dir) / args.env
    bb_out = env_out / args.backbone
    bb_out.mkdir(parents=True, exist_ok=True)

    splits_path = env_out / "splits.pt"
    if splits_path.is_file():
        splits = torch.load(splits_path, map_location="cpu", weights_only=False)
        print(f"[SPLITS] Loaded existing zero-leakage splits from {splits_path}: {splits['gate']}")
    else:
        raw_dir = Path(args.raw_data_dir)
        eval_h5 = raw_dir / spec["eval_h5"]
        train_h5 = raw_dir / spec["train_h5"]
        splits = build_episode_disjoint_splits(
            args.env,
            eval_h5=eval_h5,
            train_h5=train_h5,
            n_test=args.n_test,
            n_cal=args.n_cal,
            n_train_horizon=args.n_train_horizon,
            n_train_single=args.n_train_single,
            seed=args.seed,
        )
        torch.save(splits, splits_path)
        (env_out / "leakage_gate.json").write_text(json.dumps(splits["gate"], indent=2) + "\n", encoding="utf-8")
        print(f"[SPLITS] Saved four-layer zero-leakage splits to {splits_path}")

    act_mean, act_std = splits["act_mean"], splits["act_std"]
    run_dir = Path(args.base_ckpt_dir) / args.env / args.backbone / "seed0"
    base_model, _ = load_backbone_from_run(run_dir, device=str(device))

    is_dino = args.backbone == "dino_wm"
    cem_samples = 64 if is_dino else 300
    cem_steps = 10 if is_dino else 30
    n_cal_eff = min(len(splits["cal_tasks"]), 100 if is_dino else args.n_cal)
    n_htr_eff = min(len(splits["train_horizon_tasks"]), 180 if is_dino else args.n_train_horizon)
    n_str_eff = min(len(splits["train_single_anchors"]), 240 if is_dino else args.n_train_single)

    print(f"[BRANCHES] Simulating & encoding single-block branches ({n_str_eff} x {args.m_branches})...")
    single_tr = simulate_and_encode_single_branches(
        args.env, args.backbone, base_model, splits["train_single_anchors"][:n_str_eff],
        act_mean, act_std, device=device, m_branches=args.m_branches, seed=args.seed,
    )
    torch.save(single_tr, bb_out / "single_train.pt")

    single_cal = simulate_and_encode_single_branches(
        args.env, args.backbone, base_model, splits["cal_tasks"][:min(120, n_cal_eff)],
        act_mean, act_std, device=device, m_branches=args.m_branches, seed=9027,
    )
    torch.save(single_cal, bb_out / "single_cal.pt")

    print(f"[SHORTLISTS] Simulating & encoding CEM horizon shortlists (train={n_htr_eff}, cal={n_cal_eff})...")
    horizon_tr = simulate_and_encode_horizon_shortlists(
        args.env, args.backbone, base_model, splits["train_horizon_tasks"][:n_htr_eff],
        act_mean, act_std, device=device, cem_samples=cem_samples, cem_steps=cem_steps, seed=3001,
    )
    torch.save(horizon_tr, bb_out / "horizon_train.pt")

    horizon_cal = simulate_and_encode_horizon_shortlists(
        args.env, args.backbone, base_model, splits["cal_tasks"][:n_cal_eff],
        act_mean, act_std, device=device, cem_samples=cem_samples, cem_steps=cem_steps, seed=4001,
    )
    torch.save(horizon_cal, bb_out / "horizon_cal.pt")
    print(f"[DONE] Saved branch and shortlist caches to {bb_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
