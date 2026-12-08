#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline BRANQEL training and split-conformal calibration (Algorithm 1)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from branqel.backbones import load_backbone_from_run
from branqel.envs import ENV_SPECS, detect_device
from branqel.models import ObjectSubspaceProjector, infer_embed_dim, run_identity_canary
from branqel.planner import audit_change_protect_on_cal
from branqel.trainer import (
    build_pair_tensors_single,
    calibrate_on_heldout,
    compute_rollout_cache,
    sha256_file,
    train_branch_residual,
    train_pairwise_utility,
    train_rc_aux_head,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train BRANQEL modules (U_P, CBR r_theta, PGUC f_phi, Conformal q_alpha).")
    ap.add_argument("--env", required=True, choices=["pusht", "ogbcube", "reacher"])
    ap.add_argument("--backbone", required=True, choices=["sigreg", "smwm", "dino_wm"])
    ap.add_argument("--data-dir", default="./data", help="Directory containing <env>/<backbone>/{single_train,horizon_train,horizon_cal}.pt.")
    ap.add_argument("--base-ckpt-dir", default="./checkpoints/base_backbones", help="Directory containing frozen base world-model weights.")
    ap.add_argument("--ckpt-dir", default="./checkpoints/adapters", help="Output directory for trained BRANQEL adapter bundles.")
    ap.add_argument("--steps-cbr", type=int, default=0, help="CBR optimization steps (0 = auto: 900 for JEPA, 600 for DINO-WM).")
    ap.add_argument("--steps-pguc", type=int, default=0, help="PGUC optimization steps (0 = auto: 900 for JEPA, 700 for DINO-WM).")
    ap.add_argument("--subspace-rank", type=int, default=8, help="Rank r of Protect-deflated object-effect subspace U_P.")
    ap.add_argument("--subspace-deflation", type=float, default=0.01, help="Deflation regularization lambda_0.")
    ap.add_argument("--adapter-rank", type=int, default=48, help="Low-rank FiLM bottleneck d_r.")
    ap.add_argument("--lambda-cos", type=float, default=0.5, help="Cosine directional loss weight lambda_c.")
    ap.add_argument("--lambda-prot", type=float, default=0.5, help="Protect dead-zone loss weight lambda_p.")
    ap.add_argument("--lambda-fact", type=float, default=-1.0, help="Factual anchor weight lambda_f (-1 = auto: 1.0 JEPA, 2.0 DINO-WM).")
    ap.add_argument("--lambda-trust", type=float, default=-1.0, help="Trust-region weight lambda_t (-1 = auto: 0.05 JEPA, 0.80 DINO-WM).")
    ap.add_argument("--alpha", type=float, default=0.10, help="Nominal post-selection wrong-swap risk bound alpha.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    t0 = time.time()
    device = detect_device(args.device)
    spec = ENV_SPECS[args.env]
    is_dino = args.backbone == "dino_wm"
    model_type = "dino_wm" if is_dino else "jepa"
    action_dim = spec["frameskip"] * spec["action_dim"]

    steps_cbr = args.steps_cbr if args.steps_cbr > 0 else (600 if is_dino else 900)
    steps_pguc = args.steps_pguc if args.steps_pguc > 0 else (700 if is_dino else 900)
    lam_fact = args.lambda_fact if args.lambda_fact >= 0.0 else (2.0 if is_dino else 1.0)
    lam_trust = args.lambda_trust if args.lambda_trust >= 0.0 else (0.80 if is_dino else 0.05)
    batch_cbr = 16 if is_dino else 32
    chunk_sz = 16 if is_dino else 32

    base_run = Path(args.base_ckpt_dir) / args.env / args.backbone / "seed0"
    print(f"[TRAIN] env={args.env} backbone={args.backbone} seed={args.seed} device={device}")
    base_model, _ = load_backbone_from_run(base_run, device=str(device))
    embed_dim = infer_embed_dim(base_model, model_type)

    # 1. Exact Identity Canary check BEFORE training
    max_diff = run_identity_canary(base_model, model_type, action_dim, device)
    print(f"[CANARY PASS] max|z_hat(theta_0) - z_hat^(0)| = {max_diff:.1e}")

    # 2. Load pre-encoded branch splits
    bdir = Path(args.data_dir) / args.env / args.backbone
    single_tr = torch.load(bdir / "single_train.pt", map_location="cpu", weights_only=False)
    horizon_tr = torch.load(bdir / "horizon_train.pt", map_location="cpu", weights_only=False)
    horizon_cal = torch.load(bdir / "horizon_cal.pt", map_location="cpu", weights_only=False)
    single_cal = torch.load(bdir / "single_cal.pt", map_location="cpu", weights_only=False) if (bdir / "single_cal.pt").is_file() else horizon_cal

    # 3. Fit frozen ObjectSubspaceProjector U_P on training split ONLY
    pair_info = build_pair_tensors_single(single_tr, spec["change_thresh"], spec["protect_thresh"])
    projector = ObjectSubspaceProjector(embed_dim=embed_dim, proj_dim=min(args.subspace_rank, embed_dim))
    proj_stats = projector.fit_from_branches(
        pair_info["dz_pairs"], pair_info["do_pairs"], pair_info["da_pairs"], ridge=args.subspace_deflation
    )
    print(f"[SUBSPACE U_P] {proj_stats}")

    # 4. Train CBR adapter (and w/o Protect ablation)
    cbr_full, cbr_st = train_branch_residual(
        base_model, model_type, single_tr, horizon_tr, projector, pair_info,
        action_dim, embed_dim, device,
        steps=steps_cbr, batch_size=batch_cbr,
        lambda_cos=args.lambda_cos, lambda_prot=args.lambda_prot,
        lambda_fact=lam_fact, lambda_trust=lam_trust,
        use_protect=True, rank=args.adapter_rank, seed=args.seed,
    )
    cbr_noprot, cbr_np_st = train_branch_residual(
        base_model, model_type, single_tr, horizon_tr, projector, pair_info,
        action_dim, embed_dim, device,
        steps=steps_cbr, batch_size=batch_cbr,
        lambda_cos=args.lambda_cos, lambda_prot=args.lambda_prot,
        lambda_fact=lam_fact, lambda_trust=lam_trust,
        use_protect=False, rank=args.adapter_rank, seed=args.seed,
    )

    # 5. Cache horizon rollouts & train 3-head subspace-aware PGUC ensemble f_phi
    zroll_base_tr = compute_rollout_cache(base_model, None, model_type, horizon_tr, device, chunk_size=chunk_sz)
    zroll_base_cal = compute_rollout_cache(base_model, None, model_type, horizon_cal, device, chunk_size=chunk_sz)
    zroll_cbr_tr = compute_rollout_cache(base_model, cbr_full, model_type, horizon_tr, device, chunk_size=chunk_sz)
    zroll_cbr_cal = compute_rollout_cache(base_model, cbr_full, model_type, horizon_cal, device, chunk_size=chunk_sz)

    pguc_cbr, pguc_cbr_st = train_pairwise_utility(
        zroll_cbr_tr, horizon_tr, embed_dim, device, steps=steps_pguc, mode="pguc", seed=args.seed, projector=projector
    )
    pguc_base, pguc_base_st = train_pairwise_utility(
        zroll_base_tr, horizon_tr, embed_dim, device, steps=steps_pguc, mode="pguc", seed=args.seed, projector=None
    )
    dma_head, dma_st = train_pairwise_utility(
        zroll_base_tr, horizon_tr, embed_dim, device, steps=steps_pguc, mode="dma", seed=args.seed
    )
    rc_head = train_rc_aux_head(horizon_tr, embed_dim, device, steps=steps_pguc, seed=args.seed)

    # 6. Split-conformal shortlist calibration on held-out calibration split
    cal_br, cal_br_st = calibrate_on_heldout(pguc_cbr, zroll_cbr_cal, horizon_cal, device, alpha=args.alpha)
    cal_pg, cal_pg_st = calibrate_on_heldout(pguc_base, zroll_base_cal, horizon_cal, device, alpha=args.alpha)
    g1_audit = audit_change_protect_on_cal(
        base_model, model_type, projector, single_cal, spec["change_thresh"], spec["protect_thresh"], device,
        {"base": None, "cbr_noprot": cbr_noprot, "cbr_full": cbr_full},
    )

    run_name = f"{args.env}_{args.backbone}_s{args.seed}"
    out_root = Path(args.ckpt_dir) / run_name
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_root / "branqel_bundle.pt"

    bundle = {
        "env": args.env,
        "backbone": args.backbone,
        "model_type": model_type,
        "embed_dim": embed_dim,
        "action_dim": action_dim,
        "seed": args.seed,
        "projector_state": projector.cpu().state_dict(),
        "cbr_state": cbr_full.cpu().state_dict(),
        "cbr_noprot_state": cbr_noprot.cpu().state_dict(),
        "pguc_cbr_state": pguc_cbr.cpu().state_dict(),
        "pguc_base_state": pguc_base.cpu().state_dict(),
        "dma_state": dma_head.cpu().state_dict(),
        "rc_aux_state": rc_head.cpu().state_dict(),
        "conformal_branqel": cal_br.to_dict(),
        "conformal_pguc_only": cal_pg.to_dict(),
    }
    torch.save(bundle, ckpt_path)
    sha = sha256_file(ckpt_path)

    ready = {
        "status": "READY",
        "env": args.env,
        "backbone": args.backbone,
        "seed": args.seed,
        "bundle_path": f"checkpoints/adapters/{run_name}/branqel_bundle.pt",
        "bundle_sha256": sha,
        "identity_canary_max_diff": max_diff,
        "subspace_stats": proj_stats,
        "pair_stats": pair_info["stats"],
        "cbr_stats": cbr_st,
        "cbr_noprot_stats": cbr_np_st,
        "pguc_cbr_stats": pguc_cbr_st,
        "pguc_base_stats": pguc_base_st,
        "dma_stats": dma_st,
        "conformal_branqel": cal_br_st,
        "conformal_pguc_only": cal_pg_st,
        "g1_audit_cal": g1_audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_root / "READY.json").write_text(json.dumps(ready, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {ckpt_path} (sha256={sha[:12]}, q_alpha={cal_br_st['q']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
