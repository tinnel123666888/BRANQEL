#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-loop MPC evaluation and shortlist/G1 diagnostics for BRANQEL (Algorithm 2)."""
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
from branqel.models import (
    BranchResidualAdapter,
    ConformalShortlistCalibrator,
    ObjectSubspaceProjector,
    PairwiseUtilityHead,
    ReachabilityHead,
)
from branqel.planner import audit_change_protect_on_cal, evaluate_closed_loop


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate closed-loop visual MPC with BRANQEL and peer baselines.")
    ap.add_argument("--env", required=True, choices=["pusht", "ogbcube", "reacher"])
    ap.add_argument("--backbone", required=True, choices=["sigreg", "smwm", "pldm", "forward_only", "dino_wm"])
    ap.add_argument("--modes", nargs="+", default=["branqel"], help="Planning modes (e.g. branqel, base_cem, rate_matched_cem, rc_aux, dma, round_trip_check, cbr_only, cbr_noprot, pguc_only, branqel_nocal).")
    ap.add_argument("--data-dir", default="./data", help="Directory containing <env>/splits.pt and optional branch caches.")
    ap.add_argument("--ckpt-dir", default="./checkpoints/adapters", help="Directory containing trained BRANQEL adapter bundles.")
    ap.add_argument("--base-ckpt-dir", default="./checkpoints/base_backbones", help="Directory containing frozen base world-model weights.")
    ap.add_argument("--bundle-path", default="", help="Optional explicit path to branqel_bundle.pt (overrides --ckpt-dir/<env>_<backbone>_s<seed>/branqel_bundle.pt).")
    ap.add_argument("--out-dir", default="./results", help="Output directory for evaluation JSONs.")
    ap.add_argument("--eval-budget", type=int, default=50, help="Closed-loop primitive action budget B (50 or 25).")
    ap.add_argument("--num-eval", type=int, default=100, help="Number of held-out test episodes to evaluate (max 100).")
    ap.add_argument("--cem-samples", type=int, default=0, help="CEM population size N_c (0 = auto: 300 for JEPA, 64 for DINO-WM).")
    ap.add_argument("--cem-steps", type=int, default=0, help="CEM iterations I (0 = auto: 30 for JEPA, 10 for DINO-WM).")
    ap.add_argument("--audit-shortlist-n", type=int, default=100, help="Number of episodes to run offline shortlist oracle/swap audit.")
    ap.add_argument("--run-g1-audit", action="store_true", help="Also run held-out G1 Change/Protect selectivity audit if calibration cache is present.")
    ap.add_argument("--save-frames", action="store_true", help="Save rendered 224x224 RGB trajectory keyframes.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = detect_device(args.device)
    spec = ENV_SPECS[args.env]
    is_dino = args.backbone == "dino_wm"
    model_type = "dino_wm" if is_dino else "jepa"

    cem_samples = args.cem_samples if args.cem_samples > 0 else (64 if is_dino else 300)
    cem_steps = args.cem_steps if args.cem_steps > 0 else (10 if is_dino else 30)
    topk = max(12, cem_samples // 10)

    splits_path = Path(args.data_dir) / args.env / "splits.pt"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Episode-disjoint split file not found: {splits_path}. Run `python scripts/download_assets.py` first.")
    splits = torch.load(splits_path, map_location="cpu", weights_only=False)
    tasks = splits["test_tasks"][: args.num_eval]
    act_mean, act_std = splits["act_mean"], splits["act_std"]

    base_run = Path(args.base_ckpt_dir) / args.env / args.backbone / "seed0"
    print(f"[EVAL] env={args.env} backbone={args.backbone} modes={args.modes} B={args.eval_budget} CEM={cem_samples}x{cem_steps} (top-{topk}) device={device}")
    base_model, _ = load_backbone_from_run(base_run, device=str(device))

    bundle_p = Path(args.bundle_path) if args.bundle_path else (Path(args.ckpt_dir) / f"{args.env}_{args.backbone}_s{args.seed}" / "branqel_bundle.pt")
    adapter_cbr = adapter_noprot = pguc_cbr = pguc_base = dma_head = rc_head = None
    cal_branqel = cal_pguc = projector = None

    if bundle_p.is_file():
        b = torch.load(bundle_p, map_location="cpu", weights_only=False)
        ed, ad = int(b["embed_dim"]), int(b["action_dim"])
        projector = ObjectSubspaceProjector(ed, proj_dim=int(b["projector_state"]["basis"].shape[0]))
        projector.load_state_dict(b["projector_state"])
        adapter_cbr = BranchResidualAdapter(ed, ad).to(device).eval()
        adapter_cbr.load_state_dict(b["cbr_state"])
        adapter_noprot = BranchResidualAdapter(ed, ad).to(device).eval()
        adapter_noprot.load_state_dict(b["cbr_noprot_state"])
        pguc_cbr = PairwiseUtilityHead(ed, hidden_dim=128, dropout=0.15, n_ensemble=3).to(device).eval()
        pguc_cbr.load_state_dict(b["pguc_cbr_state"])
        pguc_base = PairwiseUtilityHead(ed, hidden_dim=128, dropout=0.15, n_ensemble=3).to(device).eval()
        pguc_base.load_state_dict(b["pguc_base_state"])
        dma_head = PairwiseUtilityHead(ed, hidden_dim=128, dropout=0.15, n_ensemble=1).to(device).eval()
        dma_head.load_state_dict(b["dma_state"])
        rc_head = ReachabilityHead(ed).to(device).eval()
        rc_head.load_state_dict(b["rc_aux_state"])
        cal_branqel = ConformalShortlistCalibrator.from_dict(b["conformal_branqel"])
        cal_pguc = ConformalShortlistCalibrator.from_dict(b["conformal_pguc_only"])
    elif any(m not in {"base_cem", "rate_matched_cem", "round_trip_check", "random"} for m in args.modes):
        raise FileNotFoundError(f"Adapter bundle required for {args.modes} but not found at {bundle_p}")

    tag_suffix = f"_s{args.seed}" if args.seed != 42 else ""
    out_dir = Path(args.out_dir) / f"{args.env}_{args.backbone}_b{args.eval_budget}{tag_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.run_g1_audit and projector is not None:
        scal_pt = Path(args.data_dir) / args.env / args.backbone / "single_cal.pt"
        hcal_pt = Path(args.data_dir) / args.env / args.backbone / "horizon_cal.pt"
        cal_pt = scal_pt if scal_pt.is_file() else hcal_pt
        if cal_pt.is_file():
            cal_data = torch.load(cal_pt, map_location="cpu", weights_only=False)
            g1_res = audit_change_protect_on_cal(
                base_model, model_type, projector, cal_data,
                spec["change_thresh"], spec["protect_thresh"], device,
                {"base": None, "cbr_noprot": adapter_noprot, "cbr_full": adapter_cbr},
            )
            (out_dir / "g1_change_protect_audit.json").write_text(json.dumps(g1_res, indent=2) + "\n", encoding="utf-8")
            print(f"[G1 AUDIT] {g1_res}")

    summaries = []
    for mode in args.modes:
        t0 = time.time()
        adap = adapter_noprot if mode == "cbr_noprot" else adapter_cbr
        pguc = pguc_base if mode == "pguc_only" else pguc_cbr
        conf = cal_pguc if mode == "pguc_only" else cal_branqel
        fdir = (out_dir / "frames" / mode) if args.save_frames else None
        res = evaluate_closed_loop(
            env_name=args.env,
            backbone_name=args.backbone,
            base_model=base_model,
            model_type=model_type,
            tasks=tasks,
            act_mean=act_mean,
            act_std=act_std,
            mode=mode,
            device=device,
            eval_budget=args.eval_budget,
            num_samples=cem_samples,
            n_steps=cem_steps,
            topk=topk,
            adapter=adap,
            pguc=pguc,
            dma=dma_head,
            rc_head=rc_head,
            conformal=conf,
            audit_shortlist_n=min(args.audit_shortlist_n, len(tasks)) if mode != "random" else 0,
            save_frames_dir=fdir,
            seed=args.seed,
        )
        res["summary"]["wall_sec"] = round(time.time() - t0, 1)
        res["summary"]["seed"] = args.seed
        (out_dir / f"eval_{mode}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        summaries.append(res["summary"])
        print(f"[SUMMARY] {res['summary']}")

    (out_dir / "summary_all.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
