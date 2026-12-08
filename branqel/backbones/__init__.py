"""Unified loader for frozen latent world model checkpoints (LeWM/SIGReg, SMWM, PLDM, Forward-only, DINO-WM)."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import hydra
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf

from .dino_wm import build_dino_wm
from .jepa import ARPredictor, Embedder, InverseModel, JEPA, MLP
from .pldm import PlanningPLDM


def build_jepa(cfg: DictConfig) -> JEPA:
    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=cfg.patch_size,
        image_size=cfg.img_size,
        pretrained=False,
        use_mask_token=False,
    )
    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim
    return JEPA(
        encoder=encoder,
        predictor=ARPredictor(
            num_frames=int(cfg.wm.get("history_size", 1)),
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            **cfg.predictor,
        ),
        action_encoder=Embedder(input_dim=effective_act_dim, emb_dim=embed_dim),
        projector=MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d),
        pred_proj=MLP(input_dim=hidden_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d),
        inverse_model=InverseModel(
            embed_dim=embed_dim,
            action_dim=effective_act_dim,
            hidden_dim=cfg.inverse.get("hidden_dim", 256),
        ),
    )


def _remap_pldm_targets(node):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "_target_" and isinstance(v, str):
                v = v.replace("baselines.pldm.vendor.pldm.module.", "branqel.backbones.pldm.")
                v = v.replace("baselines.pldm.vendor.pldm.pldm.PLDM", "branqel.backbones.pldm.PlanningPLDM")
            out[k] = _remap_pldm_targets(v)
        return out
    if isinstance(node, list):
        return [_remap_pldm_targets(x) for x in node]
    return node


def load_backbone_from_run(run_dir: Path | str, device: str = "cpu") -> Tuple[torch.nn.Module, DictConfig]:
    """Load a frozen base world model from `<run_dir>/{config.yaml, weights.pt}`."""
    run_dir = Path(run_dir)
    train_cfg = OmegaConf.load(run_dir / "config.yaml")
    method = train_cfg.get("method", "pldm" if "model" in train_cfg else ("dino_wm" if "backbone" in train_cfg else "smwm"))
    if method == "dino_wm":
        model = build_dino_wm(train_cfg, pretrained=False)
    elif method == "pldm":
        raw_m = _remap_pldm_targets(OmegaConf.to_container(train_cfg.model, resolve=False))
        m_cfg = OmegaConf.create(raw_m)
        model = PlanningPLDM(
            **{
                name: hydra.utils.instantiate(m_cfg[name])
                for name in ("encoder", "predictor", "action_encoder", "projector", "pred_proj")
            }
        )
    else:
        model = build_jepa(train_cfg)

    weights = run_dir / "weights.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model, train_cfg
