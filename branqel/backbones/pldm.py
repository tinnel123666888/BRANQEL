"""PLDM backbone loader compatible with released PLDM checkpoints."""
from __future__ import annotations

import torch
from einops import rearrange
from torch import nn

from .jepa import Attention, ConditionalBlock, Embedder, FeedForward, MLP


class Predictor(nn.Module):
    def __init__(self, *, num_frames: int, depth: int, heads: int, mlp_dim: int, input_dim: int, hidden_dim: int, output_dim: int | None = None, dim_head: int = 64, dropout: float = 0.0, emb_dropout: float = 0.0):
        super().__init__()
        self.num_frames = int(num_frames)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        from .jepa import Transformer
        self.transformer = Transformer(input_dim, hidden_dim, output_dim or input_dim, depth, heads, dim_head, mlp_dim, dropout)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t_len = x.size(1)
        return self.transformer(self.dropout(x + self.pos_embedding[:, :t_len]), c)


class PlanningPLDM(nn.Module):
    def __init__(self, encoder: nn.Module, predictor: nn.Module, action_encoder: nn.Module, projector: nn.Module | None = None, pred_proj: nn.Module | None = None):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

    def encode(self, info: dict) -> dict:
        pixels = info["pixels"].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        emb = self.projector(output.last_hidden_state[:, 0])
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        return rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
