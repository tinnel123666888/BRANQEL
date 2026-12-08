"""BRANQEL: Counterfactual Branch Residuals and Certified Shortlist Calibration for Latent World Models."""

__version__ = "1.0.0"

from .models import (
    BranchResidualAdapter,
    ConformalShortlistCalibrator,
    ObjectSubspaceProjector,
    PairwiseUtilityHead,
    ReachabilityHead,
    encode_frames_batch,
    infer_embed_dim,
    rollout_jepa_with_adapter,
    run_identity_canary,
)

__all__ = [
    "BranchResidualAdapter",
    "ConformalShortlistCalibrator",
    "ObjectSubspaceProjector",
    "PairwiseUtilityHead",
    "ReachabilityHead",
    "encode_frames_batch",
    "infer_embed_dim",
    "rollout_jepa_with_adapter",
    "run_identity_canary",
]
