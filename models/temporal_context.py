"""Reusable temporal and 3D-context blocks for GazeStateNet v2.

The blocks in this file do not depend on image backbones.  This keeps the
learned gaze model testable and lets pose/object/depth extractors be replaced
without changing the gaze estimator.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_direction(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=1e-8)


def rotation_to_neg_z(direction: torch.Tensor) -> torch.Tensor:
    """Build a stable, roll-consistent frame with ``R @ direction = -z``.

    Unlike the Rodrigues implementation used by the legacy model, this also
    handles directions parallel or antiparallel to the target axis.
    """
    forward = normalize_direction(direction)
    up = torch.zeros_like(forward)
    up[:, 1] = 1.0
    alternate_up = torch.zeros_like(forward)
    alternate_up[:, 0] = 1.0
    use_alternate = (forward * up).sum(-1, keepdim=True).abs() > 0.99
    up = torch.where(use_alternate, alternate_up, up)
    right = normalize_direction(torch.cross(up, forward, dim=-1))
    corrected_up = normalize_direction(torch.cross(forward, right, dim=-1))
    return torch.stack([right, corrected_up, -forward], dim=1)


def vmf_nll(direction: torch.Tensor, kappa: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Numerically stable vMF negative log-likelihood on S2."""
    direction = normalize_direction(direction)
    target = normalize_direction(target)
    kappa = kappa.squeeze(-1).clamp(0.05, 150.0)
    cosine = (direction * target).sum(dim=-1).clamp(-1.0, 1.0)
    log_likelihood = (
        kappa * cosine
        + torch.log(kappa)
        - torch.log1p(-torch.exp(-2.0 * kappa))
        - kappa
    )
    return -log_likelihood.mean()


class TemporalGazeHead(nn.Module):
    """Batch-first temporal gaze predictor with per-frame outputs."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, layers: int = 2):
        super().__init__()
        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=layers,
            bidirectional=True,
            batch_first=True,
        )
        output_dim = hidden_dim * 2
        self.direction = nn.Sequential(
            nn.Linear(output_dim, 128), nn.GELU(), nn.Linear(128, 3)
        )
        self.kappa = nn.Sequential(
            nn.Linear(output_dim, 64), nn.GELU(), nn.Linear(64, 1), nn.Softplus()
        )

    def forward(self, x: torch.Tensor) -> dict:
        hidden, _ = self.encoder(x)
        return {
            "direction": normalize_direction(self.direction(hidden)),
            "kappa": self.kappa(hidden),
            "hidden": hidden,
        }


class DirectionDistanceEncoding(nn.Module):
    """Fourier encoding that separates 3D direction and radial distance."""

    def __init__(self, num_frequencies: int = 6):
        super().__init__()
        self.num_frequencies = num_frequencies
        frequencies = 2.0 ** torch.arange(num_frequencies) * math.pi
        self.register_buffer("frequencies", frequencies)

    @property
    def output_dim(self) -> int:
        # direction(3) and distance(1), each encoded with sin and cos
        return (3 + 1) * self.num_frequencies * 2

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        distance = points.norm(dim=-1, keepdim=True)
        direction = points / distance.clamp_min(1e-8)
        separated = torch.cat([direction, torch.log1p(distance)], dim=-1)
        angles = separated.unsqueeze(-1) * self.frequencies
        return torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2)


class Context3DEncoder(nn.Module):
    """Encode head-centred 3D pose and object points with a Transformer.

    Inputs are expected in the already aligned, head-centred coordinate frame.
    This explicit contract avoids silently mixing camera and body coordinates.
    """

    def __init__(self, model_dim: int = 128, heads: int = 4, layers: int = 2):
        super().__init__()
        self.position_encoding = DirectionDistanceEncoding()
        encoded_dim = self.position_encoding.output_dim
        self.pose_projection = nn.Linear(encoded_dim, model_dim)
        self.object_projection = nn.Linear(encoded_dim, model_dim)
        self.pose_type = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.object_type = nn.Parameter(torch.zeros(1, 1, model_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.residual = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, 64), nn.GELU(), nn.Linear(64, 3)
        )
        self.confidence = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, 1))

    def forward(
        self,
        pose_points: torch.Tensor,
        object_points: torch.Tensor,
        pose_mask: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        pose_tokens = self.pose_projection(self.position_encoding(pose_points)) + self.pose_type
        object_tokens = self.object_projection(self.position_encoding(object_points)) + self.object_type
        tokens = torch.cat([pose_tokens, object_tokens], dim=1)

        if pose_mask is None:
            pose_mask = torch.ones(pose_points.shape[:2], dtype=torch.bool, device=pose_points.device)
        if object_mask is None:
            object_mask = torch.ones(object_points.shape[:2], dtype=torch.bool, device=object_points.device)
        valid = torch.cat([pose_mask, object_mask], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        weights = valid.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return {
            "residual": self.residual(pooled),
            "confidence_logit": self.confidence(pooled),
            "embedding": pooled,
        }


class ConfidenceResidualFusion(nn.Module):
    """Fuse a temporal direction with a context residual using reliability cues."""

    def __init__(self, temporal_dim: int = 256):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(temporal_dim + 4, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        temporal_direction: torch.Tensor,
        temporal_hidden: torch.Tensor,
        context_residual: torch.Tensor,
        head_kappa: torch.Tensor,
        body_kappa: torch.Tensor,
        motion_stability: torch.Tensor,
        context_logit: torch.Tensor,
    ) -> dict:
        reliability = torch.cat(
            [head_kappa, body_kappa, motion_stability, context_logit], dim=-1
        )
        alpha = self.gate(torch.cat([temporal_hidden, reliability], dim=-1))
        direction = normalize_direction(temporal_direction + alpha * context_residual)
        return {"direction": direction, "context_weight": alpha}
