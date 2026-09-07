"""Confidence-aware BODY_25 pose and bounded tangent gaze corrections."""
import math
import torch
from torch import nn
from torch.nn import functional as F

BODY25_FLIP = [0, 1, 5, 6, 7, 2, 3, 4, 8, 12, 13, 14, 9, 10, 11,
               16, 15, 18, 17, 22, 23, 24, 19, 20, 21]


def normalize_pose(keypoints):
    """Remove image translation/scale; retain detector confidence, no GT 3D."""
    if keypoints.shape[-2:] != (25, 3):
        raise ValueError(f"Expected BODY_25 [..,25,3], got {keypoints.shape}")
    kp = keypoints.float()
    valid = torch.isfinite(kp).all(-1) & (kp[..., 2] > 0.05)
    kp = torch.nan_to_num(kp)
    confidence = kp[..., 2].clamp(0, 1) * valid
    xy = torch.where(valid[..., None], kp[..., :2], torch.zeros_like(kp[..., :2]))
    weight = confidence[..., None]
    center = (xy * weight).sum(-2, keepdim=True) / weight.sum(-2, keepdim=True).clamp_min(1e-6)
    centered = xy - center
    scale = ((centered.square().sum(-1, keepdim=True) * weight).sum(-2, keepdim=True)
             / weight.sum(-2, keepdim=True).clamp_min(1e-6)).sqrt().clamp_min(1e-4)
    normalized = (centered / scale).clamp(-5, 5) * valid[..., None]
    return torch.cat([normalized, confidence[..., None]], -1)


def flip_pose(pose):
    result = pose[..., BODY25_FLIP, :].clone()
    result[..., 0] *= -1
    return result


class PoseResidualHead(nn.Module):
    """Local motion + global temporal experts; pose confidence gates its input.

    Zero-initialized tangent correction starts from the predicted head direction.
    Maximum correction is bounded, but never uses gaze labels as input.
    """
    def __init__(self, use_pose=True, max_degrees=60.0):
        super().__init__()
        self.use_pose = use_pose
        self.max_radians = math.radians(max_degrees)
        self.pose = nn.Sequential(nn.Linear(75, 64), nn.GELU(), nn.Dropout(0.15)) if use_pose else None
        self.input = nn.Sequential(nn.Linear(10 + (64 if use_pose else 0), 128), nn.LayerNorm(128), nn.GELU())
        self.local = nn.Sequential(nn.Conv1d(128, 128, 3, padding=1), nn.GELU())
        self.global_temporal = nn.GRU(128, 64, num_layers=2, batch_first=True,
                                      bidirectional=True, dropout=0.15)
        self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())
        self.residual = nn.Linear(128, 3)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, head, body, head_kappa, body_kappa, velocity, pose):
        base = F.normalize(head.float(), dim=-1)
        features = [base, body.float(), torch.log1p(head_kappa.float().clamp_min(0)),
                    torch.log1p(body_kappa.float().clamp_min(0)), velocity.float().clamp(-5, 5)]
        if self.use_pose:
            confidence = pose[..., 2].mean(-1, keepdim=True)
            features.append(self.pose((pose * pose[..., 2:3]).flatten(-2)) * confidence)
        x = self.input(torch.cat(features, -1))
        local = self.local(x.transpose(1, 2)).transpose(1, 2)
        global_features, _ = self.global_temporal(x)
        gate = self.gate(torch.cat([local, global_features], -1))
        raw = self.residual(gate * local + (1 - gate) * global_features).float()
        tangent = raw - (raw * base).sum(-1, keepdim=True) * base
        # atan(tan(max_angle)*r/sqrt(1+r^2)) is bounded by max_angle.
        offset = math.tan(self.max_radians) * tangent / torch.sqrt(1 + tangent.square().sum(-1, keepdim=True))
        prediction = F.normalize(base + offset, dim=-1)
        return prediction, offset
