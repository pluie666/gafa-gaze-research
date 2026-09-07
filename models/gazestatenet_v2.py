"""GazeStateNet v2: temporal GAFA backbone with optional 3D context residuals."""

from typing import Optional

import torch
import torch.nn as nn
import pytorch_lightning as pl

from models.hbnet import HBNet
from models.rhfd_features import MultiScaleRHFDExtractor
from models.temporal_context import (
    ConfidenceResidualFusion,
    Context3DEncoder,
    TemporalGazeHead,
    rotation_to_neg_z,
    vmf_nll,
)


class GazeStateNetV2(pl.LightningModule):
    """A clean experimental model with explicit temporal/context boundaries.

    ``pose_points`` and ``object_points`` are optional head-centred 3D context
    tensors shaped ``[B, T, N, 3]``.  When absent, the output is the temporal
    baseline and no placeholder context is learned.
    """

    def __init__(self, n_frames: int = 7, statistics_dim: int = 8):
        super().__init__()
        self.n_frames = n_frames
        self.hbnet = HBNet()
        self.statistics = MultiScaleRHFDExtractor(
            window_sizes=(3, 5, 7), hidden_dim=32, output_dim=statistics_dim
        )
        self.temporal_head = TemporalGazeHead(6 + statistics_dim)
        self.context_encoder = Context3DEncoder()
        self.fusion = ConfidenceResidualFusion(temporal_dim=256)

    def freeze_hbnet(self):
        self.hbnet.eval()
        for parameter in self.hbnet.parameters():
            parameter.requires_grad = False
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if not any(p.requires_grad for p in self.hbnet.parameters()):
            self.hbnet.eval()
        return self

    def load_pretrained_hbnet(self, checkpoint_path: str, map_location: str = "cpu"):
        # PyTorch 2.6 defaults to weights-only loading, while the original
        # project used 1.10 where that keyword did not exist.
        try:
            state = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        except TypeError:
            state = torch.load(checkpoint_path, map_location=map_location)
        state = state.get("state_dict", state)
        hbnet_state = {key[6:]: value for key, value in state.items() if key.startswith("hbnet.")}
        if not hbnet_state:
            raise ValueError("Checkpoint contains no 'hbnet.' parameters")
        self.hbnet.load_state_dict(hbnet_state, strict=True)
        return self.freeze_hbnet()

    def forward(
        self,
        img: torch.Tensor,
        head_mask: torch.Tensor,
        body_dv: torch.Tensor,
        pose_points: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        pose_mask: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
    ) -> tuple:
        head, body = self.hbnet(img, head_mask, body_dv)

        # Only the analytical statistics are detached.  Their projector and
        # gate remain trainable.
        with torch.no_grad():
            raw_statistics = self.statistics.extract_raw(
                head["direction"].detach(), body_dv.detach()
            )
        statistics = self.statistics.project(raw_statistics.detach())

        reference = head["direction"][:, self.n_frames // 2]
        rotation = rotation_to_neg_z(reference)
        head_direction = torch.einsum("bij,btj->bti", rotation, head["direction"])
        body_direction = torch.einsum("bij,btj->bti", rotation, body["direction"])
        temporal_input = torch.cat(
            [head_direction * head["kappa"], body_direction * body["kappa"], statistics], dim=-1
        )
        result = self.temporal_head(temporal_input)
        result["context_weight"] = torch.zeros_like(result["kappa"])

        if pose_points is not None and object_points is not None:
            batch, frames = pose_points.shape[:2]
            context = self.context_encoder(
                pose_points.flatten(0, 1),
                object_points.flatten(0, 1),
                None if pose_mask is None else pose_mask.flatten(0, 1),
                None if object_mask is None else object_mask.flatten(0, 1),
            )
            residual = context["residual"].reshape(batch, frames, 3)
            context_logit = context["confidence_logit"].reshape(batch, frames, 1)
            stability = 1.0 - raw_statistics[..., :1].clamp(0.0, 1.0)
            fused = self.fusion(
                result["direction"],
                result["hidden"],
                residual,
                head["kappa"],
                body["kappa"],
                stability,
                context_logit,
            )
            result.update(fused)

        result["direction"] = torch.einsum(
            "bij,btj->bti", rotation.transpose(1, 2), result["direction"]
        )
        result["raw_statistics"] = raw_statistics
        return result, head, body

    def configure_optimizers(self):
        parameters = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=5e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def _shared_step(self, batch: dict, stage: str):
        result, _, _ = self(
            batch["image"],
            batch["head_mask"],
            batch["body_dv"],
            batch.get("pose_points"),
            batch.get("object_points"),
            batch.get("pose_mask"),
            batch.get("object_mask"),
        )
        target = batch["gaze_dir"]
        cosine_loss = 1.0 - (result["direction"] * target).sum(dim=-1).clamp(-1.0, 1.0).mean()
        concentration_loss = vmf_nll(result["direction"].detach(), result["kappa"], target)
        loss = cosine_loss + 0.1 * concentration_loss
        angular_error = torch.rad2deg(
            torch.acos((result["direction"] * target).sum(dim=-1).clamp(-1.0, 1.0))
        ).mean()
        self.log(f"{stage}_loss", loss, prog_bar=stage != "train", sync_dist=True)
        self.log(f"{stage}_mae", angular_error, prog_bar=True, sync_dist=True)
        return loss

    def training_step(self, batch: dict, batch_idx: int):
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int):
        return self._shared_step(batch, "val")

    def test_step(self, batch: dict, batch_idx: int):
        return self._shared_step(batch, "test")
