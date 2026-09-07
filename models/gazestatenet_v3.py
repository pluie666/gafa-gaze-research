"""Experimental pose-conditioned temporal residual model, not a UAGE reproduction."""
import torch
from torch.nn import functional as F
import pytorch_lightning as pl
from models.hbnet import HBNet
from models.pose_residual import PoseResidualHead


class GazeStateNetV3(pl.LightningModule):
    def __init__(self, use_pose=True, lr=0.0003, epochs=20):
        super().__init__()
        self.save_hyperparameters()
        self.hbnet = HBNet().requires_grad_(False).eval()
        self.head = PoseResidualHead(use_pose=use_pose)

    def load_hbnet(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state = checkpoint.get('state_dict', checkpoint)
        self.hbnet.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith('hbnet.')}, strict=True)

    def train(self, mode=True):
        super().train(mode)
        self.hbnet.eval()
        return self

    def forward(self, batch):
        with torch.no_grad():
            head, body = self.hbnet(batch['image'], batch['head_mask'], batch['body_dv'])
        return self.head(head['direction'], body['direction'], head['kappa'], body['kappa'],
                         batch['body_dv'], batch['pose'])

    def step(self, batch, stage):
        prediction, offset = self(batch)
        target = F.normalize(batch['gaze_dir'].float(), dim=-1)
        dot = (prediction * target).sum(-1).clamp(-1, 1)
        # Chord distance is proportional to small-angle error without acos's
        # singular derivative. Small regularization discourages large corrections.
        loss = torch.sqrt((prediction - target).square().sum(-1) + 1e-6).mean()
        loss = loss + 0.002 * offset.square().sum(-1).mean()
        mae = torch.rad2deg(torch.acos(dot)).mean()
        self.log(f'{stage}_loss', loss, on_step=False, on_epoch=True, batch_size=len(target))
        self.log(f'{stage}_mae', mae, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(target))
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self.step(batch, 'val')

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.head.parameters(), lr=self.hparams.lr, weight_decay=0.005)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.hparams.epochs)
        return {'optimizer': optimizer, 'lr_scheduler': scheduler}
