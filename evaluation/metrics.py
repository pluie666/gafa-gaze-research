"""Official batch-mean and frame-weighted metrics on identical predictions."""
import math
import torch


def angular_radians(prediction, target):
    # Deliberately no renormalization: matches official compute_mae.
    return torch.acos((prediction * target).sum(-1).clamp(-1, 1))


class DualMetrics:
    def __init__(self):
        self.batch_values = {k: [] for k in ['all_3d', 'front_3d', 'back_3d', 'all_2d', 'front_2d', 'back_2d']}
        self.sums = dict.fromkeys(['all_3d', 'front_3d', 'back_3d'], 0.0)
        self.counts = dict.fromkeys(self.sums, 0)
        self.empty_batches = dict.fromkeys(self.batch_values, 0)
        self.invalid_batches = dict.fromkeys(self.batch_values, 0)

    def update(self, prediction, target):
        if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 3:
            raise ValueError('Expected matching [B,T,3] predictions and targets')
        if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
            raise ValueError('Non-finite 3D prediction/target: refusing to silently omit samples')
        # Preserve official arithmetic order: mean radians, then convert to degrees.
        rad3 = angular_radians(prediction, target)
        pred2 = prediction[..., :2] / prediction[..., :2].norm(dim=-1, keepdim=True)
        target2 = target[..., :2] / target[..., :2].norm(dim=-1, keepdim=True)
        rad2 = angular_radians(pred2, target2)
        window_front = target[:, 0, 2] <= 0
        for suffix, rad in [('3d', rad3), ('2d', rad2)]:
            for prefix, values in [('all', rad), ('front', rad[window_front]), ('back', rad[~window_front])]:
                key = prefix + '_' + suffix
                if values.numel() == 0:
                    self.empty_batches[key] += 1
                    continue
                mean = torch.rad2deg(values.mean()).item()
                if math.isfinite(mean):
                    self.batch_values[key].append(mean)
                else:
                    # Official nanmean skips nonempty batches with undefined 2D projections.
                    self.invalid_batches[key] += 1
        front = target[..., 2] <= 0
        angles = torch.rad2deg(rad3)
        for key, values in [('all_3d', angles), ('front_3d', angles[front]), ('back_3d', angles[~front])]:
            self.sums[key] += values.double().sum().item()
            self.counts[key] += values.numel()

    def report(self):
        return {
            'official_batch_mean_window_front': {
                k: sum(v) / len(v) if v else None for k, v in self.batch_values.items()},
            'frame_weighted_per_frame_front': {
                k: self.sums[k] / n if n else None for k, n in self.counts.items()},
            'frame_counts': self.counts,
            'official_empty_group_batches': self.empty_batches,
            'official_invalid_nonempty_batches': self.invalid_batches,
        }
