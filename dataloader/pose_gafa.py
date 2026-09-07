"""Explicit augmentation contract for V3; legacy V2 loader is untouched."""
import torch
from torch.utils.data import Dataset
from models.pose_residual import normalize_pose, flip_pose


class PoseDataset(Dataset):
    def __init__(self, source, augment=False):
        self.source, self.augment = source, augment

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        item = self.source[index]
        # Return only observables and the training target. In particular, no
        # annotated head/body 3D positions or ground-truth orientations enter V3.
        result = {k: item[k].float().clone() for k in ['image', 'head_mask', 'body_dv', 'gaze_dir']}
        result['pose'] = normalize_pose(item['keypoints'])
        if self.augment and torch.rand(()) < 0.5:
            result['image'] = result['image'].flip(-1)
            result['head_mask'] = result['head_mask'].flip(-1)
            result['body_dv'][..., 0] *= -1
            result['gaze_dir'][..., 0] *= -1
            result['pose'] = flip_pose(result['pose'])
        return result
