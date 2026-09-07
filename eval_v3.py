"""Per-recording, frame-weighted evaluation. Keep protocol fixed across variants."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataloader.gafa import create_gafa_dataset
from dataloader.pose_gafa import PoseDataset
from models.gazestatenet_v3 import GazeStateNetV3

TEST_RECORDINGS = ['library/1029_2', 'lab/1013_2', 'kitchen/1022_2',
                   'living_room/006', 'courtyard/002', 'courtyard/003']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data_root', default='data/preprocessed')
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    args = parser.parse_args()
    model = GazeStateNetV3.load_from_checkpoint(args.checkpoint, map_location='cpu').cuda().eval()
    results = {}
    with torch.inference_mode():
        for scene in TEST_RECORDINGS:
            dataset = PoseDataset(create_gafa_dataset(7, [scene], root_dir=args.data_root, interval=7, augment=False))
            loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
            sums = dict(all_3d=0.0, front_3d=0.0, back_3d=0.0)
            counts = dict.fromkeys(sums, 0)
            for batch in tqdm(loader, desc=scene):
                batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                pred, _ = model(batch)
                target = F.normalize(batch['gaze_dir'], dim=-1)
                angles = torch.rad2deg(torch.acos((pred * target).sum(-1).clamp(-1, 1)))
                front = target[..., 2] <= 0
                for name, mask in [('all_3d', torch.ones_like(front)), ('front_3d', front), ('back_3d', ~front)]:
                    sums[name] += angles[mask].double().sum().item()
                    counts[name] += mask.sum().item()
            results[scene] = {'sum_degrees': sums, 'counts': counts,
                              'mae': {k: sums[k] / counts[k] if counts[k] else None for k in sums}}
    total = {k: sum(r['sum_degrees'][k] for r in results.values()) /
             sum(r['counts'][k] for r in results.values()) for k in ['all_3d', 'front_3d', 'back_3d']}
    report = {'checkpoint': args.checkpoint, 'tta': False, 'interval': 7,
              'front_definition': 'per-frame target z <= 0 (differs from legacy window-first mask)',
              'recordings': results, 'frame_weighted_mae': total}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(total, indent=2))


if __name__ == '__main__':
    main()
