"""Compare official GAFA, its HBNet head, and V3 on exactly the same batches.

The official model's unusual LSTM axes are preserved for checkpoint reproduction.
Do not change batch size, shuffle, sequence order, or chunk batches per recording.
"""
import argparse
from bisect import bisect_right
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from vendor.gafa_official.models.gazenet import GazeNet
from vendor.gafa_official.dataloader.gafa import create_gafa_dataset
from models.gazestatenet_v3 import GazeStateNetV3
from models.pose_residual import normalize_pose
from evaluation.metrics import DualMetrics

SCENES = ['library/1029_2', 'lab/1013_2', 'kitchen/1022_2',
          'living_room/006', 'courtyard/002', 'courtyard/003']


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class OfficialInputs(Dataset):
    """Official preprocessing and ordering, with scene ids and optional observed pose."""
    def __init__(self, root, use_pose):
        self.source = create_gafa_dataset(7, SCENES, root_dir=root, interval=7)
        self.use_pose = use_pose
        self.scene_ids = [SCENES.index('/'.join(Path(d.video_path).parts[-3:-1])) for d in self.source.datasets]

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        camera = bisect_right(self.source.cumulative_sizes, index)
        local = index - (self.source.cumulative_sizes[camera-1] if camera else 0)
        item = self.source[index]
        batch = {k: item[k] for k in ['image', 'head_mask', 'body_dv', 'gaze_dir']}
        batch['scene_id'] = self.scene_ids[camera]
        if self.use_pose:
            sequence = self.source.datasets[camera]
            start = sequence.valid_index[local]
            batch['pose'] = normalize_pose(torch.as_tensor(sequence.keypoints[start:start+7]))
        else:
            batch['pose'] = torch.zeros(7, 25, 3)
        return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default='models/weights/gazenet_GAFA.pth')
    parser.add_argument('--v3_checkpoint', required=True)
    parser.add_argument('--data_root', default='data/preprocessed')
    parser.add_argument('--output', default='output/unified_eval.json')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--precision', choices=['16-mixed', '32'], default='16-mixed')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--max_batches', type=int, default=0, help='Debug only; zero means complete evaluation')
    args = parser.parse_args()
    if args.max_batches < 0:
        parser.error('--max_batches must be nonnegative')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f'{output} exists; choose a new --output to preserve results')
    device = torch.device(args.device)
    if device.type == 'cpu' and args.precision != '32':
        parser.error('CPU evaluation requires --precision 32')
    torch.manual_seed(42)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
    official = GazeNet(n_frames=7)
    state = torch.load(args.weights, map_location='cpu', weights_only=False)
    official.load_state_dict(state.get('state_dict', state), strict=True)
    # Explicit loading avoids Lightning's version-dependent torch.load defaults.
    state3 = torch.load(args.v3_checkpoint, map_location='cpu', weights_only=False)
    v3 = GazeStateNetV3(**state3.get('hyper_parameters', {}))
    v3.load_state_dict(state3['state_dict'], strict=True)
    same_hbnet = all(torch.equal(t, v3.hbnet.state_dict()[k]) for k, t in official.hbnet.state_dict().items())
    official.to(device).eval()
    v3.to(device).eval()
    dataset = OfficialInputs(args.data_root, use_pose=v3.hparams.use_pose)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, drop_last=False,
                        num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    names = ['official_gafa', 'hbnet_head', 'v3']
    totals = {k: DualMetrics() for k in names}
    scenes = {s: {k: DualMetrics() for k in names} for s in SCENES}
    manifest = [{'path': str(Path(d.video_path).relative_to(Path(args.data_root))),
                 'windows': len(d), 'annotation_sha256': sha256(Path(d.video_path) / 'annotation.pickle')}
                for d in dataset.source.datasets]
    print(f'Windows={len(dataset)} batch_size=32 precision={args.precision} identical_HBNet={same_hbnet}', flush=True)
    batches, windows = 0, 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc='Unified evaluation'):
            scene_id = batch.pop('scene_id')
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            context = torch.autocast('cuda', dtype=torch.float16) if args.precision == '16-mixed' else nullcontext()
            with context:
                gaze, head, body = official(batch['image'], batch['head_mask'], batch['body_dv'])
                # Evaluate the actual V3 forward path even when weights match:
                # equal weights alone do not establish identical implementations.
                prediction3, _ = v3(batch)
                predictions = {'official_gafa': gaze['direction'], 'hbnet_head': head['direction'], 'v3': prediction3}
                for name, pred in predictions.items():
                    totals[name].update(pred, batch['gaze_dir'])
                    for i in scene_id.unique().tolist():
                        mask = (scene_id == i).to(device)
                        scenes[SCENES[i]][name].update(pred[mask], batch['gaze_dir'][mask])
            batches += 1
            windows += len(scene_id)
            if args.max_batches and batches >= args.max_batches:
                break
    report = {
        'complete': windows == len(dataset), 'evaluated_windows': windows, 'total_windows': len(dataset),
        'batches': batches, 'batch_size': 32, 'n_frames': 7, 'interval': 7, 'shuffle': False, 'tta': False,
        'precision': args.precision, 'device': str(device), 'torch_version': torch.__version__,
        'official_weights_sha256': sha256(args.weights), 'v3_checkpoint_sha256': sha256(args.v3_checkpoint),
        'identical_hbnet_state': same_hbnet, 'v3_use_pose': v3.hparams.use_pose,
        'upstream': json.loads((Path(__file__).parent / 'vendor/gafa_official/SOURCE.json').read_text()),
        'camera_manifest': manifest, 'metrics': {k: v.report() for k, v in totals.items()},
        'per_recording_frame_weighted': {
            s: {k: v.report()['frame_weighted_per_frame_front'] for k, v in metrics.items()}
            for s, metrics in scenes.items()},
        'notes': ['Original LSTM batch semantics preserved.',
                  'No target renormalization in either aggregation; differs from previous V3 evaluation.',
                  'Both courtyard directories retained as in official released protocol.',
                  'Modern runtime; matching source does not guarantee bitwise agreement with published result.'],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print('COMPLETE' if report['complete'] else 'DEBUG ONLY: INCOMPLETE EVALUATION', flush=True)
    for name, metric in totals.items():
        print(name, json.dumps(metric.report(), indent=2), flush=True)
    print('Saved:', output, flush=True)


if __name__ == '__main__':
    main()
