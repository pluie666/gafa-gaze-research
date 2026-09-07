"""Reproducible V3 training with held-out training recordings, never test selection."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader
from dataloader.gafa import create_gafa_dataset
from dataloader.pose_gafa import PoseDataset
from models.gazestatenet_v3 import GazeStateNetV3

TRAIN_RECORDINGS = ['library/1026_3', 'library/1028_2', 'library/1028_5',
                    'lab/1013_1', 'lab/1014_1', 'kitchen/1022_4', 'kitchen/1015_4',
                    'living_room/004', 'living_room/005', 'courtyard/004', 'courtyard/005']
VALIDATION_RECORDINGS = ['library/1028_5', 'living_room/005']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data/preprocessed')
    parser.add_argument('--weights', default='models/weights/gazenet_GAFA.pth')
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--no_pose', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume')
    args = parser.parse_args()
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision('high')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'experiment.json'
    if manifest.exists() and not args.resume:
        raise FileExistsError('Use a new --output directory or --resume a checkpoint')
    train_scenes = [s for s in TRAIN_RECORDINGS if s not in VALIDATION_RECORDINGS]
    if args.smoke:
        train_scenes = ['living_room/004']
    val_scenes = VALIDATION_RECORDINGS[:1] if args.smoke else VALIDATION_RECORDINGS
    settings = dict(vars(args), train_recordings=train_scenes, validation_recordings=val_scenes,
                    hbnet_sha256=hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
                    torch_version=torch.__version__, lightning_version=pl.__version__)
    if not manifest.exists():
        manifest.write_text(json.dumps(settings, indent=2), encoding='utf8')
    loaders = []
    for scenes, augment in [(train_scenes, True), (val_scenes, False)]:
        source = create_gafa_dataset(7, scenes, root_dir=args.data_root, interval=1 if augment else 7, augment=False)
        dataset = PoseDataset(source, augment=augment)
        loaders.append(DataLoader(dataset, batch_size=args.batch_size, shuffle=augment,
                                  num_workers=args.num_workers, pin_memory=True,
                                  persistent_workers=args.num_workers > 0))
        print('Training' if augment else 'Validation', len(dataset), scenes, flush=True)
    model = GazeStateNetV3(use_pose=not args.no_pose, lr=args.lr, epochs=args.epochs)
    model.load_hbnet(args.weights)
    checkpoint = ModelCheckpoint(dirpath=root / 'checkpoints', monitor='val_mae', mode='min',
                                 save_top_k=1, save_last=True, filename='{epoch:02d}-{val_mae:.4f}')
    trainer = pl.Trainer(accelerator='gpu', devices=1, precision='16-mixed',
                         max_epochs=1 if args.smoke else args.epochs,
                         limit_train_batches=20 if args.smoke else 1.0,
                         limit_val_batches=5 if args.smoke else 1.0,
                         gradient_clip_val=1.0, callbacks=[checkpoint],
                         logger=CSVLogger(str(root), name='metrics'), log_every_n_steps=10)
    trainer.fit(model, *loaders, ckpt_path=args.resume)
    print('Best checkpoint:', checkpoint.best_model_path, flush=True)


if __name__ == '__main__':
    main()
