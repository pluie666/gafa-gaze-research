"""Sample-weighted evaluation for the refactored GazeStateNet V2 model."""

import argparse

import torch
from torch.utils.data import DataLoader

from dataloader.gafa import create_gafa_dataset
from models.gazestatenet_v2 import GazeStateNetV2


TEST_SCENES = [
    "library/1029_2",
    "lab/1013_2",
    "kitchen/1022_2",
    "living_room/006",
    "courtyard/002",
    "courtyard/003",
]


class AngularAccumulator:
    def __init__(self):
        self.sums = {name: 0.0 for name in ("all_3d", "front_3d", "back_3d", "all_2d")}
        self.counts = {name: 0 for name in self.sums}

    def _add(self, name, prediction, target):
        if target.numel() == 0:
            return
        cosine = (prediction * target).sum(dim=-1).clamp(-1.0, 1.0)
        angles = torch.rad2deg(torch.acos(cosine))
        self.sums[name] += angles.double().sum().item()
        self.counts[name] += angles.numel()

    def update(self, prediction, target):
        front = target[:, 0, 2] <= 0
        self._add("all_3d", prediction, target)
        self._add("front_3d", prediction[front], target[front])
        self._add("back_3d", prediction[~front], target[~front])
        prediction_2d = torch.nn.functional.normalize(prediction[..., :2], dim=-1, eps=1e-8)
        target_2d = torch.nn.functional.normalize(target[..., :2], dim=-1, eps=1e-8)
        self._add("all_2d", prediction_2d, target_2d)

    def means(self):
        return {
            name: self.sums[name] / self.counts[name] if self.counts[name] else float("nan")
            for name in self.sums
        }


def predict(model, image, head_mask, body_dv, use_tta):
    prediction = model(image, head_mask, body_dv)[0]["direction"]
    if not use_tta:
        return prediction
    flipped_velocity = body_dv.clone()
    flipped_velocity[..., 0] *= -1
    flipped = model(image.flip(-1), head_mask.flip(-1), flipped_velocity)[0]["direction"]
    flipped[..., 0] *= -1
    return torch.nn.functional.normalize(prediction + flipped, dim=-1, eps=1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", required=True, help="Original GAFA checkpoint containing HBNet")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tta", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = GazeStateNetV2(n_frames=7).load_pretrained_hbnet(args.weights)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    model.to(device).eval()
    dataset = create_gafa_dataset(7, TEST_SCENES, root_dir=args.data_root, interval=7)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )

    metrics = AngularAccumulator()
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            head_mask = batch["head_mask"].to(device)
            body_dv = batch["body_dv"].to(device)
            target = batch["gaze_dir"].to(device)
            metrics.update(predict(model, image, head_mask, body_dv, args.tta), target)

    for name, value in metrics.means().items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
