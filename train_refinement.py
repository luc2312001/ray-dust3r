#!/usr/bin/env python3
"""Train the post-alignment multi-view pointmap refiner.

Each ``.pt`` file under the train/validation directories is one scene record
with the following fields (view-major tensors or lists are accepted):

* ``images``: RGB images, (V, 3, H, W) or (V, H, W, 3), values in [0, 1]
* ``pointmaps``: optimized scene-frame pointmaps, (V, H, W, 3)
* ``confidences``: confidence maps, (V, H, W)
* ``intrinsics``: pixel-space camera intrinsics, (V, 3, 3)
* ``camera_to_world``: optimized camera-to-world poses, (V, 4, 4)
* ``ground_truth_pointmaps``: camera-frame GT pointmaps, (V, H, W, 3)
* ``ground_truth_camera_to_world``: GT camera-to-world poses, (V, 4, 4)
* optional ``valid_masks``: GT validity masks, (V, H, W)

GT pointmaps are aligned to the optimized scene frame using the shared scale
alignment helper before the supervised loss is evaluated. Generate these
records after running a frozen DUSt3R model and global scene optimization.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dust3r.losses import SupervisedPointRefinementLoss
from dust3r.refinement import MultiViewPointRefinement, align_ground_truth_pointmaps


REQUIRED_FIELDS = (
    "images",
    "pointmaps",
    "confidences",
    "intrinsics",
    "camera_to_world",
    "ground_truth_pointmaps",
    "ground_truth_camera_to_world",
)


class SceneRecordDataset(Dataset):
    """Load one globally aligned multi-view scene from each torch file."""

    def __init__(self, directory):
        self.files = sorted(Path(directory).rglob("*.pt"))
        if not self.files:
            raise ValueError(f"no .pt scene records found under {directory}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        record = torch.load(self.files[index], map_location="cpu", weights_only=False)
        if not isinstance(record, dict):
            raise TypeError(f"{self.files[index]} must contain a dictionary")
        missing = [key for key in REQUIRED_FIELDS if key not in record]
        if missing:
            raise KeyError(f"{self.files[index]} is missing fields: {missing}")
        return record


def _collate_one_scene(batch):
    # Scene view counts/resolutions can vary; process one scene per step.
    return batch[0]


def _move_views(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32)
    if isinstance(value, (list, tuple)):
        return [torch.as_tensor(view, dtype=torch.float32, device=device) for view in value]
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _prepare_batch(record, device):
    images = _move_views(record["images"], device)
    pointmaps = _move_views(record["pointmaps"], device)
    confidences = _move_views(record["confidences"], device)
    intrinsics = _move_views(record["intrinsics"], device)
    camera_to_world = _move_views(record["camera_to_world"], device)
    ground_truth_pointmaps = _move_views(record["ground_truth_pointmaps"], device)
    ground_truth_camera_to_world = _move_views(
        record["ground_truth_camera_to_world"], device
    )
    valid_masks = record.get("valid_masks")
    if valid_masks is not None:
        valid_masks = [
            torch.as_tensor(mask, dtype=torch.bool, device=device)
            for mask in valid_masks
        ]

    targets = align_ground_truth_pointmaps(
        pointmaps,
        ground_truth_pointmaps,
        ground_truth_camera_to_world,
        camera_to_world,
        valid_masks=valid_masks,
    )
    finite_masks = [torch.isfinite(target).all(dim=-1) for target in targets]
    if valid_masks is not None:
        finite_masks = [mask & supplied for mask, supplied in zip(finite_masks, valid_masks)]
    return images, pointmaps, confidences, intrinsics, camera_to_world, targets, finite_masks


def _run_epoch(model, criterion, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    count = 0

    for record in loader:
        batch = _prepare_batch(record, device)
        images, pointmaps, confidences, intrinsics, poses, targets, masks = batch
        if training:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(images, pointmaps, confidences, intrinsics, poses)
            loss = criterion(prediction, targets, masks)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                prediction = model(images, pointmaps, confidences, intrinsics, poses)
                loss = criterion(prediction, targets, masks)

        total_loss += float(loss.detach())
        count += 1
    return total_loss / max(count, 1)


def get_args_parser():
    parser = argparse.ArgumentParser("DUSt3R post-alignment refinement training")
    parser.add_argument("--train_data", required=True, help="directory of train scene .pt records")
    parser.add_argument("--val_data", default=None, help="optional directory of validation scene .pt records")
    parser.add_argument("--output_dir", default="./output_refinement")
    parser.add_argument("--resume", default=None, help="refinement checkpoint to resume")
    parser.add_argument("--positional_encoding", default="G-Ray", choices=(
        "G-Ray", "RayRoPE", "G-Ray+RayRoPE"))
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--embed_dim", type=int, default=192)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    train_data = SceneRecordDataset(args.train_data)
    train_loader = DataLoader(
        train_data, batch_size=1, shuffle=True, num_workers=args.num_workers,
        collate_fn=_collate_one_scene,
    )
    val_loader = None
    if args.val_data:
        val_loader = DataLoader(
            SceneRecordDataset(args.val_data), batch_size=1, shuffle=False,
            num_workers=args.num_workers, collate_fn=_collate_one_scene,
        )

    model = MultiViewPointRefinement(
        positional_encoding=args.positional_encoding,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        depth=args.depth,
    ).to(device)
    criterion = SupervisedPointRefinementLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    for epoch in range(start_epoch, args.epochs):
        train_loss = _run_epoch(model, criterion, train_loader, device, optimizer)
        val_loss = (
            _run_epoch(model, criterion, val_loader, device)
            if val_loader is not None else None
        )
        stats = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        print(json.dumps(stats))

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(checkpoint, output_dir / "checkpoint-last.pth")
        score = val_loss if val_loss is not None else train_loss
        if score < best_val:
            best_val = score
            torch.save(checkpoint, output_dir / "checkpoint-best.pth")

    final_path = output_dir / "refiner-final.pth"
    torch.save({
        "model": model.state_dict(),
        "args": vars(args),
        "epoch": args.epochs - 1,
    }, final_path)
    print(f"Saved final refinement checkpoint: {final_path}")


if __name__ == "__main__":
    train(get_args_parser().parse_args())
