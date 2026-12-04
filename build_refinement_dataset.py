#!/usr/bin/env python3
"""Build post-alignment refinement training records from scene manifests.

The manifest is a JSON list of scenes. Each scene contains:

    {
      "name": "scene_001",
      "images": ["images/000.png", "images/001.png", "images/002.png"],
      "intrinsics": [[[fx,0,cx], [0,fy,cy], [0,0,1]], ...],
      "gt_pointmaps": ["gt/000.npy", "gt/001.npy", "gt/002.npy"],
      "gt_camera_to_world": [[[...4x4...]], ...],
      "valid_masks": ["valid/000.npy", "valid/001.npy", "valid/002.npy"]
    }

Intrinsic matrices must describe the images *after* ``load_images`` resize
and crop preprocessing. Each GT pointmap must have shape (H, W, 3), be in its
own camera coordinate frame, and match that preprocessed image resolution.
``valid_masks`` is optional; finite GT points are considered valid otherwise.

The builder runs DUSt3R inference and global alignment, then saves one .pt
record per scene in the exact format consumed by ``train_refinement.py``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import dust3r.utils.path_to_croco  # noqa: F401
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.refinement import align_ground_truth_pointmaps
from dust3r.utils.image import load_images


def _resolve(base_dir, value):
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def _load_array(base_dir, value, key=None):
    if isinstance(value, str):
        loaded = np.load(_resolve(base_dir, value))
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if key is None:
                if len(loaded.files) != 1:
                    raise ValueError(f"{value} contains multiple arrays; specify a key")
                key = loaded.files[0]
            result = loaded[key]
            loaded.close()
            return result
        return loaded
    return np.asarray(value)


def _load_view_arrays(scene, base_dir):
    points = [_load_array(base_dir, path, key="pointmap") for path in scene["gt_pointmaps"]]
    poses = np.asarray(scene["gt_camera_to_world"], dtype=np.float32)
    intrinsics = np.asarray(scene["intrinsics"], dtype=np.float32)
    if len(points) != len(scene["images"]):
        raise ValueError("gt_pointmaps must have one entry per image")
    if poses.shape != (len(points), 4, 4):
        raise ValueError("gt_camera_to_world must have shape (views, 4, 4)")
    if intrinsics.shape != (len(points), 3, 3):
        raise ValueError("intrinsics must have shape (views, 3, 3)")

    masks = scene.get("valid_masks")
    if masks is not None:
        if len(masks) != len(points):
            raise ValueError("valid_masks must have one entry per image")
        masks = [np.asarray(_load_array(base_dir, value), dtype=bool) for value in masks]
    return points, poses, intrinsics, masks


@torch.no_grad()
def build_scene_record(scene, scene_index, model, device, base_dir, image_size,
                       scene_graph, niter, schedule, lr, verbose=True):
    image_paths = [_resolve(base_dir, image) for image in scene["images"]]
    images = load_images(
        [str(path) for path in image_paths], size=image_size,
        verbose=verbose, patch_size=model.patch_size,
        square_ok=getattr(model, "square_ok", False),
    )
    if len(images) < 3:
        raise ValueError("refinement dataset scenes require at least 3 views for global optimization")

    gt_pointmaps, gt_poses, intrinsics, valid_masks = _load_view_arrays(scene, base_dir)
    expected_shapes = [tuple(view["img"].shape[-2:]) for view in images]
    for view_index, (pointmap, expected) in enumerate(zip(gt_pointmaps, expected_shapes)):
        if pointmap.shape != (*expected, 3):
            raise ValueError(
                f"scene {scene_index} view {view_index}: GT pointmap has shape "
                f"{pointmap.shape}, expected {(*expected, 3)} after image preprocessing"
            )
        if valid_masks is not None and valid_masks[view_index].shape != expected:
            raise ValueError(f"scene {scene_index} view {view_index}: valid mask shape mismatch")

    pairs = make_pairs(
        images,
        scene_graph=scene.get("scene_graph", scene_graph),
        prefilter=None,
        symmetrize=True,
    )
    if not pairs:
        raise ValueError(f"scene {scene_index} produced no image pairs")
    predictions = inference(pairs, model, device, batch_size=1, verbose=verbose)
    optimized_scene = global_aligner(
        predictions, device=device,
        mode=GlobalAlignerMode.PointCloudOptimizer,
        verbose=verbose,
    )
    optimized_scene.compute_global_alignment(
        init="mst", niter=niter, schedule=schedule, lr=lr
    )

    pointmaps = [points.detach() for points in optimized_scene.get_pts3d()]
    camera_to_world = optimized_scene.get_im_poses().detach()
    confidences = [confidence.detach() for confidence in optimized_scene.get_conf(mode="id")]
    intrinsics = torch.as_tensor(intrinsics, dtype=torch.float32, device=device)
    gt_pointmaps = [
        torch.as_tensor(points, dtype=torch.float32, device=device)
        for points in gt_pointmaps
    ]
    gt_valid_masks = (
        [torch.as_tensor(mask, dtype=torch.bool, device=device) for mask in valid_masks]
        if valid_masks is not None else None
    )
    target_pointmaps = align_ground_truth_pointmaps(
        pointmaps,
        gt_pointmaps,
        torch.as_tensor(gt_poses, dtype=torch.float32, device=device),
        camera_to_world,
        valid_masks=gt_valid_masks,
    )

    # Persist visualization RGB in [0, 1]; the refiner accepts CHW or HWC.
    return {
        "images": [torch.as_tensor(image, dtype=torch.float32) for image in optimized_scene.imgs],
        "pointmaps": [points.cpu() for points in pointmaps],
        "confidences": [confidence.cpu() for confidence in confidences],
        "intrinsics": intrinsics.cpu(),
        "camera_to_world": camera_to_world.cpu(),
        "ground_truth_pointmaps": [points.cpu() for points in gt_pointmaps],
        "ground_truth_camera_to_world": torch.as_tensor(gt_poses, dtype=torch.float32),
        "valid_masks": (
            [mask.cpu() for mask in gt_valid_masks]
            if gt_valid_masks is not None
            else [
                torch.isfinite(target).all(dim=-1).cpu()
                & torch.isfinite(source).all(dim=-1).cpu()
                for target, source in zip(target_pointmaps, pointmaps)
            ]
        ),
        "name": str(scene.get("name", f"scene_{scene_index:06d}")),
    }


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON file containing a list of scene entries")
    parser.add_argument("--model", required=True, help="DUSt3R model checkpoint or Hugging Face model name")
    parser.add_argument("--output_dir", required=True, help="directory for generated scene .pt files")
    parser.add_argument("--image_size", type=int, default=512, choices=(224, 512))
    parser.add_argument("--scene_graph", default="complete", help="scene graph passed to make_pairs (e.g. complete, swin-3)")
    parser.add_argument("--niter", type=int, default=300, help="global alignment optimization iterations")
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="linear")
    parser.add_argument("--lr", type=float, default=0.01, help="global alignment learning rate")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(args):
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        raise ValueError("manifest root must be a JSON list of scenes")
    device = torch.device(args.device)
    model = AsymmetricCroCo3DStereo.from_pretrained(args.model).to(device).eval()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    end = len(manifest) if args.limit is None else min(len(manifest), args.start_index + args.limit)
    for index in range(args.start_index, end):
        scene = manifest[index]
        for field in ("images", "intrinsics", "gt_pointmaps", "gt_camera_to_world"):
            if field not in scene:
                raise KeyError(f"manifest scene {index} is missing '{field}'")
        record = build_scene_record(
            scene, index, model, device, manifest_path.parent,
            args.image_size, args.scene_graph, args.niter,
            args.schedule, args.lr, verbose=not args.quiet,
        )
        output_path = output_dir / f"{record['name']}.pt"
        torch.save(record, output_path)
        print(f"[{index + 1}/{end}] saved {output_path}")


if __name__ == "__main__":
    main(get_args_parser().parse_args())
