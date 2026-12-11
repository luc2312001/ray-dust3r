"""Preprocess DL3DV-10K NeRF exports or undistorted COLMAP dense workspaces."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import numpy as np

if not __package__:
    import path_to_root  # noqa: F401
from datasets_preprocess.posed_pairs import Frame, prepare_dataset, relative_asset
from dust3r.utils.geometry import colmap_to_opencv_intrinsics


def nerf_frames(scene):
    with (scene / "transforms.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    # Index available resolutions once, rather than probing every directory for every frame.
    image_folders = sorted((p for p in scene.iterdir() if p.is_dir() and p.name.startswith("images_")
                     and p.name[7:].isdigit()), key=lambda p: int(p.name[7:]))
    native = scene / "images"
    if native.is_dir():
        image_folders.insert(0, native)
    available = [(folder, {p.name for p in folder.iterdir()}) for folder in image_folders]
    frames = []
    for frame in sorted(metadata["frames"], key=lambda item: item["file_path"]):
        path = relative_asset(frame["file_path"])
        if len(path.parts) == 2 and path.parts[0] == "images" and available:
            image = next((folder / path.name for folder, names in available if path.name in names), None)
            if image is None:
                raise FileNotFoundError(scene / path)
        else:
            image = scene / path
            if not image.is_file():
                raise FileNotFoundError(image)

        camera = metadata | frame
        if camera.get("camera_model", "OPENCV") not in ("OPENCV", "OPENCV_FISHEYE", "PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError(f"Unsupported DL3DV camera model: {camera['camera_model']}")
        fx, fy, cx, cy = (camera[k] for k in ("fl_x", "fl_y", "cx", "cy"))
        K = colmap_to_opencv_intrinsics(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32))
        pose = np.asarray(frame["transform_matrix"], dtype=np.float32).copy()
        pose[:3, 1:3] *= -1  # OpenGL to OpenCV camera axes; world coordinates are unchanged.
        fisheye = camera.get("camera_model") == "OPENCV_FISHEYE"
        keys = ("k1", "k2", "k3", "k4") if fisheye else ("k1", "k2", "p1", "p2", "k3")
        distortion = tuple(float(camera.get(key, 0)) for key in keys)
        depth = scene / relative_asset(frame["depth_file_path"]) if frame.get("depth_file_path") else None
        scale = 0.001 if depth is not None and depth.suffix == ".png" else 1.0
        frames.append(Frame(image, K, (camera["w"], camera["h"]), pose, depth, scale, distortion, fisheye))
    return frames


def colmap_frames(scene):
    # Optional: only the dense COLMAP variant needs pycolmap.
    import pycolmap

    sparse = scene / "sparse"
    if (sparse / "0").is_dir():
        sparse /= "0"
    reconstruction = pycolmap.Reconstruction(str(sparse))
    frames = []
    for image in sorted(reconstruction.images.values(), key=lambda item: item.name):
        camera = reconstruction.cameras[image.camera_id]
        if camera.model.name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError(f"Expected an undistorted COLMAP model in {sparse}, got {camera.model.name}")
        path = relative_asset(image.name)
        depth = scene / "stereo" / "depth_maps" / path.parent / (path.name + ".geometric.bin")
        K = colmap_to_opencv_intrinsics(camera.calibration_matrix().astype(np.float32))
        pose = np.eye(4, dtype=np.float32)
        pose[:3] = image.cam_from_world().inverse().matrix()
        frames.append(Frame(scene / "images" / path, K, (camera.width, camera.height), pose,
                            depth if depth.is_file() else None))
    return frames


def load_scene(scene, *, pair_stride):
    frames = nerf_frames(scene) if (scene / "transforms.json").is_file() else colmap_frames(scene)
    first = np.arange(max(0, len(frames) - pair_stride), dtype=np.int32)
    return frames, np.column_stack((first, first + pair_stride))


def preprocess(root, output_dir, split, *, image_size=512, workers=os.cpu_count() or 1,
               pair_stride=1, require_depth=False, max_scenes=None):
    root, output = Path(root).resolve(), Path(output_dir).resolve()
    if output == root or root in output.parents:
        raise ValueError("Output must be outside the raw dataset")
    if pair_stride < 1:
        raise ValueError("pair_stride must be positive")
    if split not in ("train", "val", "test") or (max_scenes is not None and max_scenes < 1):
        raise ValueError("Use train, val, or test and a positive max_scenes")
    candidates = []
    for directory, children, files in os.walk(root):
        if "transforms.json" in files or ("sparse" in children and "images" in children):
            candidates.append(Path(directory))
            children.clear()
        else:
            children[:] = [child for child in children if not child.startswith(".")]
    scenes = [(p.relative_to(root).as_posix() if p != root else p.name, p) for p in sorted(candidates)]
    return prepare_dataset(scenes[:max_scenes], partial(load_scene, pair_stride=pair_stride), output / split,
                           image_size=image_size, workers=workers, require_depth=require_depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dl3dv_dir", required=True)
    parser.add_argument("--output_dir", default="data/dl3dv_processed")
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--pair-stride", type=int, default=1)
    parser.add_argument("--require-depth", action="store_true")
    parser.add_argument("--max-scenes", type=int, help="Process only the first N scenes for a smoke test.")
    args = parser.parse_args()
    preprocess(args.dl3dv_dir, args.output_dir, args.split, image_size=args.img_size, workers=args.workers,
               pair_stride=args.pair_stride, require_depth=args.require_depth, max_scenes=args.max_scenes)


if __name__ == "__main__":
    main()
