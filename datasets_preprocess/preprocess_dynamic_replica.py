#!/usr/bin/env python3
"""Build a DUSt3R pair index from the official Dynamic Replica annotations.

Reference: https://github.com/facebookresearch/dynamic_stereo
RGB and packed depth stay in the source dataset; the index stores camera geometry
and relative asset paths instead of duplicating images.
"""

import argparse
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


SPLITS = ("train", "valid", "test")


def camera_parameters(viewpoint, image_size):
    intrinsics, poses = batch_camera_parameters([viewpoint], [image_size])
    return intrinsics[0], poses[0]


def batch_camera_parameters(viewpoints, image_sizes):
    half_size = np.asarray(image_sizes, dtype=np.float64)[:, ::-1] / 2
    formats = np.array([viewpoint["intrinsics_format"].lower() for viewpoint in viewpoints])
    isotropic = formats == "ndc_isotropic"
    invalid = formats[~isotropic & (formats != "ndc_norm_image_bounds")]
    if invalid.size:
        raise ValueError(f"Unsupported Dynamic Replica intrinsics format: {invalid[0]}")
    scale = np.where(isotropic[:, None], half_size.min(axis=1, keepdims=True), half_size)

    intrinsics = np.zeros((len(viewpoints), 3, 3), dtype=np.float32)
    intrinsics[:, [0, 1], [0, 1]] = np.asarray([v["focal_length"] for v in viewpoints]) * scale
    intrinsics[:, :2, 2] = half_size - np.asarray([v["principal_point"] for v in viewpoints]) * scale
    intrinsics[:, 2, 2] = 1

    # PyTorch3D uses row vectors and +X left / +Y up. DUSt3R expects an
    # OpenCV camera-to-world transform acting on column vectors.
    world_to_camera = np.zeros((len(viewpoints), 4, 4), dtype=np.float64)
    world_to_camera[:, :3, :3] = np.asarray([v["R"] for v in viewpoints]).transpose(0, 2, 1)
    world_to_camera[:, :3, 3] = [v["T"] for v in viewpoints]
    world_to_camera[:, 3, 3] = 1
    world_to_camera[:, :2] *= -1
    return intrinsics, np.linalg.inv(world_to_camera).astype(np.float32)


def find_annotations(root, split):
    filename = f"frame_annotations_{split}.jgz"
    for candidate in (root / split / filename, root / filename):
        if candidate.is_file():
            return candidate
    matches = []
    for directory, children, files in os.walk(root):
        if filename in files:
            matches.append(Path(directory) / filename)
            children.clear()  # Assets below a split directory cannot contain another split.
        else:
            children[:] = [name for name in children if not name.startswith(".")]
    if not matches:
        raise FileNotFoundError(f"No {filename} found under {root}")
    if len(matches) != 1:
        raise ValueError(f"Multiple {filename} files under {root}; select a more specific input directory")
    return matches[0]


def asset_path(path):
    relative = Path(path)
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"Expected a split-relative asset path, got {path!r}")
    return relative


def inventory_files(directories, workers):
    def scan(directory):
        try:
            with os.scandir(directory) as entries:
                return directory, {os.path.normcase(entry.name) for entry in entries if entry.is_file()}
        except (FileNotFoundError, NotADirectoryError):
            return directory, set()

    if workers == 1 or len(directories) < 2:
        return dict(map(scan, directories))
    with ThreadPoolExecutor(max_workers=min(workers, len(directories))) as pool:
        return dict(pool.map(scan, directories))


def preprocess_split(raw_root, output_dir, split, *, pair_mode="stereo", allow_missing_depth=False,
                     workers=os.cpu_count() or 1):
    if workers < 1:
        raise ValueError("workers must be positive")
    if split not in SPLITS or pair_mode not in ("stereo", "temporal"):
        raise ValueError(f"Unsupported split or pair mode: {split!r}, {pair_mode!r}")
    annotations = find_annotations(Path(raw_root).resolve(), split)
    source_dir = annotations.parent
    with gzip.open(annotations, "rt", encoding="utf-8") as stream:
        records = json.load(stream)

    annotated = {}
    directories = set()
    for record in records:
        camera = record["camera_name"]
        if camera not in ("left", "right"):
            raise ValueError(f"Unknown Dynamic Replica camera: {camera}")
        key = record["sequence_name"], record["frame_number"], camera
        if key in annotated:
            raise ValueError(f"Duplicate Dynamic Replica frame: {key}")
        image = asset_path(record["image"]["path"])
        depth_entry = record.get("depth") or {}
        depth = asset_path(depth_entry["path"]) if depth_entry.get("path") else None
        directories.add(source_dir / image.parent)
        if depth is not None:
            directories.add(source_dir / depth.parent)
        annotated[key] = record, image, depth

    files = inventory_files(directories, workers)
    frames = {}
    for key, (record, image, depth) in annotated.items():
        if os.path.normcase(image.name) not in files[source_dir / image.parent]:
            if pair_mode == "temporal":
                continue
            raise FileNotFoundError(f"Missing RGB file {source_dir / image}. "
                                    "For a left-camera-only export, use --pair-mode temporal.")
        frames[key] = record, image, depth

    pair_keys = []
    for scene, number, camera in sorted(frames):
        first = scene, number, camera
        if pair_mode == "stereo":
            if camera != "left":
                if (scene, number, "left") not in frames:
                    raise ValueError(f"Missing left camera for {scene}, frame {number}")
                continue
            second = scene, number, "right"
            if second not in frames:
                raise ValueError(f"Missing right camera for {scene}, frame {number}")
        else:
            second = scene, number + 1, camera
            if second not in frames:
                continue
        pair_keys.append((first, second))
    if not pair_keys:
        raise ValueError(f"No {pair_mode} pairs found in {annotations}")

    keys = sorted({key for pair in pair_keys for key in pair})
    frame_indices = {key: index for index, key in enumerate(keys)}
    image_paths, depth_paths, depth_scales, viewpoints, image_sizes = [], [], [], [], []
    for key in keys:
        record, image, depth = frames[key]
        if depth is None or os.path.normcase(depth.name) not in files[source_dir / depth.parent]:
            if not allow_missing_depth:
                raise FileNotFoundError(f"Missing depth for {source_dir / image}: {depth or 'no depth annotation'}")
            depth = None
        scale = float(record["depth"].get("scale_adjustment", 1.0)) if depth is not None else 1.0
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid depth scale for {image}: {scale}")
        image_paths.append(image.as_posix())
        depth_paths.append(depth.as_posix() if depth is not None else "")
        depth_scales.append(scale)
        viewpoints.append(record["viewpoint"])
        image_sizes.append(record["image"]["size"])
    intrinsics, poses = batch_camera_parameters(viewpoints, image_sizes)

    output = Path(output_dir) / f"dynamic_replica_{split}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez(
            temporary, source_dir=str(source_dir), pair_mode=pair_mode,
            pairs=np.array([[frame_indices[a], frame_indices[b]] for a, b in pair_keys], dtype=np.int32),
            sequences=np.array([key[0] for key in keys]),
            frame_numbers=np.array([key[1] for key in keys], dtype=np.int32),
            cameras=np.array([key[2] for key in keys]),
            image_paths=np.array(image_paths), depth_paths=np.array(depth_paths),
            depth_scales=np.array(depth_scales, dtype=np.float32),
            intrinsics=intrinsics, poses=poses,
        )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"{split}: {len(pair_keys)} {pair_mode} pairs, {len(keys)} views "
          f"({sum(not path for path in depth_paths)} without depth) -> {output}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamic_replica_dir", required=True)
    parser.add_argument("--output_dir", default="data/dynamic_replica_processed")
    parser.add_argument("--split", choices=SPLITS, default="valid")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="Filesystem workers (default: %(default)s; 1 = serial).")
    parser.add_argument("--pair-mode", choices=("stereo", "temporal"), default="stereo",
                        help="Temporal mode pairs consecutive available frames from the same camera.")
    parser.add_argument("--allow-missing-depth", action="store_true",
                        help="Index RGB/pose-only views with no valid depth supervision.")
    args = parser.parse_args(argv)
    preprocess_split(args.dynamic_replica_dir, args.output_dir, args.split,
                     pair_mode=args.pair_mode, allow_missing_depth=args.allow_missing_depth, workers=args.workers)


if __name__ == "__main__":
    main()
