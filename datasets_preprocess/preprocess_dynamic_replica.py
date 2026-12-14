#!/usr/bin/env python3
"""Materialize Dynamic Replica RGB, metric depth, camera and optional flow.

Layout follows CUT3R: split/sequence/camera/{rgb,depth,cam,flow_forward,flow_backward}.
The split manifest catalogs processed frames; it does not reference raw files or define pairs.
"""

import argparse
import gzip
import json
import os
import shutil
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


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


def write_frame(job, *, source, output):
    scene, number, camera, record, image, depth, scale, intrinsics, pose = job
    folder = output / scene / camera
    stem = f"{number:06d}"
    rgb_path = folder / "rgb" / (stem + image.suffix.lower())
    shutil.copyfile(source / image, rgb_path)

    depth_name = ""
    if depth is not None:
        with Image.open(source / depth) as packed:
            values = np.asarray(packed, dtype=np.uint16).view(np.float16).astype(np.float32)
        if values.shape != tuple(record["image"]["size"]):
            raise ValueError(f"Depth dimensions do not match annotated RGB dimensions: {source / depth}")
        values *= scale
        values[~np.isfinite(values) | (values <= 0)] = 0
        depth_path = folder / "depth" / (stem + ".npy")
        np.save(depth_path, values, allow_pickle=False)
        depth_name = depth_path.relative_to(output).as_posix()

    for field in ("flow_forward", "flow_backward"):
        info = record.get(field) or {}
        if not info.get("path"):
            continue
        path = source / asset_path(info["path"])
        if not path.is_file():
            continue
        flow = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if flow is None:
            raise ValueError(f"Could not decode flow: {path}")
        arrays = {"flow": flow}
        mask = (record.get(field + "_mask") or {}).get("path")
        if mask:
            mask_path = source / asset_path(mask)
            if mask_path.is_file():
                arrays["mask"] = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if arrays["mask"] is None:
                    raise ValueError(f"Could not decode flow mask: {mask_path}")
        np.savez(folder / field / (stem + ".npz"), **arrays)
    timestamp = record.get("frame_timestamp")
    np.savez(folder / "cam" / (stem + ".npz"), intrinsics=intrinsics, pose=pose,
             frame_number=number, timestamp=number if timestamp is None else timestamp)
    return rgb_path.relative_to(output).as_posix(), depth_name


def preprocess_split(raw_root, output_dir, split, *, pair_mode="stereo", allow_missing_depth=False,
                     workers=os.cpu_count() or 1):
    if workers < 1:
        raise ValueError("workers must be positive")
    if split not in SPLITS or pair_mode not in ("auto", "stereo", "temporal"):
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
    first_missing_rgb = None
    for key, (record, image, depth) in annotated.items():
        if os.path.normcase(image.name) not in files[source_dir / image.parent]:
            if first_missing_rgb is None:
                first_missing_rgb = source_dir / image
            continue
        frames[key] = record, image, depth

    if pair_mode == "auto":
        complete_stereo = first_missing_rgb is None and all(
            (scene, number, "right" if camera == "left" else "left") in frames
            for scene, number, camera in frames)
        pair_mode = "stereo" if complete_stereo else "temporal"
        if not complete_stereo:
            warnings.warn("Incomplete stereo RGB; using consecutive frames from each available camera.")
    if pair_mode == "stereo" and first_missing_rgb is not None:
        raise FileNotFoundError(f"Missing RGB file {first_missing_rgb}. Use --pair-mode auto or temporal.")
    if allow_missing_depth is None:
        allow_missing_depth = pair_mode == "temporal"

    if not frames:
        raise ValueError(f"No available RGB frames in {annotations}")
    keys = sorted(frames)
    depths, depth_scales, viewpoints, image_sizes = [], [], [], []
    for scene, number, camera in keys:
        key = scene, number, camera
        if pair_mode == "stereo":
            other = "right" if camera == "left" else "left"
            if (scene, number, other) not in frames:
                raise ValueError(f"Missing {other} camera for {scene}, frame {number}")
        record, image, depth = frames[key]
        if depth is None or os.path.normcase(depth.name) not in files[source_dir / depth.parent]:
            if not allow_missing_depth:
                raise FileNotFoundError(f"Missing depth for {source_dir / image}: {depth or 'no depth annotation'}")
            depth = None
        scale = float(record["depth"].get("scale_adjustment", 1.0)) if depth is not None else 1.0
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid depth scale for {image}: {scale}")
        depths.append(depth)
        depth_scales.append(scale)
        viewpoints.append(record["viewpoint"])
        image_sizes.append(record["image"]["size"])
    intrinsics, poses = batch_camera_parameters(viewpoints, image_sizes)

    split_dir = Path(output_dir).resolve() / split
    if split_dir == source_dir or source_dir in split_dir.parents:
        raise ValueError("Processed output must not be inside the raw split")
    for scene, camera in sorted({(scene, camera) for scene, _, camera in keys}):
        if len(asset_path(scene).parts) != 1:
            raise ValueError(f"Expected a single sequence name, got {scene!r}")
        for field in ("rgb", "depth", "cam", "flow_forward", "flow_backward"):
            (split_dir / scene / camera / field).mkdir(parents=True, exist_ok=True)
    jobs = ((*key, *frames[key][:2], depth, scale, K, pose)
            for key, depth, scale, K, pose in zip(keys, depths, depth_scales, intrinsics, poses))
    write = partial(write_frame, source=source_dir, output=split_dir)
    if workers == 1:
        paths = list(tqdm(map(write, jobs), total=len(keys), desc=split))
    else:
        concurrency = min(workers, len(keys))
        paths = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool, tqdm(total=len(keys), desc=split) as progress:
            while batch := list(islice(jobs, concurrency * 8)):
                for result in pool.map(write, batch):
                    paths.append(result)
                    progress.update()
    image_paths, depth_paths = zip(*paths)
    output = split_dir / "all_metadata.npz"
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez(
            temporary, pair_mode=pair_mode,
            sequences=np.array([key[0] for key in keys]),
            frame_numbers=np.array([key[1] for key in keys], dtype=np.int32),
            cameras=np.array([key[2] for key in keys]),
            image_paths=np.array(image_paths), depth_paths=np.array(depth_paths),
            intrinsics=intrinsics, poses=poses,
        )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    missing_depth_count = depth_paths.count("")
    if missing_depth_count:
        warnings.warn(f"{missing_depth_count} processed views lack depth and cannot provide depth supervision.")
    print(f"{split}: {len(keys)} processed views, {pair_mode} sampling "
          f"({missing_depth_count} without depth) -> {output}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamic_replica_dir", "--root_dir", required=True)
    parser.add_argument("--output_dir", "--out_dir", default="data/dynamic_replica_processed")
    splits = parser.add_mutually_exclusive_group()
    splits.add_argument("--split", choices=SPLITS)
    splits.add_argument("--splits", nargs="+", choices=SPLITS)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="Filesystem workers (default: %(default)s; 1 = serial).")
    parser.add_argument("--pair-mode", choices=("auto", "stereo", "temporal"), default="auto",
                        help="Auto uses stereo when complete, otherwise consecutive same-camera frames.")
    depth_options = parser.add_mutually_exclusive_group()
    depth_options.add_argument("--allow-missing-depth", action="store_true", default=None,
                               help="Allow RGB/pose-only views (default in temporal mode).")
    depth_options.add_argument("--require-depth", action="store_false", dest="allow_missing_depth",
                               help="Fail if any selected view lacks depth.")
    args = parser.parse_args(argv)
    for split in dict.fromkeys(args.splits or [args.split or "valid"]):
        preprocess_split(args.dynamic_replica_dir, args.output_dir, split, pair_mode=args.pair_mode,
                         allow_missing_depth=args.allow_missing_depth, workers=args.workers)


if __name__ == "__main__":
    main()
