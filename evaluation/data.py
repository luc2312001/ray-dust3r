"""Readers for paired NPZ records and deterministic preprocessed CO3D-style splits."""
import json
import re
from pathlib import Path

import numpy as np

from .clouds import load_cloud


def records(dataset, min_views):
    kind = dataset["type"]
    cloud_files = dataset.get("ground_truth_clouds", {})
    if kind == "point_clouds":
        for index, pair in enumerate(dataset["cloud_pairs"]):
            path = Path(pair["prediction"])
            try:
                prediction = load_cloud(path)
                target = prediction if path == Path(pair["ground_truth"]) else load_cloud(pair["ground_truth"])
                record = {"points_pred": prediction, "points_gt": target}
            except ValueError as exc:
                record = exc
            yield f"{index:04d}-{path.stem}", record
        return
    if kind == "npz":
        files = dataset.get("files", [])
        if not isinstance(files, list) or not files:
            raise ValueError("dataset.files must list one or more NPZ paths")
        paths = [Path(path) for path in files]
        if len(set(paths)) != len(paths):
            raise ValueError("dataset.files contains duplicate records")
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"dataset.files: {path}")
        for index, path in enumerate(paths):
            try:
                with np.load(path, allow_pickle=False) as archive:
                    record = dict(archive)
                if path.stem in cloud_files:
                    record["points_gt"] = load_cloud(cloud_files[path.stem])
            except (OSError, ValueError, TypeError) as exc:
                record = ValueError(f"cannot read NPZ record {path}: {exc}")
            yield f"{index:04d}-{path.stem}", record
        return

    root = Path(dataset["root"])
    split_path = root / f"selected_seqs_{dataset['split']}.json"
    with split_path.open(encoding="utf-8") as stream:
        split = json.load(stream)
    count = dataset["views"]
    if count < min_views:
        raise ValueError(f"dataset.views must be at least {min_views} for the selected task(s)")
    requested = set(dataset.get("scenes", []))
    sequences = [(category, name, frames) for category, scenes in sorted(split.items())
                 for name, frames in sorted(scenes.items()) if not requested or f"{category}/{name}" in requested]
    missing = requested - {f"{category}/{name}" for category, name, _ in sequences}
    if missing:
        raise ValueError(f"dataset.scenes not in split {split_path}: {', '.join(sorted(missing))}")
    if not sequences:
        raise ValueError(f"no scenes in {split_path}")
    all_scenes = {f"{category}/{name}" for category, scenes in split.items() for name in scenes}
    if unknown_clouds := cloud_files.keys() - all_scenes:
        raise ValueError(f"dataset.ground_truth_clouds has unknown scenes in {split_path}: {sorted(unknown_clouds)}")
    rng = np.random.default_rng(dataset["seed"])
    for index, (category, sequence, frames) in enumerate(sequences[:dataset.get("limit")]):
        scene = root / category / sequence
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", f"{category}-{sequence}")
        try:
            if len(set(frames)) < count:
                raise ValueError(f"{scene} has fewer than {count} unique frames")
            selected = sorted(rng.choice(sorted(set(frames)), count, replace=False))
            record = read_scene(scene, selected, dataset)
            key = f"{category}/{sequence}"
            if key in cloud_files:
                record["points_gt"] = load_cloud(cloud_files[key])
        except (OSError, ValueError) as exc:
            record = exc
        yield f"{index:04d}-{safe_name}", record


def read_scene(scene, selected, dataset):
    import cv2

    def read_image(path, mode):
        if not path.is_file():
            raise FileNotFoundError(path)
        image = cv2.imread(str(path), mode)
        if image is None:
            raise ValueError(f"cannot decode {path}")
        return image

    rgb, depth, intrinsics, poses, masks = [], [], [], [], []
    width, height = dataset["resolution"]
    for index in selected:
        frame = f"frame{index:06d}"
        img = read_image(scene / "images" / f"{frame}.jpg", cv2.IMREAD_COLOR)
        path = scene / "images" / f"{frame}.npz"
        with np.load(path, allow_pickle=False) as metadata:
            for key in ("camera_intrinsics", "camera_pose", "maximum_depth"):
                if key not in metadata:
                    raise ValueError(f"{path} is missing {key}")
            k = metadata["camera_intrinsics"].astype(np.float32)
            pose = metadata["camera_pose"].astype(np.float32)
            maximum = float(metadata["maximum_depth"])
        d = read_image(scene / "depths" / f"{frame}.jpg.geometric.png", cv2.IMREAD_UNCHANGED)
        h, w = img.shape[:2]
        if d.shape != (h, w) or d.dtype != np.uint16:
            raise ValueError(f"{scene}/{frame}: expected uint16 geometric depth matching RGB resolution")
        if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
                or pose.shape != (4, 4) or not np.isfinite(maximum) or maximum <= 0):
            raise ValueError(f"{path}: invalid calibration or maximum_depth")
        k[0] *= width / w
        k[1] *= height / h
        d = cv2.resize(d, (width, height), interpolation=cv2.INTER_NEAREST)
        d = d.astype(np.float32) * (maximum / 65535)
        valid = np.isfinite(d) & (d > 0)
        if dataset["mask_background"]:
            mask = read_image(scene / "masks" / f"{frame}.png", cv2.IMREAD_GRAYSCALE)
            if mask.shape != (h, w):
                raise ValueError(f"{scene}/{frame}: object mask does not match RGB resolution")
            valid &= cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 25
        rgb.append(cv2.resize(img[..., ::-1], (width, height), interpolation=cv2.INTER_AREA))
        depth.append(d)
        intrinsics.append(k)
        poses.append(pose)
        masks.append(valid)
    return {key: np.asarray(value) for key, value in {
        "rgb": rgb, "depth_gt": depth, "intrinsics_gt": intrinsics, "poses_gt": poses,
        "valid_mask": masks, "frame_ids": selected,
    }.items()}
