"""Preprocess posed splits of Niantic's Map-free Relocalization dataset."""

import argparse
import os
from functools import partial
from pathlib import Path

import numpy as np

if not __package__:
    import path_to_root  # noqa: F401
from datasets_preprocess.posed_pairs import Frame, camera_to_world, prepare_dataset, relative_asset


def split_directory(root, split):
    return root / split if (root / split).is_dir() else root


def read_calibration(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            values = line.split("#", 1)[0].split()
            if values:
                yield relative_asset(values[0]), np.array(values[1:], dtype=np.float64)


def read_intrinsics(scene):
    cameras = {}
    for path, (fx, fy, cx, cy, width, height) in read_calibration(scene / "intrinsics.txt"):
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        cameras[path] = K, (int(width), int(height))
    return cameras


def valid_pose(qt):
    return np.isfinite(qt).all() and np.any(qt[:4])


def load_scene(scene, *, split, depth_suffix, min_overlap, depth_root=None):
    intrinsics = read_intrinsics(scene)
    depth_scene = scene if depth_root is None else depth_root / scene.name
    frames, frame_ids = [], {}
    for path, qt in sorted(read_calibration(scene / "poses.txt")):
        if not valid_pose(qt):
            continue  # no ground truth for this frame
        pose = camera_to_world(qt)
        K, size = intrinsics[path]
        frame_ids[(int(path.parent.name[3:]), int(path.stem.rsplit("_", 1)[1]))] = len(frames)
        depth = (depth_scene / path).with_suffix(f".{depth_suffix}.png") if depth_suffix else None
        frames.append(Frame(scene / path, K, size, pose,
                            depth if depth is not None and depth.is_file() else None, 0.001,
                            instance=path.as_posix()))

    if split == "val":
        reference = frame_ids.get((0, 0))
        pairs = [(reference, i) for (sequence, _), i in frame_ids.items() if sequence == 1 and reference is not None]
        return frames, np.asarray(pairs, dtype=np.int32).reshape(-1, 2)

    with np.load(scene / "overlaps.npz", allow_pickle=False) as data:
        rows = data["idxs"][data["overlaps"].reshape(-1) > min_overlap]
    # Map (sequence, actual frame number) instead of using the frame number as an array offset.
    keys = np.array([sequence * 2**32 + number for sequence, number in frame_ids], dtype=np.int64)
    if not len(keys) or not len(rows):
        return frames, np.empty((0, 2), dtype=np.int32)
    order = np.argsort(keys)
    requested = rows[:, ::2].astype(np.int64) * 2**32 + rows[:, 1::2]
    sorted_keys = keys[order]
    indices = np.searchsorted(sorted_keys, requested).clip(max=len(keys) - 1)
    matched = (sorted_keys[indices] == requested).all(axis=1)
    pairs = order[indices[matched]].astype(np.int32)
    return frames, np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)


def preprocess(root, output_dir, split, *, image_size=512, workers=os.cpu_count() or 1,
               depth_suffix=None, min_overlap=0.0, require_depth=False, max_scenes=None,
               depth_root=None, link_depth=False):
    if split not in ("train", "val"):
        raise ValueError("Map-free test poses are withheld; use train or val")
    if depth_root is not None and depth_suffix is None:
        depth_suffix = "mickey"
    if link_depth and not depth_suffix:
        raise ValueError("Linked depth requires a depth source")
    if depth_suffix and ("/" in depth_suffix or "\\" in depth_suffix):
        raise ValueError("depth_suffix must be a filename suffix, such as dptkitti")
    if workers < 1 or image_size < 1:
        raise ValueError("workers and img_size must be positive")
    if max_scenes is not None and max_scenes < 1:
        raise ValueError("max_scenes must be positive")
    root, output = Path(root).resolve(), Path(output_dir).resolve()
    if output == root or root in output.parents:
        raise ValueError("Output must be outside the raw dataset")
    split_root = split_directory(root, split)
    scenes = [(p.name, p) for p in sorted(split_root.glob("s*")) if (p / "intrinsics.txt").is_file()]
    if not scenes:
        raise ValueError(f"No Map-free RGB scenes with intrinsics.txt in {split_root}; "
                         "the separate COLMAP archive does not contain the raw RGB split")
    depth_root = split_directory(Path(depth_root), split) if depth_root is not None else None
    loader = partial(load_scene, split=split, depth_suffix=depth_suffix, min_overlap=min_overlap,
                     depth_root=depth_root)
    return prepare_dataset(scenes[:max_scenes], loader, output / split, image_size=image_size,
                           workers=workers, require_depth=require_depth, link_depth=link_depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapfree_dir", required=True)
    parser.add_argument("--output_dir", default="data/mapfree_processed")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--max-scenes", type=int, help="Process only the first N scenes for a smoke test.")
    parser.add_argument("--min-overlap", type=float, default=0.0)
    parser.add_argument("--depth-suffix", help="Optional estimated millimeter PNG suffix, e.g. dptkitti.")
    parser.add_argument("--depth-root", type=Path, help="Separate depth directory (default suffix: mickey).")
    parser.add_argument("--link-depth", action="store_true",
                        help="Read original millimeter PNGs on demand instead of copying depth locally.")
    parser.add_argument("--require-depth", action="store_true")
    args = parser.parse_args()
    preprocess(args.mapfree_dir, args.output_dir, args.split, image_size=args.img_size, workers=args.workers,
               depth_suffix=args.depth_suffix, min_overlap=args.min_overlap, require_depth=args.require_depth,
               max_scenes=args.max_scenes, depth_root=args.depth_root, link_depth=args.link_depth)


if __name__ == "__main__":
    main()
