"""Backfill DL3DV-1K DA3 depth without downloading all scene archives at once."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets_preprocess.posed_pairs import atomic_savez, relative_asset, scale_intrinsics
from datasets_preprocess.preprocess_dl3dv import write_sequence_splits
from dust3r.utils.geometry import colmap_to_opencv_intrinsics


REPO = "https://huggingface.co/datasets/KangLiao/DL3DV-Depth-DA3-Aligned"
TREE = REPO.replace("/datasets/", "/api/datasets/") + "/tree/main/1K"
KEYS = ("images", "depths", "instances", "intrinsics", "poses")


def available_archives(local):
    if local is not None:
        if not local.is_dir():
            raise FileNotFoundError(local)
        return {p.stem for pattern in ("*.zip", "1K/*.zip") for p in local.glob(pattern)}
    names, url = set(), TREE
    while url:
        with urlopen(url, timeout=60) as response:
            names.update(PurePosixPath(entry["path"]).stem for entry in json.load(response)
                         if entry["type"] == "file" and entry["path"].endswith(".zip"))
            next_page = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
            url = next_page[1] if next_page else None
    return names


def load_index(root, stride):
    index = root / "all_metadata.npz"
    if index.is_file():
        with np.load(index, allow_pickle=False) as data:
            return dict(data)
    manifests = sorted(root.glob("**/scene_metadata.npz"))
    if not manifests:
        raise FileNotFoundError(f"No global index or completed scene manifests in {root}")
    chunks = []
    for manifest in manifests:
        with np.load(manifest, allow_pickle=False) as data:
            chunks.append({key: data[key] for key in KEYS})
    names = [p.parent.relative_to(root).as_posix() for p in manifests]
    print(f"Rebuilding index from {len(names)} completed scenes (pair stride {stride}).", flush=True)
    return dict(scenes=np.array(names), pair_stride=stride,
                scene_ids=np.repeat(np.arange(len(names), dtype=np.int32),
                                    [len(chunk["images"]) for chunk in chunks]),
                **{key: np.concatenate([chunk[key] for chunk in chunks]) for key in KEYS})


def output_name(image):
    return f"depth/{Path(image).stem}.da3.png"


@lru_cache(maxsize=16)
def alignment_map(source_size, source_K, model, distortion, target_size, target_K):
    init_map = (cv2.fisheye.initUndistortRectifyMap if model == "OPENCV_FISHEYE"
                else cv2.initUndistortRectifyMap)
    source_K = np.asarray(source_K).reshape(3, 3)
    target_K = np.asarray(target_K).reshape(3, 3)
    maps = init_map(source_K, np.asarray(distortion), np.eye(3), target_K, target_size, cv2.CV_32FC1)
    return cv2.convertMaps(*maps, cv2.CV_16SC2, nninterpolation=True)[0]


def align(depth, size, K, camera):
    if depth.ndim != 2 or not depth.size or depth.dtype.kind != "f":
        raise ValueError("Expected a nonempty floating-point 2D DA3 depth map")
    depth = depth.astype(np.float32, copy=False)
    source_size = depth.shape[::-1]
    reference_size = (camera["w"], camera["h"]) if camera else size
    # Accept the one-pixel rounding differences from the source's image pyramid.
    expected_height = source_size[0] * reference_size[1] / reference_size[0]
    if abs(expected_height - source_size[1]) > max(2, expected_height * .01):
        raise ValueError(f"Unexpected depth aspect ratio: {source_size} versus {reference_size}")
    if camera is None:
        return cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST_EXACT)
    model = camera.get("camera_model", "OPENCV")
    if model not in ("OPENCV", "OPENCV_FISHEYE", "PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(f"Unsupported DL3DV camera model: {model}")
    fx, fy, cx, cy = (camera[key] for key in ("fl_x", "fl_y", "cx", "cy"))
    original_K = colmap_to_opencv_intrinsics(np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]]))
    source_K = scale_intrinsics(original_K, reference_size, source_size)
    keys = ("k1", "k2", "k3", "k4") if model == "OPENCV_FISHEYE" else ("k1", "k2", "p1", "p2", "k3")
    distortion = tuple(float(camera.get(key, 0)) for key in keys)
    mapping = alignment_map(source_size, tuple(source_K.ravel()), model, distortion, size, tuple(K.ravel()))
    return cv2.remap(depth, mapping, None, cv2.INTER_NEAREST)


def write_depth(path, depth):
    valid = np.isfinite(depth) & (depth > 0)
    maximum = float(depth[valid].max()) if valid.any() else 0.
    quantized = np.zeros(depth.shape, dtype=np.uint16)
    if maximum:
        quantized[valid] = np.maximum(1, np.rint(depth[valid] / maximum * 65535)).astype(np.uint16)
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text("maximum_depth", repr(maximum))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        Image.fromarray(quantized).save(temporary, pnginfo=png_info, compress_level=6)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def source_metadata(folder, scene, raw_root):
    candidates = [folder / "transforms.json"]
    if raw_root is not None:
        candidates.extend(parent / scene / "transforms.json" for parent in (raw_root, raw_root / "1K"))
    manifest = folder / "scene_metadata.npz"
    if manifest.is_file():
        with np.load(manifest, allow_pickle=False) as data:
            if "settings" in data:
                candidates.append(Path(data["settings"][0]) / "transforms.json")
    for path in candidates:
        if path.is_file():
            metadata = json.loads(path.read_text(encoding="utf-8"))
            return {PurePosixPath(frame["file_path"]).stem: metadata | frame
                    for frame in metadata["frames"]}
    return None


def fill_scene(archive, folder, frames, cameras):
    with ZipFile(archive) as source:
        members = {}
        for name in source.namelist():
            path = PurePosixPath(name)
            if path.parent.parts[-2:] == ("dense", "depth_da3") and path.suffix == ".npy":
                if path.stem in members:
                    raise ValueError(f"Duplicate DA3 frame: {path.stem}")
                members[path.stem] = name
        missing = [frame for _, frame, _ in frames
                   if frame not in members or (cameras is not None and frame not in cameras)]
        if missing:
            raise ValueError(f"{len(missing)} unmatched frame(s), e.g. {missing[:3]}")
        for image, frame, K in frames:
            with source.open(members[frame]) as stream:
                depth = np.load(stream, allow_pickle=False)
            with Image.open(folder / relative_asset(image)) as rgb:
                depth = align(depth, rgb.size, K, cameras[frame] if cameras is not None else None)
            write_depth(folder / output_name(image), depth)


def process_scene(root, scene, frames, args):
    folder = root / relative_asset(scene)
    scene_id = folder.name
    cameras = source_metadata(folder, scene_id, args.raw_root)
    if cameras is None and not args.assume_rectified:
        raise FileNotFoundError("Original transforms.json required; supply --raw-root or, only for "
                                "known aligned rasters, --assume-rectified")
    if args.archives is not None:
        archive = args.archives / f"{scene_id}.zip"
        if not archive.is_file():
            archive = args.archives / "1K" / archive.name
        fill_scene(archive, folder, frames, cameras)
    else:
        with TemporaryDirectory(dir=root, prefix=".da3-") as scratch:
            archive = Path(scratch) / f"{scene_id}.zip"
            with urlopen(f"{REPO}/resolve/main/1K/{archive.name}", timeout=60) as response, archive.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            fill_scene(archive, folder, frames, cameras)


def sync_depths(folder, data, rows):
    depths = data["depths"][rows].tolist()
    for local, row in enumerate(rows):
        if depths[local] and (folder / depths[local]).is_file():
            continue
        name = output_name(data["images"][row])
        depths[local] = name if (folder / name).is_file() else ""
    manifest = folder / "scene_metadata.npz"
    if manifest.is_file():
        with np.load(manifest, allow_pickle=False) as source:
            scene_data = dict(source)
        if np.array_equal(scene_data["images"], data["images"][rows]) and not np.array_equal(scene_data["depths"], depths):
            scene_data["depths"] = np.asarray(depths)
            atomic_savez(manifest, **scene_data)
    data["depths"][rows] = depths


def backfill(args):
    root = args.root.resolve()
    index = root / "all_metadata.npz"
    data = load_index(root, args.pair_stride)
    original_depths = data["depths"].copy()
    # The original no-depth index uses <U1; widen it before assigning PNG paths.
    width = max(data["depths"].dtype.itemsize // 4, max(map(len, map(output_name, data["images"])), default=1))
    data["depths"] = data["depths"].astype(f"U{width}")
    if not index.is_file():
        atomic_savez(index, **data)
    if any(not (root / f"selected_seqs_{split}.json").is_file() for split in ("train", "val", "test")):
        write_sequence_splits(index, preserve_existing=True)
    if args.splits_only:
        return 0

    jobs = []
    for scene_id, scene in enumerate(data["scenes"]):
        folder = root / relative_asset(scene)
        rows = np.flatnonzero(data["scene_ids"] == scene_id)
        sync_depths(folder, data, rows)
        frames = [(data["images"][row], PurePosixPath(data["instances"][row]).stem, data["intrinsics"][row])
                  for row in rows if not data["depths"][row]]
        if frames and re.fullmatch(r"[0-9a-f]{64}", folder.name):
            jobs.append((scene, rows, frames))
    if not np.array_equal(data["depths"], original_depths):
        atomic_savez(index, **data)
    if jobs:
        available = available_archives(args.archives)
        matched = [job for job in jobs if PurePosixPath(job[0]).name in available]
        print(f"{len(matched)}/{len(jobs)} pending scenes have a matching 1K archive.", flush=True)
        jobs = matched
    jobs = jobs[:args.max_scenes]
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(jobs), args.workers):
            batch = jobs[start:start + args.workers]
            futures = [pool.submit(process_scene, root, scene, frames, args) for scene, _, frames in batch]
            for (scene, rows, frames), future in zip(batch, futures):
                try:
                    future.result()
                    print(f"{scene}: filled {len(frames)} frames", flush=True)
                except Exception as error:
                    failures += 1
                    print(f"{scene}: {error}", file=sys.stderr, flush=True)
                sync_depths(root / relative_asset(scene), data, rows)
            atomic_savez(index, **data)
    print(f"{np.count_nonzero(data['depths'])}/{len(data['depths'])} indexed frames have depth; "
          f"{failures}/{len(jobs)} attempted scenes failed.", flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/dl3dv_processed"))
    parser.add_argument("--raw-root", type=Path, help="Original scene directories with transforms.json.")
    parser.add_argument("--archives", type=Path, help="Use local scene ZIPs instead of downloading.")
    parser.add_argument("--workers", type=int, default=2, help="Maximum concurrent scene archives.")
    parser.add_argument("--max-scenes", type=int, help="Process only this many pending scenes per run.")
    parser.add_argument("--pair-stride", type=int, default=1, help="Pair stride when recovering a missing index.")
    parser.add_argument("--splits-only", action="store_true", help="Recover index and splits without downloading.")
    parser.add_argument("--assume-rectified", action="store_true",
                        help="Resize only when source and processed rasters are known to differ solely by scale.")
    args = parser.parse_args()
    if args.workers < 1 or args.pair_stride < 1 or (args.max_scenes is not None and args.max_scenes < 1):
        parser.error("workers, pair-stride and max-scenes must be positive")
    return backfill(args)


if __name__ == "__main__":
    raise SystemExit(main())
