"""Shared preprocessing for calibrated RGB(-D) frame pairs."""

from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from dust3r.datasets.utils.cropping import rescale_image_depthmap
from dust3r.utils.parallel import parallel_threads


@dataclass
class Frame:
    image: Path
    intrinsics: np.ndarray
    size: tuple
    pose: np.ndarray
    depth: Path = None
    depth_scale: float = 1.0
    distortion: tuple = ()
    fisheye: bool = False
    instance: str = ""


def atomic_savez(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temp = Path(stream.name)
    try:
        np.savez(temp, **arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_depth(path, scale):
    if path.suffix == ".bin":
        with path.open("rb") as stream:
            header = bytearray()
            while header.count(b"&") < 3 and len(header) < 64:
                byte = stream.read(1)
                if not byte:
                    break
                header.extend(byte)
            width, height, channels = map(int, header.split(b"&")[:-1])
            if channels != 1:
                raise ValueError(f"Expected single-channel COLMAP depth: {path}")
            depth = np.fromfile(stream, dtype="<f4").reshape(height, width)
    elif path.suffix == ".npy":
        depth = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    else:
        with Image.open(path) as image:
            depth = np.asarray(image, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"Expected a 2D depth map: {path}")
    if scale != 1:
        depth = depth * np.float32(scale)
    return depth


def scale_intrinsics(K, old_size, size):
    scale = np.asarray(size) / old_size
    result = K.copy()
    result[:2, :2] *= scale[:, None]
    result[:2, 2] = (K[:2, 2] + .5) * scale - .5
    return result


def camera_to_world(qt):
    rotation = Rotation.from_quat(qt[[1, 2, 3, 0]]).as_matrix().T
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = rotation
    pose[:3, 3] = -rotation @ qt[4:]
    return pose


def relative_asset(name):
    path = Path(name)
    if path.anchor or ".." in path.parts:
        raise ValueError(f"Expected a relative asset path, got {name!r}")
    return path


def write_scene(job, *, loader, output, image_size, require_depth, frame_stride=None,
                link_depth=False):
    scene, source = job
    destination = output / scene
    manifest = destination / "scene_metadata.npz"
    if frame_stride is not None:
        transforms = source / "transforms.json"
        stamp = (transforms if transforms.is_file() else source / "sparse").stat().st_mtime_ns
        settings = np.array([str(source), str(image_size), str(require_depth), str(stamp)])
        if manifest.is_file():
            with np.load(manifest, allow_pickle=False) as data:
                if "settings" in data and np.array_equal(data["settings"], settings):
                    cached = {key: data[key] for key in data.files}
                    required = set(cached["images"]) | set(cached["depths"]) - {""}
                    required.update(f"cam/{Path(name).stem}.npz" for name in cached["images"])
                    existing = {f"{folder}/{path.name}" for folder in ("rgb", "depth", "cam")
                                if (destination / folder).is_dir()
                                for path in (destination / folder).iterdir()}
                    if required <= existing:
                        return scene, cached
    frames, pairs = loader(source)
    if frame_stride is None:
        if not len(pairs):
            return scene, None
        used = np.unique(pairs)
        destination.mkdir(parents=True, exist_ok=True)
    else:
        if not frames:
            return scene, None
        used = range(len(frames))
        manifest.unlink(missing_ok=True)
        for directory in ("rgb", "depth", "cam"):
            (destination / directory).mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=2)
    def rectification(size, target, intrinsic_values, distortion, fisheye, has_depth):
        K = np.array(intrinsic_values).reshape(3, 3)
        new_K = scale_intrinsics(K, size, target)
        init_map = cv2.fisheye.initUndistortRectifyMap if fisheye else cv2.initUndistortRectifyMap
        if not has_depth:
            maps = init_map(K, np.asarray(distortion), np.eye(3), new_K, target, cv2.CV_16SC2)
            return new_K.astype(np.float32), maps, None
        maps = init_map(K, np.asarray(distortion), np.eye(3), new_K, target, cv2.CV_32FC1)
        # Nearest depth needs integer maps rounded independently of the linear RGB maps.
        depth_map = cv2.convertMaps(*maps, cv2.CV_16SC2, nninterpolation=True)[0]
        return new_K.astype(np.float32), cv2.convertMaps(*maps, cv2.CV_16SC2), depth_map

    images, depths, intrinsics, poses, instances = [], [], [], [], []
    for frame_index in used:
        frame = frames[frame_index]
        if require_depth and frame.depth is None:
            raise FileNotFoundError(f"No depth for {frame.image}")
        with Image.open(frame.image) as src:
            image = src.convert("RGB")
        depth = read_depth(frame.depth, frame.depth_scale) if frame.depth is not None and not link_depth else None
        if depth is not None and depth.shape != image.size[::-1]:
            depth = cv2.resize(depth, image.size, interpolation=cv2.INTER_NEAREST)
        size = image.size
        K = scale_intrinsics(frame.intrinsics, frame.size, size)
        if frame.fisheye or any(frame.distortion):
            scale = min(1, image_size / max(size))
            target = tuple(max(1, round(d * scale)) for d in size)
            K, maps, depth_map = rectification(
                size, target, tuple(K.ravel()), frame.distortion, frame.fisheye, depth is not None)
            image = Image.fromarray(cv2.remap(np.asarray(image), *maps, cv2.INTER_LINEAR))
            if depth is not None:
                depth = cv2.remap(depth, depth_map, None, cv2.INTER_NEAREST)
        else:
            target = (image_size, 1) if image.width >= image.height else (1, image_size)
            image, depth, K = rescale_image_depthmap(image, depth, K, target, force=False)
        tag = f"{frame_index:06d}"
        image_name = ("rgb/" if frame_stride is not None else "") + tag + ".jpg"
        image.save(destination / image_name, quality=90)
        depth_name = str(frame.depth.resolve()) if link_depth and frame.depth is not None else ""
        if depth is not None:
            if not depth.flags.writeable:
                depth = depth.copy()
            depth[~np.isfinite(depth) | (depth <= 0)] = 0
            depth_name = ("depth/" if frame_stride is not None else "") + tag + ".npy"
            np.save(destination / depth_name, depth)
        if frame_stride is not None:
            np.savez(destination / "cam" / (tag + ".npz"), intrinsic=K, pose=frame.pose)
        images.append(image_name)
        depths.append(depth_name)
        intrinsics.append(K)
        poses.append(frame.pose)
        instances.append(frame.instance or frame.image.name)

    metadata = dict(images=np.array(images), depths=np.array(depths),
                    instances=np.array(instances),
                    intrinsics=np.asarray(intrinsics, dtype=np.float32), poses=np.asarray(poses, dtype=np.float32))
    if frame_stride is None:
        metadata["pairs"] = np.searchsorted(used, pairs).astype(np.int32)
    else:
        metadata["settings"] = settings
    atomic_savez(manifest, **metadata)
    return scene, metadata


def prepare_dataset(scenes, loader, output, *, image_size, workers, require_depth=False, frame_stride=None,
                    link_depth=False):
    if workers < 1 or image_size < 1:
        raise ValueError("workers and img_size must be positive")
    if not scenes:
        raise ValueError("No matching input scenes found")
    output.mkdir(parents=True, exist_ok=True)
    process = partial(write_scene, loader=loader, output=output, image_size=image_size,
                      require_depth=require_depth, frame_stride=frame_stride, link_depth=link_depth)
    results = parallel_threads(process, scenes, workers=min(workers, len(scenes)), front_num=0, desc="Scenes")
    names, scene_ids = [], []
    arrays = {key: [] for key in ("images", "depths", "intrinsics", "poses", "instances")}
    options = {}
    if frame_stride is None:
        arrays["pairs"] = []
    else:
        options["pair_stride"] = frame_stride
    offset = 0
    for scene, data in results:
        if data is None:
            continue
        count = len(data["images"])
        scene_ids.append(np.full(count, len(names), dtype=np.int32))
        names.append(scene)
        for key in arrays:
            arrays[key].append(data[key] + offset if key == "pairs" else data[key])
        offset += count
    if not names:
        raise ValueError("No usable frames were found in the selected scenes")
    index = output / "all_metadata.npz"
    atomic_savez(index, scenes=np.array(names), scene_ids=np.concatenate(scene_ids),
                 **options, **{key: np.concatenate(value) for key, value in arrays.items()})
    depth_count = sum(np.count_nonzero(depths) for depths in arrays["depths"])
    print(f"{len(names)} scenes, {offset} views ({depth_count} with depth) -> {index}")
    return index
