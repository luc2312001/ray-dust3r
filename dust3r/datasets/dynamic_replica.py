"""DUSt3R adapter for the materialized Dynamic Replica dataset."""

from pathlib import Path

import numpy as np
from PIL import Image

from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset


class DynamicReplica(BaseStereoViewDataset):
    def __init__(self, *, ROOT, split="train", RAW_ROOT=None, **kwargs):
        split = "valid" if split == "val" else split
        super().__init__(split=split, **kwargs)
        self.source = Path(ROOT) / split
        index = self.source / "all_metadata.npz"
        self.legacy = not index.is_file()
        if self.legacy:
            index = Path(ROOT) / f"dynamic_replica_{split}.npz"
        with np.load(index, allow_pickle=False) as data:
            self.sequences = data["sequences"]
            self.frame_numbers = data["frame_numbers"]
            self.cameras = data["cameras"]
            self.image_paths = data["image_paths"]
            self.depth_paths = data["depth_paths"]
            self.intrinsics = data["intrinsics"]
            self.poses = data["poses"]
            if self.legacy:
                self.source = Path(data["source_dir"].item()) if RAW_ROOT is None else Path(RAW_ROOT)
                self.pairs = data["pairs"]
                self.depth_scales = data["depth_scales"]
            else:
                self.pairs = self._build_pairs(data["pair_mode"].item())

    def _build_pairs(self, mode):
        keys = list(zip(self.sequences, self.frame_numbers, self.cameras))
        lookup = {key: i for i, key in enumerate(keys)}
        pairs = []
        for i, (scene, number, camera) in enumerate(keys):
            if mode == "stereo":
                if camera != "left":
                    continue
                other = scene, number, "right"
            else:
                other = scene, number + 1, camera
            if other in lookup:
                pairs.append((i, lookup[other]))
        return np.asarray(pairs, dtype=np.int32).reshape(-1, 2)

    def __len__(self):
        return len(self.pairs)

    def _get_views(self, idx, resolution, rng):
        views = []
        for frame in self.pairs[idx]:
            image_path = self.source / self.image_paths[frame]
            with Image.open(image_path) as src:
                image = src.convert("RGB")
            depth_path = self.depth_paths[frame]
            if depth_path and self.legacy:
                with Image.open(self.source / depth_path) as src:
                    bits = np.asarray(src, dtype=np.uint16)
                depth = bits.view(np.float16).astype(np.float32)
                depth *= self.depth_scales[frame]
                depth[~np.isfinite(depth) | (depth <= 0)] = 0
            elif depth_path:
                depth = np.load(self.source / depth_path, allow_pickle=False)
            else:
                depth = np.zeros(image.size[::-1], dtype=np.float32)
            if depth.shape != image.size[::-1]:
                raise ValueError(f"Depth and RGB dimensions differ for {image_path}")

            image, depth, intrinsics = self._crop_resize_if_necessary(
                image, depth, self.intrinsics[frame], resolution, rng, info=image_path)
            scene = str(self.sequences[frame])
            camera = str(self.cameras[frame])
            frame_number = int(self.frame_numbers[frame])
            views.append(dict(
                img=image, depthmap=depth, camera_intrinsics=intrinsics,
                camera_pose=self.poses[frame].copy(), dataset="DynamicReplica",
                scene=scene, label=scene, instance=f"{camera}/{frame_number:04d}",
                camera=camera, frame_number=frame_number, has_depth=bool(depth_path),
            ))
        return views
