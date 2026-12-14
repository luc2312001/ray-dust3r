"""Load materialized RGB(-D) pairs and cached camera geometry."""

from pathlib import Path

import numpy as np
from PIL import Image

from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset


class PosedPairs(BaseStereoViewDataset):
    def __init__(self, *, ROOT, split="train", **kwargs):
        super().__init__(split=split, **kwargs)
        self.root = self._dataset_root(Path(ROOT), split)
        with np.load(self.root / "all_metadata.npz", allow_pickle=False) as metadata:
            self.scenes = metadata["scenes"]
            self.scene_ids = metadata["scene_ids"]
            self.images = metadata["images"]
            self.depths = metadata["depths"]
            self.intrinsics = metadata["intrinsics"]
            self.poses = metadata["poses"]
            self.pairs = self._load_pairs(metadata)
            self.instances = metadata["instances"]

    def _load_pairs(self, metadata):
        return metadata["pairs"]

    def _dataset_root(self, root, split):
        return root / split

    def __len__(self):
        return len(self.pairs)

    def _read_depth(self, folder, depth_name, size):
        return (np.load(folder / depth_name, allow_pickle=False) if depth_name
                else np.zeros(size[::-1], dtype=np.float32))

    def _get_views(self, idx, resolution, rng):
        views = []
        for frame in self.pairs[idx]:
            scene = str(self.scenes[self.scene_ids[frame]])
            folder = self.root / scene
            with Image.open(folder / self.images[frame]) as src:
                image = src.convert("RGB")
            depth_name = self.depths[frame]
            depth = self._read_depth(folder, depth_name, image.size)
            image, depth, intrinsics = self._crop_resize_if_necessary(
                image, depth, self.intrinsics[frame], resolution, rng, info=self.images[frame])
            views.append(dict(img=image, depthmap=depth, camera_intrinsics=intrinsics,
                              camera_pose=self.poses[frame].copy(), dataset=type(self).__name__,
                              scene=scene, label=scene, instance=str(self.instances[frame]),
                              has_depth=bool(depth_name)))
        return views
