"""Dataset adapter for preprocessed Map-free Relocalization."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dust3r.datasets.base.posed_pairs import PosedPairs


class MapFree(PosedPairs):
    """Training overlap pairs or validation reference/query pairs."""

    def _dataset_root(self, root, split):
        # Accept either the processed parent directory or its split directory.
        return root if root.name == split and (root / "all_metadata.npz").is_file() else root / split

    def _read_depth(self, folder, depth_name, size):
        if depth_name and Path(depth_name).is_absolute() and Path(depth_name).suffix == ".png":
            with Image.open(depth_name) as image:
                depth = np.asarray(image, dtype=np.float32) * np.float32(0.001)
            if depth.shape != size[::-1]:
                depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
            return depth
        return super()._read_depth(folder, depth_name, size)
