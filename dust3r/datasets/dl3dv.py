"""Dataset adapter for preprocessed DL3DV-10K."""

import json

import numpy as np
from PIL import Image

from dust3r.datasets.base.posed_pairs import PosedPairs


class DL3DV(PosedPairs):
    """Sample two views within one capture from the processed sequence splits."""

    def __init__(self, *, ROOT, split=None, **kwargs):
        if split not in (None, "train", "val", "test"):
            raise ValueError("DL3DV split must be None, train, val, or test")
        super().__init__(ROOT=ROOT, split=split, **kwargs)

    def _dataset_root(self, root, split):
        self._shared_root = (root / "all_metadata.npz").is_file()
        return root if self._shared_root else root / (split or "train")

    def _load_pairs(self, metadata):
        if "pairs" in metadata:  # Older DL3DV exports stored pairs explicitly.
            pairs = super()._load_pairs(metadata)
        else:
            stride = int(metadata["pair_stride"])
            first = np.arange(max(0, len(self.scene_ids) - stride), dtype=np.int32)
            second = first + stride
            same_scene = self.scene_ids[first] == self.scene_ids[second]
            pairs = np.column_stack((first[same_scene], second[same_scene]))
        if self._shared_root and self.split is not None:
            manifest = self.root / f"selected_seqs_{self.split}.json"
            if not manifest.is_file():
                raise FileNotFoundError(f"{manifest} is missing; rerun DL3DV preprocessing to write the sequence splits.")
            with manifest.open(encoding="utf-8") as stream:
                sequences = json.load(stream)
            counts = np.bincount(self.scene_ids, minlength=len(self.scenes))
            starts = np.cumsum(counts) - counts
            selected = np.zeros(len(self.scene_ids), dtype=bool)
            for scene_id, name in enumerate(self.scenes):
                frames = np.asarray(sequences.get(name, []), dtype=np.intp)
                if np.any((frames < 0) | (frames >= counts[scene_id])):
                    raise ValueError(f"Invalid frame number for {name} in {manifest}")
                selected[starts[scene_id] + frames] = True
            pairs = pairs[selected[pairs].all(axis=1)]
        return pairs

    def _read_depth(self, folder, depth_name, size):
        if not depth_name.endswith(".da3.png"):
            return super()._read_depth(folder, depth_name, size)
        with Image.open(folder / depth_name) as image:
            if image.size != size:
                raise ValueError(f"DA3 depth size {image.size} does not match RGB size {size}: {folder / depth_name}")
            depth = np.asarray(image, dtype=np.float32)
            maximum = float(image.info["maximum_depth"])
        return (depth / 65535) * maximum
