from argparse import Namespace
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image

from datasets_preprocessed.fill_dl3dv_depth import backfill
from dust3r.datasets.dl3dv import DL3DV


def test_recover_index_and_fill_depth_by_original_frame_name(tmp_path):
    root = tmp_path / "processed"
    archives = tmp_path / "archives"
    archives.mkdir()
    for scene in ("a" * 64, "b" * 64):
        folder = root / scene
        (folder / "rgb").mkdir(parents=True)
        images = ["rgb/000000.jpg", "rgb/000001.jpg"]
        instances = ["frame_00009.png", "frame_00002.png"]
        for name in images:
            Image.new("RGB", (16, 12)).save(folder / name)
        K = np.array([[16, 0, 7.5], [0, 16, 5.5], [0, 0, 1.]])
        np.savez(folder / "scene_metadata.npz", images=images, instances=instances,
                 depths=["", ""], intrinsics=np.repeat(K[None], 2, axis=0),
                 poses=np.repeat(np.eye(4)[None], 2, axis=0))
        (folder / "transforms.json").write_text(json.dumps(dict(
            w=32, h=24, fl_x=32, fl_y=32, cx=16, cy=12, k1=.1,
            frames=[{"file_path": f"images/{name}"} for name in instances],
        )))
        with ZipFile(archives / f"{scene}.zip", "w") as archive:
            for name, value in (("frame_00002", 2.), ("frame_00009", 9.)):
                depth = np.full((24, 32), value, dtype=np.float32)
                depth[:, :16] = (value / 7)
                depth[:, 12:16] = np.nan
                stream = BytesIO()
                np.save(stream, depth)
                archive.writestr(f"dense/depth_da3/{name}.npy", stream.getvalue())

    args = Namespace(root=root, archives=archives, raw_root=None, workers=2,
                     max_scenes=None, pair_stride=1, splits_only=False, assume_rectified=False)
    assert backfill(args) == 0
    sequence_sets = [json.loads((root / f"selected_seqs_{split}.json").read_text())
                     for split in ("train", "val", "test")]
    assert sorted(scene for split in sequence_sets for scene in split) == ["a" * 64, "b" * 64]
    dataset = DL3DV(ROOT=root, resolution=(16, 12))
    assert len(dataset) == 2
    for row, value in enumerate((9., 2.)):
        folder = root / dataset.scenes[0]
        restored = dataset._read_depth(folder, dataset.depths[row], (16, 12))
        assert restored.dtype == np.float32
        assert restored.max() == value and (restored == 0).any()
        np.testing.assert_allclose(restored[6, 4], value / 7, atol=value / 65535)
    stamps = {p: p.stat().st_mtime_ns for p in root.glob("*/depth/*.png")}
    assert len(stamps) == 4
    assert backfill(args) == 0
    assert stamps == {p: p.stat().st_mtime_ns for p in stamps}
