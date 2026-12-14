import json

import numpy as np
import pytest
from PIL import Image

from datasets_preprocess import preprocess_dl3dv, preprocess_mapfree
from dust3r.datasets import DL3DV, MapFree


def make_image(path, size=(32, 24)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "red").save(path)


def test_dl3dv_nerf_export_uses_pyramid_intrinsics_and_pose(tmp_path):
    root = tmp_path / "data"
    scene = root / "1K" / "capture"
    frames = []
    for index in (3, 1, 2):
        name = f"frame_{index:05}.png"
        make_image(scene / "images_2" / name)
        pose = np.eye(4)
        pose[0, 3] = index
        frames.append(dict(file_path=f"images/{name}", transform_matrix=pose.tolist()))
    (scene / "transforms.json").write_text(json.dumps(dict(
        w=64, h=48, fl_x=64, fl_y=48, cx=32, cy=24, k1=0.01, camera_model="OPENCV",
        frames=frames,
    )), encoding="utf-8")
    output = tmp_path / "processed"
    index = preprocess_dl3dv.preprocess(root, output, image_size=32, pair_stride=2)
    assert index == output / "all_metadata.npz"
    with np.load(index) as data:
        assert "pairs" not in data.files
        assert len(data["images"]) == 3
        np.testing.assert_allclose(data["intrinsics"][0], [[32, 0, 15.5], [0, 24, 11.5], [0, 0, 1]])
    processed = output / "1K" / "capture"
    assert len(list((processed / "rgb").glob("*.jpg"))) == 3
    camera = processed / "cam" / "000001.npz"
    with np.load(camera) as data:
        assert data["pose"][0, 3] == 2
    stamp = camera.stat().st_mtime_ns
    preprocess_dl3dv.preprocess(root, output, image_size=32, pair_stride=2)
    assert camera.stat().st_mtime_ns == stamp
    camera.unlink()
    preprocess_dl3dv.preprocess(root, output, image_size=32, pair_stride=2)
    assert camera.is_file()
    root.rename(tmp_path / "raw_unavailable")
    dataset = DL3DV(ROOT=output, resolution=(32, 24))
    assert len(dataset) == 1
    first, last = dataset[0]
    assert first["instance"] == "frame_00001.png" and last["instance"] == "frame_00003.png"
    np.testing.assert_array_equal(first["camera_pose"][:3, :3], np.diag([1, -1, -1]))
    assert last["camera_pose"][0, 3] == 3
    assert not first["has_depth"] and not first["valid_mask"].any()


def test_dl3dv_dense_colmap_reads_geometric_depth(tmp_path):
    pytest.importorskip("pycolmap")
    dense = tmp_path / "raw" / "capture" / "dense"
    sparse = dense / "sparse"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 32 24 32 24 16 12\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.png\n\n2 1 0 0 0 1 0 0 1 b.png\n\n")
    (sparse / "points3D.txt").touch()
    for image in ("a.png", "b.png"):
        make_image(dense / "images" / image)
        depth_dir = dense / "stereo" / "depth_maps"
        depth_dir.mkdir(parents=True, exist_ok=True)
        with (depth_dir / (image + ".geometric.bin")).open("wb") as stream:
            stream.write(b"32&24&1&")
            np.full((24, 32), 2.5, dtype="<f4").tofile(stream)
    output = tmp_path / "processed"
    preprocess_dl3dv.preprocess(tmp_path / "raw", output, image_size=32, require_depth=True)
    dataset = DL3DV(ROOT=output, resolution=(32, 24))
    first, second = dataset[0]
    assert first["has_depth"]
    np.testing.assert_allclose(first["depthmap"], 2.5)
    np.testing.assert_allclose(second["camera_pose"][:3, 3], [-1, 0, 0])


def test_dl3dv_loader_splits_one_processed_root_by_capture(tmp_path):
    scenes = np.array([f"scene-{i}" for i in range(100)])
    scene_ids = np.repeat(np.arange(len(scenes)), 2)
    np.savez(tmp_path / "all_metadata.npz", scenes=scenes, scene_ids=scene_ids, pair_stride=1,
             images=["a", "b"] * len(scenes), depths=[""] * len(scene_ids),
             instances=["a", "b"] * len(scenes), intrinsics=np.zeros((len(scene_ids), 3, 3)),
             poses=np.zeros((len(scene_ids), 4, 4)))
    preprocess_dl3dv.write_sequence_splits(tmp_path / "all_metadata.npz")
    full = DL3DV(ROOT=tmp_path, resolution=32)
    assert len(full) == len(scenes)
    subsets = []
    for split in ("train", "val", "test"):
        dataset = DL3DV(ROOT=tmp_path, split=split, resolution=32)
        ids = dataset.scene_ids[dataset.pairs]
        assert len(ids) and np.all(ids[:, 0] == ids[:, 1])
        subsets.extend(ids[:, 0])
    assert sorted(subsets) == list(range(len(scenes)))
    manifest = tmp_path / "selected_seqs_val.json"
    selected = json.loads(manifest.read_text())
    scene = next(iter(selected))
    assert selected[scene] == [0, 1]
    manifest.write_text(json.dumps({scene: [0]}))
    assert len(DL3DV(ROOT=tmp_path, split="val", resolution=32)) == 0


def make_mapfree_scene(root, split, scene_name):
    scene = root / split / scene_name
    names = ("seq0/frame_00000.jpg", "seq1/frame_00004.jpg", "seq1/frame_00009.jpg")
    for name in names:
        make_image(scene / name)
        Image.fromarray(np.full((24, 32), 1750, dtype=np.uint16)).save(
            (scene / name).with_suffix(".dptkitti.png"))
    (scene / "intrinsics.txt").write_text("".join(f"{name} 32 24 16 12 32 24\n" for name in names))
    (scene / "poses.txt").write_text("".join(f"{name} 1 0 0 0 {i} 0 0\n" for i, name in enumerate(names)) +
                                    "seq1/frame_00010.jpg 0 0 0 0 0 0 0\n")
    np.savez(scene / "overlaps.npz",
             idxs=[[0, 0, 1, 4], [0, 0, 1, 4], [0, 0, 1, 9], [0, 0, 1, 10]],
             overlaps=[.5, .5, .1, .9])


@pytest.mark.parametrize("split,count", [("train", 2), ("val", 4)])
def test_mapfree_pairs_depth_and_parallel_output(tmp_path, split, count):
    raw = tmp_path / "raw"
    for name in ("s00000", "s00001"):
        make_mapfree_scene(raw, split, name)
    outputs = [tmp_path / f"workers{n}" for n in (1, 2)]
    first_index, second_index = [
        preprocess_mapfree.preprocess(raw, out, split, image_size=32, workers=n,
                                      depth_suffix="dptkitti", min_overlap=.2, require_depth=True)
        for n, out in zip((1, 2), outputs)]
    with np.load(first_index) as a, np.load(second_index) as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    ds = MapFree(ROOT=outputs[-1], split=split, resolution=(32, 24))
    assert len(ds) == count
    reference, query = ds[0]
    assert reference["scene"] == query["scene"] == "s00000"
    assert (reference["instance"], query["instance"]) == ("seq0/frame_00000.jpg", "seq1/frame_00004.jpg")
    assert query["has_depth"] and query["valid_mask"].all()
    np.testing.assert_allclose(query["depthmap"], 1.75)
    np.testing.assert_allclose(query["camera_pose"][:3, 3], [-1, 0, 0])


def test_mapfree_colmap_only_has_actionable_error(tmp_path):
    (tmp_path / "colmap" / "s00000" / "seq0").mkdir(parents=True)
    with pytest.raises(ValueError, match="COLMAP archive does not contain"):
        preprocess_mapfree.preprocess(tmp_path, tmp_path.parent / "processed", "train")


@pytest.mark.parametrize("link_depth", [False, True])
def test_mapfree_external_mickey_depth(tmp_path, link_depth):
    raw = tmp_path / "raw"
    scene = "s00000"
    make_mapfree_scene(raw, "val", scene)
    source = raw / "val" / scene
    poses = source / "poses.txt"
    ref, query4, query9, unposed = poses.read_text().splitlines()
    poses.write_text("\n".join((ref, query9, unposed, query4)))

    depth_root = tmp_path / "depth" / "val"
    for path in source.glob("*/*.dptkitti.png"):
        destination = depth_root / scene / path.parent.name / path.name.replace("dptkitti", "mickey")
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)

    output = tmp_path / "processed"
    preprocess_mapfree.preprocess(raw, output, "val", image_size=32, workers=1, require_depth=True,
                                  depth_root=depth_root.parent,
                                  link_depth=link_depth)
    dataset = MapFree(ROOT=output / "val", split="val", resolution=(32, 24))
    assert len(dataset) == 2
    views = dataset[0]
    assert views[1]["instance"] == "seq1/frame_00004.jpg"
    np.testing.assert_allclose(views[1]["depthmap"], 1.75)
