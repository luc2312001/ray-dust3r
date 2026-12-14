import gzip
import json

import numpy as np
import pytest
from PIL import Image

from datasets_preprocess.preprocess_dynamic_replica import camera_parameters, main, preprocess_split
from dust3r.datasets import DynamicReplica


def viewpoint(camera="left"):
    return dict(R=np.eye(3).tolist(), T=[0 if camera == "left" else 0.2, 0, 0],
                focal_length=[2, 2], principal_point=[0, 0], intrinsics_format="ndc_isotropic")


def make_split(root, scenes, *, missing_right=False, missing_depth=False):
    source = root / "export" / "valid"
    source.mkdir(parents=True)
    annotations = []
    for scene, numbers in scenes.items():
        for number in numbers:
            for camera in ("left", "right"):
                folder = source / f"{scene}_{camera}"
                folder.mkdir(exist_ok=True)
                image_path = folder / f"{number}_rgb.png"
                depth_path = folder / f"{number}_depth.png"
                annotations.append(dict(
                    sequence_name=scene, frame_number=number, camera_name=camera,
                    image=dict(path=image_path.relative_to(source).as_posix(), size=[24, 32]),
                    depth=dict(path=depth_path.relative_to(source).as_posix(), scale_adjustment=2.0),
                    viewpoint=viewpoint(camera),
                ))
                if camera == "right" and missing_right:
                    continue
                Image.new("RGB", (32, 24), "red").save(image_path)
                if not missing_depth:
                    depth = np.full((24, 32), 1.5, dtype=np.float16)
                    depth[0, 0], depth[0, 1], depth[0, 2] = np.nan, np.inf, -1
                    Image.fromarray(depth.view(np.uint16)).save(depth_path)
    with gzip.open(source / "frame_annotations_valid.jgz", "wt", encoding="utf-8") as stream:
        json.dump(annotations[::-1], stream)
    return source


@pytest.mark.parametrize("intrinsics_format, expected", [
    ("ndc_isotropic", (48, 72, 20, 30)),
    ("ndc_norm_image_bounds", (64, 72, 16, 30)),
])
def test_camera_conversion(intrinsics_format, expected):
    rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    annotation = dict(R=rotation, T=[1, 2, 3], focal_length=[2, 3],
                      principal_point=[0.5, -0.25], intrinsics_format=intrinsics_format)
    intrinsics, pose = camera_parameters(annotation, (48, 64))
    np.testing.assert_allclose(intrinsics[[0, 1, 0, 1], [0, 1, 2, 2]], expected)
    world = np.array([4, -1, 5])
    camera = (world @ rotation + annotation["T"]) * [-1, -1, 1]
    np.testing.assert_allclose(pose @ np.r_[camera, 1], np.r_[world, 1])


def test_stereo_index_and_adapter(tmp_path):
    raw = tmp_path / "raw"
    make_split(raw, {"scene": [2, 0, 1]})
    output = tmp_path / "processed"
    main(["--dynamic_replica_dir", str(raw), "--output_dir", str(output), "--split", "valid"])
    raw.rename(tmp_path / "raw_unavailable")
    processed = output / "valid" / "scene" / "left"
    assert (processed / "rgb" / "000000.png").is_file()
    assert (processed / "depth" / "000000.npy").is_file()
    with np.load(processed / "cam" / "000000.npz") as camera:
        assert camera["pose"].shape == (4, 4)
    dataset = DynamicReplica(ROOT=output, split="val", resolution=(32, 24))
    assert len(dataset) == 3
    left, right = dataset[0]
    assert [left["camera"], right["camera"]] == ["left", "right"]
    assert left["frame_number"] == right["frame_number"] == 0
    assert left["img"].shape == (3, 24, 32)
    assert left["has_depth"] and right["has_depth"]
    np.testing.assert_array_equal(left["depthmap"][0, :3], [0, 0, 0])
    assert not left["valid_mask"][0, :3].any()
    np.testing.assert_array_equal(left["depthmap"][left["valid_mask"]], 3.0)
    np.testing.assert_allclose(right["camera_pose"][:3, 3], [-0.2, 0, 0])
    np.testing.assert_allclose(left["camera_intrinsics"], [[24, 0, 16], [0, 24, 12], [0, 0, 1]])


def test_left_only_temporal_pairs_do_not_cross_gaps_or_scenes(tmp_path):
    raw = tmp_path / "raw"
    source = make_split(raw, {"a": [0, 2, 3], "b": [4, 5]}, missing_right=True, missing_depth=True)
    output = tmp_path / "processed"
    with pytest.raises(FileNotFoundError, match="_right"):
        preprocess_split(raw, output, "valid")
    with pytest.raises(FileNotFoundError, match="Missing depth"):
        preprocess_split(raw, output, "valid", pair_mode="temporal")
    assert not output.exists()

    preprocess_split(raw, output, "valid", pair_mode="temporal", allow_missing_depth=True)
    dataset = DynamicReplica(ROOT=output, RAW_ROOT=source, split="valid", resolution=(16, 12))
    assert len(dataset) == 2
    for views, (scene, frames) in zip(dataset, [("a", [2, 3]), ("b", [4, 5])]):
        assert [v["frame_number"] for v in views] == frames
        for view in views:
            assert view["scene"] == scene and view["camera"] == "left"
            assert not view["has_depth"]
            assert not view["valid_mask"].any()
            assert view["depthmap"].shape == (12, 16)


@pytest.mark.parametrize("pair_mode", ["stereo", "temporal"])
def test_serial_and_threaded_indices_match(tmp_path, pair_mode):
    raw = tmp_path / "raw"
    make_split(raw, {"a": [0, 1, 2], "b": [2, 3]})
    serial = preprocess_split(raw, tmp_path / "serial", "valid", pair_mode=pair_mode, workers=1)
    parallel = preprocess_split(raw, tmp_path / "parallel", "valid", pair_mode=pair_mode, workers=4)
    with np.load(serial) as expected, np.load(parallel) as actual:
        assert expected.files == actual.files
        for key in expected.files:
            np.testing.assert_array_equal(expected[key], actual[key])


@pytest.mark.parametrize("mode_args", [[], ["--pair-mode", "temporal"]])
def test_cli_accepts_left_only_export_without_depth(tmp_path, mode_args):
    raw = tmp_path / "raw"
    make_split(raw, {"a": [0, 1]}, missing_right=True, missing_depth=True)
    output = tmp_path / "processed"
    args = ["--dynamic_replica_dir", str(raw), "--output_dir", str(output), *mode_args]
    with pytest.warns(UserWarning, match="lack depth"):
        main(args)
    with np.load(output / "valid" / "all_metadata.npz") as data:
        assert data["pair_mode"].item() == "temporal"
        assert "pairs" not in data.files
        assert (data["depth_paths"] == "").all()
    dataset = DynamicReplica(ROOT=output, split="valid", resolution=(16, 12))
    assert len(dataset) == 1
    with pytest.raises(FileNotFoundError, match="Missing depth"):
        main([*args, "--require-depth"])


def test_materializes_optional_flow(tmp_path):
    raw = tmp_path / "raw"
    source = make_split(raw, {"scene": [0]})
    annotations = source / "frame_annotations_valid.jgz"
    with gzip.open(annotations, "rt", encoding="utf-8") as stream:
        records = json.load(stream)
    for field in ("flow_forward", "flow_forward_mask"):
        records[0][field] = {"path": field + ".png"}
        Image.fromarray(np.full((24, 32), 17, dtype=np.uint8)).save(source / (field + ".png"))
    with gzip.open(annotations, "wt", encoding="utf-8") as stream:
        json.dump(records, stream)
    output = tmp_path / "processed"
    preprocess_split(raw, output, "valid", workers=2)
    with np.load(output / "valid" / "scene" / records[0]["camera_name"] / "flow_forward" / "000000.npz") as flow:
        np.testing.assert_array_equal(flow["flow"], np.full((24, 32), 17, dtype=np.uint8))
        np.testing.assert_array_equal(flow["mask"], flow["flow"])


def test_materializes_train_validation_and_test_separately(tmp_path):
    raw = tmp_path / "raw"
    output = tmp_path / "processed"
    for split in ("train", "valid", "test"):
        source = make_split(raw / split, {"scene": [0]})
        (source / "frame_annotations_valid.jgz").rename(source / f"frame_annotations_{split}.jgz")
    main(["--dynamic_replica_dir", str(raw), "--output_dir", str(output),
          "--splits", "train", "valid", "test", "--workers", "2"])
    for split in ("train", "val", "test"):
        dataset = DynamicReplica(ROOT=output, split=split, resolution=(32, 24))
        assert len(dataset) == 1 and dataset[0][0]["has_depth"]
