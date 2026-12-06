import json

import numpy as np
import pytest

from evaluation.config import load_config
from evaluation.evaluator import evaluate, prepare_clouds
from evaluation.metrics import (
    absolute_pose_errors, depth_metrics, fuse_depths, reconstruction_metrics, relative_pose_errors,
)
from evaluation.report import save_ply


def camera_poses():
    cameras = np.repeat(np.eye(4)[None], 2, axis=0)
    cameras[1, 0, 3] = 1
    return cameras


def test_depth_masks_thresholds_and_invalid_predictions():
    target = np.array([[1., 1., 1., 0.]])
    predicted = np.array([[1., 1.03, 1.25, np.nan]])
    report = depth_metrics(predicted, target, alignment="none")
    assert report["inlier_1_03_pct"] == pytest.approx(100 / 3)
    assert report["delta_1_25_pct"] == pytest.approx(200 / 3)
    assert depth_metrics(2 * target, target)["abs_rel_pct"] == 0
    predicted[0, 0] = 0
    with pytest.raises(ValueError, match="invalid values"):
        depth_metrics(predicted, target)


def test_relative_pose_baseline_sign_and_failed_localization():
    gt = camera_poses()
    prediction = gt.copy()
    prediction[1, 0, 3] *= -2
    np.testing.assert_allclose(relative_pose_errors(prediction, gt), [[0], [180]])
    np.testing.assert_allclose(relative_pose_errors(prediction, gt, sign_invariant=True), [[0], [0]])
    prediction[1] = prediction[0]
    assert np.isinf(relative_pose_errors(prediction, gt)[1]).all()
    prediction[1] = np.nan
    translation, rotation = absolute_pose_errors(prediction, gt)
    assert translation[0] == rotation[0] == 0
    assert np.isinf(translation[1]) and np.isinf(rotation[1])


def test_confidence_fusion_aligns_scales_and_keeps_missing_pixels():
    depth = np.array([[[1., 2., np.nan]], [[2., 4., np.nan]]])
    confidence = np.array([[[4., 4., 4.]], [[1., 1., 1.]]])
    np.testing.assert_allclose(fuse_depths(depth, confidence), [[1., 2., np.nan]])


def test_precomputed_evaluator_report_and_exports(tmp_path):
    gt = camera_poses()
    depth = np.ones((2, 3, 4))
    np.savez(tmp_path / "scene.npz", rgb=np.zeros((2, 3, 4, 3), dtype=np.uint8),
             depth_gt=depth, depth_pred=depth * 2, poses_gt=gt, poses_pred=gt,
             points_pred=np.array([[0., 0., 0.], [1., 0., 0.]]),
             points_gt=np.array([[0., 0., 0.]]), runtime_seconds=[1., 2.])
    payload = {"tasks": ["multiview_depth", "reconstruction", "relative_pose", "runtime"],
               "dataset": {"type": "npz", "files": ["scene.npz"]}, "output_dir": "out"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    config = load_config(path)
    assert evaluate(config, validate_only=True)
    assert not (tmp_path / "out").exists()
    assert evaluate(config)
    out = tmp_path / "out"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = {row["task"]: row for row in summary["metrics"]}
    assert rows["multiview_depth"]["abs_rel_pct"] == 0
    assert rows["reconstruction"]["accuracy"] == 0.5
    assert rows["reconstruction"]["completeness"] == 0
    assert rows["reconstruction"]["overall"] == 0.25
    assert rows["relative_pose"]["maa_30_pct"] == 100
    assert rows["runtime"]["runtime_seconds"] == 1.5
    assert not summary["errors"]
    assert (out / "report.md").is_file()
    assert (out / "per_record.csv").is_file()
    for name in ("data.npz", "preview.png", "prediction.ply", "ground_truth.ply"):
        assert (out / "0000-scene" / name).is_file()

    np.savez(tmp_path / "scene.npz", depth_gt=depth)
    config["output_dir"] = str(tmp_path / "missing")
    assert not evaluate(config)
    errors = json.loads((tmp_path / "missing" / "summary.json").read_text(encoding="utf-8"))["errors"]
    assert "depth_pred" in errors[0]["error"]


def test_point_cloud_files_score_without_depth_or_poses(tmp_path):
    gt = np.array([[0., 0., 0.], [3., 0., 0.]])
    prediction = np.array([[0., 0., 0.], [1., 0., 0.], [5., 0., 0.]])
    save_ply(tmp_path / "target cloud.ply", gt)
    np.savetxt(tmp_path / "prediction.xyz", prediction)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "tasks": ["reconstruction"], "output_dir": "out",
        "dataset": {"type": "point_clouds",
                    "cloud_pairs": [{"prediction": "prediction.xyz", "ground_truth": "target cloud.ply"}]},
        "metrics": {"cloud_unit": "mm"},
    }), encoding="utf-8")
    config = load_config(config_path)
    assert evaluate(config, validate_only=True)
    assert evaluate(config)
    out = tmp_path / "out"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))["metrics"][0]
    assert summary["accuracy"] == 1
    assert summary["completeness"] == 1
    assert summary["unit"] == "mm"
    with np.load(out / "0000-prediction" / "data.npz") as exported:
        np.testing.assert_array_equal(exported["points_gt"], gt)
        np.testing.assert_array_equal(exported["points_pred_scored"], prediction)


def test_external_cloud_overrides_npz_ground_truth(tmp_path):
    from evaluation.data import records

    external = np.array([[3., 0., 0.]])
    np.save(tmp_path / "sensor.npy", external)
    np.savez(tmp_path / "scene.npz", points_gt=np.zeros((1, 3)))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "tasks": ["reconstruction"], "output_dir": "out",
        "dataset": {"type": "npz", "files": ["scene.npz"], "ground_truth_clouds": {"scene": "sensor.npy"}},
    }), encoding="utf-8")
    config = load_config(config_path)
    _, record = next(records(config["dataset"], 2))
    np.testing.assert_array_equal(record["points_gt"], external)
    record.update(pointmaps_pred=np.array([[[[3., 0., 0.], [0., 0., 0.]]]]),
                  cloud_mask=np.array([[[True, False]]]), valid_mask=np.array([[[False, False]]]))
    pred, gt = prepare_clouds(record, config["metrics"])
    np.testing.assert_array_equal(pred, gt)


def test_reconstruction_uses_directional_query_masks_and_strict_cutoff():
    prediction = [[0., 0., 0.], [11., 0., 0.], [50., 0., 0.]]
    target = [[0., 0., 0.], [10., 0., 0.], [100., 0., 0.]]
    report = reconstruction_metrics(prediction, target, distance_cutoff=40,
                                    accuracy_mask=[True, True, True], completeness_mask=[False, True, True])
    assert report["accuracy_points"] == 2
    assert report["completeness_points"] == 1
    assert report["accuracy"] == 0.5
    assert report["completeness"] == 1
    assert report["overall"] == 0.75


def test_processed_co3d_uses_scene_cloud_and_resizes_calibration(tmp_path):
    import cv2
    from evaluation.data import records

    scene = tmp_path / "category" / "scene"
    for folder in ("images", "depths", "masks"):
        (scene / folder).mkdir(parents=True)
    split = {"category": {"scene": [1, 2]}}
    (tmp_path / "selected_seqs_test.json").write_text(json.dumps(split), encoding="utf-8")
    for frame in ("frame000001", "frame000002"):
        assert cv2.imwrite(str(scene / "images" / f"{frame}.jpg"), np.zeros((4, 8, 3), np.uint8))
        assert cv2.imwrite(str(scene / "depths" / f"{frame}.jpg.geometric.png"),
                           np.full((4, 8), 65535, np.uint16))
        assert cv2.imwrite(str(scene / "masks" / f"{frame}.png"), np.full((4, 8), 255, np.uint8))
        np.savez(scene / "images" / f"{frame}.npz", camera_intrinsics=np.diag([40., 30., 1.]),
                 camera_pose=np.eye(4), maximum_depth=3.)
    cloud = tmp_path / "gt.xyz"
    np.savetxt(cloud, [[0., 0., 3.]])
    config = {"type": "processed_co3d", "root": str(tmp_path), "split": "test", "seed": 0,
              "views": 2, "resolution": [4, 2], "mask_background": True,
              "ground_truth_clouds": {"category/scene": str(cloud)}}
    _, record = next(records(config, 2))
    np.testing.assert_array_equal(record["frame_ids"], [1, 2])
    np.testing.assert_array_equal(record["depth_gt"], np.full((2, 2, 4), 3.))
    np.testing.assert_array_equal(record["intrinsics_gt"][0], np.diag([20., 15., 1.]))
    np.testing.assert_array_equal(record["points_gt"], [[0., 0., 3.]])
