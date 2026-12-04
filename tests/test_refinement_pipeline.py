import numpy as np
import torch
from torch.utils.data import DataLoader

from dust3r.refinement import MultiViewPointRefinement
from dust3r.losses import SupervisedPointRefinementLoss
from train_refinement import (
    SceneRecordDataset,
    _collate_one_scene,
    _run_epoch,
)
from build_refinement_dataset import build_scene_record


def _geometry(num_views=3, height=16, width=16):
    rows, cols = torch.meshgrid(
        torch.arange(height), torch.arange(width), indexing="ij"
    )
    local = torch.stack((
        cols.float() / width,
        rows.float() / height,
        torch.ones_like(rows, dtype=torch.float32),
    ), dim=-1)
    poses = torch.eye(4).repeat(num_views, 1, 1)
    for index in range(num_views):
        poses[index, 0, 3] = index * 0.2
    # Points are converted from camera-local scale 2 into the common scene frame.
    from dust3r.utils.geometry import geotrf
    points = [geotrf(poses[index], local * 2) for index in range(num_views)]
    images = [torch.rand(3, height, width) for _ in range(num_views)]
    confidences = [torch.ones(height, width) for _ in range(num_views)]
    intrinsics = torch.stack([
        torch.tensor([[12., 0., width / 2], [0., 12., height / 2], [0., 0., 1.]])
        for _ in range(num_views)
    ])
    return local, points, images, confidences, intrinsics, poses


def _record():
    local, points, images, confidences, intrinsics, poses = _geometry()
    return {
        "images": images,
        "pointmaps": points,
        "confidences": confidences,
        "intrinsics": intrinsics,
        "camera_to_world": poses,
        "ground_truth_pointmaps": [
            local + torch.tensor([0.1, 0.0, 0.0]) for _ in points
        ],
        "ground_truth_camera_to_world": poses.clone(),
        "valid_masks": [torch.ones(local.shape[:2], dtype=torch.bool) for _ in points],
    }


def test_training_loop_updates_refinement_head():
    record = _record()
    model = MultiViewPointRefinement(
        positional_encoding="G-Ray+RayRoPE", patch_size=8,
        embed_dim=96, num_heads=4, depth=1,
    )
    loader = DataLoader([record], batch_size=1, collate_fn=_collate_one_scene)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    head_before = model.point_delta_head.weight.detach().clone()

    mean_loss = _run_epoch(
        model, SupervisedPointRefinementLoss(), loader,
        torch.device("cpu"), optimizer,
    )

    assert np.isfinite(mean_loss)
    assert not torch.equal(head_before, model.point_delta_head.weight.detach())


def test_dataset_builder_emits_records_consumed_by_training_dataset(tmp_path, monkeypatch):
    local, points, _, confidences, intrinsics, poses = _geometry()
    optimized_imgs = [np.full((16, 16, 3), 0.5, dtype=np.float32) for _ in points]

    class FakeScene:
        imgs = optimized_imgs

        def compute_global_alignment(self, **kwargs):
            assert kwargs["init"] == "mst"

        def get_pts3d(self):
            return points

        def get_im_poses(self):
            return poses

        def get_conf(self, mode=None):
            assert mode == "id"
            return confidences

    class FakeModel:
        patch_size = 8
        square_ok = False

    monkeypatch.setattr(
        "build_refinement_dataset.load_images",
        lambda paths, **kwargs: [
            {"img": torch.zeros(1, 3, 16, 16), "idx": i}
            for i, _ in enumerate(paths)
        ],
    )
    monkeypatch.setattr("build_refinement_dataset.make_pairs", lambda *args, **kwargs: [object()])
    monkeypatch.setattr("build_refinement_dataset.inference", lambda *args, **kwargs: object())
    monkeypatch.setattr("build_refinement_dataset.global_aligner", lambda *args, **kwargs: FakeScene())

    scene = {
        "name": "tiny_scene",
        "images": ["a.png", "b.png", "c.png"],
        "intrinsics": intrinsics.tolist(),
        "gt_pointmaps": [local.numpy() for _ in points],
        "gt_camera_to_world": poses.tolist(),
    }
    record = build_scene_record(
        scene, 0, FakeModel(), torch.device("cpu"), tmp_path,
        512, "complete", 1, "linear", 0.01, verbose=False,
    )
    torch.save(record, tmp_path / "tiny_scene.pt")

    loaded = SceneRecordDataset(tmp_path)[0]
    assert len(loaded["pointmaps"]) == 3
    assert loaded["images"][0].shape == (16, 16, 3)
    assert loaded["intrinsics"].shape == (3, 3, 3)
    assert loaded["valid_masks"][0].shape == (16, 16)


def test_demo_inference_exports_refined_pointmaps(monkeypatch, tmp_path):
    from dust3r import demo

    _, points, images, confidences, intrinsics, poses = _geometry()
    scene_images = [np.full((16, 16, 3), 0.5, dtype=np.float32) for _ in points]
    captured = {}

    class FakeScene:
        imgs = scene_images
        min_conf_thr = 0
        conf_trf = staticmethod(lambda value: value)

        def get_focals(self):
            return torch.ones(3)

        def get_im_poses(self):
            return poses

        def get_pts3d(self):
            return points

        def get_masks(self):
            return [torch.ones(16, 16, dtype=torch.bool) for _ in points]

        def get_conf(self, mode=None):
            return confidences

        def get_intrinsics(self):
            return intrinsics

    class OffsetRefiner(torch.nn.Module):
        def forward(self, image_views, point_views, confidence_views, Ks, c2w):
            return [point + 0.25 for point in point_views]

    def capture_export(outdir, imgs, pts3d, masks, focals, cameras, **kwargs):
        captured["points"] = pts3d
        return str(tmp_path / "scene.glb")

    monkeypatch.setattr(demo, "_convert_scene_output_to_glb", capture_export)
    output = demo.get_3D_model_from_scene(
        str(tmp_path), True, FakeScene(), refiner=OffsetRefiner()
    )

    assert output.endswith("scene.glb")
    for actual, source in zip(captured["points"], points):
        np.testing.assert_allclose(actual, source.numpy() + 0.25)
