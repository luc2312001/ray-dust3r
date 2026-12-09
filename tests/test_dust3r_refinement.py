import pytest
import torch

from dust3r.refinement import (
    MultiViewPointRefinement,
    align_ground_truth_pointmaps,
    refine_scene,
    supervised_pointmap_loss,
)
from dust3r.utils.geometry import geotrf


def _scene_inputs(device="cpu"):
    images = []
    pointmaps = []
    confidences = []
    intrinsics = []
    for height, width in ((16, 16), (16, 24)):
        rows, cols = torch.meshgrid(
            torch.arange(height), torch.arange(width), indexing="ij"
        )
        pointmaps.append(torch.stack((
            cols.float() / width,
            rows.float() / height,
            torch.ones_like(rows, dtype=torch.float32),
        ), dim=-1).to(device))
        images.append(torch.rand(3, height, width, device=device))
        confidences.append(torch.ones(height, width, device=device))
        intrinsics.append(torch.tensor(
            [[12.0, 0.0, width / 2], [0.0, 12.0, height / 2], [0.0, 0.0, 1.0]],
            device=device,
        ))

    poses = torch.eye(4, device=device).repeat(2, 1, 1)
    poses[1, 0, 3] = 0.2
    return images, pointmaps, confidences, torch.stack(intrinsics), poses


@pytest.mark.parametrize("encoding", ["G-Ray", "RayRoPE", "G-Ray+RayRoPE"])
def test_refinement_is_residual_and_trainable_for_each_ray_encoding(encoding):
    images, pointmaps, confidence, intrinsics, poses = _scene_inputs()
    refiner = MultiViewPointRefinement(
        positional_encoding=encoding,
        patch_size=8,
        embed_dim=96,
        num_heads=4,
        depth=1,
    )

    refined = refiner(images, pointmaps, confidence, intrinsics, poses)
    assert len(refined) == 2
    for output, source in zip(refined, pointmaps):
        assert output.shape == source.shape
        torch.testing.assert_close(output, source)

    targets = [pointmap + 0.05 for pointmap in pointmaps]
    loss = supervised_pointmap_loss(
        refined, targets, [torch.ones_like(mask, dtype=torch.bool) for mask in confidence]
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert refiner.point_delta_head.weight.grad is not None
    assert torch.isfinite(refiner.point_delta_head.weight.grad).all()


@pytest.mark.parametrize("encoding", ["G-Ray", "RayRoPE", "G-Ray+RayRoPE"])
def test_refinement_updates_pointmaps_and_trains_attention(encoding):
    images, pointmaps, confidences, intrinsics, poses = _scene_inputs()
    refiner = MultiViewPointRefinement(
        positional_encoding=encoding,
        patch_size=8,
        embed_dim=96,
        num_heads=4,
        depth=1,
    )
    # The production initialization is intentionally identity-preserving. Use a
    # nonzero prediction head here so the loss can exercise the attention stack.
    with torch.no_grad():
        refiner.point_delta_head.weight.normal_(std=0.01)

    refined = refiner(images, pointmaps, confidences, intrinsics, poses)
    assert len(refined) == len(pointmaps)
    assert all(output.shape == source.shape for output, source in zip(refined, pointmaps))
    assert any(not torch.allclose(output, source)
               for output, source in zip(refined, pointmaps))

    targets = [pointmap + 0.05 for pointmap in pointmaps]
    loss = supervised_pointmap_loss(
        refined, targets,
        [torch.ones_like(confidence, dtype=torch.bool) for confidence in confidences],
    )
    loss.backward()

    for name in ("q_proj.weight", "k_proj.weight", "v_proj.weight"):
        gradient = getattr(refiner.blocks[0], name.split(".")[0]).weight.grad
        assert gradient is not None, f"{encoding} did not backpropagate to {name}"
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


def test_ground_truth_pointmaps_align_to_optimized_scene_frame():
    rows, cols = torch.meshgrid(torch.arange(4), torch.arange(5), indexing="ij")
    points_local = torch.stack((
        cols.float() / 5,
        rows.float() / 4,
        torch.ones_like(rows, dtype=torch.float32),
    ), dim=-1)
    gt_poses = torch.eye(4).repeat(2, 1, 1)
    gt_poses[1, 0, 3] = 0.25
    scene_poses = torch.eye(4).repeat(2, 1, 1)
    scene_poses[1, 0, 3] = 0.5

    gt_pointmaps = [
        geotrf(gt_poses[index], points_local) for index in range(2)
    ]
    scene_pointmaps = [
        geotrf(scene_poses[index], points_local * 2) for index in range(2)
    ]
    targets = align_ground_truth_pointmaps(
        scene_pointmaps, gt_pointmaps, gt_poses, scene_poses
    )

    for target, expected in zip(targets, scene_pointmaps):
        torch.testing.assert_close(target, expected)


def test_refine_scene_uses_optimized_scene_outputs():
    images, pointmaps, confidence, intrinsics, poses = _scene_inputs()

    class Scene:
        imgs = images

        def get_pts3d(self):
            return pointmaps

        def get_conf(self, mode=None):
            assert mode == "id"
            return confidence

        def get_intrinsics(self):
            return intrinsics

        def get_im_poses(self):
            return poses

    refiner = MultiViewPointRefinement(
        positional_encoding="G-Ray", patch_size=8, embed_dim=96,
        num_heads=4, depth=1,
    )
    refined = refine_scene(Scene(), refiner)
    for output, source in zip(refined, pointmaps):
        torch.testing.assert_close(output, source)
