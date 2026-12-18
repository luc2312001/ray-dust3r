import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "croco"))

from models.ray_blocks import RayAttention
from models.ray_position import GRayRayRoPE, GRayRoPE, RayRoPE, ray_angles


def _calibration(batch_size=1):
    intrinsics = torch.tensor(
        [[24.0, 0.0, 16.0], [0.0, 24.0, 16.0], [0.0, 0.0, 1.0]]
    ).expand(batch_size, -1, -1).clone()
    poses = torch.eye(4).expand(batch_size, -1, -1).clone()
    return intrinsics, poses


def test_g_ray_pinhole_and_ray_map_coordinates_match():
    positions = torch.tensor([[[1, 1], [0, 0]]])
    intrinsics, _ = _calibration()
    intrinsics[:, 0, 2] = 12.0
    intrinsics[:, 1, 2] = 12.0
    from_intrinsics = ray_angles(positions, intrinsics, patch_size=(8, 8))

    rays = torch.tensor([[[0.0, 0.0, 1.0], [-1.0 / 3.0, -1.0 / 3.0, 1.0]]])
    from_map = ray_angles(positions, ray_map=rays, patch_size=(8, 8))
    torch.testing.assert_close(from_intrinsics, from_map)
    torch.testing.assert_close(from_intrinsics[0, 0], torch.zeros(2))

    pixel_map = torch.zeros(1, 16, 16, 3)
    pixel_map[..., 2] = 1.0
    from_pixel_map = ray_angles(
        positions, ray_map=pixel_map, patch_size=(8, 8), image_size=(16, 16)
    )
    torch.testing.assert_close(
        from_pixel_map, torch.zeros_like(from_pixel_map)
    )


def test_g_ray_attention_preserves_shape_and_gradients():
    attention = RayAttention(dim=32, num_heads=4, rope=GRayRoPE())
    features = torch.randn(2, 5, 32, requires_grad=True)
    angles = torch.randn(2, 5, 2)

    output = attention(features, angles)
    assert output.shape == features.shape
    output.square().mean().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_rayrope_relative_coordinates_ignore_global_world_frame():
    rope = RayRoPE()
    intrinsics, poses = _calibration()
    positions = torch.tensor([[[0, 0], [1, 1]]])
    query = rope.make_context(intrinsics, poses, positions, (8, 8))
    key_poses = poses.clone()
    key_poses[:, 0, 3] = 0.25
    key = rope.make_context(intrinsics, key_poses, positions, (8, 8))
    depth = torch.tensor([[[0.0, -1.0], [0.5, 0.25]]])
    coordinates, widths = rope._projected_coordinates(query, key, depth)
    assert coordinates.shape == widths.shape == (1, 2, 12)
    cosine, sine = rope._coefficients(query, key, depth, head_dim=64)
    assert cosine.shape == sine.shape == (1, 2, 2, 12)

    global_transform = torch.eye(4)
    global_transform[:3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    global_transform[0, 3] = 2.0
    global_transform[1, 3] = -1.0
    world_to_new_world = torch.linalg.inv(global_transform)
    query_changed = rope.make_context(
        intrinsics, poses @ world_to_new_world, positions, (8, 8)
    )
    key_changed = rope.make_context(
        intrinsics, key_poses @ world_to_new_world, positions, (8, 8)
    )
    changed_coordinates, changed_widths = rope._projected_coordinates(
        query_changed, key_changed, depth
    )

    torch.testing.assert_close(coordinates, changed_coordinates, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(widths, changed_widths, atol=1e-5, rtol=1e-5)


def test_combined_encoding_replaces_only_projected_direction_with_query_ray_angles():
    combined = GRayRayRoPE(num_rays_per_patch=1)
    ray_rope = RayRoPE(num_rays_per_patch=1)
    key_intrinsics, poses = _calibration()
    query_intrinsics = key_intrinsics.clone()
    query_intrinsics[:, 0, 0] *= 2
    query_intrinsics[:, 0, 2] += 7
    key_poses = poses.clone()
    key_poses[:, 0, 3] = -0.25
    positions = torch.tensor([[[1, 1]]])
    query = combined.make_context(query_intrinsics, poses, positions, (8, 8))
    key = combined.make_context(key_intrinsics, key_poses, positions, (8, 8))
    depth = torch.zeros(1, 1, 2, requires_grad=True)

    coordinates, widths = combined._projected_coordinates(query, key, depth)
    plain_coordinates, plain_widths = ray_rope._projected_coordinates(query, key, depth)
    # The patch center is (12, 12), so its key ray is (-1/6, -1/6, 1).
    # The query-frame camera center is shifted by +0.25 along x.
    endpoint_depths = torch.tensor([-1.0, 1.0]).exp()
    endpoint_angles = torch.stack((
        (0.25 / endpoint_depths - 1 / 6).atan(),
        torch.full_like(endpoint_depths, -1 / 6).atan(),
    ), dim=-1)
    torch.testing.assert_close(coordinates[0, 0, 3:5], endpoint_angles.mean(dim=0))
    torch.testing.assert_close(widths[0, 0, 3:5], (endpoint_angles[1] - endpoint_angles[0]).abs())
    torch.testing.assert_close(coordinates[..., [0, 1, 2, 5]], plain_coordinates[..., [0, 1, 2, 5]])
    torch.testing.assert_close(widths[..., [0, 1, 2, 5]], plain_widths[..., [0, 1, 2, 5]])

    cosine, sine = combined._coefficients(query, key, depth, head_dim=36)
    frequencies = torch.tensor([0.5, 1.5, 4.5])
    phase = frequencies[:, None] * endpoint_angles.mean(dim=0)
    attenuation = torch.sinc(frequencies[:, None] * widths[0, 0, 3:5] / (2 * torch.pi))
    torch.testing.assert_close(cosine[0, 0, :, 3:5], phase.cos() * attenuation)
    torch.testing.assert_close(sine[0, 0, :, 3:5], phase.sin() * attenuation)
    (cosine.sum() + sine.sum()).backward()
    assert torch.isfinite(depth.grad).all()
