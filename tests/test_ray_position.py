import sys
from pathlib import Path

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "croco"))

from models.blocks import Attention
from models.croco import CroCoNet
from models.ray_position import GRayRayRoPE, GRayRoPE, RayRoPE, ray_angles
from dust3r.model import AsymmetricCroCo3DStereo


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
    attention = Attention(dim=32, num_heads=4, rope=GRayRoPE())
    features = torch.randn(2, 5, 32, requires_grad=True)
    angles = torch.randn(2, 5, 2)

    output = attention(features, angles)
    assert output.shape == features.shape
    output.square().mean().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_g_ray_model_accepts_flattened_ray_maps():
    model = CroCoNet(
        img_size=16,
        patch_size=8,
        enc_embed_dim=24,
        enc_depth=1,
        enc_num_heads=2,
        dec_embed_dim=24,
        dec_depth=1,
        dec_num_heads=2,
        pos_embed="G-Ray",
    )
    image = torch.randn(1, 3, 16, 16)
    rays = torch.zeros(1, 2, 4, 3)
    rays[..., 2] = 1.0
    prediction, _, _ = model(image, image, ray_maps=rays)
    assert prediction.shape == (1, 4, 8 * 8 * 3)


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


def test_combined_encoding_applies_inverse_transforms_in_reverse_order():
    combined = GRayRayRoPE()
    g_ray = GRayRoPE()
    ray_rope = RayRoPE()
    intrinsics, poses = _calibration()
    key_poses = poses.clone()
    key_poses[:, 0, 3] = 0.2
    positions = torch.tensor([[[0, 0], [1, 1]]])
    query_context = combined.make_context(intrinsics, poses, positions, (8, 8))
    key_context = combined.make_context(intrinsics, key_poses, positions, (8, 8))
    query_angles = ray_angles(positions, intrinsics, patch_size=(8, 8))
    key_angles = ray_angles(positions, intrinsics, patch_size=(8, 8))
    q, k, v = (torch.randn(1, 2, 2, 24) for _ in range(3))
    query_features = torch.randn(1, 2, 48)
    key_features = torch.randn(1, 2, 48)
    depth_q_proj = torch.nn.Linear(48, 2)
    depth_k_proj = torch.nn.Linear(48, 2)

    q_combined, k_combined, v_combined, inverse_combined = combined.apply_attention(
        q, k, v, query_angles, key_angles,
        query_context=query_context,
        key_context=key_context,
        query_features=query_features,
        key_features=key_features,
        depth_q_proj=depth_q_proj,
        depth_k_proj=depth_k_proj,
    )
    q_g, k_g, v_g, inverse_g = g_ray.apply_attention(q, k, v, query_angles, key_angles)
    q_expected, k_expected, v_expected, inverse_ray = ray_rope.apply_attention(
        q_g, k_g, v_g,
        positions, positions,
        query_context=query_context,
        key_context=key_context,
        query_features=query_features,
        key_features=key_features,
        depth_q_proj=depth_q_proj,
        depth_k_proj=depth_k_proj,
    )

    torch.testing.assert_close(q_combined, q_expected)
    torch.testing.assert_close(k_combined, k_expected)
    torch.testing.assert_close(v_combined, v_expected)
    attended = torch.randn_like(q)
    torch.testing.assert_close(
        inverse_combined(attended), inverse_g(inverse_ray(attended))
    )


@pytest.mark.parametrize("position_mode", ["G-Ray", "RayRoPE", "G-Ray+RayRoPE"])
def test_croco_position_mode_forward_backward(position_mode):
    model = CroCoNet(
        img_size=32,
        patch_size=8,
        enc_embed_dim=48,
        enc_depth=1,
        enc_num_heads=2,
        dec_embed_dim=48,
        dec_depth=1,
        dec_num_heads=2,
        mask_ratio=0.25,
        pos_embed=position_mode,
    )
    images = torch.randn(1, 3, 32, 32)
    intrinsics, poses = _calibration()
    intrinsics = intrinsics[:, None].expand(-1, 2, -1, -1)
    poses = poses[:, None].expand(-1, 2, -1, -1).clone()
    poses[:, 1, 0, 3] = 0.2

    output, _, _ = model(
        images,
        images,
        camera_intrinsics=intrinsics,
        world_to_camera=poses if position_mode in ("RayRoPE", "G-Ray+RayRoPE") else None,
    )
    assert output.shape == (1, 16, 8 * 8 * 3)
    assert torch.isfinite(output).all()
    output.mean().backward()

    if position_mode in ("RayRoPE", "G-Ray+RayRoPE"):
        predictor = model.dec_blocks[0].cross_attn.depth_proj_q
        assert predictor.weight.grad is not None
        assert torch.isfinite(predictor.weight.grad).all()


def test_ray_modes_report_missing_calibration():
    model = CroCoNet(
        img_size=16,
        patch_size=8,
        enc_embed_dim=24,
        enc_depth=1,
        enc_num_heads=2,
        dec_embed_dim=24,
        dec_depth=1,
        dec_num_heads=2,
        pos_embed="RayRoPE",
    )
    image = torch.randn(1, 3, 16, 16)
    with pytest.raises(ValueError, match="pixel-space intrinsics"):
        model(image, image)


@pytest.mark.parametrize("position_mode", ["G-Ray", "RayRoPE", "G-Ray+RayRoPE"])
def test_dust3r_ray_position_mode_forward_backward(position_mode):
    model = _dust3r_model(position_mode)
    images1 = torch.randn(2, 3, 16, 16)
    images2 = torch.randn(2, 3, 16, 16)
    intrinsics, poses = _calibration(batch_size=2)
    poses[1, 0, 3] = 0.2
    view1 = {
        "img": images1,
        "true_shape": torch.tensor([[16, 16], [16, 16]]),
        "camera_intrinsics": intrinsics,
        "camera_pose": poses,
        "instance": ["first", "second"],
    }
    view2 = {
        "img": images2,
        "true_shape": torch.tensor([[16, 16], [16, 16]]),
        "camera_intrinsics": intrinsics.flip(0),
        "camera_pose": poses.flip(0),
        "instance": ["second", "first"],
    }

    output1, output2 = model(view1, view2)
    assert output1["pts3d"].shape == (2, 16, 16, 3)
    assert output2["pts3d_in_other_view"].shape == (2, 16, 16, 3)
    loss = output1["pts3d"].square().mean() + output2["pts3d_in_other_view"].square().mean()
    loss.backward()
    if position_mode in ("RayRoPE", "G-Ray+RayRoPE"):
        predictor = model.dec_blocks[0].cross_attn.depth_proj_q
        assert predictor.weight.grad is not None
        assert torch.isfinite(predictor.weight.grad).all()


def _dust3r_model(position_mode, patch_embed_cls="PatchEmbedDust3R"):
    return AsymmetricCroCo3DStereo(
        img_size=(16, 16),
        patch_size=8,
        enc_embed_dim=48,
        enc_depth=1,
        enc_num_heads=2,
        dec_embed_dim=48,
        dec_depth=1,
        dec_num_heads=2,
        pos_embed=position_mode,
        patch_embed_cls=patch_embed_cls,
        landscape_only=False,
    )


@pytest.mark.parametrize(
    ("position_mode", "include_pose", "expected_error"),
    [
        ("G-Ray", False, "G-Ray requires camera intrinsics"),
        ("RayRoPE", False, "camera_pose for both views"),
        ("RayRoPE", True, "pixel-space intrinsics"),
        ("G-Ray+RayRoPE", False, "camera_pose for both views"),
        ("G-Ray+RayRoPE", True, "G-Ray requires camera intrinsics"),
    ],
)
def test_dust3r_ray_modes_report_missing_calibration(position_mode, include_pose, expected_error):
    model = _dust3r_model(position_mode)
    view = {
        "img": torch.randn(1, 3, 16, 16),
        "true_shape": torch.tensor([[16, 16]]),
        "instance": ["view"],
    }
    if include_pose:
        view["camera_pose"] = torch.eye(4)[None]
    with pytest.raises(ValueError, match=expected_error):
        model(view, view)


def test_dust3r_manyar_orients_intrinsics_for_portrait_tokens():
    model = _dust3r_model("G-Ray", patch_embed_cls="ManyAR_PatchEmbed")
    image = torch.randn(2, 3, 16, 16)
    true_shape = torch.tensor([[16, 8], [8, 16]])
    intrinsics = torch.tensor(
        [
            [[12.0, 0.0, 5.0], [0.0, 20.0, 7.0], [0.0, 0.0, 1.0]],
            [[12.0, 0.0, 5.0], [0.0, 20.0, 7.0], [0.0, 0.0, 1.0]],
        ]
    )
    _, grid_pos = model.patch_embed(image, true_shape=true_shape)
    mapped_intrinsics = model._orient_intrinsics(intrinsics, true_shape)
    _, angles, _ = model._encode_image(image, true_shape, intrinsics)
    expected_angles = ray_angles(
        grid_pos, mapped_intrinsics, patch_size=model.patch_embed.patch_size
    )
    torch.testing.assert_close(angles, expected_angles)
