from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
GAZEBO_ROOT = ROOT / "data" / "chair2_gazebo_processed"
SEQUENCE_ROOT = GAZEBO_ROOT / "chair_2" / "chair_2_seq000"
TARGET_SIZE = (64, 48)


@pytest.mark.parametrize("position_mode", ["G-Ray", "RayRoPE", "G-Ray+RayRoPE"])
def test_legacy_model_checkpoint_selects_matching_backbone(tmp_path, position_mode):
    from dust3r.ray_model import AsymmetricCroCo3DRayStereo

    options = dict(
        img_size=(16, 16), patch_size=8, enc_embed_dim=48, dec_embed_dim=48,
        enc_depth=1, dec_depth=1, enc_num_heads=2, dec_num_heads=2,
        landscape_only=False, pos_embed=position_mode,
    )
    model = AsymmetricCroCo3DRayStereo(**options).eval()
    spec = ", ".join(f"{key}={value!r}" for key, value in options.items())
    checkpoint = tmp_path / "legacy.pth"
    torch.save({
        "args": Namespace(model=f"AsymmetricCroCo3DStereo({spec})"),
        "model": model.state_dict(),
    }, checkpoint)
    restored = AsymmetricCroCo3DRayStereo.from_pretrained(checkpoint).eval()
    assert type(restored) is AsymmetricCroCo3DRayStereo
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    views = [
        {"img": torch.randn(1, 3, 16, 16), "instance": [str(index)]}
        for index in range(2)
    ]
    for view in views:
        view["camera_intrinsics"] = torch.tensor([[[16., 0., 8.], [0., 16., 8.], [0., 0., 1.]]])
        view["camera_pose"] = torch.eye(4).unsqueeze(0)
    with torch.no_grad():
        expected = model(*views)
        actual = restored(*views)
    for expected_view, actual_view in zip(expected, actual):
        torch.testing.assert_close(actual_view, expected_view)


def _load_gazebo_view(frame_index):
    image_path = SEQUENCE_ROOT / "images" / f"frame{frame_index:06d}.jpg"
    metadata_path = SEQUENCE_ROOT / "images" / f"frame{frame_index:06d}.npz"
    depth_path = SEQUENCE_ROOT / "depths" / f"frame{frame_index:06d}.jpg.geometric.png"
    mask_path = SEQUENCE_ROOT / "masks" / f"frame{frame_index:06d}.png"

    image = Image.open(image_path).convert("RGB")
    original_width, original_height = image.size
    target_width, target_height = TARGET_SIZE
    image = image.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    image_tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()
    image_tensor = (image_tensor / 127.5 - 1.0).unsqueeze(0)

    with np.load(metadata_path) as metadata:
        intrinsics = metadata["camera_intrinsics"].astype(np.float32).copy()
        camera_pose = metadata["camera_pose"].astype(np.float32).copy()
        maximum_depth = float(metadata["maximum_depth"])

    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if depth is None or mask is None:
        raise FileNotFoundError(f"Missing depth or mask data for frame {frame_index}")
    depth = depth.astype(np.float32) / 65535.0 * maximum_depth
    mask = mask.astype(np.float32) / 255.0 > 0.1
    depth[~mask] = 0.0
    depth = cv2.resize(depth, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

    intrinsics[0, :] *= target_width / original_width
    intrinsics[1, :] *= target_height / original_height
    from dust3r.utils.geometry import depthmap_to_absolute_camera_coordinates

    pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(
        depth, intrinsics, camera_pose
    )
    if not valid_mask.any():
        raise ValueError(f"No valid depth pixels for frame {frame_index}")

    return {
        "img": image_tensor,
        "true_shape": torch.tensor([[target_height, target_width]], dtype=torch.int32),
        "camera_intrinsics": torch.from_numpy(intrinsics[None]),
        "camera_pose": torch.from_numpy(camera_pose[None]),
        "pts3d": torch.from_numpy(pts3d[None]),
        "valid_mask": torch.from_numpy(valid_mask[None]),
        "instance": [f"frame{frame_index:06d}"],
    }


@pytest.mark.parametrize("position_mode", ["G-Ray", "RayRoPE", "G-Ray+RayRoPE"])
def test_gazebo_ray_mode_training_step_and_inference(position_mode):
    if not SEQUENCE_ROOT.is_dir():
        pytest.skip(f"Gazebo test dataset is not available at {GAZEBO_ROOT}")

    from dust3r.inference import inference, loss_of_one_batch
    from dust3r.losses import ConfLoss, L21, Regr3D
    from dust3r.ray_model import AsymmetricCroCo3DRayStereo

    device = torch.device("cpu")
    model = AsymmetricCroCo3DRayStereo(
        img_size=TARGET_SIZE[::-1],
        patch_size=8,
        enc_embed_dim=48,
        enc_depth=1,
        enc_num_heads=2,
        dec_embed_dim=48,
        dec_depth=1,
        dec_num_heads=2,
        patch_embed_cls="PatchEmbedDust3R",
        pos_embed=position_mode,
        head_type="linear",
        landscape_only=False,
    ).to(device)
    criterion = ConfLoss(Regr3D(L21, norm_mode="avg_dis"), alpha=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    batch = (_load_gazebo_view(0), _load_gazebo_view(5))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    training_result = loss_of_one_batch(batch, model, criterion, device, symmetrize_batch=True)
    loss, _ = training_result["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    head_weight = model.downstream_head1.proj.weight
    assert head_weight.grad is not None
    assert torch.isfinite(head_weight.grad).all()
    weight_before_step = head_weight.detach().clone()
    optimizer.step()
    assert not torch.equal(weight_before_step, head_weight.detach())

    model.eval()
    prediction = inference([batch], model, device, batch_size=1, verbose=False)
    assert torch.isfinite(prediction["pred1"]["pts3d"]).all()
    assert torch.isfinite(prediction["pred2"]["pts3d_in_other_view"]).all()
