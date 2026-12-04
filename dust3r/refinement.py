import torch
import torch.nn as nn
import torch.nn.functional as F

import dust3r.utils.path_to_croco  # noqa: F401
from models.blocks import MultiViewRefinementBlock
from models.ray_position import GRayRayRoPE, GRayRoPE, RayRoPE, ray_angles
from dust3r.utils.geometry import geotrf


def _as_views(value, name):
    if isinstance(value, torch.Tensor):
        if (name in ("images", "pointmaps") and value.ndim == 3) or (
                name == "confidences" and value.ndim == 2):
            return [value]
        if (name in ("images", "pointmaps") and value.ndim == 4) or (
                name == "confidences" and value.ndim == 3):
            return list(value.unbind(0))
        raise ValueError(f"{name} has an unsupported tensor shape: {tuple(value.shape)}")
    return list(value)


def _image_to_chw(image, device):
    image = torch.as_tensor(image, dtype=torch.float32, device=device)
    if image.ndim != 3:
        raise ValueError("each refinement image must have three dimensions")
    if image.shape[-1] == 3:
        return image.permute(2, 0, 1)
    if image.shape[0] == 3:
        return image
    raise ValueError("each refinement image must be RGB")


def _pointmap_to_hwc(pointmap, device):
    pointmap = torch.as_tensor(pointmap, dtype=torch.float32, device=device)
    if pointmap.ndim != 3:
        raise ValueError("each pointmap must have shape (height, width, 3)")
    if pointmap.shape[-1] == 3:
        return pointmap
    if pointmap.shape[0] == 3:
        return pointmap.permute(1, 2, 0)
    raise ValueError("each pointmap must have three coordinates per pixel")


def _confidence_to_hw(confidence, height, width, device):
    confidence = torch.as_tensor(confidence, dtype=torch.float32, device=device)
    if confidence.ndim == 3 and confidence.shape[0] == 1:
        confidence = confidence.squeeze(0)
    elif confidence.ndim == 3 and confidence.shape[-1] == 1:
        confidence = confidence.squeeze(-1)
    if confidence.shape != (height, width):
        raise ValueError("confidence maps must match their pointmap resolution")
    return confidence


class MultiViewPointRefinement(nn.Module):
    def __init__(self, positional_encoding="G-Ray", patch_size=16,
                 embed_dim=192, num_heads=8, depth=4, mlp_ratio=4.0,
                 drop=0.0, attn_drop=0.0):
        super().__init__()
        if positional_encoding not in ("G-Ray", "RayRoPE", "G-Ray+RayRoPE"):
            raise ValueError(
                "positional_encoding must be 'G-Ray', 'RayRoPE', or 'G-Ray+RayRoPE'"
            )
        if patch_size <= 0 or depth <= 0:
            raise ValueError("patch_size and depth must be positive")

        self.positional_encoding = positional_encoding
        self.patch_size = patch_size
        self.ray_rope = (
            RayRoPE()
            if positional_encoding in ("RayRoPE", "G-Ray+RayRoPE")
            else None
        )
        self.patch_embed = nn.Conv2d(
            8, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        if positional_encoding == "G-Ray":
            position_encoder = GRayRoPE()
        elif positional_encoding == "RayRoPE":
            position_encoder = RayRoPE()
        else:
            position_encoder = GRayRayRoPE()
        self.blocks = nn.ModuleList([
            MultiViewRefinementBlock(
                embed_dim,
                num_heads,
                position_encoder,
                mlp_ratio=mlp_ratio,
                drop=drop,
                attn_drop=attn_drop,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.point_delta_head = nn.Linear(
            embed_dim, patch_size * patch_size * 3
        )
        nn.init.zeros_(self.point_delta_head.weight)
        nn.init.zeros_(self.point_delta_head.bias)

    def forward(self, images, pointmaps, confidences, intrinsics, camera_to_world):
        device = self.patch_embed.weight.device
        images = _as_views(images, "images")
        pointmaps = _as_views(pointmaps, "pointmaps")
        confidences = _as_views(confidences, "confidences")
        intrinsics = torch.as_tensor(intrinsics, dtype=torch.float32, device=device)
        camera_to_world = torch.as_tensor(
            camera_to_world, dtype=torch.float32, device=device
        )
        if intrinsics.ndim == 2:
            intrinsics = intrinsics.unsqueeze(0)
        if camera_to_world.ndim == 2:
            camera_to_world = camera_to_world.unsqueeze(0)

        num_views = len(images)
        if not (num_views and len(pointmaps) == len(confidences) == num_views):
            raise ValueError("images, pointmaps, and confidences must align by view")
        if intrinsics.shape != (num_views, 3, 3):
            raise ValueError("intrinsics must have shape (num_views, 3, 3)")
        if camera_to_world.shape != (num_views, 4, 4):
            raise ValueError("camera_to_world must have shape (num_views, 4, 4)")
        if not torch.isfinite(intrinsics).all() or not torch.isfinite(camera_to_world).all():
            raise ValueError("camera intrinsics and poses must be finite")

        tokens, positions, contexts, original_points, valid_pixels = [], [], [], [], []
        patch = self.patch_size
        for index, (image, pointmap, confidence) in enumerate(
                zip(images, pointmaps, confidences)):
            image = _image_to_chw(image, device)
            pointmap = _pointmap_to_hwc(pointmap, device)
            height, width = pointmap.shape[:2]
            if image.shape[1:] != (height, width):
                raise ValueError("each image and pointmap must have the same resolution")
            if height % patch or width % patch:
                raise ValueError("image dimensions must be divisible by patch_size")

            confidence = _confidence_to_hw(confidence, height, width, device)
            valid = torch.isfinite(pointmap).all(dim=-1) & torch.isfinite(confidence)
            clean_points = torch.nan_to_num(pointmap)
            clean_confidence = torch.nan_to_num(confidence).clamp_min(0)
            clean_confidence = clean_confidence / clean_confidence.mean().clamp_min(1e-6)
            features = torch.cat((
                torch.nan_to_num(image),
                clean_points.permute(2, 0, 1),
                torch.log1p(clean_confidence).unsqueeze(0),
                valid.to(torch.float32).unsqueeze(0),
            ), dim=0)

            patch_features = self.patch_embed(features.unsqueeze(0))
            grid_height, grid_width = patch_features.shape[-2:]
            rows, cols = torch.meshgrid(
                torch.arange(grid_height, device=device),
                torch.arange(grid_width, device=device),
                indexing="ij",
            )
            patch_positions = torch.stack((rows, cols), dim=-1).reshape(1, -1, 2)
            if self.positional_encoding in ("G-Ray", "G-Ray+RayRoPE"):
                position = ray_angles(
                    patch_positions, intrinsics[index:index + 1],
                    patch_size=(patch, patch),
                )
            else:
                position = patch_positions
            if self.positional_encoding in ("RayRoPE", "G-Ray+RayRoPE"):
                context = self.ray_rope.make_context(
                    intrinsics[index:index + 1],
                    torch.linalg.inv(camera_to_world[index:index + 1]),
                    patch_positions,
                    (patch, patch),
                )
            else:
                context = None

            tokens.append(patch_features.flatten(2).transpose(1, 2))
            positions.append(position)
            contexts.append(context)
            original_points.append(pointmap)
            valid_pixels.append(valid)

        for block in self.blocks:
            tokens = [
                block(
                    tokens[query_index],
                    positions[query_index],
                    contexts[query_index],
                    tokens,
                    positions,
                    contexts,
                )
                for query_index in range(num_views)
            ]

        refined_pointmaps = []
        for index, features in enumerate(tokens):
            height, width = original_points[index].shape[:2]
            grid_height, grid_width = height // patch, width // patch
            delta = self.point_delta_head(self.norm(features))
            delta = delta.reshape(1, grid_height, grid_width, patch, patch, 3)
            delta = delta.permute(0, 1, 3, 2, 4, 5).reshape(
                1, height, width, 3
            )[0]
            refined = original_points[index] + delta
            refined_pointmaps.append(torch.where(
                valid_pixels[index][..., None], refined, original_points[index]
            ))
        return refined_pointmaps


def refine_scene(scene, refiner):
    if scene.imgs is None:
        raise ValueError("scene refinement requires the aligned scene images")
    return refiner(
        scene.imgs,
        [pointmap.detach() for pointmap in scene.get_pts3d()],
        [confidence.detach() for confidence in scene.get_conf(mode="id")],
        scene.get_intrinsics().detach(),
        scene.get_im_poses().detach(),
    )


def align_ground_truth_pointmaps(scene_pointmaps, ground_truth_pointmaps,
                                 ground_truth_camera_to_world,
                                 scene_camera_to_world, valid_masks=None):
    num_views = len(scene_pointmaps)
    if not (num_views and len(ground_truth_pointmaps)
            == len(ground_truth_camera_to_world) == num_views):
        raise ValueError("pointmaps and camera poses must align by view")
    if valid_masks is not None and len(valid_masks) != num_views:
        raise ValueError("valid_masks must align with the pointmaps")

    scene_poses = torch.as_tensor(scene_camera_to_world, dtype=torch.float32)
    if scene_poses.shape != (num_views, 4, 4):
        raise ValueError("scene_camera_to_world must have shape (num_views, 4, 4)")

    scene_local, target_local, masks = [], [], []
    for index in range(num_views):
        scene_points = torch.as_tensor(scene_pointmaps[index], dtype=torch.float32)
        target_points = torch.as_tensor(
            ground_truth_pointmaps[index], dtype=torch.float32,
            device=scene_points.device,
        )
        scene_pose = scene_poses[index].to(scene_points.device)
        target_pose = torch.as_tensor(
            ground_truth_camera_to_world[index], dtype=torch.float32,
            device=scene_points.device,
        )
        if target_pose.ndim == 3 and target_pose.shape[0] == 1:
            target_pose = target_pose.squeeze(0)
        if scene_points.shape != target_points.shape or scene_points.shape[-1] != 3:
            raise ValueError("scene and ground-truth pointmaps must match in shape")
        if target_pose.shape != (4, 4):
            raise ValueError("each ground-truth camera pose must have shape (4, 4)")

        estimated_local = geotrf(torch.linalg.inv(scene_pose), scene_points)
        target_camera = geotrf(torch.linalg.inv(target_pose), target_points)
        valid = (
            torch.isfinite(estimated_local).all(dim=-1)
            & torch.isfinite(target_camera).all(dim=-1)
        )
        if valid_masks is not None:
            valid &= torch.as_tensor(
                valid_masks[index], dtype=torch.bool, device=scene_points.device
            )
        if not valid.any():
            raise ValueError(f"view {index} has no valid ground-truth points")
        scene_local.append(estimated_local)
        target_local.append(target_camera)
        masks.append(valid)

    scale_num = sum(
        (estimated[valid] * target[valid]).sum()
        for estimated, target, valid in zip(scene_local, target_local, masks)
    )
    scale_den = sum(
        target[valid].square().sum()
        for target, valid in zip(target_local, masks)
    )
    scale = scale_num / scale_den.clamp_min(1e-8)
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("could not align ground-truth points to the optimized scene scale")

    return [
        geotrf(scene_poses[index].to(target.device), target * scale)
        for index, target in enumerate(target_local)
    ]


def supervised_pointmap_loss(refined_pointmaps, target_pointmaps, valid_masks):
    num_views = len(refined_pointmaps)
    if not num_views or len(target_pointmaps) != num_views or len(valid_masks) != num_views:
        raise ValueError("predictions, targets, and masks must align by view")

    total_error = None
    total_points = 0
    for index, (prediction, target, valid_mask) in enumerate(
            zip(refined_pointmaps, target_pointmaps, valid_masks)):
        target = torch.as_tensor(
            target, dtype=prediction.dtype, device=prediction.device
        )
        valid = torch.as_tensor(
            valid_mask, dtype=torch.bool, device=prediction.device
        ).clone()
        if prediction.shape != target.shape or prediction.shape[-1] != 3:
            raise ValueError("refined and target pointmaps must have matching (H, W, 3) shapes")
        valid &= torch.isfinite(prediction).all(dim=-1) & torch.isfinite(target).all(dim=-1)
        if not valid.any():
            raise ValueError(f"view {index} has no valid points for refinement loss")
        error = F.smooth_l1_loss(prediction[valid], target[valid], reduction="sum")
        total_error = error if total_error is None else total_error + error
        total_points += int(valid.sum()) * 3
    return total_error / total_points
