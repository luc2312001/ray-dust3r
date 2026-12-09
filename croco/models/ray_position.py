import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


try:
    from .cugray import ray_angles as _cuda_ray_angles
except ImportError:
    _cuda_ray_angles = None

try:
    from .curayrope import apply_rope as _cuda_apply_rope
except ImportError:
    _cuda_apply_rope = None


@dataclass
class RayPositionContext:
    intrinsics: torch.Tensor
    world_to_camera: torch.Tensor
    positions: torch.Tensor
    patch_size: Tuple[int, int]


def _validate_positions(positions):
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("positions must have shape (batch, tokens, 2) in (row, column) order")


def _grid_to_rays(positions, intrinsics, patch_size):
    _validate_positions(positions)
    if intrinsics.shape != (positions.shape[0], 3, 3):
        raise ValueError("camera intrinsics must have shape (batch, 3, 3)")
    coords = positions.to(dtype=intrinsics.dtype)
    pixel_x = (coords[..., 1] + 0.5) * patch_size[1]
    pixel_y = (coords[..., 0] + 0.5) * patch_size[0]
    pixels = torch.stack((pixel_x, pixel_y, torch.ones_like(pixel_x)), dim=-1)
    return torch.linalg.solve(intrinsics, pixels.transpose(1, 2)).transpose(1, 2)


def _grid_to_ray_samples(positions, intrinsics, patch_size, offsets):
    _validate_positions(positions)
    if intrinsics.shape != (positions.shape[0], 3, 3):
        raise ValueError("camera intrinsics must have shape (batch, 3, 3)")
    coords = positions.to(dtype=intrinsics.dtype)
    offsets = intrinsics.new_tensor(offsets)
    pixel_x = coords[..., 1, None] * patch_size[1] + offsets[:, 0] * patch_size[1]
    pixel_y = coords[..., 0, None] * patch_size[0] + offsets[:, 1] * patch_size[0]
    pixels = torch.stack((pixel_x, pixel_y, torch.ones_like(pixel_x)), dim=-1)
    batch, tokens, num_rays, _ = pixels.shape
    rays = torch.linalg.solve(
        intrinsics, pixels.reshape(batch, tokens * num_rays, 3).transpose(1, 2)
    ).transpose(1, 2)
    return rays.reshape(batch, tokens, num_rays, 3)


def _patch_ray_map(ray_map, positions, patch_size, image_size=None):
    _validate_positions(positions)
    if ray_map.ndim == 3:
        if ray_map.shape[:2] != positions.shape[:2] or ray_map.shape[-1] != 3:
            raise ValueError("flattened ray_map must have shape (batch, tokens, 3)")
        return ray_map
    if ray_map.ndim != 4 or ray_map.shape[0] != positions.shape[0] or ray_map.shape[-1] != 3:
        raise ValueError("ray_map must have shape (batch, height, width, 3) or (batch, tokens, 3)")

    if image_size is None:
        raise ValueError("image_size is required when ray_map is a spatial tensor")
    grid_size = (image_size[0] // patch_size[0], image_size[1] // patch_size[1])
    if ray_map.shape[1:3] == grid_size:
        rays = ray_map
        rows = positions[..., 0].long()
        cols = positions[..., 1].long()
    elif ray_map.shape[1:3] == tuple(image_size):
        rows = ((positions[..., 0] + 0.5) * patch_size[0]).long().clamp_max(image_size[0] - 1)
        cols = ((positions[..., 1] + 0.5) * patch_size[1]).long().clamp_max(image_size[1] - 1)
        rays = ray_map
    else:
        raise ValueError(
            "spatial ray_map must match either the patch grid or the input image resolution"
        )
    batch_indices = torch.arange(ray_map.shape[0], device=ray_map.device)[:, None]
    return rays[batch_indices, rows, cols]


def ray_angles(positions, intrinsics=None, patch_size=(1, 1), ray_map=None, image_size=None):
    """Map patch-grid coordinates to camera-local horizontal and vertical angles."""
    if ray_map is not None:
        rays = _patch_ray_map(ray_map, positions, patch_size, image_size)
    elif intrinsics is not None:
        rays = _grid_to_rays(positions, intrinsics, patch_size)
    else:
        raise ValueError("G-Ray requires camera intrinsics or a calibrated ray_map")

    if not torch.isfinite(rays).all() or (rays.norm(dim=-1) == 0).any():
        raise ValueError("camera rays must be finite and nonzero")
    if _cuda_ray_angles is not None and rays.is_cuda and not rays.requires_grad:
        return _cuda_ray_angles(rays.float().contiguous()).to(dtype=rays.dtype)

    rays = F.normalize(rays, dim=-1)
    return torch.stack((torch.atan2(rays[..., 0], rays[..., 2]),
                        torch.atan2(rays[..., 1], rays[..., 2])), dim=-1)


def _apply_coefficients(tokens, cosine, sine, inverse=False, split_half=False):
    """Apply per-token SO(2) blocks with arbitrary differentiable coefficients."""
    batch, heads, length, head_dim = tokens.shape
    if split_half:
        num_freqs, coord_dim = cosine.shape[-2:]
    else:
        coord_dim, num_freqs = cosine.shape[-2:]
    rope_dim = 2 * coord_dim * num_freqs
    if rope_dim == 0:
        raise ValueError(
            f"attention head dimension {head_dim} is too small for {coord_dim}-coordinate RayRoPE"
        )
    if cosine.shape[:2] != (batch, length) or sine.shape != cosine.shape:
        raise ValueError("rotary coefficients do not match the token batch and sequence dimensions")

    if _cuda_apply_rope is not None and tokens.is_cuda and not torch.is_grad_enabled():
        return _cuda_apply_rope(
            tokens.contiguous(), cosine.contiguous(), sine.contiguous(), inverse, split_half
        )

    if split_half:
        pair_count = coord_dim * num_freqs
        first = tokens[..., :pair_count].reshape(batch, heads, length, num_freqs, coord_dim)
        second = tokens[..., pair_count:rope_dim].reshape(
            batch, heads, length, num_freqs, coord_dim
        )
        cosine = cosine.unsqueeze(1)
        sine = sine.unsqueeze(1)
        if inverse:
            first_rotated = first * cosine + second * sine
            second_rotated = -first * sine + second * cosine
        else:
            first_rotated = first * cosine - second * sine
            second_rotated = first * sine + second * cosine
        rotated = torch.cat((first_rotated.flatten(-2), second_rotated.flatten(-2)), dim=-1)
        return torch.cat((rotated, tokens[..., rope_dim:]), dim=-1) if rope_dim < head_dim else rotated

    paired = tokens[..., :rope_dim].reshape(batch, heads, length, coord_dim, num_freqs, 2)
    first, second = paired.unbind(dim=-1)
    cosine = cosine.unsqueeze(1)
    sine = sine.unsqueeze(1)
    if inverse:
        rotated = torch.stack((first * cosine + second * sine,
                               -first * sine + second * cosine), dim=-1)
    else:
        rotated = torch.stack((first * cosine - second * sine,
                               first * sine + second * cosine), dim=-1)
    rotated = rotated.reshape(batch, heads, length, rope_dim)
    if rope_dim == head_dim:
        return rotated
    return torch.cat((rotated, tokens[..., rope_dim:]), dim=-1)


class GRayRoPE(nn.Module):
    """Ray-angle RoPE, with query/key/value and inverse-output transformations."""

    def __init__(self, freq_scale=1.0, freq_base=100.0):
        super().__init__()
        if freq_scale <= 0 or freq_base <= 0:
            raise ValueError("freq_scale and freq_base must be positive")
        self.freq_scale = float(freq_scale)
        self.freq_base = float(freq_base)

    def _coefficients(self, angles, head_dim):
        if angles.ndim != 3 or angles.shape[-1] != 2:
            raise ValueError("G-Ray angles must have shape (batch, tokens, 2)")
        if not angles.is_floating_point():
            raise ValueError("G-Ray angles must use a floating-point dtype")
        if head_dim % 4:
            raise ValueError("G-Ray attention head dimensions must be divisible by 4")
        num_freqs = head_dim // 4
        indices = torch.arange(num_freqs, device=angles.device, dtype=torch.float32)
        freqs = self.freq_scale * self.freq_base ** (-indices / num_freqs)
        phase = angles.float().unsqueeze(-1) * freqs
        return phase.cos().to(angles.dtype), phase.sin().to(angles.dtype)

    def apply_attention(self, q, k, v, qpos, kpos, **kwargs):
        cos_q, sin_q = (value.to(q.dtype) for value in self._coefficients(qpos, q.shape[-1]))
        cos_k, sin_k = (value.to(k.dtype) for value in self._coefficients(kpos, k.shape[-1]))
        q = _apply_coefficients(q, cos_q, sin_q)
        k = _apply_coefficients(k, cos_k, sin_k)
        v = _apply_coefficients(v, cos_k, sin_k)
        return q, k, v, lambda output: _apply_coefficients(output, cos_q, sin_q, inverse=True)


class RayRoPE(nn.Module):
    """Projective RayRoPE using predicted log-depth and log-depth uncertainty."""

    def __init__(self, freq_base=3.0, max_log_depth=3.0, num_rays_per_patch=3):
        super().__init__()
        if freq_base <= 0:
            raise ValueError("freq_base must be positive")
        ray_offsets = {
            1: ((0.5, 0.5),),
            2: ((0.0, 0.0), (1.0, 1.0)),
            3: ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
        }
        if num_rays_per_patch not in ray_offsets:
            raise ValueError("num_rays_per_patch must be 1, 2, or 3")
        self.freq_base = float(freq_base)
        self.max_log_depth = float(max_log_depth)
        self.ray_offsets = ray_offsets[num_rays_per_patch]
        self.predict_depth = True
        self.coord_dim = 3 + 3 * num_rays_per_patch

    def make_context(self, intrinsics, world_to_camera, positions, patch_size):
        _validate_positions(positions)
        batch = positions.shape[0]
        if intrinsics is None or intrinsics.shape != (batch, 3, 3):
            raise ValueError("RayRoPE requires pixel-space intrinsics of shape (batch, 3, 3)")
        if world_to_camera is None or world_to_camera.shape != (batch, 4, 4):
            raise ValueError("RayRoPE requires world-to-camera poses of shape (batch, 4, 4)")
        if not torch.isfinite(intrinsics).all() or not torch.isfinite(world_to_camera).all():
            raise ValueError("camera calibration must contain only finite values")
        return RayPositionContext(intrinsics, world_to_camera, positions, tuple(patch_size))

    def _projected_coordinates(self, query_context, key_context, depth_prediction):
        q_positions = query_context.positions
        k_positions = key_context.positions
        if q_positions.shape[0] != k_positions.shape[0]:
            raise ValueError("query and key camera contexts must have the same batch size")
        if depth_prediction.shape != (*k_positions.shape[:2], 2):
            raise ValueError("RayRoPE depth predictions must have shape (batch, key_tokens, 2)")

        dtype = torch.float32
        qk = query_context.intrinsics.to(device=depth_prediction.device, dtype=dtype)
        kk = key_context.intrinsics.to(device=depth_prediction.device, dtype=dtype)
        qpose = query_context.world_to_camera.to(device=depth_prediction.device, dtype=dtype)
        kpose = key_context.world_to_camera.to(device=depth_prediction.device, dtype=dtype)

        # A query-camera-relative transform removes dependence on the global world frame.
        relative = qpose @ torch.linalg.inv(kpose)
        centers = relative[:, None, :3, 3].expand(-1, k_positions.shape[1], -1)
        rays = _grid_to_ray_samples(
            k_positions, kk, key_context.patch_size, self.ray_offsets
        ).to(dtype=dtype)
        rays = rays / rays[..., 2:3].clamp_min(1e-6)

        log_depth = depth_prediction[..., 0:1]
        log_sigma = depth_prediction[..., 1:2].clamp(max=self.max_log_depth)
        sigma = torch.exp(log_sigma)
        depth_min = torch.exp(torch.clamp(log_depth - sigma, max=self.max_log_depth)).clamp(0.01, 100.0)
        depth_max = torch.exp(torch.clamp(log_depth + sigma, max=self.max_log_depth)).clamp(0.01, 100.0)
        depths = torch.stack((depth_min, depth_max), dim=0).unsqueeze(-2)

        rotation = relative[:, :3, :3]
        translation = relative[:, :3, 3]
        points_key = rays.unsqueeze(0) * depths
        points_query = torch.einsum("bij,ebnrj->ebnri", rotation, points_key)
        points_query = points_query + translation[None, :, None, None, :]
        projected = torch.einsum("bij,ebnrj->ebnri", qk, points_query)
        projected_direction = F.normalize(projected, dim=-1, eps=1e-6)
        projected_depth = points_query[..., 2:3].abs().clamp_min(1e-4)

        direction = projected_direction[..., :2]
        endpoint_coordinates = torch.cat((direction, projected_depth), dim=-1)
        coord_min = endpoint_coordinates[0]
        coord_max = endpoint_coordinates[1]
        ray_coordinates = ((coord_min + coord_max) * 0.5).flatten(-2, -1)
        ray_widths = (coord_max - coord_min).abs().flatten(-2, -1)
        coordinates = torch.cat((centers, ray_coordinates), dim=-1)
        widths = torch.cat((torch.zeros_like(centers), ray_widths), dim=-1)
        return coordinates, widths

    def _coefficients(self, query_context, key_context, depth_prediction, head_dim):
        coordinates, widths = self._projected_coordinates(
            query_context, key_context, depth_prediction
        )
        num_freqs = head_dim // (2 * self.coord_dim)
        if num_freqs < 1:
            raise ValueError(
                f"RayRoPE requires attention head_dim >= {2 * self.coord_dim}; got {head_dim}"
            )

        ray_periods = (8.0, 8.0, 80.0) * len(self.ray_offsets)
        periods = coordinates.new_tensor((4.0, 4.0, 4.0) + ray_periods)
        freq_index = torch.arange(num_freqs, device=coordinates.device, dtype=coordinates.dtype)
        ratio = self.freq_base ** (freq_index / max(num_freqs - 1, 1))
        frequencies = (2 * math.pi / periods[:, None]) * ratio[None, :]
        phase = coordinates.unsqueeze(-1) * frequencies
        half_width_phase = widths.unsqueeze(-1) * frequencies * 0.5
        attenuation = torch.sinc(half_width_phase / math.pi)
        cosine = phase.cos() * attenuation
        sine = phase.sin() * attenuation
        return (
            cosine.transpose(-1, -2).to(depth_prediction.dtype).contiguous(),
            sine.transpose(-1, -2).to(depth_prediction.dtype).contiguous(),
        )

    def apply_attention(self, q, k, v, qpos, kpos, query_context=None, key_context=None,
                        query_features=None, key_features=None, depth_q_proj=None,
                        depth_k_proj=None, **kwargs):
        if query_context is None or key_context is None:
            raise ValueError("RayRoPE attention requires query and key camera contexts")
        if any(value is None for value in (query_features, key_features, depth_q_proj, depth_k_proj)):
            raise ValueError("RayRoPE attention is missing per-layer depth predictors")

        q_depth = depth_q_proj(query_features)
        k_depth = depth_k_proj(key_features)
        cos_q, sin_q = self._coefficients(query_context, query_context, q_depth, q.shape[-1])
        cos_k, sin_k = self._coefficients(query_context, key_context, k_depth, k.shape[-1])

        q = _apply_coefficients(q, cos_q, sin_q, inverse=True, split_half=True)
        k = _apply_coefficients(k, cos_k, sin_k, inverse=True, split_half=True)
        v = _apply_coefficients(v, cos_k, sin_k, inverse=True, split_half=True)
        return q, k, v, lambda output: _apply_coefficients(
            output, cos_q, sin_q, split_half=True
        )


class GRayRayRoPE(nn.Module):
    """Compose G-Ray then RayRoPE within each attention layer."""

    def __init__(self):
        super().__init__()
        self.g_ray = GRayRoPE()
        self.ray_rope = RayRoPE()
        # MultiViewRefinementBlock uses this capability flag to create the
        # depth predictors required by the RayRoPE component.
        self.predict_depth = True

    def make_context(self, intrinsics, world_to_camera, positions, patch_size):
        return self.ray_rope.make_context(
            intrinsics, world_to_camera, positions, patch_size
        )

    def apply_attention(self, q, k, v, qpos, kpos, query_context=None,
                        key_context=None, query_features=None, key_features=None,
                        depth_q_proj=None, depth_k_proj=None, **kwargs):
        if query_context is None or key_context is None:
            raise ValueError("combined G-Ray and RayRoPE requires camera contexts")

        q, k, v, inverse_g_ray = self.g_ray.apply_attention(q, k, v, qpos, kpos)
        q, k, v, inverse_ray_rope = self.ray_rope.apply_attention(
            q,
            k,
            v,
            query_context.positions,
            key_context.positions,
            query_context=query_context,
            key_context=key_context,
            query_features=query_features,
            key_features=key_features,
            depth_q_proj=depth_q_proj,
            depth_k_proj=depth_k_proj,
            **kwargs,
        )

        def inverse_output(output):
            return inverse_g_ray(inverse_ray_rope(output))

        return q, k, v, inverse_output
