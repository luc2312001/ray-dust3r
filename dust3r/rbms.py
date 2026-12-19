"""Reference-only stencil selection and ray-bundle supervision in camera-1 gauge."""
import math

import torch
from torch import nn


def camera_rays(intrinsics, height, width):
    y, x = torch.meshgrid(torch.arange(height, device=intrinsics.device),
                          torch.arange(width, device=intrinsics.device), indexing='ij')
    inverse = torch.linalg.inv(intrinsics)
    q = (x[..., None] * inverse[:, None, None, :, 0]
         + y[..., None] * inverse[:, None, None, :, 1] + inverse[:, None, None, :, 2])
    length = q.norm(dim=-1, keepdim=True)
    return q / length, length, inverse[..., :2]


def ray_jacobian(d, length, axes):
    """Derivative of a normalized ray with respect to the two pixel axes."""
    projection = (d[..., None] * axes).sum(-2, keepdim=True)
    return (axes - d[..., None] * projection) / length[..., None]


def gram(rows):
    # Explicit three-component dots also avoid reduced-precision TF32 matmuls.
    return (rows.unsqueeze(-2) * rows.unsqueeze(-3)).sum(-1)


def robust(squared, epsilon):
    return (squared + epsilon ** 2).sqrt() - epsilon


class SurfaceSupervision(nn.Module):
    def __init__(self, theta_max_deg=70., psi_max_deg=75., tau_D=.05, tau_G=1e-12,
                 kappa_max=1e4, eta=1e-6, epsilon_G=1e-3, epsilon_s=1e-3,
                 mode='combined', confidence_weighted=False):
        super().__init__()
        if not (0 <= theta_max_deg <= 90 and 0 <= psi_max_deg <= 90 and tau_D >= 0
                and tau_G > 0 and kappa_max >= 1 and min(eta, epsilon_G, epsilon_s) > 0):
            raise ValueError("Invalid RBMS geometry thresholds")
        self.cos_theta = math.cos(math.radians(theta_max_deg))
        self.cos_psi = math.cos(math.radians(psi_max_deg))
        self.tau_D, self.tau_G, self.kappa_max = tau_D, tau_G, kappa_max
        self.eta, self.epsilon_G, self.epsilon_s = eta, epsilon_G, epsilon_s
        if mode not in ('combined', 'metric', 'slope', 'tangent'):
            raise ValueError(f"Unknown RBMS mode: {mode}")
        self.mode = mode
        self.confidence_weighted = confidence_weighted

    @torch.no_grad()
    def reference(self, ref, mask, gt, first_pose, scale):
        batch, height, width = mask.shape
        pose = gt['camera_pose'].to(ref)
        rotation = first_pose[:, :3, :3].mT @ pose[:, :3, :3]
        offset = pose[:, :3, 3:] - first_pose[:, :3, 3:]
        center = (first_pose[:, :3, :3].mT @ offset).view(batch, 1, 1, 3) / scale
        if gt.get('depthmap') is not None:
            depth = gt['depthmap'].to(ref, non_blocking=True)
        else:
            depth = ((ref - center) * rotation[:, None, None, :, 2]).sum(-1) * scale[..., 0]
        intrinsics = gt['camera_intrinsics'].to(ref)
        if depth.shape != mask.shape or intrinsics.shape != (batch, 3, 3):
            raise ValueError("RBMS: inconsistent depthmap or camera_intrinsics shape")
        if not (torch.isfinite(intrinsics).all() and torch.isfinite(pose).all()):
            raise ValueError("RBMS requires finite post-augmentation intrinsics and camera poses")
        rays, lengths, axes = camera_rays(intrinsics, height, width)
        valid = mask & depth.isfinite() & (depth > 0)
        # The extrema check includes the diagonal: max/min bounds every edge.
        ids = torch.arange(mask.numel(), device=mask.device).reshape_as(mask)
        a, b = ids[:, :-1, :-1], ids[:, :-1, 1:]
        c, d = ids[:, 1:, :-1], ids[:, 1:, 1:]
        indices = torch.stack((torch.stack((a, b, c), -1), torch.stack((d, c, b), -1)), -2)
        indices = indices.reshape(-1, 3)
        count = len(indices)
        sign = torch.ones_like(indices[:, 0], dtype=ref.dtype)
        sign[1::2] = -1
        depths = depth.reshape(-1)[indices]
        pixel_ok = valid.reshape(-1)[indices].all(1)
        low, high = depths.amin(1), depths.amax(1)
        depth_ok = high - low <= self.tau_D * low
        keep = pixel_ok & depth_ok
        stats = dict(invalid=(~pixel_ok).sum(), depth=(pixel_ok & ~depth_ok).sum())
        # Boolean advanced indexing calls nonzero on CUDA. Compact once per
        # stage and reuse the integer gather across its associated tensors.
        keep = keep.nonzero(as_tuple=True)[0]
        indices, sign = indices[keep], sign[keep]
        endpoints = ref.reshape(-1, 3)[indices]
        tangent = endpoints[:, 1:] - endpoints[:, :1]
        metric = gram(tangent)
        normal = torch.linalg.cross(tangent[:, 0], tangent[:, 1])
        area2 = normal.square().sum(-1)
        # For a PSD 2x2 Gram, det = squared area. Avoid subtractive cancellation.
        g11, g22 = metric[:, 0, 0], metric[:, 1, 1]
        largest = (g11 + g22 + torch.hypot(g11 - g22, 2 * metric[:, 0, 1])) / 2
        regular = (area2 >= self.tau_G * largest) & (largest.square() <= self.kappa_max * area2) & (area2 > 0)
        stats['gram'] = (~regular).sum()
        regular = regular.nonzero(as_tuple=True)[0]
        indices, sign, metric = indices[regular], sign[regular], metric[regular]
        normal = normal[regular] / area2[regular, None].sqrt()
        anchor = indices[:, 0]
        pair = anchor // (height * width)
        ray = rays.reshape(-1, 3)[anchor]
        rotated = (rotation[pair] * ray[:, None]).sum(-1)
        off_axis = ray[:, 2] >= self.cos_theta
        incidence = (normal * rotated).sum(-1).abs() >= self.cos_psi
        stats.update(off_axis=(~off_axis).sum(), incidence=(off_axis & ~incidence).sum())
        keep = (off_axis & incidence).nonzero(as_tuple=True)[0]
        indices, pair = indices[keep], pair[keep]
        # cholesky reports a failed reference factorization rather than dropping it.
        L = Ld = None
        if len(keep) > 0:
            if self.mode in ('metric', 'combined'):
                L = torch.linalg.cholesky(metric[keep])
            if self.mode in ('slope', 'combined'):
                # Construct angular Jacobians only for retained anchors.
                jac = ray_jacobian(ray[keep], lengths.reshape(-1, 1)[indices[:, 0]], axes[pair])
                angular = gram(jac.mT)
                Ld = torch.linalg.cholesky(angular)
        stats.update(accepted=len(pair), fraction=len(pair) / max(1, count))
        return indices, pair, sign[keep], tangent[regular][keep], (L, Ld), center, stats

    def forward(self, points, scale, views, predictions):
        ref1, ref2, pred1, pred2, mask1, mask2, _ = points
        totals = pred1.new_zeros((len(pred1), 3))
        stats = {}
        for v, (ref, pred, mask, gt) in enumerate(zip((ref1, ref2), (pred1, pred2), (mask1, mask2), views)):
            ids, pair, sign, target, (L, Ld), center, counts = self.reference(
                ref, mask, gt, views[0]['camera_pose'].to(ref), scale)
            ends = pred.reshape(-1, 3)[ids]
            tangent = ends[:, 1:] - ends[:, :1]
            whiten = torch.linalg.solve_triangular
            metric = slope_error = ends[:, 0, 0] * 0
            if L is not None:
                W = whiten(L, tangent, upper=False)
                # gram(L^-1 Tref^T) is I; its floating-point representation
                # gives zero strain and gradient at equality, including in FP32.
                strain = .5 * (gram(W) - gram(whiten(L, target, upper=False)))
                metric = robust(strain.square().sum((-2, -1)), self.epsilon_G)
            elif self.mode == 'tangent':
                squared = (tangent - target).square().sum((-2, -1)) / target.square().sum((-2, -1))
                metric = robust(squared, self.epsilon_G)
            if Ld is not None:
                def log_range(x):
                    return .5 * ((x - center).square().sum(-1) + self.eta ** 2).log()

                residual = (log_range(pred) - log_range(ref)).reshape(-1)[ids]
                slope = sign[:, None] * (residual[:, 1:] - residual[:, :1])
                angular = whiten(Ld, slope[..., None], upper=False)
                slope_error = robust(angular.square().sum((-2, -1)), self.epsilon_s)
            weight = torch.ones_like(metric)
            if self.confidence_weighted:
                conf = predictions[v]['conf'].detach().reshape(-1)[ids].to(metric)
                weight = (conf / (1 + conf)).mean(-1)
            terms = torch.stack((metric * weight, slope_error * weight, weight), 1)
            totals = totals.index_add(0, pair, terms)
            stats.update({f'rbms_v{v+1}_{k}': n for k, n in counts.items()})
        keys = [k for k, value in stats.items() if torch.is_tensor(value)]
        stats.update(zip(keys, torch.stack([stats[k] for k in keys]).tolist()))
        denominator = totals[:, 2:]
        means = totals[:, :2] / torch.where(denominator > 0, denominator, 1)
        return means[:, 0], means[:, 1], stats
