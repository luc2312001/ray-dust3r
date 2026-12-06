"""Metric formulas from docs/Metrics/metrics.tex, independent of inference."""
import itertools
import os

import numpy as np
from scipy.spatial import cKDTree


def depth_metrics(prediction, target, mask=None, *, alignment="median"):
    prediction, target = np.asarray(prediction, float), np.asarray(target, float)
    if prediction.shape != target.shape or target.ndim != 2:
        raise ValueError("depth_pred and depth_gt must have matching (H, W) shapes")
    valid = np.isfinite(target) & (target > 0)
    if mask is not None:
        if np.shape(mask) != target.shape:
            raise ValueError("valid_mask must match depth_gt")
        valid &= np.asarray(mask, bool)
    if not valid.any():
        raise ValueError("depth_gt has no positive finite pixels inside valid_mask")
    p, g = prediction[valid], target[valid]
    if not (np.isfinite(p) & (p > 0)).all():
        bad = np.count_nonzero(~(np.isfinite(p) & (p > 0)))
        raise ValueError(f"depth_pred has {bad} invalid values on GT-valid pixels; not dropping them")
    scale = float(np.median(g) / np.median(p)) if alignment == "median" else 1.
    if alignment not in {"median", "none"}:
        raise ValueError("depth alignment must be median or none")
    p = p * scale
    ratio = np.maximum(p / g, g / p)
    return {
        "abs_rel_pct": float(100 * np.mean(np.abs(p - g) / g)),
        "delta_1_25_pct": float(100 * np.mean(ratio < 1.25)),
        "inlier_1_03_pct": float(100 * np.mean(ratio < 1.03)),
        "depth_scale": scale,
        "valid_pixels": int(valid.sum()),
    }


def fuse_depths(depth, confidence):
    """Align same-camera point predictions to the most confident one, then average."""
    depth, confidence = np.asarray(depth, float), np.asarray(confidence, float)
    if depth.shape != confidence.shape or depth.ndim != 3 or not len(depth):
        raise ValueError("depth fusion needs matching (pairs, height, width) tensors")
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence > 0)
    weights = np.where(valid, confidence, 0)
    anchor = np.argmax(weights.sum(axis=(1, 2)))
    fused = np.zeros(depth.shape[1:])
    total = np.zeros_like(fused)
    for d, weight, mask in zip(depth, weights, valid):
        shared = mask & valid[anchor]
        if shared.any():
            scale = np.median(depth[anchor, shared]) / np.median(d[shared])
            fused[mask] += scale * d[mask] * weight[mask]
            total[mask] += weight[mask]
    return np.divide(fused, total, out=np.full_like(fused, np.nan), where=total > 0)


def point_cloud(points, name):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{name} must contain at least one point with shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} contains nonfinite coordinates")
    return points


def reconstruction_metrics(prediction, target, *, distance_cutoff=None,
                           accuracy_mask=None, completeness_mask=None):
    prediction = point_cloud(prediction, "points_pred")
    target = point_cloud(target, "points_gt")

    def distances(query, reference, mask):
        if mask is not None:
            if np.shape(mask) != (len(query),):
                raise ValueError("directional point mask must match its query cloud")
            query = query[np.asarray(mask, bool)]
        large_search = max(len(query), len(reference)) >= 50_000 and min(len(query), len(reference)) >= 4_096
        workers = min(4, os.cpu_count() or 1) if large_search else 1
        if large_search and distance_cutoff is None:
            # The KD-tree splits along coordinate axes. A rigid PCA rotation
            # gives elongated or nearly planar clouds tighter bounding boxes.
            # Rotating both clouds preserves Euclidean nearest-neighbor distances.
            center = reference.mean(axis=0)
            centered = reference - center
            _, axes = np.linalg.eigh(centered.T @ centered)
            reference = centered @ axes
            query = (query - center) @ axes
        bound = np.inf if distance_cutoff is None else distance_cutoff
        distance = cKDTree(reference).query(query, workers=workers, distance_upper_bound=bound)[0]
        if distance_cutoff is not None:
            distance = distance[distance < distance_cutoff]
        if not len(distance):
            raise ValueError("reconstruction mask or distance cutoff excluded every query point")
        return distance

    accuracy = distances(prediction, target, accuracy_mask)
    completeness = distances(target, prediction, completeness_mask)
    return {
        "accuracy": float(accuracy.mean()),
        "completeness": float(completeness.mean()),
        "overall": float((accuracy.mean() + completeness.mean()) / 2),
        "accuracy_points": len(accuracy),
        "completeness_points": len(completeness),
    }


def poses(array, name):
    array = np.asarray(array, dtype=float)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3 or array.shape[1:] != (4, 4) or not len(array):
        raise ValueError(f"{name} must be a nonempty (N, 4, 4) camera-to-world array")
    r = array[:, :3, :3]
    if (not np.isfinite(array).all() or not np.allclose(array[:, 3], [0, 0, 0, 1])
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-4)):
        raise ValueError(f"{name} must contain finite rigid camera-to-world transforms")
    return array


def rotation_error(prediction, target):
    relative = np.swapaxes(target, -1, -2) @ prediction
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def relative_pose_errors(prediction, target, pairs=None, *, sign_invariant=False, epsilon=1e-8):
    p, g = poses(prediction, "poses_pred"), poses(target, "poses_gt")
    if p.shape != g.shape:
        raise ValueError("poses_pred must match poses_gt")
    if pairs is None:
        pairs = list(itertools.combinations(range(len(g)), 2))
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs)
            or not np.issubdtype(pairs.dtype, np.integer)
            or (pairs < 0).any() or (pairs >= len(g)).any()
            or (pairs[:, 0] == pairs[:, 1]).any()):
        raise ValueError("pose_pairs must contain valid distinct camera indices (M, 2)")
    i, j = pairs.T
    p, g = np.linalg.inv(p[i]) @ p[j], np.linalg.inv(g[i]) @ g[j]
    rotation = rotation_error(p[:, :3, :3], g[:, :3, :3])
    p, g = p[:, :3, 3], g[:, :3, 3]
    pn, gn = np.linalg.norm(p, axis=1), np.linalg.norm(g, axis=1)
    valid = (pn > epsilon) & (gn > epsilon)
    translation = np.full(len(p), np.inf)
    cosine = np.sum((p[valid] / pn[valid, None]) * (g[valid] / gn[valid, None]), axis=1)
    if sign_invariant:
        cosine = np.abs(cosine)
    translation[valid] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return rotation, translation


def relative_pose_summary(rotation, translation, *, maa="continuous"):
    joint = np.maximum(rotation, translation)
    if maa == "continuous":
        score = np.mean(np.clip(1 - joint / 30, 0, 1))
    elif maa == "discrete":
        score = np.mean(joint[:, None] < np.arange(1, 31))
    else:
        raise ValueError("maa must be continuous or discrete")
    return {
        "rra_15_pct": float(100 * np.mean(rotation < 15)),
        "rta_15_pct": float(100 * np.mean(translation < 15)),
        "maa_30_pct": float(100 * score),
        "pose_pairs": len(joint),
        "degenerate_pairs": int(np.isinf(translation).sum()),
    }


def absolute_pose_errors(prediction, target):
    g = poses(target, "poses_gt")
    p = np.asarray(prediction, float)
    if p.shape == (4, 4):
        p = p[None]
    if p.shape != g.shape:
        raise ValueError("poses_pred must match poses_gt")
    # An all-NaN pose explicitly represents failed localization, not a missing query.
    success = ~np.isnan(p).all(axis=(1, 2))
    translation, rotation = np.full(len(g), np.inf), np.full(len(g), np.inf)
    if success.any():
        p = poses(p[success], "successful poses_pred")
        translation[success] = 100 * np.linalg.norm(p[:, :3, 3] - g[success, :3, 3], axis=1)
        rotation[success] = rotation_error(p[:, :3, :3], g[success, :3, :3])
    return translation, rotation


def localization_summary(translation, rotation):
    return {
        "median_translation_cm": float(np.median(translation)),
        "median_rotation_deg": float(np.median(rotation)),
        "queries": len(rotation),
        "failed_queries": int(np.isinf(rotation).sum()),
    }
