"""Rigid registration of a complete asset to a partially observed depth cloud."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .metrics import point_cloud


def estimate_model_to_world(asset, observed):
    asset = point_cloud(asset, "asset")
    observed = point_cloud(observed, "observed depth")
    rng = np.random.default_rng(0)
    if len(asset) > 40000:
        asset = asset[rng.choice(len(asset), 40000, replace=False)]
    if len(observed) > 2500:
        observed = observed[rng.choice(len(observed), 2500, replace=False)]
    if min(len(asset), len(observed)) < 6:
        raise ValueError("asset registration needs at least six points in each cloud")
    tree = cKDTree(asset)
    rotations = Rotation.create_group("O").as_matrix()
    # Also try PCA frame permutations; these cover tilted assets.
    bases = []
    for points in (asset, observed):
        _, basis = np.linalg.eigh(np.cov(points.T))
        basis[:, 0] *= np.linalg.det(basis)
        bases.append(basis)
    rotations = np.concatenate((rotations, bases[0] @ rotations @ bases[1].T))
    best_score = float("inf")
    for rotation in rotations:
        # Solve world -> model so unobserved asset surfaces do not drive the fit.
        translation = np.median(asset, axis=0) - np.median(observed @ rotation.T, axis=0)
        for _ in range(25):
            moved = observed @ rotation.T + translation
            distances, indices = tree.query(moved)
            keep = np.argsort(distances)[:max(6, int(0.85 * len(distances)))]
            source, target = observed[keep], asset[indices[keep]]
            x, y = source.mean(axis=0), target.mean(axis=0)
            u, _, vh = np.linalg.svd((source - x).T @ (target - y))
            correction = np.diag([1, 1, np.linalg.det(vh.T @ u.T)])
            update = vh.T @ correction @ u.T
            shift = y - x @ update.T
            converged = np.linalg.norm(update - rotation) + np.linalg.norm(shift - translation) < 1e-6
            rotation, translation = update, shift
            if converged:
                break
        distances, _ = tree.query(observed @ rotation.T + translation)
        median, p90 = np.percentile(distances, [50, 90])
        score = median + p90
        if score < best_score:
            best_score = score
            transform = np.eye(4)
            transform[:3, :3] = rotation.T
            transform[:3, 3] = -rotation.T @ translation
            residual = np.array([median, p90])
    return transform, residual
