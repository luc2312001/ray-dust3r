"""Load sampled point clouds without resampling or changing their coordinate frame."""
from pathlib import Path

import numpy as np

from .metrics import point_cloud


CLOUD_SUFFIXES = {".ply", ".xyz", ".npy"}


def load_cloud(path):
    path = Path(path)
    try:
        suffix = path.suffix.lower()
        if suffix == ".ply":
            import trimesh

            geometry = trimesh.load(path, file_type="ply", process=False)
            if not isinstance(geometry, trimesh.points.PointCloud):
                raise ValueError("expected a vertex-only PLY; sample mesh surfaces before evaluation")
            points = geometry.vertices
        elif suffix == ".xyz":
            points = np.loadtxt(path, ndmin=2)
        elif suffix == ".npy":
            points = np.load(path, allow_pickle=False)
        else:
            raise ValueError("supported point cloud extensions: .ply, .xyz, .npy")
        return point_cloud(points, str(path))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"cannot load point cloud {path}: {exc}") from exc
