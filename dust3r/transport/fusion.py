"""Fuse calibrated optical-axis depth into a bounded, observed TSDF mesh."""

from itertools import product

import numpy as np

from . import RAY_EPSILON_FRACTION


FUSION_VERSION = 3
CORNERS = np.array(list(product(range(2), repeat=3)))
TETRAHEDRA = np.array([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
                      [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])


def fuse_depths(observations, voxel_size=None, device='cpu'):
    cameras, minima, maxima = [], [], []
    for obs in observations:
        depth = obs['depthmap']
        valid = obs['valid_mask'] & np.isfinite(depth) & (depth > 0)
        if not valid.any():
            continue
        # A few far-depth spikes can dominate the world bounds and erase the
        # surface at the automatic grid resolution. Reject them from both the
        # bounds and integration; they must not contribute false free space.
        q1, q3 = np.percentile(depth[valid], [25, 75])
        far = max(q3 + 3 * (q3 - q1), 1.25 * q3)
        valid &= depth <= far
        y, x = np.nonzero(valid)
        k, pose = obs['camera_intrinsics'], obs['camera_pose']
        rotation, translation = pose[:3, :3], pose[:3, 3]
        local = np.linalg.solve(k, np.stack((x, y, np.ones_like(x)))).T * depth[valid, None]
        points = local @ rotation.T + translation
        if not np.isfinite(points).all():
            raise ValueError('Depth fusion requires finite world points and camera poses')
        minima.append(points.min(0))
        maxima.append(points.max(0))
        cameras.append((depth, valid, k, rotation, translation))
    if len(cameras) < 2:
        raise ValueError('Depth fusion needs at least two valid observations of one scene')

    lower, upper = np.min(minima, axis=0), np.max(maxima, axis=0)
    extent = upper - lower
    pitch = extent.max() / 128 if voxel_size is None else voxel_size
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError('Depth fusion requires a positive, finite voxel size')
    truncation = 4 * pitch
    origin = lower - truncation
    intervals = np.ceil(extent / pitch) + 9
    if not np.isfinite(intervals).all() or np.prod(intervals) > 4_000_000:
        raise ValueError('Depth fusion grid exceeds 4 million samples; increase --voxel-size')
    shape = tuple(intervals.astype(int))
    if device == 'cpu':
        tsdf, observed = integrate_numpy(cameras, shape, origin, pitch)
    else:
        tsdf, observed = integrate_torch(cameras, shape, origin, pitch, device)
    vertices, faces = extract_surface(tsdf, observed, origin, pitch)
    return vertices, faces, float(pitch)


def integrate_numpy(cameras, shape, origin, pitch):
    truncation = 4 * pitch
    size = int(np.prod(shape))
    tsdf = np.zeros(size, dtype=np.float32)
    observed = np.zeros(size, dtype=bool)

    for start in range(0, size, 32768):
        rows = slice(start, min(start + 32768, size))
        world = origin + pitch * np.stack(np.unravel_index(np.arange(rows.start, rows.stop), shape), axis=1)
        total = np.zeros(len(world))
        count = np.zeros(len(world), dtype=np.int32)
        for depth, valid, k, rotation, translation in cameras:
            local = (world - translation) @ rotation
            positive = np.flatnonzero(local[:, 2] > 0)
            image = local[positive] @ k.T
            uv = np.rint(image[:, :2] / image[:, 2:])
            height, width = depth.shape
            inside = ((uv >= 0) & (uv < [width, height])).all(1)
            indices = positive[inside]
            x, y = uv[inside].astype(int).T
            sdf = depth[y, x] - local[indices, 2]
            supported = valid[y, x] & (sdf >= -truncation)
            indices = indices[supported]
            total[indices] += np.minimum(sdf[supported] / truncation, 1.)
            count[indices] += 1
        observed[rows] = count > 0
        tsdf[rows] = total / count.clip(min=1)

    return tsdf.reshape(shape), observed.reshape(shape)


def integrate_torch(cameras, shape, origin, pitch, device):
    """Project voxel batches into camera batches without per-batch host transfers."""
    import torch

    def tensor(value, dtype=torch.float64):
        return torch.as_tensor(value, dtype=dtype, device=device)

    batches = []
    for start in range(0, len(cameras), 4):
        depths, masks, intrinsics, rotations, translations = zip(*cameras[start:start + 4])
        sizes = [depth.size for depth in depths]
        batches.append((tensor(np.concatenate([depth.ravel() for depth in depths])),
                        tensor(np.concatenate([mask.ravel() for mask in masks]), torch.bool),
                        tensor(np.stack(intrinsics)).transpose(-1, -2), tensor(np.stack(rotations)),
                        tensor(np.stack(translations))[:, None, :],
                        tensor([(depth.shape[1], depth.shape[0]) for depth in depths], torch.int64)[:, None, :],
                        tensor(np.cumsum([0, *sizes[:-1]]), torch.int64)[:, None]))

    size = int(np.prod(shape))
    origin = tensor(origin)
    tsdf = torch.empty(size, dtype=torch.float32, device=device)
    observed = torch.empty(size, dtype=torch.bool, device=device)
    truncation = 4 * pitch
    for start in range(0, size, 131072):
        stop = min(start + 131072, size)
        linear = torch.arange(start, stop, device=device)
        grid = torch.stack((linear // (shape[1] * shape[2]),
                            linear // shape[2] % shape[1], linear % shape[2]), dim=-1)
        world = origin + pitch * grid.to(dtype=origin.dtype)
        total = torch.zeros(len(world), device=device, dtype=origin.dtype)
        count = torch.zeros(len(world), device=device, dtype=torch.int32)
        for depth, valid, intrinsics, rotation, translation, limits, offsets in batches:
            local = (world - translation) @ rotation
            positive = local[..., 2] > 0
            image = local @ intrinsics
            scale = torch.where(positive, image[..., 2], 1.)
            uv = (image[..., :2] / scale[..., None]).round()
            inside = positive & ((uv >= 0) & (uv < limits)).all(dim=-1)
            x, y = torch.where(inside[..., None], uv, 0.).long().unbind(dim=-1)
            pixels = offsets + y * limits[..., 0] + x
            sdf = depth[pixels] - local[..., 2]
            supported = inside & valid[pixels] & (sdf >= -truncation)
            total += torch.where(supported, (sdf / truncation).clamp_max(1.), 0.).sum(dim=0)
            count += supported.sum(dim=0, dtype=torch.int32)
        observed[start:stop] = count > 0
        tsdf[start:stop] = total / count.clamp_min(1)

    return tsdf.reshape(shape), observed.reshape(shape)


def surface_cells(tsdf, observed):
    """Scan the grid on its current device before transferring selected cells."""
    cells = tuple(n - 1 for n in tsdf.shape)
    on_numpy = isinstance(tsdf, np.ndarray)
    if on_numpy:
        known = np.ones(cells, dtype=bool)
        positive = np.zeros(cells, dtype=bool)
        negative = np.zeros(cells, dtype=bool)
    else:
        known = observed.new_ones(cells)
        positive = observed.new_zeros(cells)
        negative = observed.new_zeros(cells)
    for corner in CORNERS:
        region = tuple(slice(start, start + size) for start, size in zip(corner, cells))
        known &= observed[region]
        positive |= tsdf[region] >= 0
        negative |= tsdf[region] < 0
    active = known & positive & negative
    return np.argwhere(active) if on_numpy else active.nonzero().cpu().numpy()


def extract_surface(tsdf, observed, origin, pitch):
    """March tetrahedra only in fully observed cells; weld shared edge crossings."""
    base = surface_cells(tsdf, observed)
    if not len(base):
        raise ValueError('No supported TSDF surface; check depth overlap or adjust --voxel-size')
    if not isinstance(tsdf, np.ndarray):
        tsdf = tsdf.cpu().numpy()
    shape = tsdf.shape
    grid = base[:, None, :] + CORNERS
    ids = np.ravel_multi_index(tuple(grid.transpose(2, 0, 1)), shape)
    tetrahedra = ids[:, TETRAHEDRA].reshape(-1, 4)
    field = tsdf.ravel()
    bits = (field[tetrahedra] >= 0) @ np.array([1, 2, 4, 8])
    edges, solid_side = [], []
    for code in range(1, 15):
        group = tetrahedra[bits == code]
        if not len(group):
            continue
        inside = [i for i in range(4) if not code & (1 << i)]
        outside = [i for i in range(4) if code & (1 << i)]
        if len(inside) == len(outside):
            a, b = inside
            c, d = outside
            pattern = [[(a, c), (a, d), (b, d)], [(a, c), (b, d), (b, c)]]
        else:
            single, others = (inside, outside) if len(inside) == 1 else (outside, inside)
            pattern = [[(single[0], i) for i in others]]
        edges.append(group[:, pattern].reshape(-1, 2))
        solid_side.append(np.repeat(group[:, inside[0]], len(pattern)))
    if not edges:
        raise ValueError('No supported TSDF surface; check depth overlap or adjust --voxel-size')

    edges = np.concatenate(edges)
    exact = field[edges] == 0
    rows, columns = np.nonzero(exact)
    edges[rows, 1 - columns] = edges[rows, columns]
    edges, reverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    endpoints = np.stack(np.unravel_index(edges, shape), axis=-1)
    value = field[edges]
    difference = value[:, 0] - value[:, 1]
    fraction = np.divide(value[:, 0], difference, out=np.zeros(len(edges)), where=difference != 0)
    grid_vertices = endpoints[:, 0] + fraction[:, None] * (endpoints[:, 1] - endpoints[:, 0])
    vertices = origin + pitch * grid_vertices
    faces = reverse.reshape(-1, 3)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    # Test the same world-space area used by the renderer. The bounding box
    # before removing faces is conservative; leave a margin for CPU/CUDA rounding.
    scene_length = np.linalg.norm(np.ptp(vertices, axis=0))
    minimum_area2 = max(1e-10 * pitch ** 2, (2 * RAY_EPSILON_FRACTION * scene_length) ** 2)
    area2 = np.linalg.norm(normal, axis=1)
    keep = np.isfinite(area2) & (area2 > minimum_area2)
    solid_points = origin + pitch * np.stack(np.unravel_index(np.concatenate(solid_side), shape), axis=-1)
    towards_free_space = a - solid_points
    flip = (normal * towards_free_space).sum(1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    faces = faces[keep]
    if not len(faces):
        raise ValueError('No triangles survived scene-scale TSDF cleanup; check depth overlap and --voxel-size')
    used, reverse = np.unique(faces, return_inverse=True)
    return vertices[used], reverse.reshape(-1, 3)
