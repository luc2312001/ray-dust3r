"""Reference path tracing and differentiable replay of frozen path support."""

from dataclasses import dataclass

import numpy as np
import torch


GRAZING = 1e-7
EDGE_TOLERANCE = 1e-10


def array_ops(value):
    if isinstance(value, torch.Tensor):
        return torch, {'device': value.device}
    return np, {}


def flat_indices(mask):
    return mask.nonzero(as_tuple=True)[0] if isinstance(mask, torch.Tensor) else np.flatnonzero(mask)


def length(vector, keepdims=False):
    if isinstance(vector, torch.Tensor):
        return torch.linalg.vector_norm(vector, dim=-1, keepdim=keepdims)
    return np.linalg.norm(vector, axis=-1, keepdims=keepdims)


def sphere(samples):
    xp, _ = array_ops(samples)
    z = 2 * samples[..., 0] - 1
    phi = 2 * np.pi * samples[..., 1]
    radial = xp.sqrt(1 - z * z)
    return xp.stack((radial * xp.cos(phi), radial * xp.sin(phi), z), -1)


def cosine_hemisphere(samples, normal):
    xp, opts = array_ops(normal)
    axis = xp.eye(3, dtype=normal.dtype, **opts)[xp.abs(normal).argmin(-1)]
    cross = torch.linalg.cross if xp is torch else np.cross
    tangent = cross(axis, normal)
    tangent /= length(tangent, keepdims=True)
    bitangent = cross(normal, tangent)
    radius = xp.sqrt(samples[:, :1])
    phi = 2 * np.pi * samples[:, 1:]
    return radius * (xp.cos(phi) * tangent + xp.sin(phi) * bitangent) + xp.sqrt(1 - radius ** 2) * normal


def environment(direction, basis):
    """Constant illumination (None), or orthonormal real SH through degree 2."""
    xp, _ = array_ops(direction)
    x, y, z = direction.T
    if basis is None:
        return xp.ones_like(x)
    functions = (xp.full_like(x, 1 / np.sqrt(4 * np.pi)),
                 np.sqrt(3 / (4 * np.pi)) * y, np.sqrt(3 / (4 * np.pi)) * z,
                 np.sqrt(3 / (4 * np.pi)) * x, np.sqrt(15 / (4 * np.pi)) * x * y,
                 np.sqrt(15 / (4 * np.pi)) * y * z, np.sqrt(5 / (16 * np.pi)) * (3 * z * z - 1),
                 np.sqrt(15 / (4 * np.pi)) * x * z, np.sqrt(15 / (16 * np.pi)) * (x * x - y * y))
    return functions[basis]


def build_bounds(lo, hi, ray_epsilon):
    centers = (lo + hi) / 2

    def build(indices):
        lower = lo[indices].min(axis=0) - ray_epsilon
        upper = hi[indices].max(axis=0) + ray_epsilon
        if len(indices) <= 16:
            return lower, upper, np.sort(indices), ()
        axis = np.ptp(centers[indices], axis=0).argmax()
        middle = len(indices) // 2
        order = np.argpartition(centers[indices, axis], middle)
        left, right = indices[order[:middle]], indices[order[middle:]]
        return lower, upper, None, (build(left), build(right))

    return build(np.arange(len(lo)))


class Mesh:
    def __init__(self, vertices, faces, ray_epsilon):
        self.faces = faces
        self.triangles = vertices[faces]
        self.a = self.triangles[:, 0]
        self.ab = self.triangles[:, 1] - self.a
        self.ac = self.triangles[:, 2] - self.a
        area_vector = np.cross(self.ab, self.ac)
        self.area2 = np.linalg.norm(area_vector, axis=1)
        if not np.isfinite(self.area2).all() or np.any(self.area2 <= ray_epsilon ** 2):
            raise ValueError('Reference mesh has degenerate triangles at the configured scene scale')
        self.normal = area_vector / self.area2[:, None]
        self.ray_epsilon = ray_epsilon
        lo, hi = self.triangles.min(axis=1), self.triangles.max(axis=1)
        self.bounds = build_bounds(lo, hi, ray_epsilon)

    def intersect(self, origins, directions):
        """Nearest double-sided hit and barycentrics, using a CPU BVH."""
        face = np.full(len(origins), -1, dtype=np.int64)
        distance = np.full(len(origins), np.inf)
        bary = np.zeros((len(origins), 3))
        moving = directions != 0
        inverse = np.divide(1, directions, where=moving, out=np.zeros_like(directions))
        for start in range(0, len(origins), 2048):
            stack = [(self.bounds, np.arange(start, min(start + 2048, len(origins))))]
            while stack:
                (lo, hi, triangles, children), rows = stack.pop()
                if not len(rows):
                    continue
                origin, inv, nonparallel = origins[rows], inverse[rows], moving[rows]
                l, h = (lo - origin) * inv, (hi - origin) * inv
                near = np.where(nonparallel, np.minimum(l, h), -np.inf).max(axis=1)
                far = np.where(nonparallel, np.maximum(l, h), np.inf).min(axis=1)
                outside = (~nonparallel & ((origin < lo) | (origin > hi))).any(axis=1)
                rows = rows[~outside & (far >= np.maximum(near, self.ray_epsilon)) & (near <= distance[rows])]
                if children:
                    stack.extend((child, rows) for child in children)
                    continue
                if not len(rows):
                    continue
                ray = directions[rows, None, :]
                ab, ac = self.ab[triangles], self.ac[triangles]
                h = np.cross(ray, ac)
                det = (ab * h).sum(-1)
                stable = np.abs(det) > GRAZING * self.area2[triangles]
                inv = np.divide(1, det, out=np.zeros_like(det), where=stable)
                s = origins[rows, None, :] - self.a[triangles]
                u = (s * h).sum(-1) * inv
                q = np.cross(s, ab)
                v = (ray * q).sum(-1) * inv
                t = (ac * q).sum(-1) * inv
                edge = EDGE_TOLERANCE
                hit = stable & (u >= -edge) & (v >= -edge) & (u + v <= 1 + edge) & (t > self.ray_epsilon)
                t = np.where(hit, t, np.inf)
                best = t.argmin(axis=1)
                batch = np.arange(len(rows))
                nearest = t[batch, best]
                nearer = (nearest < distance[rows]) | ((nearest == distance[rows]) & (triangles[best] < face[rows]))
                i, j = batch[nearer], best[nearer]
                face[rows[i]] = triangles[j]
                distance[rows[i]] = t[i, j]
                bary[rows[i]] = np.stack((1 - u[i, j] - v[i, j], u[i, j], v[i, j]), axis=1)
        return face, distance, bary


@dataclass
class Bounce:
    pixels: np.ndarray
    face: np.ndarray
    bary: np.ndarray
    parent: np.ndarray
    area_pdf: np.ndarray
    lit: np.ndarray
    light: np.ndarray
    energy: np.ndarray


def trace(mesh, origin, rays, random, bounces, directional=None, basis=None, strength=1., statistics=None):
    """Trace one path per sensor sample with directional NEE or environment escape.

    Secondary rays are cosine sampled, then converted to reference area samples
    for replay. Their reference area PDF is held fixed; replay moves the sampled
    barycentric points and differentiates the exchange and area Jacobian.
    """
    xp, opts = array_ops(rays)
    pixels = xp.arange(len(rays), **opts)
    origins = xp.broadcast_to(origin, rays.shape)
    direction = rays
    parent = xp.empty(0, dtype=xp.int64, **opts)
    paths = []
    background = xp.zeros(len(rays), dtype=rays.dtype, **opts)
    face, distance, bary = mesh.intersect(origins, direction)
    if directional is None:
        misses = face == -1
        background[misses] = strength * environment(rays[misses], basis)
    for depth in range(bounces):
        incidence = (-direction * mesh.normal[face]).sum(-1)
        hits = flat_indices((face >= 0) & (incidence > GRAZING))
        if statistics is not None:
            statistics['rejected_backfaces'] += ((face >= 0) & (incidence <= 0)).sum()
        if not len(hits):
            break
        pixels, face, bary = pixels[hits], face[hits], bary[hits]
        direction, distance = direction[hits], distance[hits]
        normal = mesh.normal[face]
        points = origins[hits] + distance[:, None] * direction
        area_pdf = xp.empty(0, dtype=rays.dtype, **opts)
        if depth:
            cosine_out = (parent_normal[hits] * direction).sum(-1)
            cosine_in = (-normal * direction).sum(-1)
            area_pdf = cosine_out * cosine_in / (np.pi * distance ** 2)
            if (~xp.isfinite(area_pdf) | (area_pdf <= 0)).any():
                raise ValueError('Invalid secondary area PDF; inspect grazing or near-contact geometry')
            if statistics is not None:
                statistics['finite_segments'] += len(hits)
                statistics['min_segment_length'] = xp.minimum(statistics['min_segment_length'], distance.min())
                cosine = xp.minimum(cosine_out.min(), cosine_in.min())
                statistics['min_segment_cosine'] = xp.minimum(statistics['min_segment_cosine'], cosine)
            parent = hits
        next_direction = next_hit = None
        if directional is None or depth + 1 < bounces:
            next_direction = cosine_hemisphere(random[depth, pixels], normal)
            next_hit = mesh.intersect(points, next_direction)
        if directional is None:
            lit = flat_indices(next_hit[0] == -1)
            light = next_direction[lit]
            angular_pdf = (normal[lit] * light).sum(-1) / np.pi
            if (~xp.isfinite(angular_pdf) | (angular_pdf <= 0)).any():
                raise ValueError('Invalid terminal solid-angle PDF; inspect grazing directions')
            energy = strength * environment(light, basis) / angular_pdf
        else:
            lit = flat_indices((normal * directional).sum(-1) > 0)
            light = xp.broadcast_to(directional, (len(lit), 3))
            blockers, _, _ = mesh.intersect(points[lit], light)
            visible = blockers == -1
            lit, light = lit[visible], light[visible]
            energy = xp.full((len(lit),), strength, dtype=rays.dtype, **opts)
        paths.append(Bounce(pixels, face, bary, parent, area_pdf, lit, light, energy))
        if next_hit is None:
            break
        face, distance, bary = next_hit
        origins = points
        parent_normal = normal
        direction = next_direction
    return paths, background


def replay(vertices, mesh, origin, rays, paths, background, albedo):
    """Frozen linear radiance; independent reference for derivative checks."""
    def fixed(value):
        return torch.as_tensor(value, dtype=vertices.dtype, device=vertices.device)

    image = fixed(background)
    brdf = albedo / np.pi
    for depth, bounce in enumerate(paths):
        a, b, c = vertices[mesh.faces[bounce.face]].unbind(dim=1)
        cross = torch.linalg.cross(b - a, c - a)
        area2 = torch.linalg.vector_norm(cross, dim=-1)
        normal = cross / area2[:, None]
        if depth == 0:
            ray = fixed(rays[bounce.pixels])
            o = fixed(origin)
            distance = ((a - o) * normal).sum(-1) / (ray * normal).sum(-1)
            point = o + distance[:, None] * ray
            throughput = torch.ones_like(distance)
        else:
            uv = fixed(bounce.bary)
            point = uv[:, :1] * a + uv[:, 1:2] * b + uv[:, 2:] * c
            delta = point - last_point[bounce.parent]
            distance = torch.linalg.vector_norm(delta, dim=-1)
            direction = delta / distance[:, None]
            cos_out = (last_normal[bounce.parent] * direction).sum(-1).clip(min=0)
            cos_in = (-normal * direction).sum(-1).abs()
            exchange = cos_out * cos_in / distance.square()
            jacobian = area2 / fixed(mesh.area2[bounce.face])
            throughput = last_throughput[bounce.parent] * brdf * exchange * jacobian / fixed(bounce.area_pdf)
        last_point, last_normal, last_throughput = point, normal, throughput
        lit = bounce.lit
        direct = brdf * (normal[lit] * fixed(bounce.light)).sum(-1).clip(min=0) * fixed(bounce.energy)
        pixels = torch.as_tensor(bounce.pixels[lit], device=vertices.device)
        image = image.index_add(0, pixels, throughput[lit] * direct)
    return image
