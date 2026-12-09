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


def trace(mesh, origin, rays, random, bounces, directional=None, basis=None, strength=1.):
    """Trace one path per sensor sample, with next-event estimation at every hit.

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
    for depth in range(bounces):
        face, distance, bary = mesh.intersect(origins, direction)
        if depth == 0 and directional is None:
            misses = face == -1
            background[misses] = strength * environment(rays[misses], basis)
        hits = flat_indices((face >= 0) & ((-direction * mesh.normal[face]).sum(-1) > GRAZING))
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
            if (area_pdf <= 0).any():
                raise ValueError('Degenerate secondary path PDF')
            parent = hits
        if directional is None:
            light = sphere(random[depth, 0, pixels])
            energy = (4 * np.pi * strength) * environment(light, basis)
        else:
            light = xp.broadcast_to(directional, points.shape)
            energy = xp.full((len(points),), strength, dtype=rays.dtype, **opts)
        lit = flat_indices((normal * light).sum(-1) > GRAZING)
        blockers, _, _ = mesh.intersect(points[lit], light[lit])
        lit = lit[blockers == -1]
        paths.append(Bounce(pixels, face, bary, parent, area_pdf, lit, light[lit], energy[lit]))
        origins = points
        parent_normal = normal
        direction = cosine_hemisphere(random[depth, 1, pixels], normal)
    return paths, background


def replay(vertices, mesh, origin, rays, paths, background, albedo):
    """Linear radiance with fixed hit IDs, incidence support and shadow masks.

    PyTorch differentiates only the smooth normal, intersection, exchange,
    and surface-area algebra below. It never differentiates the ray tracer.
    """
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
            cos_out = (last_normal[bounce.parent] * direction).sum(-1)
            cos_in = (-normal * direction).sum(-1)
            exchange = cos_out * cos_in / distance.square()
            jacobian = area2 / fixed(mesh.area2[bounce.face])
            throughput = last_throughput[bounce.parent] * brdf * exchange * jacobian / fixed(bounce.area_pdf)
        last_point, last_normal, last_throughput = point, normal, throughput
        lit = bounce.lit
        direct = brdf * (normal[lit] * fixed(bounce.light)).sum(-1) * fixed(bounce.energy)
        pixels = torch.as_tensor(bounce.pixels[lit], device=vertices.device)
        image = image.index_add(0, pixels, throughput[lit] * direct)
    return image
