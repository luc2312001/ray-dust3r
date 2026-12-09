"""Batched BVH traversal on a torch device, without a compiled extension."""

import numpy as np
import torch

from .render import EDGE_TOLERANCE, GRAZING, build_bounds, flat_indices, length


class TorchMesh:
    def __init__(self, vertices, faces, ray_epsilon, device):
        self.device = torch.device(device)
        self.faces = torch.as_tensor(np.ascontiguousarray(faces, dtype=np.int64), device=device)
        self.triangles = torch.as_tensor(np.ascontiguousarray(vertices), dtype=torch.float64, device=device)[self.faces]
        self.a, b, c = self.triangles.unbind(1)
        self.ab, self.ac = b - self.a, c - self.a
        area_vector = torch.linalg.cross(self.ab, self.ac)
        self.area2 = length(area_vector)
        if not (torch.isfinite(self.area2) & (self.area2 > ray_epsilon ** 2)).all():
            raise ValueError('Reference mesh has degenerate triangles at the configured scene scale')
        self.normal = area_vector / self.area2[:, None]
        self.ray_epsilon = ray_epsilon

        # Build the same BVH as the CPU backend; only its traversal is on CUDA.
        lo = self.triangles.amin(dim=1).cpu().numpy()
        hi = self.triangles.amax(dim=1).cpu().numpy()
        bounds, children, leaves = [], [], []

        def flatten(node):
            lower, upper, ids, branches = node
            index = len(bounds)
            bounds.append((lower, upper))
            children.append((-1, -1))
            leaves.append(np.full(16, -1, dtype=np.int64))
            if branches:
                children[index] = tuple(flatten(child) for child in branches)
            else:
                leaves[index][:len(ids)] = ids
            return index

        flatten(build_bounds(lo, hi, ray_epsilon))
        self.bounds = torch.as_tensor(np.asarray(bounds), device=device)
        self.children = torch.as_tensor(children, device=device)
        self.leaves = torch.as_tensor(np.asarray(leaves), device=device)

    def triangle_hits(self, origins, rays, ids):
        """Test batches of rays against candidate faces (-1 denotes padding)."""
        ab, ac = self.ab[ids], self.ac[ids]
        ray = rays[:, None, :]
        h = torch.linalg.cross(ray, ac)
        det = (ab * h).sum(-1)
        stable = det.abs() > GRAZING * self.area2[ids]
        inv = torch.where(stable, det.reciprocal(), 0.)
        s = origins[:, None, :] - self.a[ids]
        u = (s * h).sum(-1) * inv
        q = torch.linalg.cross(s, ab)
        v = (ray * q).sum(-1) * inv
        t = (ac * q).sum(-1) * inv
        edge = EDGE_TOLERANCE
        hit = ((ids >= 0) & stable & (u >= -edge) & (v >= -edge) & (u + v <= 1 + edge)
               & (t > self.ray_epsilon))
        return torch.where(hit, t, torch.inf), u, v

    @torch.no_grad()
    def intersect(self, origins, directions):
        """Traverse batches of ray/node pairs; keep leaf work and queues bounded."""
        chunk = 8192
        miss = len(self.faces)
        device = directions.device
        faces = torch.full((len(origins),), miss, device=device)
        distances = directions.new_full((len(origins),), torch.inf)
        bary = torch.zeros_like(directions)
        for start in range(0, len(origins), chunk):
            rows = slice(start, start + chunk)
            origin, ray = origins[rows], directions[rows]
            face, distance = faces[rows], distances[rows]
            moving = ray != 0
            inverse = torch.where(moving, ray.reciprocal(), 0.)
            all_ids = torch.arange(len(ray), device=device)
            stack = [(all_ids, torch.zeros_like(all_ids))]
            while stack:
                ids, nodes = stack.pop()
                if len(ids) > chunk:
                    stack.append((ids[chunk:], nodes[chunk:]))
                    ids, nodes = ids[:chunk], nodes[:chunk]
                lo, hi = self.bounds[nodes].unbind(1)
                o, inv, nonparallel = origin[ids], inverse[ids], moving[ids]
                l, h = (lo - o) * inv, (hi - o) * inv
                near = torch.where(nonparallel, torch.minimum(l, h), -torch.inf).amax(1)
                far = torch.where(nonparallel, torch.maximum(l, h), torch.inf).amin(1)
                outside = (~nonparallel & ((o < lo) | (o > hi))).any(1)
                active = flat_indices(~outside & (far >= near.clamp_min(self.ray_epsilon)) & (near <= distance[ids]))
                ids, nodes = ids[active], nodes[active]
                children = self.children[nodes]
                leaf = children[:, 0] < 0
                leaf_rows = flat_indices(leaf)
                if len(leaf_rows):
                    hits = ids[leaf_rows]
                    candidates = self.leaves[nodes[leaf_rows]]
                    t, _, _ = self.triangle_hits(origin[hits], ray[hits], candidates)
                    nearest, column = t.min(1)
                    candidate = candidates.gather(1, column[:, None]).squeeze(1)
                    previous = distance.clone()
                    distance.scatter_reduce_(0, hits, nearest, reduce='amin')
                    face.masked_fill_(distance < previous, miss)
                    best = torch.where(nearest.isfinite() & (nearest == distance[hits]), candidate, miss)
                    face.scatter_reduce_(0, hits, best, reduce='amin')
                internal = flat_indices(~leaf)
                if len(internal):
                    stack.append((ids[internal].repeat_interleave(2), children[internal].flatten()))

            hit = flat_indices(face != miss)
            _, u, v = self.triangle_hits(origin[hit], ray[hit], face[hit, None])
            bary[rows][hit] = torch.cat((1 - u - v, u, v), dim=1)
        faces.masked_fill_(faces == miss, -1)
        return faces, distances, bary
