"""Analytic reverse accumulation for the detached-surface path estimator."""

from dataclasses import dataclass
import math

import torch


def dot(left, right):
    return (left * right).sum(-1, keepdim=True)


@dataclass
class Segment:
    direction: torch.Tensor
    distance: torch.Tensor
    source_cosine: torch.Tensor
    target_cosine: torch.Tensor
    area_scale: torch.Tensor
    weight: torch.Tensor


@torch.no_grad()
def path_blocks(mesh, origin, rays, paths, albedo, device):
    """Yield (measurement rows, triangle vertex IDs, dF/dvertex) at each hit.

    Each ray has one continuation, so parent indices are unique within a
    bounce. Multiple occurrences of a vertex are coalesced by the caller.
    """
    if not paths:
        return

    def fixed(value):
        return torch.as_tensor(value, device=device)

    origin, rays = fixed(origin), fixed(rays)
    brdf = albedo / math.pi
    states = []
    for bounce in paths:
        pixels, bary, parent, lit, light, energy = map(
            fixed, (bounce.pixels, bounce.bary, bounce.parent, bounce.lit, bounce.light, bounce.energy))
        ids = fixed(mesh.faces[bounce.face]).long()
        triangles = fixed(mesh.triangles[bounce.face])
        normal = fixed(mesh.normal[bounce.face])
        area2 = fixed(mesh.area2[bounce.face])[:, None]
        point = (bary[..., None] * triangles).sum(1)
        response = torch.zeros_like(area2)
        response_scale = brdf * energy[:, None]
        response[lit] = response_scale * dot(normal[lit], light).clamp_min(0)
        segment = None
        if states:
            previous = states[-1]
            delta = point - previous['point'][parent]
            distance = delta.norm(dim=-1, keepdim=True)
            direction = delta / distance
            source_cosine = dot(previous['normal'][parent], direction).clamp_min(0)
            target_cosine = -dot(normal, direction)
            area_scale = brdf / (fixed(bounce.area_pdf)[:, None] * distance.square())
            weight = area_scale * source_cosine * target_cosine.abs()
            segment = Segment(direction, distance, source_cosine, target_cosine, area_scale, weight)
            throughput = previous['throughput'][parent] * weight
        else:
            ray = rays[pixels]
            point = origin + ray * (dot(triangles[:, 0] - origin, normal) / dot(ray, normal))
            throughput = torch.ones_like(area2)
        normal_grad = torch.zeros_like(normal)
        normal_grad[lit] = throughput[lit] * response_scale * (dot(normal[lit], light) > 0) * light
        states.append(dict(pixels=pixels, bary=bary, parent=parent, ids=ids, triangles=triangles,
                           point=point, normal=normal, area2=area2, segment=segment, throughput=throughput,
                           suffix=response, normal_grad=normal_grad, point_grad=torch.zeros_like(point)))

    for depth in reversed(range(len(states))):
        state = states[depth]
        normal, area2, parent = state['normal'], state['area2'], state['parent']
        point_grad, normal_grad = state['point_grad'], state['normal_grad']
        a, b, c = state['triangles'].unbind(1)
        segment = state['segment']
        area_grad = 0.
        if segment is not None:
            previous = states[depth - 1]
            w, r = segment.direction, segment.distance
            upstream = previous['throughput'][parent] * state['suffix']
            previous['suffix'][parent] += segment.weight * state['suffix']

            # Reverse the source cosine, absolute target cosine, r^-2
            # exchange and target's relative area, holding q* fixed.
            source_normal = previous['normal'][parent]
            source_grad = upstream * segment.area_scale * segment.target_cosine.abs()
            source_grad *= dot(source_normal, w) > 0
            target_grad = upstream * segment.area_scale * segment.source_cosine * segment.target_cosine.sign()
            previous['normal_grad'][parent] += source_grad * w
            normal_grad -= target_grad * w
            direction_grad = source_grad * source_normal - target_grad * normal
            exchange = upstream * segment.weight
            area_grad = exchange / area2
            delta_grad = (direction_grad - w * (dot(w, direction_grad) + 2 * exchange)) / r
            previous['point_grad'][parent] -= delta_grad
            point_grad += delta_grad
        else:
            # Fixed camera ray: d tau = n·sum_i(bary_i * dv_i)/(n·ray).
            ray = rays[state['pixels']]
            point_grad = normal * (dot(point_grad, ray) / dot(normal, ray))

        cross_grad = (normal_grad - normal * dot(normal, normal_grad)) / area2 + area_grad * normal
        grad_b = torch.linalg.cross(c - a, cross_grad)
        grad_c = torch.linalg.cross(cross_grad, b - a)
        normal_blocks = torch.stack((-grad_b - grad_c, grad_b, grad_c), dim=1)
        blocks = normal_blocks + state['bary'][..., None] * point_grad[:, None]
        yield state['pixels'], state['ids'], blocks
