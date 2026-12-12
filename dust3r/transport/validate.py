"""Held-out frozen and unrestricted path-transport fidelity checks."""

import numpy as np
import torch

from . import CACHE_VERSION
from .derivatives import path_blocks
from .render import replay


def validate(scene, metadata, displacement, steps, spp=None):
    if metadata['version'] != CACHE_VERSION:
        raise ValueError('Validation requires a rebuilt full sparse cache')
    if (metadata['geometry_hash'] != scene.geometry_hash or metadata['measurements'] != scene.measurements
            or metadata['scene_length'] != scene.length or metadata['units'] != scene.units):
        raise ValueError('Manifest geometry, measurement cameras/masks or coordinates differ from the cache')
    if displacement.shape != scene.vertices.shape or not np.isfinite(displacement).all():
        raise ValueError('displacement must be finite and match vertex shape (N, 3)')
    if not all(np.isfinite(step) and step > 0 for step in steps):
        raise ValueError('All validation steps must be positive and finite')
    displacement = np.asarray(displacement, dtype=np.float64)

    settings = metadata['settings'].copy()
    if spp is not None:
        settings['spp'] = spp
    count = settings['replicates'] * settings['spp']
    vertices = torch.as_tensor(scene.vertices, device=scene.device)
    delta = torch.as_tensor(displacement, dtype=vertices.dtype, device=scene.device)
    perturbations = [(scene.vertices + step * displacement, scene.vertices - step * displacement) for step in steps]
    perturbed = [tuple(torch.as_tensor(v, device=scene.device) for v in pair) for pair in perturbations]
    unrestricted = [[scene.make_mesh(v) for v in pair] for pair in perturbations]
    squared = np.zeros((len(steps), 8))
    dot = np.zeros(len(steps))

    for configuration in metadata['held_out']:
        n = scene.measurements[configuration['camera']]['pixels']
        linear = vertices.new_zeros(n)
        reference = torch.zeros_like(linear)
        changes = vertices.new_zeros((len(steps), 4, n))
        for origin, rays, random in scene.path_samples(configuration, settings):
            paths, background = scene.trace(scene.mesh, configuration, settings, origin, rays, random)

            def frozen(v):
                return replay(v, scene.mesh, origin, rays, paths, background, settings['albedo'])

            for rows, ids, blocks in path_blocks(scene.mesh, origin, rays, paths, settings['albedo'], scene.device):
                linear.index_add_(0, rows, (delta[ids] * blocks).sum((1, 2)) / count)
            reference += frozen(vertices) / count
            for index, (pair, meshes) in enumerate(zip(perturbed, unrestricted)):
                for sign, (v, mesh) in enumerate(zip(pair, meshes)):
                    changes[index, sign] += frozen(v) / count
                    new_paths, new_background = scene.trace(mesh, configuration, settings, origin, rays, random)
                    changes[index, sign + 2] += replay(v, mesh, origin, rays, new_paths, new_background,
                                                       settings['albedo']) / count

        for index, step in enumerate(steps):
            plus, minus, full, full_minus = changes[index]
            central = (plus - minus) / 2
            prediction = linear * step
            frozen_change = plus - reference
            full_change = full - reference
            full_central = (full - full_minus) / 2
            signals = (central - prediction, prediction, frozen_change - prediction,
                       frozen_change, full_change - prediction, full_change, full_central - prediction, full_central)
            weight = configuration['weight']
            squared[index] += weight * np.array([float(x.square().mean()) for x in signals])
            dot[index] += weight * float((prediction * full_change).mean())

    rows = []
    for step, values, inner in zip(steps, squared, dot):
        fd, linear, frozen_error, frozen, full_error, full, full_fd_error, full_fd = np.sqrt(values)
        alignment = float(np.clip(inner / (linear * full), -1, 1)) if linear * full else None
        rows.append(dict(step=step, central_difference_rms_error=float(fd / step),
                         central_difference_relative_error=float(fd / (linear + 1e-12)),
                         frozen_relative_error=float(frozen_error / (frozen + 1e-12)),
                         unrestricted_relative_error=float(full_error / (full + 1e-12)),
                         unrestricted_directional_relative_error=float(full_fd_error / (full_fd + 1e-12)),
                         unrestricted_image_change_cosine=alignment,
                         linear_change_rms=float(linear), frozen_change_rms=float(frozen),
                         unrestricted_change_rms=float(full)))
    return dict(held_out_configurations=len(metadata['held_out']), paths_per_pixel=count, results=rows)
