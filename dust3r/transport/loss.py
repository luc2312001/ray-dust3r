"""Pairwise pullback of offline vertex-space sketches, with no renderer imports."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import CACHE_VERSION


def pair_residuals(predicted, target_world, camera_pose, valid):
    """Scale over all valid points of both views; do not detach the scale."""
    rotation, origin = camera_pose[:3, :3], camera_pose[:3, 3]
    displacement = torch.where(valid[:, None], target_world - origin, 0.)
    predicted = torch.where(valid[:, None], predicted, 0.)
    target_local = displacement @ rotation
    count = valid.sum().clamp_min(1)
    target_scale = target_local.norm(dim=-1).sum() / count
    predicted_scale = predicted.norm(dim=-1).sum() / count
    scale = target_scale / predicted_scale.clamp_min(1e-8)
    return (scale * predicted) @ rotation.T - displacement


def sketch_energy(sketch, vertex_ids, residuals):
    """Average observations of shared vertices, then gather only their columns."""
    vertices, inverse, counts = np.unique(vertex_ids, return_inverse=True, return_counts=True)
    device = residuals.device
    average = residuals.new_zeros((len(vertices), 3)).index_add(
        0, torch.as_tensor(inverse, device=device), residuals)
    average = average / torch.as_tensor(counts, device=device)[:, None]
    columns = torch.as_tensor(sketch[vertices], dtype=residuals.dtype, device=device)
    projected = average.flatten() @ columns.flatten(0, 1)
    return projected.square().mean()


class TransportLoss:
    def __init__(self, root, weight, gate_tau=None, gate_power=2.):
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError('Transport weight must be positive and finite')
        if gate_tau is not None and (not math.isfinite(gate_tau) or gate_tau <= 0):
            raise ValueError('Transport gate threshold must be positive and finite')
        if not math.isfinite(gate_power) or gate_power <= 0:
            raise ValueError('Transport gate power must be positive and finite')
        self.weight = weight
        self.gate_tau = gate_tau
        self.gate_power = gate_power
        self.index = {}
        self.scenes = {}
        root = Path(root)
        paths = [root / 'metadata.json'] if (root / 'metadata.json').exists() else sorted(root.glob('*/metadata.json'))
        for path in paths:
            metadata = json.loads(path.read_text(encoding='utf-8'))
            if metadata['version'] != CACHE_VERSION:
                raise ValueError(f'Unsupported transport cache version in {path}')
            self.scenes[path.parent] = metadata
            for index, observation in enumerate(metadata['observations']):
                key = tuple(observation['key'])
                if key in self.index:
                    raise ValueError(f'Duplicate transport observation {key} across caches')
                self.index[key] = (path.parent, index, observation)
        if not self.index:
            raise ValueError(f'No transport cache observations under {root}')
        self._load = lru_cache(maxsize=8)(self._load)

    @staticmethod
    def _load(path):
        with np.load(path / 'associations.npz', allow_pickle=False) as data:
            associations = dict(data)
        sketch = np.load(path / 'sketch.npy', mmap_mode='r', allow_pickle=False)
        return associations, sketch

    def __call__(self, view1, view2, pred1, pred2):
        views = view1, view2
        keys = [zip(*(view[name] for name in ('dataset', 'label', 'instance'))) for view in views]
        matches = [(i, self.index.get(a), self.index.get(b)) for i, (a, b) in enumerate(zip(*keys))]
        matches = [(i, a, b) for i, a, b in matches if a is not None and b is not None and a[0] == b[0]]
        zero = pred1['pts3d'].new_zeros((), dtype=torch.float32)
        if not matches:
            return zero, dict(transport_loss=0., transport_coverage=0., transport_gate=0.)

        fields = 'true_shape', 'camera_intrinsics', 'camera_pose'
        camera_data = [{field: view[field].detach().cpu().numpy() for field in fields} for view in views]
        predictions = pred1['pts3d'].float(), pred2['pts3d_in_other_view'].float()
        losses, gates, checks = [], [], []
        for i, first, second in matches:
            path = first[0]
            scene_length = self.scenes[path]['scene_length']
            associations, sketch = self._load(path)
            predicted, target, masks, selected, ids = [], [], [], [], []
            for view, prediction, camera, (_, index, record) in zip(views, predictions, camera_data, (first, second)):
                shape_matches = list(camera['true_shape'][i]) == record['shape']
                intrinsics_match = np.allclose(camera['camera_intrinsics'][i], record['model_intrinsics'],
                                               rtol=1e-6, atol=1e-5)
                pose_matches = np.allclose(camera['camera_pose'][i], record['camera_pose'], rtol=1e-6, atol=1e-6)
                if not (shape_matches and intrinsics_match and pose_matches):
                    raise ValueError(f"Transport cache camera/crop mismatch for {record['key']}")
                points = view['pts3d'][i].reshape(-1, 3).float()
                mask = view['valid_mask'][i].flatten()
                pixels = torch.as_tensor(associations[f'pixels_{index}'], device=points.device)
                expected = torch.as_tensor(associations[f'points_{index}'], dtype=points.dtype, device=points.device)
                checks.append((mask[pixels] & torch.isclose(points[pixels], expected, rtol=2e-6,
                                                           atol=scene_length * 1e-5).all(-1)).all())
                predicted.append(prediction[i].reshape(-1, 3))
                target.append(points)
                masks.append(mask)
                selected.append(pixels)
                ids.append(associations[f'ids_{index}'])
            if not any(len(item) for item in ids):
                continue
            # Include unsampled valid points in the scale and optional gate.
            mask = torch.cat(masks)
            flat_pixels = torch.cat((selected[0], selected[1] + masks[0].numel()))
            residual = pair_residuals(torch.cat(predicted), torch.cat(target), view1['camera_pose'][i].float(), mask)
            gate = residual.new_ones(())
            if self.gate_tau is not None:
                rmse = (residual.detach().square().sum() / mask.sum().clamp_min(1)).sqrt() / scene_length
                gate = (1 + (rmse / self.gate_tau).pow(self.gate_power)).reciprocal()
            energy = sketch_energy(sketch, np.concatenate(ids), residual[flat_pixels])
            gates.append(gate)
            losses.append(gate * energy)

        if checks and not torch.stack(checks).all():
            raise ValueError('Transport sample depth/validity differs from the reference crop')
        batch_size = len(predictions[0])
        loss = torch.stack(losses).sum() / batch_size if losses else zero
        return self.weight * loss, dict(transport_loss=float(loss.detach()),
                                        transport_coverage=len(losses) / batch_size,
                                        transport_gate=float(torch.stack(gates).mean()) if gates else 0.)
