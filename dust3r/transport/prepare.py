"""Export registered meshes and fixed-crop DUSt3R observations."""

import json
import tempfile
from pathlib import Path

import numpy as np

OBSERVATION_EXPORT_VERSION = 2


def load_mesh(path):
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as mesh:
            return mesh['vertices'], mesh['faces']
    import trimesh
    mesh = trimesh.load_mesh(path, process=False)
    return mesh.vertices, mesh.faces


def prepare_scene(mesh_path, output, dataset, pairs, scene, units, stride, max_cameras, validate, voxel_size=None,
                  device='cpu'):
    if output.exists():
        raise FileExistsError(f'Scene output already exists: {output}')
    for index in pairs:
        if not 0 <= index < len(dataset):
            raise ValueError(f'Pair index {index} is outside the dataset (length {len(dataset)})')

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.transport-') as temporary:
        payload = Path(temporary) / 'scene'
        payload.mkdir()
        observations = {}
        source_scenes = set()
        measured = 0
        export_all = getattr(dataset, 'transport_observations', None)
        groups = (export_all(pairs),) if export_all is not None else (dataset[index] for index in pairs)
        for views in groups:
            for view in views:
                key = tuple(view[name] for name in ('dataset', 'label', 'instance'))
                source_scene = view.get('scene')
                if source_scene is None and mesh_path is None:
                    raise ValueError('Depth fusion requires each dataset view to provide a scene ID')
                if source_scene is not None:
                    source_scenes.add((view['dataset'], source_scene))
                    if len(source_scenes) > 1:
                        raise ValueError(f'Pair indices span multiple dataset scenes: {sorted(source_scenes)}')
                depth = view['depthmap']
                mask = view['valid_mask']
                intrinsics = view['camera_intrinsics']
                height, width = view['true_shape']
                if width < height:
                    depth, mask = depth.T, mask.T
                    intrinsics = intrinsics[[1, 0, 2]]
                arrays = dict(depthmap=depth, valid_mask=mask, camera_intrinsics=intrinsics,
                              camera_pose=view['camera_pose'])

                if key in observations:
                    with np.load(payload / observations[key]['file'], allow_pickle=False) as previous:
                        if not all(np.array_equal(previous[field], value) for field, value in arrays.items()):
                            raise ValueError(f'Different crops or geometry for observation {key}')
                    continue

                weight = 0
                if measured < max_cameras and mask.any():
                    measurement = np.zeros_like(mask)
                    measurement[::stride, ::stride] = mask[::stride, ::stride]
                    if not measurement.any():
                        measurement.flat[np.flatnonzero(mask)[0]] = True
                    arrays['measurement_mask'] = measurement
                    weight = 1
                    measured += 1
                name = f'observation_{len(observations):04d}.npz'
                np.savez_compressed(payload / name, **arrays)
                observations[key] = dict(file=name, key=key, measurement_weight=weight)

        if mesh_path is None:
            from .fusion import FUSION_VERSION, fuse_depths

            def saved_observations():
                for record in observations.values():
                    with np.load(payload / record['file'], allow_pickle=False) as archive:
                        yield archive

            print(f'{scene}: fusing depth (TSDF integration on {device}; surface scan on {device}; '
                  'triangulation on CPU)', flush=True)
            vertices, faces, pitch = fuse_depths(saved_observations(), voxel_size, device=device)
            geometry = dict(method='depth_tsdf', voxel_size=pitch, version=FUSION_VERSION, fusion_device=device)
        else:
            vertices, faces = load_mesh(mesh_path)
            geometry = dict(method='registered_mesh')
        np.savez(payload / 'mesh.npz', vertices=vertices, faces=faces)
        manifest = payload / 'scene.json'
        data = dict(scene=scene, units=units, mesh='mesh.npz', geometry=geometry,
                    observation_export_version=OBSERVATION_EXPORT_VERSION,
                    observations=list(observations.values()))
        if source_scenes:
            data['source_scene'] = next(iter(source_scenes))
        manifest.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        validate(manifest)
        payload.rename(output)
    return output / 'scene.json'
