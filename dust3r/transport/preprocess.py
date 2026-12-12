"""Prepare, build, or validate scene caches: python -m dust3r.transport.preprocess --help."""

import argparse
import hashlib
import json
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import CACHE_VERSION, RAY_EPSILON_FRACTION
from .derivatives import path_blocks
from .render import GRAZING, Mesh, array_ops, flat_indices, length, sphere, trace
from .sparse import FACTOR_FILES


def mesh_array(mesh, value):
    if isinstance(mesh.normal, torch.Tensor):
        return torch.as_tensor(value, device=mesh.normal.device)
    return value


def host_array(value):
    return value.cpu().numpy() if isinstance(value, torch.Tensor) else value


def array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


class Observation:
    def __init__(self, root, entry):
        self.key = entry.get('key')
        if self.key is not None and (len(self.key) != 3 or not all(isinstance(s, str) for s in self.key)):
            raise ValueError('An observation key must be [dataset, label, instance]')
        with np.load(root / entry['file'], allow_pickle=False) as data:
            self.pose = np.asarray(data['camera_pose'], dtype=np.float64)
            self.k = np.asarray(data['camera_intrinsics'], dtype=np.float64)
            self.depth = np.asarray(data['depthmap'], dtype=np.float64)
            self.valid = np.isfinite(self.depth) & (self.depth > 0)
            if 'valid_mask' in data:
                if data['valid_mask'].shape != self.depth.shape:
                    raise ValueError('valid_mask and depthmap must have the same shape')
                self.valid &= data['valid_mask'].astype(bool)
            self.measurement = np.asarray(data['measurement_mask'], dtype=bool) if 'measurement_mask' in data else self.valid
        if self.depth.ndim != 2 or self.measurement.shape != self.depth.shape:
            raise ValueError('depthmap and measurement_mask must have matching (H, W) shapes')
        if self.pose.shape != (4, 4) or not np.isfinite(self.pose).all() or not np.allclose(self.pose[3], [0, 0, 0, 1]):
            raise ValueError('camera_pose must be a finite camera-to-world homogeneous matrix')
        rotation = self.pose[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or np.linalg.det(rotation) <= 0:
            raise ValueError('camera_pose must have a proper orthogonal rotation')
        if self.k.shape != (3, 3) or not np.isfinite(self.k).all() or not np.allclose(self.k[2], [0, 0, 1]):
            raise ValueError('camera_intrinsics must be a finite pinhole matrix')
        if np.linalg.det(self.k) == 0:
            raise ValueError('camera_intrinsics must be invertible')
        self.weight = float(entry.get('measurement_weight', 0))
        if not np.isfinite(self.weight) or self.weight < 0 or (self.weight > 0 and not self.measurement.any()):
            raise ValueError('Measurement weights must be nonnegative, with nonempty masks for measured cameras')

    def rays(self, mask):
        y, x = np.nonzero(mask)
        camera = np.linalg.solve(self.k, np.stack((x, y, np.ones_like(x)))).T
        world = camera @ self.pose[:3, :3].T
        return world / np.linalg.norm(world, axis=-1, keepdims=True), world

    def associate(self, mesh, tolerance):
        rays, world = self.rays(self.valid)
        origin = self.pose[:3, 3]
        points = origin + self.depth[self.valid, None] * world
        rays, origin, points = (mesh_array(mesh, a) for a in (rays, origin, points))
        xp, opts = array_ops(rays)
        face, distance, _ = mesh.intersect(xp.broadcast_to(origin, rays.shape), rays)
        on_surface = (face >= 0) & (xp.abs(distance - length(points - origin)) <= tolerance)
        on_surface &= (-rays * mesh.normal[face]).sum(-1) > GRAZING
        candidates = mesh.faces[face]
        distances = length(mesh.triangles[face] - points[:, None])
        nearest = distances.argmin(1)
        errors = distances[xp.arange(len(nearest), **opts), nearest]
        eligible = host_array(flat_indices(on_surface & (errors <= tolerance)))
        pixels = np.flatnonzero(self.valid)[eligible]
        rows = mesh_array(mesh, eligible)
        ids = host_array(candidates[rows, nearest[rows]])
        eligible_errors = host_array(errors[rows])
        height, width = self.depth.shape
        # Match BaseStereoViewDataset.transpose_to_landscape, including K row order.
        model_k = self.k
        if width < height:
            y, x = np.divmod(pixels, width)
            pixels = x * height + y
            model_k = self.k[[1, 0, 2]]
        metadata = dict(key=self.key, shape=[height, width], camera_pose=self.pose.tolist(),
                        model_intrinsics=model_k.tolist(), valid=int(self.valid.sum()), eligible=len(eligible),
                        coverage=len(eligible) / max(int(self.valid.sum()), 1),
                        association_rmse=float(np.sqrt(np.mean(eligible_errors ** 2))) if len(eligible) else None,
                        association_max=float(eligible_errors.max()) if len(eligible) else None)
        return metadata, pixels, ids, host_array(points[rows])


class Scene:
    def __init__(self, manifest, device='cpu'):
        self.device = torch.device(device)
        manifest = Path(manifest)
        spec = json.loads(manifest.read_text(encoding='utf-8'))
        self.name = spec['scene']
        self.units = spec['units']
        if not all(isinstance(s, str) and s for s in (self.name, self.units)):
            raise ValueError('scene and units must be nonempty strings')
        with np.load(manifest.parent / spec['mesh'], allow_pickle=False) as data:
            self.vertices = np.asarray(data['vertices'], dtype=np.float64)
            self.faces = np.asarray(data['faces'])
        v, f = self.vertices, self.faces
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all() or len(v) < 3:
            raise ValueError('vertices must be finite (N, 3) world points')
        if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in 'iu'
                or f.min() < 0 or f.max() >= len(v)):
            raise ValueError('faces must be nonempty (F, 3) integer vertex indices')
        self.length = float(spec.get('scene_length', np.linalg.norm(np.ptp(v, axis=0))))
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError('scene_length must be positive and finite')
        self.mesh = self.make_mesh(v)
        self.geometry_hash = array_hash(v, f)
        self.observations = [Observation(manifest.parent, entry) for entry in spec['observations']]
        self.cameras = [obs for obs in self.observations if obs.weight > 0]
        if not self.cameras:
            raise ValueError('Set measurement_weight on at least one observation')
        weights = np.array([obs.weight for obs in self.cameras])
        self.probabilities = weights / weights.max()
        self.probabilities /= self.probabilities.sum()
        self.measurements = [dict(key=o.key, probability=float(p), camera_pose=o.pose.tolist(),
                                  intrinsics=o.k.tolist(), shape=list(o.depth.shape),
                                  pixels=int(o.measurement.sum()), mask_hash=array_hash(o.measurement))
                             for o, p in zip(self.cameras, self.probabilities)]

    def make_mesh(self, vertices):
        ray_epsilon = RAY_EPSILON_FRACTION * self.length
        if self.device.type == 'cuda':
            from .torch_mesh import TorchMesh
            return TorchMesh(vertices, self.faces, ray_epsilon, self.device)
        return Mesh(vertices, self.faces, ray_epsilon)

    def configurations(self, settings, rng):
        if settings['mode'] == 'directional':
            lights = [(light.tolist(), None) for light in sphere(rng.random((settings['lights'], 2)))]
        elif settings['mode'] == 'sh':
            lights = [(None, basis) for basis in range((settings['sh_degree'] + 1) ** 2)]
        else:
            lights = [(None, None)]
        for camera, probability in enumerate(self.probabilities):
            for directional, basis in lights:
                yield dict(camera=camera, directional=directional, basis=basis,
                           weight=float(probability) / len(lights), path_seed=int(rng.integers(2**63)))

    def path_samples(self, configuration, settings, rays=None, start=0):
        obs = self.cameras[configuration['camera']]
        if rays is None:
            rays, _ = obs.rays(obs.measurement)
        rays = mesh_array(self.mesh, rays)
        origin = mesh_array(self.mesh, obs.pose[:3, 3])
        seeds = np.random.default_rng(configuration['path_seed'])
        for seed in seeds.integers(2**63, size=settings['replicates'] * settings['spp']):
            rng = np.random.Generator(np.random.PCG64(seed))
            # Draws are indexed by global row, independent of assembly chunk size.
            rng.bit_generator.advance(start * settings['bounces'] * 2)
            random = rng.random((len(rays), settings['bounces'], 2)).transpose(1, 0, 2)
            yield origin, rays, mesh_array(self.mesh, random)

    def trace(self, mesh, configuration, settings, origin, rays, random, statistics=None):
        light = configuration['directional']
        return trace(mesh, origin, rays, random, settings['bounces'],
                     None if light is None else mesh_array(mesh, np.asarray(light, dtype=np.float64)), configuration['basis'],
                     settings['strength'], statistics)

    def jacobian_chunks(self, configuration, settings, statistics=None):
        camera = self.cameras[configuration['camera']]
        rays, _ = camera.rays(camera.measurement)
        vertices = len(self.vertices)
        num_samples = settings['replicates'] * settings['spp']
        row_scale = np.sqrt(configuration['weight'] / len(rays)) / num_samples
        for start in range(0, len(rays), 256):
            chunk = rays[start:start + 256]
            keys, values = [], []
            for origin, directions, random in self.path_samples(configuration, settings, chunk, start):
                paths, _ = self.trace(self.mesh, configuration, settings, origin, directions, random, statistics)
                for rows, ids, blocks in path_blocks(self.mesh, origin, directions, paths,
                                                     settings['albedo'], self.device):
                    keys.append((rows[:, None] * vertices + ids).flatten())
                    values.append(blocks.flatten(0, 1))
            unique = torch.empty(0, dtype=torch.long, device=self.device)
            blocks = torch.empty((0, 3), dtype=torch.float64, device=self.device)
            if keys:
                unique, inverse = torch.unique(torch.cat(keys), return_inverse=True)
                blocks = blocks.new_zeros((len(unique), 3)).index_add_(0, inverse, torch.cat(values))
                nonzero = blocks.ne(0).any(1)
                unique, blocks = unique[nonzero], blocks[nonzero] * row_scale
                if not torch.isfinite(blocks).all():
                    raise ValueError('Nonfinite derivative blocks; inspect grazing and short paths')
            yield len(chunk), unique // vertices, unique % vertices, blocks


def write_factor(scene, payload, configurations, settings):
    """Write sorted row blocks incrementally, without materializing a dense Jacobian."""
    pointers = [np.zeros(1, dtype=np.int64)]
    count = rows_written = 0
    vertex_count = len(scene.vertices)
    if vertex_count - 1 > np.iinfo(np.int32).max:
        raise ValueError('Mesh vertex IDs exceed the sparse cache format')
    diagonal = torch.zeros((vertex_count, 3, 3), dtype=torch.float64, device=scene.device)
    storage = np.dtype(settings['storage']).newbyteorder('<')
    statistics = {key: mesh_array(scene.mesh, np.asarray(value)) for key, value in
                  dict(rejected_backfaces=0, finite_segments=0, min_segment_length=np.inf,
                       min_segment_cosine=np.inf).items()}
    with ExitStack() as files:
        id_file, block_file = [files.enter_context((payload / name).open('wb')) for name in FACTOR_FILES[1:]]
        for configuration in configurations:
            configuration['row_start'] = rows_written
            for size, rows, ids, blocks in scene.jacobian_chunks(configuration, settings, statistics):
                row_counts = np.bincount(host_array(rows), minlength=size)
                pointers.append(count + np.cumsum(row_counts))
                count += len(ids)
                rows_written += size
                stored = host_array(blocks).astype(storage)
                if not np.isfinite(stored).all() or (len(stored) and not np.any(stored != 0, axis=1).all()):
                    raise ValueError('Derivative blocks cannot be represented at this storage precision')
                host_array(ids).astype('<i4').tofile(id_file)
                stored.tofile(block_file)
                values = blocks.to(dtype=torch.float32).double() if storage.itemsize == 4 else blocks
                diagonal.index_add_(0, ids, values[:, :, None] * values[:, None, :])
    offsets = np.concatenate(pointers)
    if offsets[-1] <= np.iinfo(np.int32).max:
        offsets = offsets.astype(np.int32)
    np.save(payload / FACTOR_FILES[0], offsets, allow_pickle=False)
    blocks = host_array(diagonal)
    traces = np.trace(blocks, axis1=1, axis2=2)
    raw_trace = float(traces.sum())
    h0 = raw_trace / (3 * vertex_count)
    supported = traces > 0
    condition = np.full(vertex_count, np.nan)
    if h0 > 0:
        eig = np.maximum(np.linalg.eigvalsh(blocks[supported]), 0)
        floor = settings['block_epsilon'] * h0
        condition[supported] = (eig[:, -1] + floor) / (eig[:, 0] + floor)
    np.savez(payload / 'diagnostics.npz', trace=traces, condition=condition, diagonal=blocks)
    rows = len(offsets) - 1
    diagnostics = dict(raw_trace=raw_trace, h0=h0, supported_vertices=int(supported.sum()),
                       block_density=count / (rows * vertex_count),
                       factor_bytes=int(offsets.nbytes + count * (4 + 3 * storage.itemsize)),
                       paths={key: value.item() if np.isfinite(value.item()) else None
                              for key, value in statistics.items()})
    return dict(rows=rows, blocks=count, vertices=vertex_count, dtype=storage.str), diagnostics


def build(scene, output, settings):
    light_rng, validation_rng = [np.random.default_rng(s) for s in
                                 np.random.SeedSequence(settings['seed']).spawn(2)]
    records, associations, keys = [], {}, set()
    for obs in scene.observations:
        if obs.key is None:
            continue
        if tuple(obs.key) in keys:
            raise ValueError(f'Duplicate observation key {obs.key}')
        keys.add(tuple(obs.key))
        record, pixels, ids, points = obs.associate(scene.mesh, settings['association_tolerance'])
        index = len(records)
        records.append(record)
        valid = obs.valid.T if obs.depth.shape[1] < obs.depth.shape[0] else obs.valid
        associations.update({f'pixels_{index}': pixels, f'ids_{index}': ids, f'points_{index}': points,
                             f'valid_{index}': np.packbits(valid)})
    if not any(item['eligible'] for item in records):
        valid_pixels = sum(item['valid'] for item in records)
        raise ValueError(f'{scene.name}: no supported vertex associations across {valid_pixels} valid pixels '
                         f"at tolerance {settings['association_tolerance']:g} {scene.units}. "
                         'Inspect the mesh, camera alignment, and fusion voxel size.')

    configurations = list(scene.configurations(settings, light_rng))
    validation_settings = dict(settings, lights=settings['validation_lights'])
    held_out = list(scene.configurations(validation_settings, validation_rng))

    metadata = dict(version=CACHE_VERSION, scene=scene.name, units=scene.units, scene_length=scene.length,
                    geometry_hash=scene.geometry_hash, measurements=scene.measurements, observations=records,
                    settings=settings, configurations=configurations, held_out=held_out,
                    derivative=dict(grazing_cosine=GRAZING, ray_epsilon=scene.mesh.ray_epsilon,
                                    parameterization='fixed camera rays, detached secondary barycentrics and escape directions',
                                    shading='one-sided flat Lambertian', sensor='linear grayscale',
                                    depth='optical axis', sh='real orthonormal, uniform complete bands'),
                    software=dict(numpy=np.__version__, torch=str(torch.__version__), device=str(scene.device),
                                  cuda=torch.version.cuda if scene.device.type == 'cuda' else None))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Cache output already exists: {output}')
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.transport-') as temporary:
        payload = Path(temporary) / 'cache'
        payload.mkdir()
        metadata['factor'], metadata['diagnostics'] = write_factor(scene, payload, configurations, settings)
        np.savez(payload / 'associations.npz', **associations)
        np.savez_compressed(payload / 'measurement_masks.npz', *(o.measurement for o in scene.cameras))
        (payload / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        payload.rename(output)
    return metadata


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='export a registered mesh and fixed-crop dataset observations')
    prepare.add_argument('mesh', type=Path, nargs='?', help='registered mesh; omit with --from-depth')
    prepare.add_argument('output', type=Path, help='new scene directory')
    prepare.add_argument('--from-depth', action='store_true', help='fuse same-scene depth maps into a mesh')
    prepare.add_argument('--voxel-size', type=float, help='fusion voxel size in scene units (default: longest extent / 128)')
    prepare.add_argument('--dataset', required=True, help='DUSt3R dataset class name')
    prepare.add_argument('--root', required=True, help='root of the preprocessed DUSt3R dataset')
    prepare.add_argument('--pairs', nargs='+', type=int, required=True,
                         help='zero-based scene identifiers for CO3D; enumerate pairs covering all views for other datasets')
    prepare.add_argument('--scene', required=True, help='scene name in the manifest')
    prepare.add_argument('--units', required=True, help='common units for mesh, depths, and translations')
    prepare.add_argument('--resolution', nargs='+', type=positive, default=[224], help='square size or WIDTH HEIGHT')
    prepare.add_argument('--seed', type=positive, default=1, help='fixed dataset seed; use the same one in training')
    prepare.add_argument('--dataset-options', default='{}', help='extra constructor arguments as JSON, e.g. split')
    prepare.add_argument('--measurement-stride', type=positive, default=8, help='pixel grid spacing for the renderer')
    prepare.add_argument('--measurement-cameras', type=positive, default=2, help='maximum number of measured cameras')
    create = commands.add_parser('build', help='build one immutable scene cache in a new directory')
    create.add_argument('manifest', type=Path)
    create.add_argument('output', type=Path)
    create.add_argument('--association-tolerance', type=float, required=True, help='strict tolerance in scene units')
    create.add_argument('--mode', choices=['directional', 'constant', 'sh'], default='directional')
    create.add_argument('--sh-degree', type=int, choices=[0, 1, 2], default=1)
    create.add_argument('--strength', type=float, default=1.)
    create.add_argument('--albedo', type=float, default=0.7)
    create.add_argument('--bounces', type=positive, default=2, help='1 is the direct-only control')
    create.add_argument('--spp', type=positive, default=8, help='paths per measured pixel per replicate')
    create.add_argument('--replicates', type=positive, default=2)
    create.add_argument('--lights', type=positive, default=16, help='IID directional lights per camera')
    create.add_argument('--validation-lights', type=positive, default=4, help='independent held-out directional lights')
    create.add_argument('--block-epsilon', type=float, default=0.01)
    create.add_argument('--storage', choices=['float32', 'float64'], default='float32')
    create.add_argument('--seed', type=int, default=0)
    verify = commands.add_parser('validate', help='compare held-out derivatives and nonlinear renders')
    verify.add_argument('manifest', type=Path)
    verify.add_argument('cache', type=Path)
    verify.add_argument('displacement', type=Path, help='(N, 3) .npy displacement in world units')
    verify.add_argument('--steps', type=float, nargs='+', default=[0.01, 0.1, 1.])
    verify.add_argument('--spp', type=positive, help='override paths per pixel for validation')
    for command in (prepare, create, verify):
        command.add_argument('--device', choices=['cpu', 'cuda'], default='cpu', help='preprocessing device (default: cpu)')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('--device cuda requires an accessible CUDA GPU and a CUDA-enabled PyTorch installation')
    load_scene = partial(Scene, device=args.device)
    if args.command == 'prepare':
        from dust3r import datasets
        from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
        from .prepare import prepare_scene

        if args.from_depth == (args.mesh is not None):
            prepare.error('Supply either a registered mesh or --from-depth (omit the mesh positional argument)')
        if args.voxel_size is not None and (not args.from_depth or not np.isfinite(args.voxel_size) or args.voxel_size <= 0):
            prepare.error('--voxel-size must be positive and finite and used with --from-depth')

        dataset_class = getattr(datasets, args.dataset, None)
        if not isinstance(dataset_class, type) or not issubclass(dataset_class, BaseStereoViewDataset):
            prepare.error(f'Unknown DUSt3R dataset class: {args.dataset}')
        try:
            options = json.loads(args.dataset_options)
        except json.JSONDecodeError as error:
            prepare.error(f'Invalid --dataset-options: {error.msg}')
        if not isinstance(options, dict) or {'ROOT', 'resolution', 'seed', 'aug_crop'} & options.keys():
            prepare.error('--dataset-options must be a JSON object without ROOT, resolution, seed, or aug_crop')
        if len(args.resolution) > 2 or args.resolution[0] < args.resolution[-1]:
            prepare.error('--resolution must be a square size or WIDTH HEIGHT with WIDTH >= HEIGHT')
        resolution = args.resolution[0] if len(args.resolution) == 1 else tuple(args.resolution)
        dataset = dataset_class(ROOT=args.root, resolution=resolution, seed=args.seed, aug_crop=False, **options)
        manifest = prepare_scene(args.mesh, args.output, dataset, args.pairs, args.scene, args.units,
                                 args.measurement_stride, args.measurement_cameras, validate=load_scene,
                                 voxel_size=args.voxel_size, device=args.device)
        print(manifest)
    elif args.command == 'build':
        settings = vars(args).copy()
        for name in ('manifest', 'command', 'output', 'device'):
            del settings[name]
        if not (0 < args.albedo < 1 and args.seed >= 0 and
                all(np.isfinite(x) and x > 0 for x in (args.strength, args.block_epsilon, args.association_tolerance))):
            parser.error('Invalid albedo, diagnostic epsilon, seed, strength or association tolerance')
        result = build(load_scene(args.manifest), args.output, settings)
        print(json.dumps(dict(scene=result['scene'], diagnostics=result['diagnostics'],
                              observations=result['observations']), indent=2))
    else:
        from .validate import validate
        with (args.cache / 'metadata.json').open(encoding='utf-8') as stream:
            result = validate(load_scene(args.manifest), json.load(stream),
                              np.load(args.displacement, allow_pickle=False), args.steps, args.spp)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
