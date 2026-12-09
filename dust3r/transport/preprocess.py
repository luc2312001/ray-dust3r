"""Prepare, build, or validate scene caches: python -m dust3r.transport.preprocess --help."""

import argparse
import hashlib
import json
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import CACHE_VERSION, RAY_EPSILON_FRACTION
from .render import GRAZING, Mesh, array_ops, flat_indices, length, replay, sphere, trace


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

    def associate(self, mesh, tolerance, count, rng):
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
        selected = np.sort(rng.choice(eligible, min(count, len(eligible)), replace=False))
        pixels = np.flatnonzero(self.valid)[selected]
        sample_ids = mesh_array(mesh, selected)
        ids = host_array(candidates[sample_ids, nearest[sample_ids]])
        eligible_errors = host_array(errors[mesh_array(mesh, eligible)])
        height, width = self.depth.shape
        # Match BaseStereoViewDataset.transpose_to_landscape, including K row order.
        model_k = self.k
        if width < height:
            y, x = np.divmod(pixels, width)
            pixels = x * height + y
            model_k = self.k[[1, 0, 2]]
        metadata = dict(key=self.key, shape=[height, width], camera_pose=self.pose.tolist(),
                        model_intrinsics=model_k.tolist(), valid=int(self.valid.sum()), eligible=len(eligible),
                        samples=len(selected), inclusion_probability=len(selected) / max(len(eligible), 1),
                        coverage=len(eligible) / max(int(self.valid.sum()), 1),
                        association_rmse=float(np.sqrt(np.mean(eligible_errors ** 2))) if len(eligible) else None,
                        association_max=float(eligible_errors.max()) if len(eligible) else None)
        return metadata, pixels, ids, host_array(points[sample_ids])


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

    def probe(self, settings, seed):
        rng = np.random.default_rng(seed)
        camera = int(rng.choice(len(self.cameras), p=self.probabilities))
        light, basis = None, None
        if settings['mode'] == 'directional':
            light = sphere(rng.random(2)).tolist()
        elif settings['mode'] == 'sh':
            # Uniform basis p_q = beta_q = 1/Q, so sqrt(beta_q / p_q) = 1.
            basis = int(rng.integers((settings['sh_degree'] + 1) ** 2))
        return dict(camera=camera, directional=light, basis=basis,
                    cotangent_seed=int(rng.integers(2**63)), path_seed=int(rng.integers(2**63)))

    def path_samples(self, probe, settings):
        obs = self.cameras[probe['camera']]
        rays, _ = obs.rays(obs.measurement)
        rays = mesh_array(self.mesh, rays)
        origin = mesh_array(self.mesh, obs.pose[:3, 3])
        rng = np.random.default_rng(probe['path_seed'])
        for _ in range(settings['replicates'] * settings['spp']):
            random = rng.random((settings['bounces'], 2, len(rays), 2))
            yield origin, rays, mesh_array(self.mesh, random)

    def trace(self, mesh, probe, settings, origin, rays, random):
        light = probe['directional']
        return trace(mesh, origin, rays, random, settings['bounces'],
                     None if light is None else mesh_array(mesh, np.asarray(light)), probe['basis'], settings['strength'])

    def vjp(self, probe, settings):
        n = self.measurements[probe['camera']]['pixels']
        rng = np.random.default_rng(probe['cotangent_seed'])
        cotangent = torch.as_tensor((2 * rng.integers(2, size=n) - 1) / np.sqrt(n), device=self.device)
        vertices = torch.as_tensor(self.vertices, device=self.device).requires_grad_()
        for origin, rays, random in self.path_samples(probe, settings):
            paths, background = self.trace(self.mesh, probe, settings, origin, rays, random)
            image = replay(vertices, self.mesh, origin, rays, paths, background, settings['albedo'])
            if image.requires_grad:
                (image @ cotangent).backward()
        # A miss or entirely dark path is a legitimate zero measurement.
        if vertices.grad is None:
            return np.zeros_like(self.vertices)
        return vertices.grad.cpu().numpy() / (settings['replicates'] * settings['spp'])


def normalize(sketch, alpha, epsilon):
    probes = sketch.shape[-1]
    blocks = (sketch @ sketch.transpose(0, 2, 1)) / probes
    eig, basis = np.linalg.eigh(blocks)
    traces = np.trace(blocks, axis1=1, axis2=2)
    supported = traces > 0
    h0 = float(traces[supported].mean() / 3) if supported.any() else 0.
    gram = sketch.reshape(-1, probes)
    total = np.square(gram.T @ gram / probes).sum()
    coupling = float(np.clip(1 - np.square(blocks).sum() / total, 0, 1)) if total > 0 else None
    condition = None
    if h0:
        eig = np.maximum(eig, 0)
        condition = (eig[:, -1] + epsilon * h0) / (eig[:, 0] + epsilon * h0)
        if alpha:
            transform = (basis * (eig[:, None, :] / h0 + epsilon) ** (-alpha / 2)) @ basis.transpose(0, 2, 1)
            sketch = transform @ sketch
    diagnostics = dict(raw_trace=float(traces.sum()), h0=h0, supported_vertices=int(supported.sum()),
                       off_diagonal_energy_fraction=coupling)
    return sketch, traces, condition, diagnostics


def build(scene, output, settings):
    association_rng, probe_rng, validation_rng = [np.random.default_rng(s) for s in
                                                  np.random.SeedSequence(settings['seed']).spawn(3)]
    records, associations, keys = [], {}, set()
    for obs in scene.observations:
        if obs.key is None:
            continue
        if tuple(obs.key) in keys:
            raise ValueError(f'Duplicate observation key {obs.key}')
        keys.add(tuple(obs.key))
        record, pixels, ids, points = obs.associate(scene.mesh, settings['association_tolerance'],
                                                   settings['samples'], association_rng)
        index = len(records)
        records.append(record)
        associations.update({f'pixels_{index}': pixels, f'ids_{index}': ids, f'points_{index}': points})
    if not any(item['samples'] for item in records):
        valid_pixels = sum(item['valid'] for item in records)
        raise ValueError(f'{scene.name}: no supported vertex associations across {valid_pixels} valid pixels '
                         f"at tolerance {settings['association_tolerance']:g} {scene.units}. "
                         'Inspect the mesh, camera alignment, and fusion voxel size.')

    probes = [scene.probe(settings, int(probe_rng.integers(2**63))) for _ in range(settings['probes'])]
    held_out = [scene.probe(settings, int(validation_rng.integers(2**63)))
                for _ in range(settings['validation_probes'])]
    sketch = np.stack([scene.vjp(probe, settings) for probe in probes], axis=-1)
    if not np.isfinite(sketch).all():
        raise ValueError('Nonfinite VJPs; inspect mesh units, grazing and short paths')
    sketch, traces, condition, diagnostics = normalize(sketch, settings['alpha'], settings['block_epsilon'])
    if not diagnostics['supported_vertices']:
        raise ValueError('Scene has zero transport sensitivity at this probe budget')
    sketch = sketch.astype(settings['storage'])
    if not np.isfinite(sketch).all() or not np.any(sketch):
        raise ValueError('Sketch cannot be represented in the requested storage precision')

    metadata = dict(version=CACHE_VERSION, scene=scene.name, units=scene.units, scene_length=scene.length,
                    geometry_hash=scene.geometry_hash, measurements=scene.measurements, observations=records,
                    settings=settings, probes=probes, held_out=held_out, diagnostics=diagnostics,
                    derivative=dict(grazing_cosine=GRAZING, ray_epsilon=scene.mesh.ray_epsilon,
                                    parameterization='fixed primary hits, reference-area secondary replay',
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
        np.save(payload / 'sketch.npy', sketch, allow_pickle=False)
        np.savez(payload / 'associations.npz', **associations)
        np.savez(payload / 'diagnostics.npz', trace=traces, condition=condition)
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
    prepare.add_argument('--pairs', nargs='+', type=int, required=True, help='zero-based, same-scene dataset pair indices')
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
    create.add_argument('--samples', type=positive, default=256, help='maximum sampled pixels per observation')
    create.add_argument('--mode', choices=['directional', 'constant', 'sh'], default='directional')
    create.add_argument('--sh-degree', type=int, choices=[0, 1, 2], default=1)
    create.add_argument('--strength', type=float, default=1.)
    create.add_argument('--albedo', type=float, default=0.7)
    create.add_argument('--bounces', type=positive, default=2, help='1 is the direct-only control')
    create.add_argument('--spp', type=positive, default=8, help='paths per measured pixel per replicate')
    create.add_argument('--replicates', type=positive, default=2)
    create.add_argument('--probes', type=positive, default=16)
    create.add_argument('--validation-probes', type=positive, default=4)
    create.add_argument('--alpha', type=float, default=0.)
    create.add_argument('--block-epsilon', type=float, default=0.01)
    create.add_argument('--storage', choices=['float16', 'float32'], default='float32')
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
        if not (0 < args.albedo < 1 and 0 <= args.alpha <= 1 and args.seed >= 0 and
                all(np.isfinite(x) and x > 0 for x in (args.strength, args.block_epsilon, args.association_tolerance))):
            parser.error('Invalid albedo, block normalization, seed, strength or association tolerance')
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
