"""Prepare CO3D training scenes and optionally build their Stage 1 caches."""

import argparse
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


DEFAULT_SCENE_FRACTION = 0.10


def load_catalog(path, from_depth=False):
    jobs = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('The catalog must be a nonempty JSON list')
    names = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError('Each catalog entry must be an object')
        scene = job.get('scene')
        if not isinstance(scene, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', scene):
            raise ValueError('Each scene must be a portable directory name')
        if scene.casefold() in names:
            raise ValueError(f'Duplicate scene ID: {scene}')
        names.add(scene.casefold())
        for key in ('units',) if from_depth else ('mesh', 'units'):
            if not isinstance(job.get(key), str) or not job[key].strip():
                raise ValueError(f'{scene}: {key} must be a nonempty string')
        pairs = job.get('pairs')
        if not isinstance(pairs, list) or not pairs or not all(type(i) is int and i >= 0 for i in pairs):
            raise ValueError(f'{scene}: pairs must be a nonempty list of zero-based dataset indices')
        for key, value in (('association_tolerance', job.get('association_tolerance')), ('weight', job.get('weight', 1))):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{scene}: {key} must be positive and finite')
        if from_depth:
            job.pop('mesh', None)
        else:
            job['mesh'] = str((path.parent / job['mesh']).resolve())
    return jobs


def sample(jobs, count, mode, seed):
    if not 1 <= count <= len(jobs):
        raise ValueError(f'--count must be between 1 and {len(jobs)}')
    rng = random.Random(seed)
    remaining = sorted(jobs, key=lambda job: job['scene'])
    if mode == 'uniform':
        return rng.sample(remaining, count)
    chosen = []
    for _ in range(count):
        weights = [job.get('weight', 1) for job in remaining]
        scale = max(weights)
        index = rng.choices(range(len(remaining)), weights=[w / scale for w in weights], k=1)[0]
        chosen.append(remaining.pop(index))
    return chosen


def select_named_scenes(jobs, names):
    selected = {}
    for name in names:
        matches = [job for job in jobs if name in (job['scene'], job.get('source_scene'))]
        if len(matches) != 1:
            raise ValueError(f'Unknown or ambiguous scene: {name}. Use --mode all --dry-run to list scenes.')
        selected[matches[0]['scene']] = matches[0]
    return sorted(selected.values(), key=lambda job: job['scene'])


def co3d_for_preparation(root):
    from dust3r.datasets import Co3d

    return Co3d(ROOT=root, split='train', resolution=224, seed=1, aug_crop=False, mask_bg=True)


def discover_jobs(root, pairs_per_scene, association_tolerance):
    """Spread the selected pair indices across each CO3D sequence's frame range."""
    dataset = co3d_for_preparation(root)
    pairs_per_sequence = len(dataset.combinations)
    jobs = []
    for index, (category, sequence) in enumerate(dataset.scene_list):
        frame_count = len(dataset.scenes[category, sequence])
        if frame_count < 2:
            continue
        candidates = [i for i, (_, second) in enumerate(dataset.combinations) if second < frame_count]
        if not candidates:
            # CO3D clamps pair endpoints for sequences shorter than its minimum pair gap.
            candidates = list(range(pairs_per_sequence))
        count = min(pairs_per_scene, len(candidates))
        offsets = [(2 * i + 1) * len(candidates) // (2 * count) for i in range(count)]
        slug = re.sub(r'[^A-Za-z0-9_.-]', '-', f'{category}-{sequence}')
        jobs.append(dict(scene=f'co3d-{index:05d}-{slug}', source_scene=f'{category}/{sequence}',
                         units='dataset_units', association_tolerance=association_tolerance,
                         pairs=[index * pairs_per_sequence + candidates[offset] for offset in offsets]))
    if not jobs:
        raise ValueError('No CO3D training sequences with at least two frames were found')
    return jobs


def check_co3d_jobs(jobs, root, from_depth):
    dataset = co3d_for_preparation(root)
    seen = set()
    for job in jobs:
        if not from_depth and not Path(job['mesh']).is_file():
            raise ValueError(f"Mesh not found: {job['mesh']}. Use --from-depth to fuse the dataset depth maps.")
        if max(job['pairs']) >= len(dataset):
            raise ValueError(f"{job['scene']}: pair index exceeds the CO3D train split")
        source_scenes = {i // len(dataset.combinations) for i in job['pairs']}
        if len(source_scenes) != 1 or seen & source_scenes:
            raise ValueError(f"{job['scene']}: jobs must each reference a different single CO3D scene")
        source_name = '/'.join(dataset.scene_list[next(iter(source_scenes))])
        if job.get('source_scene', source_name) != source_name:
            raise ValueError(f"{job['scene']}: pair indices no longer refer to {job['source_scene']}")
        seen.update(source_scenes)


def run(jobs, args):
    plan_path = args.cache_root / 'selection.json'
    settings = dict(dataset_root=str(args.root.resolve()), scene_root=str(args.scene_root.resolve()),
                    mode=args.mode, seed=args.seed, count=args.count, jobs=jobs,
                    measurement_cameras=args.measurement_cameras, measurement_stride=args.measurement_stride,
                    probes=args.probes, spp=args.spp, replicates=args.replicates, bounces=args.bounces)
    if args.from_depth:
        settings['geometry'] = dict(method='depth_tsdf', voxel_size=args.voxel_size)
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding='utf-8')) != settings:
            raise ValueError('This cache root has a different selection or settings; use a new root')
    else:
        check_co3d_jobs(jobs, settings['dataset_root'], args.from_depth)
        if any(args.cache_root.glob('*/metadata.json')) or any(
                (args.scene_root / job['scene']).exists() for job in jobs):
            raise ValueError('Use new scene/cache output directories for this selection')
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=plan_path.parent, prefix='.selection-') as temporary:
            draft = Path(temporary) / plan_path.name
            draft.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
            draft.rename(plan_path)

    command = [sys.executable, '-m', 'dust3r.transport.preprocess']
    for job in jobs:
        scene = job['scene']
        scene_dir = args.scene_root / scene
        cache_dir = args.cache_root / scene
        manifest = scene_dir / 'scene.json'
        if not args.prepare_only and all(
                (cache_dir / name).is_file() for name in ('metadata.json', 'sketch.npy', 'associations.npz')):
            print(f'{scene}: cache already built', flush=True)
            continue
        if args.from_depth and manifest.is_file():
            from .fusion import FUSION_VERSION

            geometry = json.loads(manifest.read_text(encoding='utf-8')).get('geometry', {})
            if geometry.get('method') == 'depth_tsdf' and geometry.get('version', 1) < FUSION_VERSION:
                # Keep the old export intact. Resume an unfinished cache from a
                # versioned export with the current fusion algorithm instead.
                scene_dir = scene_dir.with_name(f'{scene}.tsdf-v{FUSION_VERSION}')
                manifest = scene_dir / 'scene.json'
                print(f'{scene}: replacing legacy fusion for this cache; original export kept', flush=True)
        if not manifest.is_file():
            if args.from_depth:
                mesh_options = [str(scene_dir), '--from-depth']
                if args.voxel_size is not None:
                    mesh_options += ['--voxel-size', str(args.voxel_size)]
            else:
                if not Path(job['mesh']).is_file():
                    raise ValueError(f"Mesh not found: {job['mesh']}")
                mesh_options = [job['mesh'], str(scene_dir)]
            print(f'{scene}: exporting scene', flush=True)
            subprocess.run(command + ['prepare', *mesh_options, '--dataset', 'Co3d',
                                      '--root', settings['dataset_root'], '--scene', scene, '--units', job['units'],
                                      '--resolution', '224', '--seed', '1', '--device', args.device,
                                      '--dataset-options', '{"split":"train","mask_bg":true}',
                                      '--measurement-cameras', str(args.measurement_cameras),
                                      '--measurement-stride', str(args.measurement_stride),
                                      '--pairs', *map(str, job['pairs'])], check=True)
        if args.prepare_only:
            print(f'{scene}: scene ready', flush=True)
            continue
        print(f'{scene}: building cache', flush=True)
        tolerance = job['association_tolerance']
        if tolerance is None:
            geometry = json.loads(manifest.read_text(encoding='utf-8'))['geometry']
            tolerance = geometry['voxel_size']
            print(f'{scene}: using association tolerance {tolerance:g} (one fusion voxel)', flush=True)
        subprocess.run(command + ['build', str(manifest), str(cache_dir), '--device', args.device,
                                  '--association-tolerance', str(tolerance),
                                  '--probes', str(args.probes), '--spp', str(args.spp),
                                  '--replicates', str(args.replicates), '--bounces', str(args.bounces)], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', type=Path, nargs='?', help='optional scene catalog; otherwise discover CO3D train scenes')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--count', type=int, help='number of scenes to sample')
    selection.add_argument('--fraction', type=float,
                           help=f'fraction of eligible scenes to sample (rounded up; default: {DEFAULT_SCENE_FRACTION:g})')
    selection.add_argument('--scenes', nargs='+', metavar='SCENE', help='exact scene IDs (e.g. tv/28_967_2810)')
    selection.add_argument('--all', action='store_true', help='alias for --mode all')
    parser.add_argument('--mode', choices=['uniform', 'weighted', 'all'],
                        help='scene sampling mode (default: uniform; a catalog alone selects all its scenes)')
    parser.add_argument('--seed', type=int, default=0, help='scene selection seed (not the crop seed)')
    parser.add_argument('--dry-run', action='store_true', help='print selected scenes without writing files')
    parser.add_argument('--prepare-only', action='store_true', help='export scenes without building caches')
    parser.add_argument('--from-depth', action='store_true', help='fuse the selected depths instead of using catalog meshes')
    parser.add_argument('--voxel-size', type=float, help='fusion voxel size in scene units (default: longest extent / 128)')
    parser.add_argument('--pairs-per-scene', type=int, help='pair budget for discovered scenes (default: 16)')
    parser.add_argument('--association-tolerance', type=float,
                        help='override the association tolerance (default for discovered scenes: one fusion voxel)')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--root', type=Path, default=Path('data/co3d_subset_processed'))
    parser.add_argument('--scene-root', type=Path, default=Path('scenes/co3d_224'))
    parser.add_argument('--cache-root', type=Path, default=Path('caches/co3d_224'))
    parser.add_argument('--measurement-cameras', type=int, default=2)
    parser.add_argument('--measurement-stride', type=int, default=8)
    parser.add_argument('--probes', type=int, default=16)
    parser.add_argument('--spp', type=int, default=8)
    parser.add_argument('--replicates', type=int, default=2)
    parser.add_argument('--bounces', type=int, default=2)
    args = parser.parse_args(argv)
    try:
        if args.all and args.mode not in (None, 'all'):
            raise ValueError('--all cannot be combined with a sampling mode other than all')
        if args.scenes and args.mode is not None:
            raise ValueError('--scenes cannot be combined with --mode')
        if args.mode == 'all' and (args.count is not None or args.fraction is not None):
            raise ValueError('--mode all cannot be combined with --count or --fraction')
        if args.fraction is not None and not 0 < args.fraction <= 1:
            raise ValueError('--fraction must be greater than 0 and at most 1')
        if min(args.measurement_cameras, args.measurement_stride, args.probes, args.spp, args.replicates, args.bounces) < 1:
            raise ValueError('Measurement and rendering counts must be positive')
        if args.pairs_per_scene is not None and (args.catalog is not None or args.pairs_per_scene < 1):
            raise ValueError('--pairs-per-scene must be positive and used without a catalog')
        tolerance = args.association_tolerance
        if tolerance is not None and (not math.isfinite(tolerance) or tolerance <= 0):
            raise ValueError('--association-tolerance must be positive and finite')
        args.from_depth = args.from_depth or args.catalog is None
        if args.voxel_size is not None and (not args.from_depth or not math.isfinite(args.voxel_size) or args.voxel_size <= 0):
            raise ValueError('--voxel-size must be positive and finite and used with --from-depth')
        if args.catalog is None:
            if args.mode == 'weighted':
                raise ValueError('--mode weighted requires a catalog with scene weights')
            catalog = discover_jobs(args.root, args.pairs_per_scene or 16, tolerance)
        else:
            catalog = load_catalog(args.catalog, from_depth=args.from_depth)
            if tolerance is not None:
                for job in catalog:
                    job['association_tolerance'] = tolerance
        if args.scenes:
            jobs = select_named_scenes(catalog, args.scenes)
            args.mode, args.seed, args.count = 'manual', None, len(jobs)
        elif args.all or args.mode == 'all' or (
                args.catalog is not None and args.mode is None and args.count is None and args.fraction is None):
            jobs = sorted(catalog, key=lambda job: job['scene'])
            args.mode, args.seed, args.count = 'all', None, len(jobs)
        else:
            args.mode = args.mode or 'uniform'
            if args.count is None:
                args.count = math.ceil(len(catalog) * (args.fraction or DEFAULT_SCENE_FRACTION))
            jobs = sample(catalog, args.count, args.mode, args.seed)
        names = [f"{job['source_scene']} ({job['scene']})" if 'source_scene' in job else job['scene'] for job in jobs]
        print('Selected scenes: ' + ', '.join(names), flush=True)
        if not args.dry_run:
            run(jobs, args)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
