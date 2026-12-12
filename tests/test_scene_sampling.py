import argparse
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dust3r.transport import CACHE_VERSION
from dust3r.transport.prepare import OBSERVATION_EXPORT_VERSION
from dust3r.transport.sample_scenes import discover_jobs, load_catalog, main, run, sample
from dust3r.transport.sparse import FACTOR_FILES


class SceneSamplingTest(unittest.TestCase):
    def test_sampling_is_unique_and_independent_of_catalog_order(self):
        jobs = [{'scene': f'scene-{i}', 'weight': i + 1} for i in range(8)]
        for mode in ('uniform', 'weighted'):
            with self.subTest(mode=mode):
                selected = sample(jobs, 3, mode, 42)
                self.assertEqual(len({job['scene'] for job in selected}), 3)
                self.assertEqual(sample(jobs[::-1], 3, mode, 42), selected)
        with self.assertRaisesRegex(ValueError, '--count'):
            sample(jobs, 9, 'uniform', 42)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        dataset_root = root / 'dataset'
        dataset_root.mkdir()
        (dataset_root / 'selected_seqs_train.json').write_text(json.dumps({'tv': {'sequence': [1, 2]}}))
        self.args = argparse.Namespace(root=dataset_root, scene_root=root / 'scenes', cache_root=root / 'caches',
                                       mode='uniform', seed=42, count=1, measurement_cameras=2,
                                       measurement_stride=8, lights=8, illumination='directional', sh_degree=1,
                                       spp=2, replicates=1, bounces=1, device='cpu',
                                       prepare_only=False, from_depth=False, voxel_size=None)
        self.catalog = root / 'registered_scenes.json'
        self.mesh = root / 'mesh.npz'
        self.mesh.touch()
        self.catalog.write_text(json.dumps([dict(scene='test', mesh=self.mesh.name, units='m',
                                                association_tolerance=0.01, pairs=[0, 1])]), encoding='utf-8')
        self.jobs = load_catalog(self.catalog)

    def test_resume_from_export_does_not_need_source_mesh(self):
        def interrupt_after_export(command, *, check):
            if command[3] == 'prepare':
                destination = Path(command[5])
                destination.mkdir(parents=True)
                (destination / 'scene.json').write_text(json.dumps(
                    dict(observation_export_version=OBSERVATION_EXPORT_VERSION)))
            else:
                raise subprocess.CalledProcessError(1, command)

        with patch('dust3r.transport.sample_scenes.subprocess') as child:
            child.run.side_effect = interrupt_after_export
            with self.assertRaises(subprocess.CalledProcessError):
                run(self.jobs, self.args)
        self.mesh.unlink()
        with patch('dust3r.transport.sample_scenes.subprocess') as child:
            run(self.jobs, self.args)
        self.assertEqual([call.args[0][3] for call in child.run.call_args_list], ['build'])

        completed = self.args.cache_root / 'test'
        completed.mkdir()
        (completed / 'metadata.json').write_text(json.dumps(dict(version=CACHE_VERSION)))
        for name in ('associations.npz', *FACTOR_FILES):
            (completed / name).touch()
        with patch('dust3r.transport.sample_scenes.subprocess') as child:
            run(self.jobs, self.args)
        child.run.assert_not_called()

    def test_fresh_selection_rejects_missing_mesh_before_writing_plan(self):
        self.mesh.unlink()
        with self.assertRaisesRegex(ValueError, 'Mesh not found'):
            run(self.jobs, self.args)
        self.assertFalse((self.args.cache_root / 'selection.json').exists())

    def test_rejects_changed_settings_in_existing_cache_root(self):
        with patch('dust3r.transport.sample_scenes.subprocess'):
            run(self.jobs, self.args)
        self.args.spp += 1
        with self.assertRaisesRegex(ValueError, 'different selection or settings'):
            run(self.jobs, self.args)

    def test_catalog_rejects_duplicate_scene_ids(self):
        job = json.loads(self.catalog.read_text(encoding='utf-8'))[0]
        self.catalog.write_text(json.dumps([job, dict(job, scene='TEST')]), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate scene ID'):
            load_catalog(self.catalog)

    def test_all_prepare_only_exports_every_scene_then_builds_on_rerun(self):
        (self.args.root / 'selected_seqs_train.json').write_text(
            json.dumps({'tv': {'sequence': [1, 2], 'sequence2': [1, 2]}}))
        job = json.loads(self.catalog.read_text(encoding='utf-8'))[0]
        self.catalog.write_text(json.dumps([job, dict(job, scene='second', pairs=[500])]), encoding='utf-8')
        argv = [str(self.catalog), '--all', '--root', str(self.args.root),
                '--scene-root', str(self.args.scene_root), '--cache-root', str(self.args.cache_root)]

        def export(command, *, check):
            self.assertEqual(command[3], 'prepare')
            destination = Path(command[5])
            destination.mkdir(parents=True)
            (destination / 'scene.json').write_text(json.dumps(
                dict(observation_export_version=OBSERVATION_EXPORT_VERSION)))

        with patch('dust3r.transport.sample_scenes.subprocess') as child:
            child.run.side_effect = export
            main(argv + ['--prepare-only'])
            self.assertEqual(child.run.call_count, 2)
        self.assertFalse((self.args.cache_root / 'test').exists())
        self.assertFalse((self.args.cache_root / 'second').exists())
        with patch('dust3r.transport.sample_scenes.subprocess') as child:
            main(argv)
        self.assertEqual([call.args[0][3] for call in child.run.call_args_list], ['build', 'build'])

    def test_all_and_count_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main([str(self.catalog), '--all', '--count', '1'])
        self.assertEqual(error.exception.code, 2)

    def test_from_depth_does_not_require_catalog_mesh(self):
        job = json.loads(self.catalog.read_text(encoding='utf-8'))[0]
        del job['mesh']
        self.catalog.write_text(json.dumps([job]), encoding='utf-8')
        argv = [str(self.catalog), '--all', '--from-depth', '--prepare-only', '--voxel-size', '0.1',
                '--root', str(self.args.root), '--scene-root', str(self.args.scene_root),
                '--cache-root', str(self.args.cache_root)]
        with patch('dust3r.transport.sample_scenes.subprocess') as child:
            main(argv)
        command = child.run.call_args.args[0]
        self.assertEqual(command[3:8], ['prepare', str(self.args.scene_root / 'test'), '--from-depth',
                                       '--voxel-size', '0.1'])

    def test_discovers_sequence_identifiers_in_distinct_training_scenes(self):
        split = {'tv': {'sequence': list(range(16)), 'single-frame': [1], 'second': list(range(20))}}
        (self.args.root / 'selected_seqs_train.json').write_text(json.dumps(split))
        jobs = discover_jobs(self.args.root, association_tolerance=None)
        self.assertEqual([job['source_scene'] for job in jobs], ['tv/sequence', 'tv/second'])
        for job, index in zip(jobs, (0, 2)):
            self.assertEqual(job['pairs'], [index * 495])

    def test_co3d_export_loads_every_reference_frame_not_just_pair_endpoints(self):
        from dust3r.transport.sample_scenes import co3d_for_preparation

        (self.args.root / 'selected_seqs_train.json').write_text(
            json.dumps({'tv': {'sequence': [3, 7, 8, 15]}}))
        dataset = co3d_for_preparation(str(self.args.root))

        def load(obj, sequence, frame, resolution, rng, mask_bg):
            return dict(img=None, depthmap=np.full((2, 2), int(frame != 8), dtype=np.float32),
                        camera_intrinsics=np.eye(3, dtype=np.float32),
                        camera_pose=np.eye(4, dtype=np.float32), instance=str(frame))

        with patch.object(dataset, '_load_observation', side_effect=load) as load_frame:
            observations = list(dataset.transport_observations([0]))
        self.assertEqual([view['instance'] for view in observations], ['3', '7', '15'])
        self.assertEqual([call.args[2] for call in load_frame.call_args_list], [3, 7, 8, 15])

    def test_catalog_free_cli_fuses_and_uses_voxel_size_for_tolerance(self):
        argv = ['--root', str(self.args.root), '--count', '1',
                '--scene-root', str(self.args.scene_root), '--cache-root', str(self.args.cache_root)]

        def launch(command, *, check):
            if command[3] == 'prepare':
                self.assertIn('--from-depth', command)
                destination = Path(command[4])
                destination.mkdir(parents=True)
                (destination / 'scene.json').write_text(json.dumps({'geometry': {'voxel_size': 0.125}}))
            else:
                self.assertEqual(command[command.index('--association-tolerance') + 1], '0.125')

        with patch('dust3r.transport.sample_scenes.subprocess') as child:
            child.run.side_effect = launch
            main(argv)
        self.assertEqual([call.args[0][3] for call in child.run.call_args_list], ['prepare', 'build'])

    def test_sampling_cli_count_fraction_default_and_all(self):
        jobs = [{'scene': f's{i:02}'} for i in range(11)]
        for flags, expected in (([], 2), (['--count', '3'], 3), (['--fraction', '0.25'], 3), (['--mode', 'all'], 11)):
            with self.subTest(flags=flags), patch('dust3r.transport.sample_scenes.discover_jobs', return_value=jobs):
                with patch('dust3r.transport.sample_scenes.run') as execute:
                    main(flags)
                self.assertEqual(len(execute.call_args.args[0]), expected)

    def test_manual_cli_selects_exact_scene_ids(self):
        jobs = [{'scene': 'one', 'source_scene': 'tv/first'}, {'scene': 'two', 'source_scene': 'tv/second'},
                {'scene': 'three', 'source_scene': 'tv/third'}]
        with patch('dust3r.transport.sample_scenes.discover_jobs', return_value=jobs):
            with patch('dust3r.transport.sample_scenes.run') as execute:
                main(['--scenes', 'tv/first', 'three'])
            self.assertEqual(execute.call_args.args[0], [jobs[0], jobs[2]])

    def test_cli_rejects_conflicting_or_invalid_selection(self):
        for flags in (['--mode', 'all', '--fraction', '0.5'], ['--scenes', 'tv/first', '--mode', 'uniform'],
                      ['--fraction', '0'], ['--fraction', 'nan']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(flags)

    def test_resume_regenerates_legacy_depth_export_without_overwriting_it(self):
        self.args.from_depth = True
        old_export = self.args.scene_root / 'test' / 'scene.json'
        old_manifest = json.dumps({'geometry': {'method': 'depth_tsdf', 'voxel_size': 2.55}})
        with patch('dust3r.transport.sample_scenes.subprocess'):
            run(self.jobs, self.args)
        old_export.parent.mkdir(parents=True)
        old_export.write_text(old_manifest, encoding='utf-8')

        with patch('dust3r.transport.sample_scenes.subprocess') as child:
            run(self.jobs, self.args)
        prepare, build = [call.args[0] for call in child.run.call_args_list]
        self.assertEqual(prepare[3], 'prepare')
        self.assertEqual(Path(build[4]), Path(prepare[4]) / 'scene.json')
        self.assertNotEqual(Path(prepare[4]), old_export.parent)
        self.assertEqual(old_export.read_text(encoding='utf-8'), old_manifest)
