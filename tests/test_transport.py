import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dust3r.inference import loss_of_one_batch
from dust3r.transport.derivatives import path_blocks
from dust3r.transport.loss import TransportLoss, pair_residuals
from dust3r.transport.preprocess import Scene, build, main
from dust3r.transport.render import Mesh, replay, trace
from dust3r.transport.sparse import SparseProduct, load_factor, sparse_energy
from dust3r.transport.torch_mesh import TorchMesh
from dust3r.transport.validate import validate


class TransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        cls.cache = root / 'cache'
        vertices = np.array([[-2.203125, -2, 2], [2, -2, 2], [2, 2, 2], [-2.203125, 2, 2],
                             [-3, -3, -1], [3, -3, -1], [3, 3, -1], [-3, 3, -1]], dtype=float)
        faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]])
        np.savez(root / 'mesh.npz', vertices=vertices, faces=faces)
        cls.k = np.array([[1, 0, 1.], [0, 1, 1.], [0, 0, 1.]])
        cls.depth = np.full((3, 3), 2.)
        # Keep measured rays away from triangle edges; depth associations still
        # include the whole observation, with vertices at four image corners.
        measurement = np.zeros((3, 3), dtype=bool)
        measurement[1, 1:] = True
        cls.k[0, 2] += 0.1
        np.savez(root / 'camera.npz', camera_intrinsics=cls.k, camera_pose=np.eye(4),
                 depthmap=cls.depth, measurement_mask=measurement)
        manifest = root / 'scene.json'
        cls.manifest = manifest
        manifest.write_text(json.dumps(dict(scene='fixture', units='m', mesh='mesh.npz', observations=[
            dict(file='camera.npz', key=['fixture', 'pair', i], measurement_weight=weight)
            for i, weight in (('a', 1), ('b', 3))])), encoding='utf-8')
        cls.scene = Scene(manifest)
        cls.settings = dict(association_tolerance=0.21, mode='constant', sh_degree=1, strength=1.,
                            albedo=0.7, bounces=2, spp=8, replicates=2, lights=3, validation_lights=2,
                            block_epsilon=0.01, storage='float64', seed=91)
        cls.metadata = build(cls.scene, cls.cache, cls.settings)

    def test_path_blocks_and_held_out_finite_differences(self):
        delta = np.random.default_rng(45).normal(size=self.scene.vertices.shape) * 0.01
        for mode in ('constant', 'directional', 'sh'):
            settings = dict(self.settings, mode=mode, bounces=3)
            for configuration in list(self.scene.configurations(settings, np.random.default_rng(5)))[:4]:
                dense, frozen, central = self.configuration_jacobians(configuration, settings, delta)
                np.testing.assert_allclose(dense, frozen, rtol=1e-10, atol=1e-12, err_msg=mode)
                np.testing.assert_allclose(dense @ delta.ravel(), central, rtol=1e-6, atol=1e-10, err_msg=mode)
        report = validate(self.scene, self.metadata, delta, [1e-3])['results'][0]
        self.assertGreater(report['linear_change_rms'], 0)
        self.assertLess(report['central_difference_relative_error'], 1e-6)

    def configuration_jacobians(self, configuration, settings, delta):
        scene = self.scene
        verts = torch.from_numpy(scene.vertices)
        delta = torch.as_tensor(delta)
        n = scene.measurements[configuration['camera']]['pixels']
        sample_count = settings['spp'] * settings['replicates']
        analytic, frozen = np.zeros((2, n, len(verts), 3))
        central = np.zeros(n)
        step = 1e-4
        for origin, rays, random in scene.path_samples(configuration, settings):
            paths, background = scene.trace(scene.mesh, configuration, settings, origin, rays, random)
            for rows, ids, blocks in path_blocks(scene.mesh, origin, rays, paths, settings['albedo'], 'cpu'):
                np.add.at(analytic, (rows[:, None].numpy(), ids.numpy()), blocks.numpy() / sample_count)

            def image(v):
                return replay(v, scene.mesh, origin, rays, paths, background, settings['albedo'])

            frozen += torch.autograd.functional.jacobian(image, verts).numpy() / sample_count
            central += ((image(verts + step * delta) - image(verts - step * delta))
                        / (2 * step * sample_count)).numpy()
        return analytic.reshape(n, -1), frozen.reshape(n, -1), central

    def test_full_weighted_cache_and_transpose_match_dense(self):
        delta = torch.from_numpy(np.random.default_rng(54).normal(size=self.scene.vertices.shape)).requires_grad_()
        dense = []
        for config in self.metadata['configurations']:
            _, frozen, _ = self.configuration_jacobians(config, self.settings, delta.detach().numpy())
            dense.append(frozen * np.sqrt(config['weight'] / len(frozen)))
        matrix = torch.from_numpy(np.concatenate(dense))
        factor = load_factor(self.cache, self.metadata)
        image = SparseProduct.apply(delta, factor)
        expected = matrix @ delta.flatten()
        torch.testing.assert_close(image, expected, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(torch.autograd.grad(image.square().sum(), delta)[0].flatten(),
                                   2 * matrix.T @ expected, atol=1e-12, rtol=1e-10)
        self.assertEqual(len(factor[1]), int(matrix.reshape(len(matrix), -1, 3).ne(0).any(2).sum()))

    def test_indirect_transport_changes_remote_vertex_derivatives(self):
        config = self.metadata['configurations'][0]
        def remote_blocks(bounces):
            return [blocks[ids >= 4] for _, _, ids, blocks in
                    self.scene.jacobian_chunks(config, dict(self.settings, bounces=bounces))]
        self.assertEqual(sum(len(chunk) for chunk in remote_blocks(1)), 0)
        self.assertGreater(sum(len(chunk) for chunk in remote_blocks(2)), 0)

    def test_all_eligible_corner_observations_are_exported(self):
        for record in self.metadata['observations']:
            self.assertEqual(record['valid'], 9)
            self.assertEqual(record['eligible'], 4)
        with np.load(self.cache / 'associations.npz') as associations:
            for index in range(2):
                np.testing.assert_array_equal(associations[f'pixels_{index}'], [0, 2, 6, 8])

    def test_association_not_capped_at_legacy_pixel_budget(self):
        x, y = np.meshgrid(np.arange(18), np.arange(18))
        vertices = np.stack((x, y, np.ones_like(x)), -1).reshape(-1, 3).astype(float)
        a = np.arange(324).reshape(18, 18)[:-1, :-1].ravel()
        faces = np.concatenate((np.stack((a, a + 18, a + 1), -1),
                                np.stack((a + 1, a + 18, a + 19), -1)))
        observation = self.scene.observations[0]
        mask = np.ones((18, 18), dtype=bool)
        with patch.multiple(observation, k=np.eye(3), valid=mask, depth=np.ones(mask.shape)):
            record, pixels, ids, _ = observation.associate(Mesh(vertices, faces, 1e-7), 1e-5)
        self.assertEqual(record['eligible'], 324)
        np.testing.assert_array_equal(pixels, np.arange(324))
        np.testing.assert_array_equal(ids, pixels)

    def test_sh_complete_bands_and_dark_directional_rows(self):
        settings = dict(self.settings, mode='sh')
        configs = list(self.scene.configurations(settings, np.random.default_rng(2)))
        self.assertEqual([(c['camera'], c['basis']) for c in configs],
                         [(camera, basis) for camera in (0, 1) for basis in range(4)])
        np.testing.assert_allclose([c['weight'] for c in configs], [1 / 16] * 4 + [3 / 16] * 4)
        dark = dict(configs[0], directional=[0, 0, 1], basis=None)
        rows = list(self.scene.jacobian_chunks(dark, dict(settings, bounces=1)))
        self.assertEqual(sum(chunk[0] for chunk in rows), 2)
        self.assertEqual(sum(len(chunk[2]) for chunk in rows), 0)

    def test_reference_radiance_uses_single_escape_or_directional_connection(self):
        vertices = self.scene.vertices[:4]
        mesh = Mesh(vertices, self.scene.faces[:2], 1e-7)
        origin = np.zeros(3)
        rays = np.array([[0., 0., 1.], [1., 0., 0.]])
        samples = np.random.default_rng(8).random((1, 2, 2))
        for light, expected in ((None, [0.7, 1.]), (np.array([0., 0., -1.]), [0.7 / np.pi, 0.])):
            paths, background = trace(mesh, origin, rays, samples, bounces=1, directional=light)
            actual = replay(torch.from_numpy(vertices), mesh, origin, rays, paths, background, albedo=0.7)
            np.testing.assert_allclose(actual, expected, rtol=1e-12)

    def test_scale_gauge_and_shared_vertex(self):
        pose = torch.eye(4, dtype=torch.double)
        pose[:3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        pose[:3, 3] = torch.tensor([0.1, 0.2, 0.3])
        p = torch.tensor([[1., 2., 3.], [-1., 1., 3.], [2., -3., 4.]], dtype=torch.double, requires_grad=True)
        valid = torch.tensor([True, True, False])
        world = (2 * p.detach()) @ pose[:3, :3].T + pose[:3, 3]
        torch.testing.assert_close(pair_residuals(p, world, pose, valid), torch.zeros_like(p))
        world[0, 0] += 0.2
        residual = pair_residuals(p, world, pose, valid)
        blocks = np.arange(12, dtype=float).reshape(4, 3)
        factor = np.array([0, 2, 4]), np.array([0, 1, 0, 1]), blocks
        loss = sparse_energy(factor, 2, np.array([0, 0]), residual[:2])
        expected = (torch.from_numpy(blocks[::2]) @ residual[:2].mean(0)).square().sum()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertAlmostEqual(float((p.grad * p.detach()).sum()), 0., places=12)
        torch.testing.assert_close(p.grad[2], torch.zeros_like(p.grad[2]))

    def test_bvh_returns_nearest_hit_and_keeps_ray_order(self):
        triangle = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
        vertices = (triangle + np.arange(1, 34)[:, None, None] * [0, 0, 1]).reshape(-1, 3)
        faces = np.arange(len(vertices)).reshape(-1, 3)[::-1]
        mesh = Mesh(vertices, faces, 1e-7)
        origins = np.array([[0., 0., 0.], [3., 0., 0.], [0., 0., 3.5]])
        ids, distances, barycentrics = mesh.intersect(origins, np.tile([0., 0., 1.], (3, 1)))
        np.testing.assert_array_equal(ids, [32, -1, 29])
        np.testing.assert_allclose(distances, [1., np.inf, 0.5])
        np.testing.assert_allclose(barycentrics[[0, 2]], [[0.25, 0.25, 0.5]] * 2)
        for device in ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']:
            tensor_mesh = TorchMesh(vertices, faces, 1e-7, device)
            actual = tensor_mesh.intersect(torch.as_tensor(origins, device=device),
                                           torch.tensor([[0., 0., 1.]] * 3, dtype=torch.float64, device=device))
            for result, expected in zip(actual, (ids, distances, barycentrics)):
                np.testing.assert_allclose(result.cpu().numpy(), expected)

    def test_tensor_backend_build_replay_and_validate(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        scene = Scene(self.manifest, device=device)
        with patch.object(scene, 'make_mesh', side_effect=lambda vertices: TorchMesh(
                vertices, scene.faces, scene.mesh.ray_epsilon, device)):
            scene.mesh = scene.make_mesh(scene.vertices)
            output = self.cache.parent / 'tensor_cache'
            metadata = build(scene, output, dict(self.settings, storage='float32'))
            for actual, expected in zip(load_factor(output, metadata), load_factor(self.cache, self.metadata)):
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-6)
            cpu_delta = torch.randn((len(scene.vertices), 3), dtype=torch.float32, requires_grad=True)
            device_delta = cpu_delta.detach().to(device).requires_grad_()
            expected = SparseProduct.apply(cpu_delta, load_factor(self.cache, self.metadata))
            actual = SparseProduct.apply(device_delta, load_factor(output, metadata))
            torch.testing.assert_close(actual.cpu(), expected)
            torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), device_delta)[0].cpu(),
                                       torch.autograd.grad(expected.square().sum(), cpu_delta)[0])
            with np.load(output / 'associations.npz') as actual, np.load(self.cache / 'associations.npz') as expected:
                for key in expected.files:
                    np.testing.assert_array_equal(actual[key], expected[key])
            delta = np.random.default_rng(45).normal(size=scene.vertices.shape) * 0.01
            report = validate(scene, metadata, delta, [1e-3])['results'][0]
            self.assertLess(report['central_difference_relative_error'], 1e-6)

    def test_prepare_command_exports_portrait_observations_once(self):
        from dust3r import datasets
        from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
        import trimesh

        depth = np.arange(1, 7, dtype=np.float32).reshape(3, 2)
        intrinsics = np.array([[2., 0., 1.], [0., 2., 1.], [0., 0., 1.]])

        class Fixture(BaseStereoViewDataset):
            def __init__(self, ROOT, **kwargs):
                super().__init__(**kwargs)

            def __len__(self):
                return 2

            def __getitem__(self, index):
                return [dict(dataset='Fixture', label='room', instance=instance,
                             true_shape=(3, 2), depthmap=depth.T, valid_mask=depth.T > 0,
                             camera_intrinsics=intrinsics[[1, 0, 2]], camera_pose=np.eye(4))
                        for instance in ('shared', str(index))]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh = root / 'registered.ply'
            trimesh.Trimesh(self.scene.vertices, self.scene.faces, process=False).export(mesh)
            output = root / 'prepared'
            argv = ['preprocess', 'prepare', str(mesh), str(output), '--dataset', 'Fixture', '--root', str(root),
                    '--pairs', '0', '1', '--scene', 'room', '--units', 'm', '--measurement-cameras', '1']
            with patch.object(datasets, 'Fixture', Fixture, create=True), patch.object(sys, 'argv', argv):
                main()
            scene = Scene(output / 'scene.json')
            self.assertEqual(len(scene.observations), 3)
            self.assertEqual(len(scene.cameras), 1)
            np.testing.assert_array_equal(scene.observations[0].depth, depth)
            np.testing.assert_array_equal(scene.observations[0].k, intrinsics)
            np.testing.assert_array_equal(scene.vertices, self.scene.vertices)
            np.testing.assert_array_equal(scene.faces, self.scene.faces)

    def view(self, instance):
        camera = self.scene.observations[0]
        _, world_rays = camera.rays(camera.valid)
        world = world_rays.reshape(3, 3, 3) * self.depth[..., None]
        return dict(img=torch.zeros(1, 3, 3, 3), pts3d=torch.tensor(world[None], dtype=torch.float32),
                    true_shape=torch.tensor([[3, 3]]), valid_mask=torch.ones(1, 3, 3, dtype=torch.bool),
                    camera_intrinsics=torch.tensor(self.k[None], dtype=torch.float32),
                    camera_pose=torch.eye(4)[None], dataset=['fixture'], scene=['scene'], label=['pair'], instance=[instance])

    def test_original_symmetric_batch_training_hook(self):
        transport = TransportLoss(self.cache, weight=2., gate_tau=0.1)
        offset = torch.tensor(0.03, requires_grad=True)

        def model(view1, view2):
            return dict(pts3d=view1['pts3d'] + offset), dict(pts3d_in_other_view=view2['pts3d'])

        def criterion(*_):
            return (offset * 0 + 5), {'original': 5.}

        batch = self.view('a'), self.view('b')
        kwargs = dict(model=model, criterion=criterion, device='cpu', symmetrize_batch=True, ret='loss')
        original, _ = loss_of_one_batch(batch, **kwargs)
        loss, metrics = loss_of_one_batch(batch, transport=transport, **kwargs)
        self.assertEqual(metrics['transport_coverage'], 1.)
        self.assertGreater(metrics['transport_loss'], 0.)
        torch.testing.assert_close(loss - original, torch.tensor(2 * metrics['transport_loss']), atol=3e-7, rtol=0.)
        loss.backward()
        self.assertGreater(abs(float(offset.grad)), 0)
        missing = self.view('a'), self.view('uncached')
        loss, metrics = loss_of_one_batch(missing, transport=transport, **kwargs)
        self.assertEqual(metrics['transport_coverage'], 0.)
        torch.testing.assert_close(loss, original)
        batch[1]['camera_intrinsics'][0, 0, 0] *= 2
        with self.assertRaisesRegex(ValueError, 'camera/crop mismatch'):
            loss_of_one_batch(batch, transport=transport, **kwargs)
