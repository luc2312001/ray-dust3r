import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dust3r.inference import loss_of_one_batch
from dust3r.transport.loss import TransportLoss, pair_residuals, sketch_energy
from dust3r.transport.preprocess import Scene, build, main, normalize
from dust3r.transport.render import Mesh, replay
from dust3r.transport.torch_mesh import TorchMesh
from dust3r.transport.validate import validate


class TransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        cls.cache = root / 'cache'
        vertices = np.array([[-2, -2, 2], [2, -2, 2], [2, 2, 2], [-2, 2, 2],
                             [-3, -3, -1], [3, -3, -1], [3, 3, -1], [-3, 3, -1]], dtype=float)
        faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]])
        np.savez(root / 'mesh.npz', vertices=vertices, faces=faces)
        cls.k = np.array([[1, 0, 1.], [0, 1, 1.], [0, 0, 1.]])
        cls.depth = np.full((3, 3), 2.)
        # Keep measured rays away from triangle edges; depth associations still
        # include the whole observation, with vertices at four image corners.
        measurement = np.zeros((3, 3), dtype=bool)
        measurement[1, 1] = True
        cls.k[0, 2] += 0.1
        np.savez(root / 'camera.npz', camera_intrinsics=cls.k, camera_pose=np.eye(4),
                 depthmap=cls.depth, measurement_mask=measurement)
        manifest = root / 'scene.json'
        cls.manifest = manifest
        manifest.write_text(json.dumps(dict(scene='fixture', units='m', mesh='mesh.npz', observations=[
            dict(file='camera.npz', key=['fixture', 'pair', i], measurement_weight=float(i == 'a'))
            for i in ('a', 'b')])), encoding='utf-8')
        cls.scene = Scene(manifest)
        cls.settings = dict(association_tolerance=0.21, samples=4, mode='constant', sh_degree=1, strength=1.,
                            albedo=0.7, bounces=2, spp=8, replicates=1, probes=8, validation_probes=3,
                            alpha=0., block_epsilon=0.01, storage='float32', seed=91)
        cls.metadata = build(cls.scene, cls.cache, cls.settings)

    def test_vjp_and_held_out_finite_differences(self):
        delta = np.random.default_rng(45).normal(size=self.scene.vertices.shape) * 0.01
        for mode in ('constant', 'directional', 'sh'):
            settings = dict(self.settings, mode=mode)
            probe = self.scene.probe(settings, seed=5)
            vjp = self.scene.vjp(probe, settings)
            rng = np.random.default_rng(probe['cotangent_seed'])
            cotangent = 2 * rng.integers(2, size=1) - 1
            central = 0.
            step = 1e-4
            for origin, rays, random in self.scene.path_samples(probe, settings):
                paths, background = self.scene.trace(self.scene.mesh, probe, settings, origin, rays, random)
                images = [replay(torch.from_numpy(self.scene.vertices + sign * step * delta), self.scene.mesh,
                                 origin, rays, paths, background, settings['albedo']).numpy() for sign in (1, -1)]
                central += (images[0] - images[1]) @ cotangent / (2 * step * settings['spp'])
            self.assertAlmostEqual(central, float((delta * vjp).sum()), places=9, msg=mode)
        report = validate(self.scene, self.metadata, delta, [1e-3])['results'][0]
        self.assertGreater(report['linear_change_rms'], 0)
        self.assertLess(report['central_difference_relative_error'], 1e-6)

    def test_indirect_transport_changes_the_vjp(self):
        probe = self.scene.probe(self.settings, seed=5)
        direct = self.scene.vjp(probe, dict(self.settings, bounces=1))
        indirect = self.scene.vjp(probe, self.settings)
        self.assertGreater(np.linalg.norm(indirect[4:]), 0)
        np.testing.assert_array_equal(direct[4:], 0.)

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
        sketch = np.arange(12, dtype=float).reshape(2, 3, 2)
        loss = sketch_energy(sketch, [0, 0], residual[:2])
        expected = (residual[:2].mean(0) @ torch.from_numpy(sketch[0])).square().mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertAlmostEqual(float((p.grad * p.detach()).sum()), 0., places=12)
        torch.testing.assert_close(p.grad[2], torch.zeros_like(p.grad[2]))
        whitened, _, _, diagnostic = normalize(sketch, alpha=1., epsilon=1e-8)
        eig = np.linalg.eigvalsh(whitened @ whitened.transpose(0, 2, 1) / 2)
        np.testing.assert_allclose(eig[:, 1:], diagnostic['h0'], rtol=5e-5)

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
            for mode in ('constant', 'directional', 'sh'):
                settings = dict(self.settings, mode=mode)
                probe = scene.probe(settings, seed=5)
                np.testing.assert_allclose(scene.vjp(probe, settings), self.scene.vjp(probe, settings),
                                           atol=1e-12, rtol=1e-10)

            output = self.cache.parent / 'tensor_cache'
            metadata = build(scene, output, self.settings)
            np.testing.assert_allclose(np.load(output / 'sketch.npy'), np.load(self.cache / 'sketch.npy'),
                                       atol=1e-12, rtol=1e-6)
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
