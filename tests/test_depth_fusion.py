import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dust3r.transport import RAY_EPSILON_FRACTION
from dust3r.transport.fusion import extract_surface, fuse_depths, integrate_numpy, integrate_torch
from dust3r.transport.prepare import prepare_scene
from dust3r.transport.render import Mesh
from dust3r.transport.torch_mesh import TorchMesh


class DepthFusionTest(unittest.TestCase):
    def observations(self):
        depth = np.full((16, 16), 2.)
        k = np.array([[16., 0., 7.5], [0., 16., 7.5], [0., 0., 1.]])
        left, right = np.eye(4), np.eye(4)
        right[0, 3] = 0.125
        return [dict(depthmap=depth, valid_mask=np.ones_like(depth, bool), camera_intrinsics=k, camera_pose=pose,
                     true_shape=depth.shape, dataset='fixture', scene='room', label='room', instance=str(i))
                for i, pose in enumerate((left, right))]

    def test_two_calibrated_views_fuse_to_one_front_facing_plane(self):
        vertices, faces, pitch = fuse_depths(self.observations(), voxel_size=0.1)
        self.assertEqual(pitch, 0.1)
        np.testing.assert_allclose(vertices[:, 2], 2.)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        self.assertTrue(np.all(np.cross(b - a, c - a)[:, 2] < 0))
        self.assertEqual(len(np.unique(vertices, axis=0)), len(vertices))

    def test_tensor_tsdf_matches_numpy_with_mixed_image_sizes_and_masks(self):
        cameras = []
        for i in range(5):  # Exercise a full batch and a shorter final batch.
            depth = np.full((7 + i, 9 - i), 1.7 + 0.05 * i)
            valid = np.ones_like(depth, dtype=bool)
            depth[0, 0] = np.nan
            valid[:2, :2] = False
            k = np.array([[9., 0., 3.7], [0., 8., 4.2], [0., 0., 1.]])
            cameras.append((depth, valid, k, np.eye(3), np.array([0.03 * i, 0.01, 0.02])))
        shape, origin, pitch = (9, 7, 18), np.array([-0.33, -0.28, -0.31]), 0.173
        expected_field, expected_mask = integrate_numpy(cameras, shape, origin, pitch)
        self.assertTrue(expected_mask.any())
        self.assertFalse(expected_mask.all())
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        field, mask = integrate_torch(cameras, shape, origin, pitch, device)
        self.assertEqual(field.device.type, device)
        self.assertEqual(mask.device.type, device)
        np.testing.assert_array_equal(mask.cpu().numpy(), expected_mask)
        np.testing.assert_allclose(field.cpu().numpy(), expected_field, atol=1e-7)

    def test_tensor_surface_scan_produces_the_same_mesh_as_numpy(self):
        field = np.broadcast_to(np.array([1., 0.6, -0.2, -1.], dtype=np.float32), (5, 6, 4)).copy()
        observed = np.ones_like(field, dtype=bool)
        observed[2, 2, :] = False
        origin = np.array([0.4, -0.1, 1.])
        expected = extract_surface(field, observed, origin, 0.1)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        actual = extract_surface(torch.as_tensor(field, device=device), torch.as_tensor(observed, device=device),
                                 origin, 0.1)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])

    def test_prepare_rejects_unrelated_scenes_before_fusing(self):
        views = self.observations()
        views[1]['scene'] = 'unrelated'
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'export'
            with patch('dust3r.transport.fusion.fuse_depths') as fuse:
                with self.assertRaisesRegex(ValueError, 'multiple dataset scenes'):
                    prepare_scene(None, output, [views], [0], 'test', 'm', 1, 2, validate=None)
                fuse.assert_not_called()
            self.assertFalse(output.exists())

    def test_far_depth_spikes_do_not_set_the_grid_scale_or_carve_the_surface(self):
        views = self.observations()
        views[0]['depthmap'] = views[0]['depthmap'].copy()
        views[0]['depthmap'][8, 8] = 400.
        vertices, faces, pitch = fuse_depths(views)
        self.assertLess(pitch, 0.03)
        self.assertGreater(len(faces), 0)
        np.testing.assert_allclose(vertices[:, 2], 2., atol=1e-6)
        self.assertEqual(views[0]['depthmap'][8, 8], 400.)

    def test_fusion_removes_slivers_rejected_at_renderer_scene_scale(self):
        field = np.ones((120, 3, 3), dtype=np.float32)
        field[:2, :, 0] = -1.
        field[-1, 1, 1] = -9e-6
        for pitch in (0.01, 1., 35.):
            with self.subTest(pitch=pitch):
                origin = np.array([13., -17., 22.]) * pitch
                vertices, faces = extract_surface(field, np.ones_like(field, dtype=bool), origin, pitch)
                self.assertEqual(len(faces), 32)  # Keep the main surface, not the distant slivers.
                ray_epsilon = RAY_EPSILON_FRACTION * np.linalg.norm(np.ptp(vertices, axis=0))
                Mesh(vertices, faces, ray_epsilon)
                TorchMesh(vertices, faces, ray_epsilon, device='cuda' if torch.cuda.is_available() else 'cpu')
