import math
import unittest

import torch

from dust3r.losses import ConfLoss, L21, RBMS, Regr3D
from dust3r.rbms import SurfaceSupervision, camera_rays, gram, ray_jacobian


def plane(height=4, width=5, batch=1, dtype=torch.float64, second=False, device='cpu'):
    def tensor(x):
        return torch.tensor(x, device=device, dtype=dtype)

    k = tensor([[12, .5, width/2], [0, 13, height/2], [0, 0, 1]])
    pose = torch.eye(4, device=device, dtype=dtype)
    if second:
        pose[:3, :3] = tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        pose[:3, 3] = tensor([.7, .2, .1])
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
    xyz = torch.stack((x, y, torch.ones_like(x)), -1).to(dtype) @ k.inverse().T * 2
    world = xyz @ pose[:3, :3].T + pose[:3, 3]

    def batches(value):
        return value.unsqueeze(0).repeat(batch, *([1] * value.ndim))

    return dict(camera_intrinsics=batches(k), camera_pose=batches(pose), pts3d=batches(world),
                valid_mask=batches(torch.ones_like(x, dtype=torch.bool)), depthmap=batches(xyz[..., 2]))


def predictions(views, distort=0.):
    out = []
    for gt, key in zip(views, ('pts3d', 'pts3d_in_other_view')):
        pts = gt['pts3d'].clone()
        pts[..., 0] += distort * pts[..., 1]
        out.append({key: pts.requires_grad_(), 'conf': torch.ones_like(pts[..., 0])})
    return out


def auxiliary(views, preds, **settings):
    points, scale = Regr3D(L21).get_all_pts3d(*views, *preds, return_scale=True)
    return SurfaceSupervision(**settings)(points, scale, views, preds)


class RBMSTests(unittest.TestCase):
    def test_training_geometry_uses_pointmap_precision(self):
        views = [plane(), plane(second=True)]  # deliberately double metadata
        preds = predictions(views, .2)
        for p in preds:
            for key, value in p.items():
                p[key] = value.detach().float().requires_grad_()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            total, _ = RBMS(ConfLoss(Regr3D(L21)))(*views, *preds)
        self.assertEqual(total.dtype, torch.float32)
        total.backward()
        for p in preds:
            grad = next(iter(p.values())).grad
            self.assertEqual(grad.dtype, torch.float32)
            self.assertTrue(grad.isfinite().all())

    def test_equality_pose_depth_and_precision(self):
        for dtype in (torch.float32, torch.float64):
            views = [plane(dtype=dtype), plane(3, 4, second=True, dtype=dtype)]
            del views[1]['depthmap']
            preds = predictions(views)
            metric, slope, stats = auxiliary(views, preds)
            self.assertEqual(stats['rbms_v2_accepted'], 12)
            self.assertEqual((metric + slope).item(), 0.)
            (metric + slope).sum().backward()
            for p in preds:
                self.assertEqual(next(iter(p.values())).grad.abs().max().item(), 0.)
            pts, scale = Regr3D(L21).get_all_pts3d(*views, *preds, return_scale=True)
            center = SurfaceSupervision().reference(pts[1], pts[5], views[1], views[0]['camera_pose'], scale)[-2]
            torch.testing.assert_close((center * scale).flatten(), views[1]['camera_pose'][0, :3, 3])

    def test_parity_and_zero_weight(self):
        views = [plane(), plane(second=True)]
        preds = predictions(views, .2)
        base = ConfLoss(Regr3D(L21), alpha=.2)
        del views[0]['camera_intrinsics']
        args = (*views, *preds)
        variables = [next(iter(p.values())) for p in preds]
        loss, details = base(*args)
        grads = torch.autograd.grad(loss, variables)
        for settings in (dict(lambda_rbms=0), dict(rbms_enabled=False)):
            actual, info = RBMS(base, **settings)(*args)
            self.assertTrue(torch.equal(actual, loss))
            self.assertEqual(info, details)
            for a, b in zip(torch.autograd.grad(actual, variables), grads):
                self.assertTrue(torch.equal(a, b))

    def test_empty_and_invalid(self):
        for case in ('invalid', 'thin', 'degenerate', 'grazing'):
            views = [plane(1 if case == 'thin' else 4) for _ in range(2)]
            for gt in views:
                if case == 'invalid':
                    gt['valid_mask'].zero_()
                    gt['pts3d'].fill_(math.nan)
                elif case == 'degenerate':
                    gt['pts3d'].zero_()
                elif case == 'grazing':
                    gt['pts3d'][..., 2] = gt['pts3d'][..., 1]
                    gt['pts3d'][..., 1] = 0
            preds = predictions(views)
            metric, slope, stats = auxiliary(views, preds)
            self.assertEqual(stats['rbms_v1_accepted'], 0)
            self.assertEqual((metric + slope).item(), 0.)
            (metric + slope).sum().backward()
            for p in preds:
                self.assertTrue(next(iter(p.values())).grad.isfinite().all())

    def test_diagonal_jump_and_pair_reduction(self):
        views = [plane(2, 2, batch=2) for _ in range(2)]
        for gt in views:
            gt['depthmap'][0, 0, 1] = 2.08
            gt['depthmap'][0, 1, 0] = 1.92
            gt['valid_mask'][0, 0, 0] = False
            gt['pts3d'][0, 0, 0] = math.nan
        preds = predictions(views, .2)
        metric, slope, stats = auxiliary(views, preds)
        self.assertEqual(stats['rbms_v1_depth'], 1)
        self.assertEqual(stats['rbms_v1_accepted'], 2)
        self.assertEqual((metric + slope)[0].item(), 0)
        self.assertGreater(metric[1].item(), 0)
        (metric + slope).mean().backward()
        self.assertTrue(preds[0]['pts3d'].grad.isfinite().all())
        views[0]['valid_mask'][0, 0, 0] = True
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            auxiliary(views, preds)

    def test_scale_and_gradients(self):
        views = [plane(2, 2), plane(2, 2, second=True)]
        preds = predictions(views, .2)
        def loss(a, b):
            maps = [dict(pts3d=a), dict(pts3d_in_other_view=b)]
            return torch.stack(auxiliary(views, maps)[:2])
        args = [next(iter(p.values())) for p in preds]
        torch.testing.assert_close(loss(*args), loss(*(p * 3 for p in args)), atol=1e-10, rtol=1e-8)
        self.assertTrue(torch.autograd.gradcheck(loss, args, atol=2e-5, rtol=1e-4))
        self.assertTrue(all(g.norm() > 0 for g in torch.autograd.grad(loss(*args).sum(), args)))

    def test_ablation_and_fp32_agreement(self):
        views = [plane(), plane(second=True)]
        preds = predictions(views, .2)
        g, s, _ = auxiliary(views, preds)
        for mode, expected in [('metric', (g, 0*s)), ('slope', (0*g, s))]:
            actual = auxiliary(views, preds, mode=mode)
            for a, b in zip(actual[:2], expected):
                torch.testing.assert_close(a, b)
        tangent, zero, _ = auxiliary(views, preds, mode='tangent')
        self.assertGreater(tangent.item(), 0)
        self.assertEqual(zero.item(), 0)
        for p in preds:
            p['conf'].requires_grad_()
        weighted = auxiliary(views, preds, confidence_weighted=True)
        for a, b in zip(weighted[:2], (g, s)):
            torch.testing.assert_close(a, b)
        sum(weighted[:2]).sum().backward()
        self.assertTrue(all(p['conf'].grad is None for p in preds))
        views = [plane(dtype=torch.float32), plane(second=True, dtype=torch.float32)]
        outputs = auxiliary(views, predictions(views, .2))
        for a, b in zip(outputs[:2], (g, s)):
            torch.testing.assert_close(a.double(), b, atol=2e-6, rtol=2e-5)

    def test_empty_baseline_and_collapsed_prediction(self):
        views = [plane(), plane(second=True)]
        preds = predictions(views)
        criterion = RBMS(ConfLoss(Regr3D(L21)))
        for p in preds:
            with torch.no_grad():
                next(iter(p.values())).zero_()
        loss, _ = criterion(*views, *preds)
        self.assertTrue(loss.isfinite())
        loss.backward()
        for gt in views:
            gt['valid_mask'].zero_()
        zero, details = criterion(*views, *preds)
        self.assertEqual(zero.item(), 0)
        self.assertTrue(all(math.isfinite(v) for v in details.values()))
        zero.backward()
        views_none_depth = [plane(), plane(second=True)]
        views_none_depth[1]['depthmap'] = None
        m, s, _ = auxiliary(views_none_depth, predictions(views_none_depth))
        self.assertEqual((m + s).item(), 0.)

    def test_weighted_slope_against_pixel_loop_oracle(self):
        # Independent reference: solve the angular quadratic form directly,
        # on unequal grids, with nonuniform weights and a displaced observer.
        views = [plane(2, 3), plane(3, 4, second=True)]
        preds = predictions(views, .2)
        points, scale = Regr3D(L21).get_all_pts3d(*views, *preds, return_scale=True)
        weighted_sum = weight_sum = 0.
        for i, (gt, pred) in enumerate(zip(views, preds)):
            h, w = gt['valid_mask'].shape[1:]
            conf = torch.arange(1, 1+h*w, dtype=scale.dtype).reshape(1, h, w)
            pred['conf'] = conf
            inverse = gt['camera_intrinsics'][0].inverse()
            center = gt['camera_pose'][0, :3, 3] / scale.item()
            def logs(pts):
                return .5 * ((pts[0]-center).square().sum(-1) + 1e-12).log()
            residual = logs(points[i+2]) - logs(points[i])
            for y in range(h-1):
                for x in range(w-1):
                    for j, k, step in ((y, x, 1), (y+1, x+1, -1)):
                        q = inverse @ inverse.new_tensor([k, j, 1])
                        ray = q / q.norm()
                        J = (torch.eye(3, dtype=q.dtype)-torch.outer(ray, ray)) @ inverse[:, :2] / q.norm()
                        delta = step * torch.stack((residual[j, k+step]-residual[j, k],
                                                    residual[j+step, k]-residual[j, k]))
                        squared = delta @ torch.linalg.solve(J.T @ J, delta)
                        c = conf[0, [j, j, j+step], [k, k+step, k]]
                        weight = (c/(1+c)).mean()
                        weighted_sum += weight * ((squared + 1e-6).sqrt() - .001)
                        weight_sum += weight
        _, slope, _ = auxiliary(views, preds, confidence_weighted=True)
        torch.testing.assert_close(slope[0], weighted_sum/weight_sum, atol=1e-12, rtol=1e-10)

    def test_rigid_and_stretch_in_normalized_gauge(self):
        views = [plane(), plane()]
        for gt in views:
            gt['pts3d'][..., 0] += .5 / 12 * gt['pts3d'][..., 1]  # remove skew
        preds = predictions(views)
        pts, scale = Regr3D(L21).get_all_pts3d(*views, *preds, return_scale=True)
        for stretch in (1., 1.5):
            def transform(x):
                return torch.stack((-x[..., 1], stretch*x[..., 0], x[..., 2]), -1) + 1
            transformed = (*pts[:2], transform(pts[2]), transform(pts[3]), *pts[4:])
            metric, _, _ = SurfaceSupervision()(transformed, scale, views, preds)
            expected = math.hypot(.5*(stretch**2-1), .001)-.001
            self.assertAlmostEqual(metric.item(), expected, places=10)

    def test_calibration_and_plane_identities(self):
        gt = plane()
        k = gt['camera_intrinsics']
        rays, lengths, axes = camera_rays(k, 4, 5)
        jac = ray_jacobian(rays, lengths, axes[:, None, None])
        uv = k.new_tensor([2., 1., 1.])
        def ray(pixel):
            q = torch.linalg.solve(k[0], pixel)
            return q / q.norm()
        for i in (0, 1):
            step = torch.zeros_like(uv)
            step[i] = 1e-5
            torch.testing.assert_close((ray(uv + step)-ray(uv - step))/2e-5, jac[0, 1, 2, :, i])
        p, q = gt['pts3d'][0, 0, :2]
        r, s = p.norm(), q.norm()
        torch.testing.assert_close((p-q).square().sum(), (r-s)**2+r*s*(rays[0,0,0]-rays[0,0,1]).square().sum())
        k[0, 0, 1] = 0
        k[0, 1, 1] = k[0, 0, 0]
        rays, lengths, axes = camera_rays(k, 4, 5)
        jac = ray_jacobian(rays, lengths, axes[:, None, None])
        d, j = rays[0, 0, 0], jac[0, 0, 0]
        r = 2 / d[2]
        grad_log = -j[2] / d[2]
        angular = gram(j.T)
        surface = r*r*(torch.outer(grad_log, grad_log) + angular)
        torch.testing.assert_close(surface, torch.eye(2, dtype=k.dtype)*(2/12)**2)
        torch.testing.assert_close(grad_log @ torch.linalg.solve(angular, grad_log), 1/d[2]**2-1)
        torch.testing.assert_close(surface.det().sqrt(), r*r*angular.det().sqrt()/d[2])
        self.assertLessEqual(torch.linalg.cond(surface), 1/d[2]**4)
