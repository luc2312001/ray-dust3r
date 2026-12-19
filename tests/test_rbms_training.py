"""Run as a module from the repository root, or via unittest discovery."""
import argparse
import json
import os
import subprocess
import sys
import time
import unittest

import torch

from dust3r.datasets import get_data_loader
from dust3r.inference import loss_of_one_batch
from dust3r.losses import ConfLoss, L21, RBMS, Regr3D
from dust3r.model import AsymmetricCroCo3DStereo
from tests.test_rbms import plane


def smoke(device, mode='E'):
    torch.manual_seed(19)
    model = AsymmetricCroCo3DStereo(img_size=(16, 16), patch_size=8, pos_embed='RoPE100',
                                    enc_embed_dim=32, enc_depth=1, enc_num_heads=4,
                                    dec_embed_dim=32, dec_depth=1, dec_num_heads=4).to(device)
    base = ConfLoss(Regr3D(L21), alpha=.2)
    settings = {'A': dict(rbms_enabled=False), 'B': dict(mode='tangent'),
                'C': dict(mode='metric'), 'D': dict(mode='slope'),
                'E': {}, 'F': dict(confidence_weighted=True)}
    criterion = RBMS(base, **settings[mode])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0001)
    first = next(model.enc_blocks.parameters())
    before = first.detach().clone()
    timings, aux, coverage = [], [], []
    gpu = torch.device(device).type == 'cuda'
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    for step in range(3):
        views = [plane(16, 16, batch=2, dtype=torch.float32, second=bool(i)) for i in range(2)]
        for i, view in enumerate(views):
            view.update(img=torch.randn(2, 3, 16, 16), true_shape=torch.tensor([[16, 16]]*2),
                        instance=[f'{step}-{i}-{b}' for b in range(2)],
                        scene=[f'scene-{b}' for b in range(2)])
        if gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        loss, stats = loss_of_one_batch(views, model, criterion, device, symmetrize_batch=True, ret='loss')
        optimizer.zero_grad()
        loss.backward()
        if not (loss.isfinite() and all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)):
            raise AssertionError('Nonfinite training loss or gradient')
        optimizer.step()
        if gpu:
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        aux.append(stats.get('rbms_aux', 0))
        coverage.append([stats.get(f'rbms_v{i}_fraction') for i in (1, 2)])
    assert not torch.equal(before, first)
    if sys.platform == 'win32':
        peak = int(subprocess.check_output(['powershell', '-NoProfile', '-Command',
                                            f'(Get-Process -Id {os.getpid()}).PeakWorkingSet64']))
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    print(json.dumps(dict(device=device, mode=mode, seconds=timings, weighted_aux=aux,
                          coverage=coverage, peak_cuda_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                          peak_working_set_bytes=peak)))


class TrainingTests(unittest.TestCase):
    def test_mixed_dataset_collate(self):
        # Mix samples with extra dataset-specific keys (e.g. DL3DV/DynamicReplica)
        # and samples with only the core DUSt3R keys (e.g. Co3d).
        base_pair = [dict(img=torch.zeros(3, 16, 16), label='a', instance='0'),
                     dict(img=torch.zeros(3, 16, 16), label='a', instance='1')]
        extra_pair = [dict(img=torch.zeros(3, 16, 16), label='b', instance='2',
                           scene='s0', camera='left', frame_number=0, has_depth=True),
                      dict(img=torch.zeros(3, 16, 16), label='b', instance='3',
                           scene='s0', camera='right', frame_number=0, has_depth=True)]
        loader = get_data_loader([extra_pair, base_pair], batch_size=2, num_workers=0,
                                 shuffle=False, drop_last=False, pin_mem=False)
        v1, v2 = next(iter(loader))
        self.assertEqual(set(v1.keys()), {'img', 'label', 'instance'})
        self.assertEqual(set(v2.keys()), {'img', 'label', 'instance'})
        self.assertEqual(v1['img'].shape, (2, 3, 16, 16))

    def test_cpu_updates(self):
        smoke('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_updates(self):
        smoke('cuda')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--mode', choices=list('ABCDEF'), default='E')
    args = parser.parse_args()
    smoke(args.device, args.mode)
