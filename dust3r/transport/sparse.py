"""Row-compressed Jacobian blocks and the online factor/transpose products."""

from pathlib import Path

import numpy as np
import torch


FACTOR_FILES = ('row_ptr.npy', 'vertex_ids.bin', 'blocks.bin')


def load_factor(path, metadata):
    path = Path(path)
    layout = metadata['factor']
    pointers = np.load(path / FACTOR_FILES[0], allow_pickle=False)
    count = layout['blocks']
    dtype = np.dtype(layout['dtype'])
    if (pointers.shape != (layout['rows'] + 1,) or pointers[0] != 0 or pointers[-1] != count
            or np.any(np.diff(pointers) < 0)):
        raise ValueError(f'Invalid sparse Jacobian row offsets: {path}')
    arrays = []
    for name, dtype, shape in zip(FACTOR_FILES[1:], ('<i4', dtype), ((count,), (count, 3))):
        if (path / name).stat().st_size != np.prod(shape) * np.dtype(dtype).itemsize:
            raise ValueError(f'Invalid sparse Jacobian file size: {path / name}')
        arrays.append(np.memmap(path / name, dtype=dtype, mode='r', shape=shape) if count
                      else np.empty(shape, dtype=dtype))
    return pointers, *arrays


def factor_chunks(factor, like, size=262144):
    pointers, vertex_ids, blocks = factor
    for start in range(0, len(vertex_ids), size):
        stop = min(start + size, len(vertex_ids))
        first, last = np.searchsorted(pointers, [start, stop - 1], side='right') - 1
        offsets = np.clip(pointers[first:last + 2], start, stop)
        rows = np.repeat(np.arange(first, last + 1), np.diff(offsets))
        # Copy read-only memory maps into tensors, then move bounded chunks to the training device.
        yield (torch.as_tensor(rows, device=like.device),
               torch.tensor(vertex_ids[start:stop], dtype=torch.long, device=like.device),
               torch.tensor(blocks[start:stop], dtype=like.dtype, device=like.device))


class SparseProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, displacement, factor):
        ctx.factor = factor
        ctx.vertices = len(displacement)
        image = displacement.new_zeros(len(factor[0]) - 1)
        for rows, ids, blocks in factor_chunks(factor, displacement):
            image.index_add_(0, rows, (blocks * displacement[ids]).sum(-1))
        return image

    @staticmethod
    def backward(ctx, cotangent):
        gradient = cotangent.new_zeros((ctx.vertices, 3))
        for rows, ids, blocks in factor_chunks(ctx.factor, cotangent):
            gradient.index_add_(0, ids, blocks * cotangent[rows, None])
        return gradient, None


def sparse_energy(factor, vertex_count, vertex_ids, residuals):
    """Average every eligible observation per vertex and apply the full factor."""
    vertices, inverse, counts = np.unique(vertex_ids, return_inverse=True, return_counts=True)
    device = residuals.device
    average = residuals.new_zeros((len(vertices), 3)).index_add(
        0, torch.as_tensor(inverse, device=device), residuals)
    average = average / torch.as_tensor(counts, device=device)[:, None]
    displacement = residuals.new_zeros((vertex_count, 3)).index_copy(
        0, torch.as_tensor(vertices, device=device), average)
    return SparseProduct.apply(displacement, factor).square().sum()
