# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
from .utils.transforms import *
from .base.batched_sampler import BatchedRandomSampler  # noqa
from .arkitscenes import ARKitScenes  # noqa
from .blendedmvs import BlendedMVS  # noqa
from .co3d import Co3d  # noqa
from .dl3dv import DL3DV  # noqa
from .dynamic_replica import DynamicReplica  # noqa
from .habitat import Habitat  # noqa
from .mapfree import MapFree  # noqa
from .megadepth import MegaDepth  # noqa
from .scannetpp import ScanNetpp  # noqa
from .staticthings3d import StaticThings3D  # noqa
from .waymo import Waymo  # noqa
from .wildrgbd import WildRGBD  # noqa


def _collate_views(batch):
    from torch.utils.data import default_collate

    first = batch[0]
    if isinstance(first, (list, tuple)) and first and all(isinstance(v, dict) for v in first):
        num_views = len(first)
        if all(isinstance(sample, (list, tuple)) and len(sample) == num_views
               and all(isinstance(v, dict) for v in sample) for sample in batch):
            common = [tuple(k for k in first[i] if all(k in sample[i] for sample in batch))
                      for i in range(num_views)]
            batch = [[{k: sample[i][k] for k in common[i]} for i in range(num_views)]
                     for sample in batch]
    return default_collate(batch)


def get_data_loader(dataset, batch_size, num_workers=8, shuffle=True, drop_last=True, pin_mem=True):
    import torch
    from croco.utils.misc import get_world_size, get_rank

    # pytorch dataset
    if isinstance(dataset, str):
        dataset = eval(dataset)

    world_size = get_world_size()
    rank = get_rank()

    try:
        sampler = dataset.make_sampler(batch_size, shuffle=shuffle, world_size=world_size,
                                       rank=rank, drop_last=drop_last)
    except (AttributeError, NotImplementedError):
        # not avail for this dataset
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.DistributedSampler(
                dataset, num_replicas=world_size, rank=rank, shuffle=shuffle, drop_last=drop_last
            )
        elif shuffle:
            sampler = torch.utils.data.RandomSampler(dataset)
        else:
            sampler = torch.utils.data.SequentialSampler(dataset)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=drop_last,
        collate_fn=_collate_views,
    )

    return data_loader
