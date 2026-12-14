#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Preprocessing code for the BlendedMVS dataset
# dataset at https://github.com/YoYo000/BlendedMVS
# 1) Download BlendedMVS.zip
# 2) Download BlendedMVS+.zip
# 3) Download BlendedMVS++.zip
# 4) Unzip everything in the same /path/to/tmp/blendedMVS/ directory
# 5) python datasets_preprocess/preprocess_blendedMVS.py --blendedmvs_dir /path/to/tmp/blendedMVS/
# --------------------------------------------------------
import os
import os.path as osp
import re
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile
from tqdm import tqdm
import numpy as np
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2

import path_to_root  # noqa
from dust3r.utils.parallel import parallel_threads
from dust3r.datasets.utils import cropping  # noqa


def get_parser():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--blendedmvs_dir', required=True)
    parser.add_argument('--precomputed_pairs', help='DUSt3R pair list (.npy). If omitted, look for '
                        'blendedmvs_pairs.npy in the output or input directory; otherwise crop without pair validation.')
    parser.add_argument('--output_dir', default='data/blendedmvs_processed')
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 1, help='Frame workers (default: %(default)s; 1 = serial).')
    return parser


def find_sequences(input_dir):
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'BlendedMVS input directory not found: {root}')
    for candidate in (root, root / 'data' / 'BlendedMVS', root / 'data', root / 'BlendedMVS'):
        if not candidate.is_dir():
            continue
        sequences = sorted(path.name for path in candidate.iterdir()
                           if re.fullmatch(r'[0-9a-fA-F]{24}', path.name)
                           and (path / 'cams').is_dir())
        if sequences:
            return candidate, sequences
    raise FileNotFoundError(f'No BlendedMVS scene folders with a cams directory found in {root} '
                            'or its standard archive subdirectories.')


def main(db_root, pairs_path, output_dir, workers=os.cpu_count() or 1):
    input_dir = Path(db_root)
    print('>> Listing all sequences')
    db_root, sequences = find_sequences(input_dir)
    print(f'   (found {len(sequences)} sequences in {db_root})')

    destination = Path(output_dir) / 'blendedmvs_pairs.npy'
    if pairs_path is None:
        pairs_path = next((path for path in (destination, input_dir / destination.name, db_root / destination.name)
                           if path.is_file()), None)
    pairs = np.load(pairs_path, allow_pickle=False) if pairs_path is not None else None
    scene_names = {}
    if pairs is None:
        print('>> No DUSt3R pair list found. Cropping only; the training loader still needs blendedmvs_pairs.npy.')
    else:
        scene_names = {(hi, lo): f"{hi:08x}{lo:016x}" for hi, lo in
                       {(hi, lo) for hi, lo, _, _, _ in pairs}}
        missing = set(scene_names.values()) - set(sequences)
        missing = sorted(scene for scene in missing if not (destination.parent / scene).is_dir())
        if missing:
            warnings.warn(
                f'The pair list references {len(missing)} unavailable BlendedMVS scenes '
                f'(e.g. {missing[0]}). Continuing with available scenes.')

    for seq in tqdm(sequences):
        out_dir = osp.join(output_dir, seq)
        os.makedirs(out_dir, exist_ok=True)

        # generate the crops
        root = osp.join(db_root, seq)
        cam_dir = osp.join(root, 'cams')
        func_args = [(root, f[:-8], out_dir) for f in os.listdir(cam_dir) if not f.startswith('pair')]
        parallel_threads(load_crop_and_save, func_args, workers=workers, star_args=True, front_num=0, leave=False)

    # Save only pairs whose two views can be loaded from the processed dataset.
    if pairs is not None:
        views = {(hi, lo, view) for hi, lo, first, second, _ in pairs for view in (first, second)}
        available = set()
        for hi, lo, view in tqdm(views):
            base = destination.parent / scene_names[hi, lo] / f"{view:08d}"
            if all(base.with_suffix(suffix).is_file() for suffix in ('.jpg', '.exr', '.npz')):
                available.add((hi, lo, view))
        keep = np.fromiter(((hi, lo, first) in available and (hi, lo, second) in available
                            for hi, lo, first, second, _ in pairs), dtype=bool, count=len(pairs))
        retained = np.count_nonzero(keep)
        if retained != len(pairs):
            warnings.warn(f'Skipped {len(pairs) - retained} pairs with missing processed views; '
                          f'{retained} pairs remain.')
        if retained != len(pairs) or Path(pairs_path).resolve() != destination.resolve():
            with NamedTemporaryFile(dir=destination.parent, suffix='.npy', delete=False) as stream:
                temporary = Path(stream.name)
            try:
                np.save(temporary, pairs[keep], allow_pickle=False)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)

    print(f'>> Done, saved everything in {output_dir}/')


def load_crop_and_save(root, img, out_dir):
    if osp.isfile(osp.join(out_dir, img + '.npz')):
        return  # already done

    # load everything
    intrinsics_in, R_camin2world, t_camin2world = _load_pose(osp.join(root, 'cams', img + '_cam.txt'))
    color_image_in = cv2.cvtColor(cv2.imread(osp.join(root, 'blended_images', img +
                                  '.jpg'), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    depthmap_in = load_pfm_file(osp.join(root, 'rendered_depth_maps', img + '.pfm'))

    # do the crop
    H, W = color_image_in.shape[:2]
    assert H * 4 == W * 3
    image, depthmap, intrinsics_out, R_in2out = _crop_image(intrinsics_in, color_image_in, depthmap_in, (512, 384))

    # write everything
    image.save(osp.join(out_dir, img + '.jpg'), quality=80)
    cv2.imwrite(osp.join(out_dir, img + '.exr'), depthmap)

    # New camera parameters
    R_camout2world = R_camin2world @ R_in2out.T
    t_camout2world = t_camin2world
    np.savez(osp.join(out_dir, img + '.npz'), intrinsics=intrinsics_out,
             R_cam2world=R_camout2world, t_cam2world=t_camout2world)


def _crop_image(intrinsics_in, color_image_in, depthmap_in, resolution_out=(800, 800)):
    image, depthmap, intrinsics_out = cropping.rescale_image_depthmap(
        color_image_in, depthmap_in, intrinsics_in, resolution_out)
    R_in2out = np.eye(3)
    return image, depthmap, intrinsics_out, R_in2out


def _load_pose(path, ret_44=False):
    with open(path) as f:
        RT = np.loadtxt(f, skiprows=1, max_rows=4, dtype=np.float32)
        K = np.loadtxt(f, skiprows=2, max_rows=3, dtype=np.float32)
    assert RT.shape == (4, 4)
    RT = np.linalg.inv(RT)  # world2cam to cam2world
    assert K.shape == (3, 3)

    if ret_44:
        return K, RT
    return K, RT[:3, :3], RT[:3, 3]  # , depth_uint8_to_f32


def load_pfm_file(file_path):
    with open(file_path, 'rb') as file:
        header = file.readline().decode('UTF-8').strip()

        if header == 'PF':
            is_color = True
        elif header == 'Pf':
            is_color = False
        else:
            raise ValueError('The provided file is not a valid PFM file.')

        dimensions = re.match(r'^(\d+)\s(\d+)\s$', file.readline().decode('UTF-8'))
        if dimensions:
            img_width, img_height = map(int, dimensions.groups())
        else:
            raise ValueError('Invalid PFM header format.')

        endian_scale = float(file.readline().decode('UTF-8').strip())
        if endian_scale < 0:
            dtype = '<f'  # little-endian
        else:
            dtype = '>f'  # big-endian

        data_buffer = file.read()
        img_data = np.frombuffer(data_buffer, dtype=dtype)

        if is_color:
            img_data = np.reshape(img_data, (img_height, img_width, 3))
        else:
            img_data = np.reshape(img_data, (img_height, img_width))

        img_data = cv2.flip(img_data, 0)

    return img_data


if __name__ == '__main__':
    parser = get_parser()
    args = parser.parse_args()
    main(args.blendedmvs_dir, args.precomputed_pairs, args.output_dir, workers=args.workers)
