#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# Script to pre-process the CO3D dataset.
# Usage:
# python3 datasets_preprocess/preprocess_co3d.py --co3d_dir /path/to/co3d
# --------------------------------------------------------

import argparse
import random
import gzip
import json
import os
import os.path as osp
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial

import PIL.Image
import numpy as np
import cv2

from matplotlib.image import imread
from tqdm.auto import tqdm

import path_to_root  # noqa
import dust3r.datasets.utils.cropping as cropping  # noqa


CATEGORIES = [
    "apple", "backpack", "ball", "banana", "baseballbat", "baseballglove",
    "bench", "bicycle", "book", "bottle", "bowl", "broccoli", "cake", "car", "carrot",
    "cellphone", "chair", "couch", "cup", "donut", "frisbee", "hairdryer", "handbag",
    "hotdog", "hydrant", "keyboard", "kite", "laptop", "microwave",
    "motorcycle",
    "mouse", "orange", "parkingmeter", "pizza", "plant", "remote", "sandwich",
    "skateboard", "stopsign",
    "suitcase", "teddybear", "toaster", "toilet", "toybus",
    "toyplane", "toytrain", "toytruck", "tv",
    "umbrella", "vase", "wineglass",
]
CATEGORIES_IDX = {cat: i for i, cat in enumerate(CATEGORIES)}  # for seeding

SINGLE_SEQUENCE_CATEGORIES = sorted(set(CATEGORIES) - set(["microwave", "stopsign", "tv"]))


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument('--single_sequence_subset', default=False, action='store_true',
                        help="prepare the single_sequence_subset instead.")
    parser.add_argument("--output_dir", type=str, default="data/co3d_processed")
    parser.add_argument("--co3d_dir", type=str, required=True)
    parser.add_argument("--num_sequences_per_object", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_quality", type=float, default=0.5, help="Minimum viewpoint quality score.")

    parser.add_argument("--img_size", type=int, default=512,
                        help=("lower dimension will be >= img_size * 3/4, and max dimension will be >= img_size"))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="Number of frame workers; use 1 for serial processing (default: %(default)s).")
    return parser


def camera_parameters(viewpoint, image_size):
    rotation = np.array(viewpoint["R"]).T
    translation = np.array(viewpoint["T"])
    rotation[:2] *= -1
    translation[:2] *= -1

    height, width = image_size
    scale = min(width, height) / 2.0
    fx, fy = np.asarray(viewpoint["focal_length"]) * scale
    cx, cy = np.array([width, height]) / 2.0 - np.asarray(viewpoint["principal_point"]) * scale
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=rotation.dtype)
    world_to_camera = np.eye(4, dtype=np.float32)
    world_to_camera[:3, :3] = rotation
    world_to_camera[:3, 3] = translation
    return intrinsics, np.linalg.inv(world_to_camera)


def get_set_list(category_dir, split, is_single_sequence_subset=False):
    listfiles = os.listdir(osp.join(category_dir, "set_lists"))
    if is_single_sequence_subset:
        # not all objects have manyview_dev
        subset_list_files = [f for f in listfiles if "manyview_dev" in f]
    else:
        subset_list_files = [f for f in listfiles if f"fewview_train" in f]

    sequences_all = []
    for subset_list_file in subset_list_files:
        with open(osp.join(category_dir, "set_lists", subset_list_file)) as f:
            subset_lists_data = json.load(f)
            sequences_all.extend(subset_lists_data[split])

    return sequences_all


def frame_mask_path(filepath):
    return filepath.replace("images", "masks").replace(".jpg", ".png")


def preprocess_frame(job, *, co3d_dir, output_dir, img_size, frame_data_by_sequence):
    seq_name, frame_number, filepath = job
    frame = frame_data_by_sequence[seq_name][frame_number]
    depth_path = frame["depth"]["path"]
    mask_path = frame_mask_path(filepath)
    assert frame["depth"]["scale_adjustment"] == 1.0
    camera_intrinsics, camera_pose = camera_parameters(frame["viewpoint"], frame["image"]["size"])

    with PIL.Image.open(osp.join(co3d_dir, filepath)) as image_file:
        image = image_file.convert("RGB")
    mask = imread(osp.join(co3d_dir, mask_path))
    with PIL.Image.open(osp.join(co3d_dir, depth_path)) as depth_file:
        # PNG stores the bit patterns of float16 depth as uint16. Nearest
        # neighbor only copies pixels, so decode the floats after resizing.
        depth_bits = np.asarray(depth_file, dtype=np.uint16)
    height, width = depth_bits.shape
    assert mask.shape == depth_bits.shape

    cx, cy = camera_intrinsics[:2, 2].round().astype(int)
    margin_x = min(cx, width - cx)
    margin_y = min(cy, height - cy)
    left, top = cx - margin_x, cy - margin_y
    right, bottom = cx + margin_x, cy + margin_y
    image, depth_bits, camera_intrinsics = cropping.crop_image_depthmap(
        image, depth_bits, camera_intrinsics, (left, top, right, bottom))
    mask = mask[top:bottom, left:right]

    # Preserve the original resolution calculation based on the uncropped input.
    resolution = np.array([width, height])
    scale = (img_size * 3 // 4) / min(height, width) + 1e-8
    output_resolution = np.floor(resolution * scale).astype(int)
    if max(output_resolution) < img_size:
        scale = img_size / max(height, width) + 1e-8
        output_resolution = np.floor(resolution * scale).astype(int)

    image, depth_bits, camera_intrinsics = cropping.rescale_image_depthmap(
        image, depth_bits, camera_intrinsics, output_resolution)
    mask = cv2.resize(mask, image.size, interpolation=cv2.INTER_NEAREST)
    depth = depth_bits.view(np.float16).astype(np.float32)
    maximum_depth = depth.max()
    if maximum_depth == 0 and not np.any(depth):
        scaled_depth = np.zeros(depth.shape, dtype=np.uint16)
    else:
        scaled_depth = (depth / maximum_depth * 65535).astype(np.uint16)

    save_img_path = osp.join(output_dir, filepath)
    save_depth_path = osp.join(output_dir, depth_path)
    save_mask_path = osp.join(output_dir, mask_path)
    for path in (save_img_path, save_depth_path, save_mask_path):
        os.makedirs(osp.dirname(path), exist_ok=True)
    image.save(save_img_path)
    for path, pixels in ((save_depth_path, scaled_depth), (save_mask_path, (mask * 255).astype(np.uint8))):
        if not cv2.imwrite(path, pixels):
            raise OSError(f"Could not write {path}")

    np.savez(osp.splitext(save_img_path)[0] + ".npz", camera_intrinsics=camera_intrinsics,
             camera_pose=camera_pose, maximum_depth=maximum_depth)


def prepare_sequences(category, co3d_dir, output_dir, img_size, split, min_quality, max_num_sequences_per_object,
                      seed, is_single_sequence_subset=False, workers=os.cpu_count() or 1):
    if workers < 1:
        raise ValueError("workers must be at least 1")
    rng = random.Random(seed)
    category_dir = osp.join(co3d_dir, category)
    if not osp.isdir(category_dir):
        return {}
    with os.scandir(category_dir) as entries:
        local_sequences = {entry.name for entry in entries if entry.is_dir()}
    sequences_all = [tuple(job) for job in get_set_list(category_dir, split, is_single_sequence_subset)
                     if job[0] in local_sequences]
    if not sequences_all:
        return {}

    frame_file = osp.join(category_dir, "frame_annotations.jgz")
    sequence_file = osp.join(category_dir, "sequence_annotations.jgz")

    with gzip.open(sequence_file, "r") as fin:
        sequence_data = json.loads(fin.read())

    good_quality_sequences = set()
    for seq_data in sequence_data:
        if seq_data["viewpoint_quality_score"] > min_quality:
            good_quality_sequences.add(seq_data["sequence_name"])

    candidates = {seq_name for seq_name, _, _ in sequences_all if seq_name in good_quality_sequences}
    if not candidates:
        return {}

    with gzip.open(frame_file, "r") as fin:
        frame_data = json.load(fin)
    frame_data_processed = {}
    for frame in frame_data:
        seq_name = frame["sequence_name"]
        if seq_name in candidates:
            frame_data_processed.setdefault(seq_name, {})[frame["frame_number"]] = frame
    del frame_data

    @lru_cache(maxsize=None)
    def available_files(directory):
        try:
            with os.scandir(osp.join(co3d_dir, directory)) as entries:
                return {entry.name for entry in entries if entry.is_file() and entry.stat().st_size > 0}
        except (FileNotFoundError, NotADirectoryError):
            return set()

    # Only sample sequences with at least one locally usable frame in this split.
    available_jobs = set()
    for job in dict.fromkeys(sequences_all):
        seq_name, frame_number, filepath = job
        frame = frame_data_processed.get(seq_name, {}).get(frame_number)
        depth = frame.get("depth") if frame else None
        if not depth:
            continue
        paths = (filepath, frame_mask_path(filepath), depth["path"])
        if all(filename in available_files(directory) for directory, filename in map(osp.split, paths)):
            available_jobs.add(job)

    sequences_numbers = sorted({seq_name for seq_name, _, _ in available_jobs})
    if len(sequences_numbers) < max_num_sequences_per_object:
        selected_sequences_numbers = sequences_numbers
    else:
        selected_sequences_numbers = rng.sample(sequences_numbers, max_num_sequences_per_object)

    selected_sequences_numbers_dict = {seq_name: [] for seq_name in selected_sequences_numbers}
    if not selected_sequences_numbers_dict:
        return selected_sequences_numbers_dict

    jobs = []
    for job in sequences_all:
        seq_name, _, filepath = job
        if seq_name not in selected_sequences_numbers_dict or job not in available_jobs:
            continue
        frame_idx = int(filepath.split('/')[-1][5:-4])
        selected_sequences_numbers_dict[seq_name].append(frame_idx)
        jobs.append(job)

    # Set lists may include the same frame more than once. Keep the manifest
    # unchanged, but don't let multiple workers write the same frame.
    unique_jobs = list(dict.fromkeys(jobs))
    process_frame = partial(
        preprocess_frame, co3d_dir=co3d_dir, output_dir=output_dir,
        img_size=img_size, frame_data_by_sequence=frame_data_processed,
    )
    if workers == 1 or len(unique_jobs) < 2:
        for job in tqdm(unique_jobs):
            process_frame(job)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in tqdm(pool.map(process_frame, unique_jobs), total=len(unique_jobs)):
                pass

    return selected_sequences_numbers_dict


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if not osp.isdir(args.co3d_dir):
        parser.error(f"CO3D directory does not exist or is inaccessible: {args.co3d_dir}")
    assert args.co3d_dir != args.output_dir
    if args.category is None:
        if args.single_sequence_subset:
            categories = SINGLE_SEQUENCE_CATEGORIES
        else:
            categories = CATEGORIES
    else:
        categories = [args.category]
    os.makedirs(args.output_dir, exist_ok=True)

    for split in ['train', 'test']:
        selected_sequences_path = os.path.join(args.output_dir, f'selected_seqs_{split}.json')
        if os.path.isfile(selected_sequences_path):
            continue

        all_selected_sequences = {}
        for category in categories:
            category_output_dir = osp.join(args.output_dir, category)
            os.makedirs(category_output_dir, exist_ok=True)
            category_selected_sequences_path = os.path.join(category_output_dir, f'selected_seqs_{split}.json')
            if os.path.isfile(category_selected_sequences_path):
                with open(category_selected_sequences_path, 'r') as fid:
                    category_selected_sequences = json.load(fid)
            else:
                print(f"Processing {split} - category = {category}")
                category_selected_sequences = prepare_sequences(
                    category=category,
                    co3d_dir=args.co3d_dir,
                    output_dir=args.output_dir,
                    img_size=args.img_size,
                    split=split,
                    min_quality=args.min_quality,
                    max_num_sequences_per_object=args.num_sequences_per_object,
                    seed=args.seed + CATEGORIES_IDX[category],
                    is_single_sequence_subset=args.single_sequence_subset,
                    workers=args.workers,
                )
                with open(category_selected_sequences_path, 'w') as file:
                    json.dump(category_selected_sequences, file)

            all_selected_sequences[category] = category_selected_sequences
        with open(selected_sequences_path, 'w') as file:
            json.dump(all_selected_sequences, file)
