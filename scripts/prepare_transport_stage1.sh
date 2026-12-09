#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if (( $# < 5 )) || [[ $1 == -* || $1 == *.json ]]; then
    exec python -m dust3r.transport.sample_scenes \
        --device "${DEVICE:-cpu}" \
        --root "${CO3D_ROOT:-data/co3d_subset_processed}" \
        --scene-root "${SCENE_ROOT:-scenes/co3d_224}" \
        --cache-root "${CACHE_ROOT:-caches/co3d_224}" \
        "$@"
fi
# Keep the original single-mesh positional form for existing scripts.
mesh=$1
scene=$2
units=$3
tolerance=$4
shift 4

if [[ -z $scene || $scene == . || $scene == .. || $scene == *[/\\]* ]]; then
    echo 'Scene ID must be a single directory name.' >&2
    exit 2
fi

device=${DEVICE:-cpu}
dataset_root=${CO3D_ROOT:-data/co3d_subset_processed}
scene_dir=${SCENE_ROOT:-scenes/co3d_224}/$scene
cache_dir=${CACHE_ROOT:-caches/co3d_224}/$scene

if [[ -e $scene_dir || -e $cache_dir ]]; then
    printf 'Choose new output paths: %s and %s must not already exist.\n' "$scene_dir" "$cache_dir" >&2
    exit 2
fi

python -m dust3r.transport.preprocess prepare "$mesh" "$scene_dir" \
    --dataset Co3d --root "$dataset_root" --scene "$scene" --units "$units" \
    --resolution 224 --seed 1 --dataset-options '{"split":"train","mask_bg":true}' \
    --pairs "$@" --device "$device"

python -m dust3r.transport.preprocess build "$scene_dir/scene.json" "$cache_dir" \
    --association-tolerance "$tolerance" --device "$device"

printf 'Stage 1 cache: %s\n' "$cache_dir"
