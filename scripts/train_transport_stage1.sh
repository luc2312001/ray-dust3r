#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash $0 <transport-cache> <validated-transport-weight> [train.py options...]" >&2
    exit 2
fi

transport_cache=$1
transport_weight=$2
shift 2
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Keep these geometry settings identical to the ones used to prepare the cache.
train_dataset="1000 @ Co3d(split='train', ROOT='data/co3d_subset_processed', aug_crop=False, mask_bg=True, resolution=224, seed=1, transform=ColorJitter)"
test_dataset="100 @ Co3d(split='test', ROOT='data/co3d_subset_processed', resolution=224, seed=777)"
model="AsymmetricCroCo3DStereo(pos_embed='RoPE100', img_size=(224, 224), head_type='linear', output_mode='pts3d', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12)"

exec torchrun --nproc_per_node="${NPROC_PER_NODE:-4}" train.py \
    --train_dataset "$train_dataset" \
    --test_dataset "$test_dataset" \
    --model "$model" \
    --train_criterion "ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2)" \
    --test_criterion "Regr3D_ScaleShiftInv(L21, gt_scale=True)" \
    --pretrained checkpoints/CroCo_V2_ViTLarge_BaseDecoder.pth \
    --transport_cache "$transport_cache" \
    --transport_weight "$transport_weight" \
    --transport_start_epoch 1 \
    --lr 0.0001 --min_lr 1e-06 --warmup_epochs 1 --epochs 10 --batch_size 16 --accum_iter 1 \
    --save_freq 1 --keep_freq 5 --eval_freq 1 \
    --output_dir checkpoints/dust3r_transport_224 \
    "$@"
