# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# DUSt3R model class
# --------------------------------------------------------
from copy import deepcopy
import torch
import os
from packaging import version
import huggingface_hub

from .utils.misc import fill_default_args, freeze_all_params, is_symmetrized, interleave, transpose_to_landscape
from .heads import head_factory
from dust3r.patch_embed import get_patch_embed

import dust3r.utils.path_to_croco  # noqa: F401
from models.croco import CroCoNet  # noqa
from models.ray_position import GRayRayRoPE, GRayRoPE, RayPositionContext, RayRoPE, ray_angles

inf = float('inf')

hf_version_number = huggingface_hub.__version__
assert version.parse(hf_version_number) >= version.parse("0.22.0"), ("Outdated huggingface_hub version, "
                                                                     "please reinstall requirements.txt")


def load_model(model_path, device, verbose=True):
    if verbose:
        print('... loading model from', model_path)
    ckpt = torch.load(model_path, map_location='cpu')
    args = ckpt['args'].model.replace("ManyAR_PatchEmbed", "PatchEmbedDust3R")
    if 'landscape_only' not in args:
        args = args[:-1] + ', landscape_only=False)'
    else:
        args = args.replace(" ", "").replace('landscape_only=True', 'landscape_only=False')
    assert "landscape_only=False" in args
    if verbose:
        print(f"instantiating : {args}")
    net = eval(args)
    s = net.load_state_dict(ckpt['model'], strict=False)
    if verbose:
        print(s)
    return net.to(device)


class AsymmetricCroCo3DStereo (
    CroCoNet,
    huggingface_hub.PyTorchModelHubMixin,
    library_name="dust3r",
    repo_url="https://github.com/naver/dust3r",
    tags=["image-to-3d"],
):
    """ Two siamese encoders, followed by two decoders.
    The goal is to output 3d points directly, both images in view1's frame
    (hence the asymmetry).   
    """

    def __init__(self,
                 output_mode='pts3d',
                 head_type='linear',
                 depth_mode=('exp', -inf, inf),
                 conf_mode=('exp', 1, inf),
                 freeze='none',
                 landscape_only=True,
                 patch_embed_cls='PatchEmbedDust3R',  # PatchEmbedDust3R or ManyAR_PatchEmbed
                 **croco_kwargs):
        self.patch_embed_cls = patch_embed_cls
        self.croco_args = fill_default_args(croco_kwargs, super().__init__)
        super().__init__(**croco_kwargs)

        # dust3r specific initialization
        self.dec_blocks2 = deepcopy(self.dec_blocks)
        self.set_downstream_head(output_mode, head_type, landscape_only, depth_mode, conf_mode, **croco_kwargs)
        self.set_freeze(freeze)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kw):
        if os.path.isfile(pretrained_model_name_or_path):
            return load_model(pretrained_model_name_or_path, device='cpu')
        else:
            try:
                model = super(AsymmetricCroCo3DStereo, cls).from_pretrained(pretrained_model_name_or_path, **kw)
            except TypeError as e:
                raise Exception(f'tried to load {pretrained_model_name_or_path} from huggingface, but failed')
            return model

    def _set_patch_embed(self, img_size=224, patch_size=16, enc_embed_dim=768):
        self.patch_size = patch_size
        self.patch_embed = get_patch_embed(self.patch_embed_cls, img_size, patch_size, enc_embed_dim)

    def load_state_dict(self, ckpt, **kw):
        # duplicate all weights for the second decoder if not present
        new_ckpt = dict(ckpt)
        if not any(k.startswith('dec_blocks2') for k in ckpt):
            for key, value in ckpt.items():
                if key.startswith('dec_blocks'):
                    new_ckpt[key.replace('dec_blocks', 'dec_blocks2')] = value
        return super().load_state_dict(new_ckpt, **kw)

    def set_freeze(self, freeze):  # this is for use by downstream models
        self.freeze = freeze
        to_be_frozen = {
            'none': [],
            'mask': [self.mask_token],
            'encoder': [self.mask_token, self.patch_embed, self.enc_blocks],
        }
        freeze_all_params(to_be_frozen[freeze])

    def _set_prediction_head(self, *args, **kwargs):
        """ No prediction head """
        return

    def set_downstream_head(self, output_mode, head_type, landscape_only, depth_mode, conf_mode, patch_size, img_size,
                            **kw):
        assert img_size[0] % patch_size == 0 and img_size[1] % patch_size == 0, \
            f'{img_size=} must be multiple of {patch_size=}'
        self.output_mode = output_mode
        self.head_type = head_type
        self.depth_mode = depth_mode
        self.conf_mode = conf_mode
        # allocate heads
        self.downstream_head1 = head_factory(head_type, output_mode, self, has_conf=bool(conf_mode))
        self.downstream_head2 = head_factory(head_type, output_mode, self, has_conf=bool(conf_mode))
        # magic wrapper
        self.head1 = transpose_to_landscape(self.downstream_head1, activate=landscape_only)
        self.head2 = transpose_to_landscape(self.downstream_head2, activate=landscape_only)

    def _encode_image(self, image, true_shape, camera_intrinsics=None, world_to_camera=None):
        # embed the image into patches  (x has size B x Npatches x C)
        x, grid_pos = self.patch_embed(image, true_shape=true_shape)

        # add positional embedding without cls token
        assert self.enc_pos_embed is None

        context = None
        pos = grid_pos
        if (self.patch_embed_cls == 'ManyAR_PatchEmbed'
                and isinstance(self.rope, (GRayRoPE, RayRoPE, GRayRayRoPE))
                and camera_intrinsics is not None):
            camera_intrinsics = self._orient_intrinsics(camera_intrinsics, true_shape)
        if isinstance(self.rope, (GRayRoPE, GRayRayRoPE)):
            pos = ray_angles(
                grid_pos,
                intrinsics=camera_intrinsics,
                patch_size=self.patch_embed.patch_size,
            )
        if isinstance(self.rope, (RayRoPE, GRayRayRoPE)):
            context = self.rope.make_context(
                camera_intrinsics, world_to_camera, grid_pos, self.patch_embed.patch_size
            )

        # now apply the transformer encoder and normalization
        for blk in self.enc_blocks:
            x = blk(x, pos, context)

        x = self.enc_norm(x)
        return x, pos, context

    @staticmethod
    def _orient_intrinsics(intrinsics, true_shape):
        """Undo the dataset's landscape transpose for ManyAR's portrait tokens."""
        if intrinsics is None:
            return None
        portrait = true_shape[:, 0] > true_shape[:, 1]
        swapped = intrinsics[:, [1, 0, 2], :]
        return torch.where(portrait[:, None, None], swapped, intrinsics)

    @staticmethod
    def _cat_view_metadata(value1, value2, name):
        if value1 is None and value2 is None:
            return None
        if value1 is None or value2 is None:
            raise ValueError(f"{name} must be provided for both views")
        return torch.cat((value1, value2), dim=0)

    @staticmethod
    def _split_context(context):
        if context is None:
            return None, None
        intrinsics1, intrinsics2 = context.intrinsics.chunk(2, dim=0)
        poses1, poses2 = context.world_to_camera.chunk(2, dim=0)
        positions1, positions2 = context.positions.chunk(2, dim=0)
        return (
            RayPositionContext(intrinsics1, poses1, positions1, context.patch_size),
            RayPositionContext(intrinsics2, poses2, positions2, context.patch_size),
        )

    @staticmethod
    def _interleave_context(context1, context2):
        if context1 is None and context2 is None:
            return None, None
        if context1 is None or context2 is None:
            raise ValueError("both views must provide camera contexts")
        intrinsics1, intrinsics2 = interleave(context1.intrinsics, context2.intrinsics)
        poses1, poses2 = interleave(context1.world_to_camera, context2.world_to_camera)
        positions1, positions2 = interleave(context1.positions, context2.positions)
        return (
            RayPositionContext(intrinsics1, poses1, positions1, context1.patch_size),
            RayPositionContext(intrinsics2, poses2, positions2, context2.patch_size),
        )

    @staticmethod
    def _view_camera_tensor(view, key, batch_size, trailing_shape, device):
        value = view.get(key)
        if value is None:
            return None
        value = torch.as_tensor(value, device=device, dtype=torch.float32)
        expected_shape = (batch_size, *trailing_shape)
        if tuple(value.shape) != expected_shape:
            raise ValueError(f"view['{key}'] must have shape {expected_shape}, got {tuple(value.shape)}")
        return value

    def _encode_image_pairs(self, img1, img2, true_shape1, true_shape2,
                            intrinsics1=None, intrinsics2=None,
                            world_to_camera1=None, world_to_camera2=None):
        if img1.shape[-2:] == img2.shape[-2:]:
            out, pos, context = self._encode_image(
                torch.cat((img1, img2), dim=0),
                torch.cat((true_shape1, true_shape2), dim=0),
                camera_intrinsics=self._cat_view_metadata(
                    intrinsics1, intrinsics2, "camera_intrinsics"
                ),
                world_to_camera=self._cat_view_metadata(
                    world_to_camera1, world_to_camera2, "world_to_camera"
                ),
            )
            out, out2 = out.chunk(2, dim=0)
            pos, pos2 = pos.chunk(2, dim=0)
            context1, context2 = self._split_context(context)
        else:
            out, pos, context1 = self._encode_image(
                img1, true_shape1, intrinsics1, world_to_camera1
            )
            out2, pos2, context2 = self._encode_image(
                img2, true_shape2, intrinsics2, world_to_camera2
            )
        return out, out2, pos, pos2, context1, context2

    def _encode_symmetrized(self, view1, view2):
        img1 = view1['img']
        img2 = view2['img']
        B = img1.shape[0]
        # Recover true_shape when available, otherwise assume that the img shape is the true one
        shape1 = view1.get(
            'true_shape', img1.new_tensor(img1.shape[-2:], dtype=torch.long)[None].repeat(B, 1)
        )
        shape2 = view2.get(
            'true_shape', img2.new_tensor(img2.shape[-2:], dtype=torch.long)[None].repeat(B, 1)
        )
        shape1 = torch.as_tensor(shape1, device=img1.device)
        shape2 = torch.as_tensor(shape2, device=img2.device)

        if isinstance(self.rope, (GRayRoPE, RayRoPE, GRayRayRoPE)):
            intrinsics1 = self._view_camera_tensor(
                view1, 'camera_intrinsics', B, (3, 3), img1.device
            )
            intrinsics2 = self._view_camera_tensor(
                view2, 'camera_intrinsics', B, (3, 3), img2.device
            )
        else:
            intrinsics1 = intrinsics2 = None
        if isinstance(self.rope, (RayRoPE, GRayRayRoPE)):
            camera_pose1 = self._view_camera_tensor(view1, 'camera_pose', B, (4, 4), img1.device)
            camera_pose2 = self._view_camera_tensor(view2, 'camera_pose', B, (4, 4), img2.device)
        else:
            camera_pose1 = camera_pose2 = None
        if isinstance(self.rope, (RayRoPE, GRayRayRoPE)):
            if camera_pose1 is None or camera_pose2 is None:
                raise ValueError("DUSt3R RayRoPE-based modes require camera_pose for both views")
            if not torch.isfinite(camera_pose1).all() or not torch.isfinite(camera_pose2).all():
                raise ValueError("DUSt3R RayRoPE-based modes require finite camera_pose values")
            camera_pose1 = torch.linalg.inv(camera_pose1)
            camera_pose2 = torch.linalg.inv(camera_pose2)

        # warning! maybe the images have different portrait/landscape orientations

        if is_symmetrized(view1, view2):
            # computing half of forward pass!'
            feat1, feat2, pos1, pos2, context1, context2 = self._encode_image_pairs(
                img1[::2], img2[::2], shape1[::2], shape2[::2],
                intrinsics1[::2] if intrinsics1 is not None else None,
                intrinsics2[::2] if intrinsics2 is not None else None,
                camera_pose1[::2] if camera_pose1 is not None else None,
                camera_pose2[::2] if camera_pose2 is not None else None,
            )
            feat1, feat2 = interleave(feat1, feat2)
            pos1, pos2 = interleave(pos1, pos2)
            context1, context2 = self._interleave_context(context1, context2)
        else:
            feat1, feat2, pos1, pos2, context1, context2 = self._encode_image_pairs(
                img1, img2, shape1, shape2, intrinsics1, intrinsics2,
                camera_pose1, camera_pose2,
            )

        return (shape1, shape2), (feat1, feat2), (pos1, pos2), (context1, context2)

    def _decoder(self, f1, pos1, f2, pos2, context1=None, context2=None):
        final_output = [(f1, f2)]  # before projection

        # project to decoder dim
        f1 = self.decoder_embed(f1)
        f2 = self.decoder_embed(f2)

        final_output.append((f1, f2))
        for blk1, blk2 in zip(self.dec_blocks, self.dec_blocks2):
            # img1 side
            f1, _ = blk1(
                *final_output[-1][::+1], pos1, pos2, context1, context2
            )
            # img2 side
            f2, _ = blk2(
                *final_output[-1][::-1], pos2, pos1, context2, context1
            )
            # store the result
            final_output.append((f1, f2))

        # normalize last output
        del final_output[1]  # duplicate with final_output[0]
        final_output[-1] = tuple(map(self.dec_norm, final_output[-1]))
        return zip(*final_output)

    def _downstream_head(self, head_num, decout, img_shape):
        B, S, D = decout[-1].shape
        # img_shape = tuple(map(int, img_shape))
        head = getattr(self, f'head{head_num}')
        return head(decout, img_shape)

    def forward(self, view1, view2):
        # encode the two images --> B,S,D
        (shape1, shape2), (feat1, feat2), (pos1, pos2), (context1, context2) = \
            self._encode_symmetrized(view1, view2)

        # combine all ref images into object-centric representation
        dec1, dec2 = self._decoder(feat1, pos1, feat2, pos2, context1, context2)

        with torch.cuda.amp.autocast(enabled=False):
            res1 = self._downstream_head(1, [tok.float() for tok in dec1], shape1)
            res2 = self._downstream_head(2, [tok.float() for tok in dec2], shape2)

        res2['pts3d_in_other_view'] = res2.pop('pts3d')  # predict view2's pts3d in view1's frame
        return res1, res2
