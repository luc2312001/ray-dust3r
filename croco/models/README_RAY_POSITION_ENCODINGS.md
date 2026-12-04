# G-Ray and RayRoPE in CroCo

This adds optional camera-aware positional modes to CroCo while leaving `cosine`
and `RoPE<number>` unchanged.

## Modes and camera inputs

`pos_embed="G-Ray"` replaces patch-grid coordinates with the horizontal and
vertical camera-ray angles from the G-Ray paper. Supply either calibrated
pixel-space intrinsics or a patch-aligned/per-pixel ray map:

```python
model = CroCoNet(pos_embed="G-Ray", ...)
prediction, mask, target = model(
    image1,
    image2,
    camera_intrinsics=intrinsics,  # (batch, 2, 3, 3), in input-image pixels
)
```

Ray maps may be `(batch, 2, height, width, 3)` in the input image resolution,
`(batch, 2, grid_height, grid_width, 3)` in patch-grid resolution, or flattened
`(batch, 2, num_patches, 3)`. Directions are camera-local `(x, y, z)` rays.
When both are supplied, `ray_maps` takes precedence for G-Ray.

`pos_embed="RayRoPE"` uses per-attention-layer depth and uncertainty predictors,
projects ray segments into the query camera frame, and applies expected rotary
coefficients to queries, keys, values, and attention outputs. It requires:

```python
prediction, mask, target = model(
    image1,
    image2,
    camera_intrinsics=intrinsics,  # (batch, 2, 3, 3), pixel-space K
    world_to_camera=poses,         # (batch, 2, 4, 4), world-to-camera SE(3)
)
```

Camera calibration must correspond to the images after their resize/crop
transforms. RayRoPE uses three rays per patch by default (the reference
implementation's corner samples); this gives a 12-value coordinate
representation: camera center plus projected direction and depth for each
ray. It uses as many complete coordinate/frequency groups as fit in a head
and leaves any remaining channels unchanged. Thus the default needs
`head_dim >= 24`. The default frequency base is 3, following the RayRoPE
implementation and paper.

`pos_embed="G-Ray+RayRoPE"` composes both encodings in every attention layer:
G-Ray transforms Q/K/V first, RayRoPE transforms them second, and the inverse
transforms are applied in reverse order after attention. This mode requires
both pixel-space intrinsics and world-to-camera poses, and each attention head
must satisfy both encodings' dimension constraints (divisible by 4 and at
least 24 with the default three rays per patch):

```python
prediction, mask, target = model(
    image1,
    image2,
    camera_intrinsics=intrinsics,
    world_to_camera=poses,
)
```

G-Ray defaults to `freq_scale=1` and `freq_base=100`, with angles measured in
radians. Its calibrated rays can come from pinhole intrinsics or a non-pinhole
camera ray map. The camera-aware modes are also accepted by the downstream
encoder wrappers through `camera_intrinsics`, `world_to_camera`, and
`ray_map(s)` arguments.

## DUSt3R integration

`AsymmetricCroCo3DStereo` accepts the same `pos_embed` choices. Its standard
view dictionaries already carry `camera_intrinsics`; G-Ray uses that field
directly. RayRoPE and the combined mode also use DUSt3R's `camera_pose` field
(camera-to-world), which the model converts to world-to-camera internally:

```python
from dust3r.model import AsymmetricCroCo3DStereo

model = AsymmetricCroCo3DStereo(
    patch_embed_cls="ManyAR_PatchEmbed",
    pos_embed="G-Ray+RayRoPE",  # or "G-Ray" or "RayRoPE"
)
prediction1, prediction2 = model(view1, view2)
```

RayRoPE and the combined mode require finite poses for both views, so datasets
with missing-pose placeholders cannot use them without supplying valid poses.
DUSt3R handles its portrait-image transpose when mapping intrinsics to the
token grid. If loading a checkpoint trained with another positional mode, fine-tune the
new per-layer depth and uncertainty predictors used by RayRoPE and the combined
mode before relying on their predictions.

## CUDA extensions

The Python implementation is differentiable and is used for training. The
optional CUDA extensions accelerate ray-to-angle conversion and rotary
coefficient application during inference. Build each from its own directory:

```powershell
Set-Location croco\models\cugray
python setup.py build_ext --inplace
Set-Location ..\curayrope
python setup.py build_ext --inplace
```

Build requires a compatible PyTorch CUDA build, CUDA Toolkit/NVCC, and a working
C++ compiler. If an extension is not built, the corresponding operation uses
the PyTorch implementation.

Run the focused tests from the repository root with:

```powershell
python -m pytest tests\test_ray_position.py
```

## References

- G-Ray: *G-ray: Ray-Level Relative Geometric Position Encoding in Multi-View
  Vision Transformers under Camera Heterogeneity* (`docs/G-ray`).
- RayRoPE: *RayRoPE: Projective Ray Positional Encoding for Multi-view
  Attention* (`docs/RayRope`), with implementation details informed by
  [Lucas-707/RayRoPE](https://github.com/Lucas-707/RayRoPE).
