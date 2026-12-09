# Path-transport metric distillation

This is an opt-in training loss. It uses a single registered reference mesh per scene, never renders during training, and does not change DUSt3R's model, confidence loss, or image-only inference.

## 1. Prepare a registered scene

From the repository root, export a scene from an already registered mesh and an existing preprocessed DUSt3R dataset:

```powershell
python -m dust3r.transport.preprocess prepare meshes/room-01.ply scenes/room-01 --dataset BlendedMVS --root data/blendedmvs_processed --pairs 0 --scene room-01 --units m --resolution 224 --seed 1
```

Append `--device cuda` to validate the scene mesh on a CUDA GPU. With `--from-depth`, this also runs TSDF voxel integration and the surface-cell scan on the GPU. Dataset decoding, crop export, triangulation, and file writes still run on the CPU. All commands default to `--device cpu`.

Replace the example paths and `--pairs 0` with the zero-based pair indices for your mesh's scene (for example, `--pairs 17 23 41`). Use the same dataset options, resolution, and seed in training, with `aug_crop=False`. Pass optional loader arguments such as the split with `--dataset-options '{"split":"train"}'` where your shell preserves the JSON quotes. The command writes `scenes/room-01/scene.json`, `mesh.npz`, and the deduplicated observation files. It uses the first two valid observations as measurement cameras with an 8-pixel grid by default; tune `--measurement-cameras` and `--measurement-stride` if needed. It does not align a mesh to the cameras.

### Prepare from depth without a supplied mesh

Use `--from-depth` and omit the mesh positional argument. DUSt3R groups the selected views by `(dataset, scene)` and fuses their valid optical-axis depths using the dataset intrinsics and camera-to-world poses. The `scene` field identifies the shared coordinate frame; `(dataset, label, instance)` still identifies an individual cached view.

```bash
python -m dust3r.transport.preprocess prepare scenes/co3d_224/example --from-depth \
  --dataset Co3d --root "$DATA" --pairs 0 1 2 3 --scene example --units dataset_units \
  --resolution 224 --seed 1 --dataset-options '{"split":"train","mask_bg":true}'
```

Depth fusion uses a bounded TSDF grid. It reports the device for voxel projection, integration, and the scan for fully observed cells with a sign change. Depth filtering, grid bounds, triangulation, and vertex welding still run on CPU. GPU usage can be idle while views are read from Drive or triangles are assembled. The saved training depths are unchanged by fusion filtering. By default the voxel size is the longest extent of the retained points divided by 128; override it with `--voxel-size` in the depth maps' units. The fused mesh is an estimate: use overlapping views of static geometry, check the cache's association coverage, and validate before training. Unseen surfaces are not reconstructed by this method.

### Manual export format

Export a nonduplicated, triangulated reference mesh (prefer complete synthetic geometry for the pilot). Save `vertices` (`N × 3` world coordinates) and `faces` (`F × 3` integer indices) in a NumPy `.npz`. Use consistent winding facing the illuminated side; surfaces scatter on their front faces and occlude rays on both sides. Do not concatenate the depth maps as overlapping meshes. The mesh and camera translations must use the same world frame and units.

Create a scene manifest with paths relative to the manifest:

```json
{
  "scene": "room-01",
  "units": "m",
  "mesh": "mesh.npz",
  "observations": [
    {"file": "a.npz", "key": ["MyDataset", "room-01", "a"], "measurement_weight": 1},
    {"file": "b.npz", "key": ["MyDataset", "room-01", "b"]},
    {"file": "extra.npz", "measurement_weight": 1}
  ]
}
```

Each observation `.npz` contains:

| Array | Convention |
|---|---|
| `depthmap` | `(H, W)` optical-axis depth; nonpositive or nonfinite values are invalid. Convert ray-length depths first. |
| `camera_intrinsics` | `3 × 3` pinhole matrix with integer pixel coordinates, in the crop's original orientation. |
| `camera_pose` | `4 × 4` camera-to-world matrix. |
| `valid_mask` | Optional `(H, W)` mask intersected with valid depth for associations. |
| `measurement_mask` | Optional `(H, W)` fixed sensor support; defaults to valid depth. Masking a small set of pixels makes a pilot cheaper without changing the training crop. |

`key` must match the existing dataset's `(dataset, label, instance)` exactly. Omit it for measurement-only cameras. Positive `measurement_weight`s are normalized into camera selection probabilities; a missing weight is zero. `scene_length` optionally sets the characteristic length; the default is the mesh bounding-box diagonal.

For supervised observations, export the exact training crop and resize, **before** DUSt3R's final portrait-to-landscape transpose. If exporting from an already returned dataset view with `true_shape[0] > true_shape[1]`, transpose its depth and validity mask back and undo the intrinsics row swap (`K[[1, 0, 2]]`). Use a fixed resolution and disable geometric augmentation for the pilot. In particular, a square target avoids the random portrait/landscape crop choice for nearly square source images. Nongeometric RGB augmentation is compatible. Camera or sampled-depth mismatches error out at training time.

## 2. Build and validate caches

```text
python -m dust3r.transport.preprocess build scenes/room-01/scene.json caches/room-01 --association-tolerance 0.005 --mode directional --bounces 2
python -m dust3r.transport.preprocess validate scenes/room-01/scene.json caches/room-01 perturbation.npy --steps 0.01 0.1 1 --spp 64
```

For GPU cache generation and validation, append `--device cuda` to `build` or `validate`. This runs ray intersections, path replay, and differentiation with CUDA-enabled PyTorch; loading, BVH construction, and writing the cache remain on the CPU. The cache format is the same for both devices, so you can build on CUDA and validate or train from the cache on CPU.

Choose the tolerance in scene units based on the mesh and registration. A pixel is eligible only when its depth agrees with the first front-facing mesh hit and a vertex of that hit triangle is within tolerance. Use a suitably resolved mesh; no association interpolation is done. Check coverage and association errors before continuing. Sampling is fixed and uniform without replacement over eligible pixels per observation, not uniform over surface area.

`--bounces 1` is the direct-only control. Use `--mode constant`, `directional`, or `sh` (degree 1 by default, complete bands). The signed SH probes use uniform basis draws with total coefficient second moment one. `--replicates` and `--spp` control derivative sampling; `--probes` controls sketch rank. `--alpha` optionally block-normalizes the vertex-space metric and defaults to zero. Outputs include the sketch, associations, camera masks, raw block trace and condition diagnostics, and reproducible held-out probe settings. Cache output directories are immutable; use a new one when changing geometry, cropping, sensor support, or settings.

The offline renderer uses flat Lambertian shading and sums all supported path depths in linear grayscale radiance. It traces primary, shadow, and continuation rays at the reference. Analytic autodiff replays fixed support; on secondary segments it differentiates the smooth exchange and the area Jacobian with the reference area PDF held fixed. Front-facing incidence within `1e-7` of grazing and ray hits at or below `1e-7 × scene_length` are excluded. This does not estimate moving-visibility boundary terms.

`validate` takes an `(N, 3)` world displacement based on the mesh's vertex order. Sweep step sizes and sample counts; compare central differences of the frozen replay first, then the held-out nonlinear renders that retrace visibility. Test coherent and high-frequency perturbations as well as real pretrained residuals. To lift a pretrained pair, compute its full-valid-pair residuals with the first camera pose, select the stored `pixels_i` from each landscape-oriented view, and average their displacements by `ids_i` in `associations.npz` (zero at all other vertices). Activation thresholds and the loss weight are experimental choices, not defaults inferred from the smoke tests.

## 3. Enable late in training

### Stage 1: CO3D at 224 × 224

#### Option 1: Sample from the preprocessed training split

No catalog or mesh files are needed. The launcher discovers eligible CO3D training scenes, fuses their depths, and builds the caches:

```bash
bash scripts/prepare_transport_stage1.sh --root "$DATA" --mode uniform --fraction 0.25 --seed 42 --device cuda
```

Use `--count 2` instead of `--fraction 0.25` for an exact count. If neither is specified, uniform sampling selects **10%**, rounded up. Use `--mode all` (or `--all`) without a count or fraction to prepare every eligible scene. `--dry-run` previews the selection and `--prepare-only` exports meshes without building caches.

If an earlier depth-fusion run failed with no supported vertex associations or degenerate triangles, rerun the same batch command after updating the code. Completed caches are skipped; unfinished legacy fusion exports are regenerated in a versioned scene directory without overwriting the old export. Fusion now removes tiny triangles that fall below the renderer's world-space area threshold.

#### Option 2: Name the scenes manually

```bash
bash scripts/prepare_transport_stage1.sh --root "$DATA" --scenes tv/28_967_2810 tv/396_49452_97531 --device cuda
```

Replace these example names with the exact `category/sequence` IDs in your training split. `--mode all --dry-run` lists the IDs. Do not combine `--scenes` with a sampling mode, count, or fraction. In Colab, you can replace `bash scripts/prepare_transport_stage1.sh` with `conda run python -m dust3r.transport.sample_scenes` and keep the same arguments.

Both options select up to 16 pairs per scene (`--pairs-per-scene`), and default to an association tolerance of one fusion voxel in the dataset's depth units (`--association-tolerance` overrides it). Check the association statistics before training. The default cache directory is `caches/co3d_224`, the same root used in the training example below.

#### Optional catalog for custom pairs or supplied meshes

Create a JSON catalog of **training** scenes that already have registered meshes. Mesh paths are relative to the catalog. Pair indices are zero-based in the original CO3D training split, before the `1000 @` wrapper; each entry must refer to a different scene.

```json
[
  {"scene":"scene-01", "mesh":"meshes/scene-01.ply", "units":"m", "association_tolerance":0.005, "pairs":[17,23,41]},
  {"scene":"scene-02", "mesh":"meshes/scene-02.ply", "units":"m", "association_tolerance":0.005, "pairs":[600,620,640]}
]
```

A catalog selects all its entries by default. Use `--scenes` with catalog IDs to select exact entries, or use `--count` or `--fraction` to sample from it:

```bash
python -m dust3r.transport.sample_scenes registered_scenes.json --count 1 --seed 42 --dry-run
python -m dust3r.transport.sample_scenes registered_scenes.json --count 1 --seed 42 --device cuda
```

The default `--mode uniform` samples scenes equally without replacement. `--mode weighted` uses each entry's positive `weight` (default `1`) as its relative chance on each draw. `--seed` controls scene selection, not the fixed training crop. On Colab, pass `--root`, `--scene-root`, and `--cache-root` to point to your data and persistent output directories. The cache root records the selection in `selection.json`; rerun with the same settings to reuse prepared scenes and skip finished caches. Use a new cache and scene root for a different cohort. Pass the cohort's `--cache-root` to training.

#### Prepare every registered scene

Replace `--count` with `--all` to process every catalog entry, without sampling. Use `--prepare-only` to export each scene's mesh, observations, and manifest without building caches:

```bash
python -m dust3r.transport.sample_scenes registered_scenes.json --all --prepare-only
```

Rerun with the same settings but without `--prepare-only` to build the caches from those exports; add `--device cuda` to build on GPU. Add `--dry-run` to preview the scene IDs without writing files. If using supplied meshes, include the path to each already aligned mesh in the catalog.

If the CO3D catalog has no prebuilt meshes, add `--from-depth`. In this mode `mesh` entries may be omitted; existing mesh paths are ignored and the `pairs` list determines which views contribute to each fused surface:

```bash
python -m dust3r.transport.sample_scenes registered_scenes.json --all --from-depth --root "$DATA" --device cuda
```

Use new `--scene-root` and `--cache-root` directories if those paths already hold a selection using prebuilt meshes.

#### Prepare one scene manually

Use the Stage 1 preparation script to export each registered CO3D scene and build its training cache:

```bash
DEVICE=cuda bash scripts/prepare_transport_stage1.sh meshes/scene-01.ply scene-01 m 0.005 17 23 41
```

Replace the mesh, scene ID, units, tolerance, and zero-based pair indices with your own. All indices must belong to the same scene in the original CO3D train split, before the `1000 @` wrapper. Omit `DEVICE=cuda` for CPU. Repeat with a different scene ID for each registered mesh. By default the script reads `data/co3d_subset_processed`, writes a manifest under `scenes/co3d_224/<scene-id>`, and writes the cache under `caches/co3d_224/<scene-id>`. Override these roots with `CO3D_ROOT`, `SCENE_ROOT`, or `CACHE_ROOT`. If a cache build fails after export, retry `build` against the saved manifest rather than exporting again. Run the separate `validate` command with your perturbation before enabling the loss.

Use the same preprocessed dataset for training. Preparation and training use resolution 224, seed 1, fixed background masking, and no geometric crop augmentation. The training launcher keeps `ColorJitter`.

```bash
# Set TRANSPORT_WEIGHT to the weight you selected during cache validation.
bash scripts/train_transport_stage1.sh caches/co3d_224 "${TRANSPORT_WEIGHT:?Set a validated transport weight}"
```

This runs the original four-GPU, ten-epoch Stage 1 schedule and starts the auxiliary loss at epoch index `1`, after the first epoch. Results go to `checkpoints/dust3r_transport_224`. Set `NPROC_PER_NODE` to change the number of devices, or append `train.py` options such as `--transport_start_epoch 3`, `--pretrained <checkpoint>` or `--output_dir <run-directory>` to override launcher defaults. The original `1000 @ Co3d(...)` wrapper resamples pair indices each epoch, so monitor `transport_coverage`: a cache built for only a few views or scenes may cover few or none of the sampled pairs.

### Other datasets and schedules

Pass the normal DUSt3R training arguments plus:

```text
--transport_cache caches --transport_weight <validated-weight> --transport_start_epoch <epoch>
```

`--transport_cache` can point to one scene cache or a directory of scene caches. Pairs without both observations in a shared cache keep the original loss. Track `transport_coverage` (fraction of ordered pairs with usable associations), `transport_loss` (batch-averaged gated auxiliary energy before the weight), and `transport_gate` (mean gate on covered pairs). `--transport_gate_tau` enables the optional detached gate on full-pair RMS divided by scene length. Without a positive weight, training behaves as before. Validate reconstruction and inference with the original DUSt3R tools; no scene files or cache are needed at inference.
