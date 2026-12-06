# DUSt3R evaluation

Run from the repo root in the DUSt3R Python environment. The NumPy scoring
path needs NumPy and SciPy, and PNG exports need matplotlib. Live inference uses
the existing DUSt3R dependencies. Live localization additionally imports the
existing visual-localization OpenCV PnP adapter, which requires
`numpy-quaternion` (listed in the repo's optional requirements).

```sh
python -m evaluation --help
python -m evaluation --config evaluation/configs/gazebo_stock.json --validate-only
python -m evaluation --config evaluation/configs/gazebo_stock.json
```

JSON paths are relative to the config, not the working directory. The stock
example downloads the configured checkpoint on the first live run if not
cached; replace `hub_id` with `checkpoint` to use local weights. Set
`device` to `cpu`, `cuda`, `cuda:N` or `mps`. Use a fresh
`output_dir` for each run. Validation checks required paths and fields without
loading model weights; it is not a model compatibility check. A run with any
record or metric errors exits nonzero and marks unavailable summaries instead
of reporting a successful run on the remaining rows.

## Configs

| File | Inputs and protocol |
| --- | --- |
| [gazebo_stock.json](configs/gazebo_stock.json) | Stock DUSt3R on a deterministic held-out Gazebo sequence: multiview depth, relative pose, reconstruction, runtime |
| [gazebo_worlds_local.json](configs/gazebo_worlds_local.json) | One test scene from the external Gazebo dataset with the local 224-linear checkpoint; CPU smoke run |
| [co3d_ray_conditioned.json](configs/co3d_ray_conditioned.json) | Local ray checkpoint on CO3D; ground-truth pose conditioning explicitly enabled for RayRoPE modes |
| [gazebo_refinement.json](configs/gazebo_refinement.json) | Stock DUSt3R with the separately trained post-alignment refiner |
| [relative_pose_co3d.json](configs/relative_pose_co3d.json) | 10 sampled CO3D views, complete graph, sign-invariant translation and discrete mAA |
| [multiview_depth_fusion.json](configs/multiview_depth_fusion.json) | Stock DUSt3R, pairwise scale alignment and confidence-weighted depth fusion |
| [monocular_npz.json](configs/monocular_npz.json) | Monocular depth from batched RGB/depth pairs; explicit median alignment example, not an official monocular protocol |
| [localization_npz.json](configs/localization_npz.json) | Query followed by already-retrieved references; live matching and PnP |
| [precomputed.json](configs/precomputed.json) | Score supplied predictions; no weights needed |

Replace the placeholder NPZ and checkpoint paths with your files. A processed
CO3D-style root needs `selected_seqs_<split>.json` and the repository's
`<category>/<sequence>/{images,depths,masks}` layout. The loader samples
`dataset.views` without replacement from each sequence using `dataset.seed`.
Specify `dataset.scenes` as a list of `category/sequence` names, or set
`dataset.limit` to restrict the deterministic sorted scene list.
`dataset.resolution` is `[width,height]`; RGB, depth, principal point and
focal lengths are resized together. Depth uses nearest-neighbor resampling.
Use `dataset.mask_background: false` if no object masks are available.

## External ground-truth point clouds

The evaluator can load vertex-only ASCII or binary PLY, whitespace-separated
XYZ, and NumPy NPY `(N,3)` clouds. No depth, cameras or checkpoint are needed
to score two clouds that already share a coordinate frame and unit:

```json
{
  "output_dir": "cloud-results",
  "tasks": ["reconstruction"],
  "model": {"type": "precomputed"},
  "dataset": {
    "type": "point_clouds",
    "cloud_pairs": [{"prediction": "scan-prediction.ply", "ground_truth": "scan-reference.ply"}]
  },
  "metrics": {"cloud_unit": "mm"}
}
```

For RGB inference on a processed dataset, add an optional
`dataset.ground_truth_clouds` mapping, e.g.
`{"chair/sequence_000": "reference.ply"}`. For NPZ input use the file stem
instead, e.g. `{"scene": "reference.ply"}` for `scene.npz`. Mapped
clouds replace depth-derived or stored reference points. For live predictions,
the optimizer confidence mask still applies, but depth-valid pixels do not
clip the reconstruction being compared to an independent scan. Camera
alignment, if enabled, targets the dataset camera frame; the external cloud
must already use that frame and unit. A declared unit labels results rather
than rescaling the arrays. If the NPZ includes a `completeness_mask`, its
indices must follow the external cloud's vertex order.

In the local DTU SampleSet, `camp001_l3.ply` is a CAMP reconstruction, **not**
the ground-truth scan. The bundled MATLAB evaluator expects
`MVS Data/Points/stl/stl001_total.ply` for scan 1; it is not in this copy.
The MATLAB pipeline also reduces prediction density, uses an observation
mask, a ground plane, and benchmark-specific distance handling. Loading the
PLY alone does not apply those rules. Supply benchmark-prepared clouds and
directional masks where needed, or run the official MATLAB pipeline for
reproducible DTU scores.

## NPZ data format

Each file is one scene, depth batch, or query group. Arrays must be numeric or
boolean (pickle disabled). Ground truth and prediction use the same order,
pixel coordinates, and units unless the chosen metric explicitly aligns them.

| Array | Shape / convention |
| --- | --- |
| `rgb` | `uint8 (N,H,W,3)`, RGB; required for live inference |
| `depth_gt`, `depth_pred` | `(N,H,W)` or one `(H,W)`; positive camera Z, not ray range |
| `valid_mask` | Optional boolean array matching depth; GT must additionally be finite and positive |
| `intrinsics_gt` | `(N,3,3)`, OpenCV pixel intrinsics for the supplied RGB/depth |
| `reference_depth`, `reference_valid_mask` | Live localization alternative to full-scene depth/mask; `(N-1,H,W)`, skips query view 0 |
| `poses_gt`, `poses_pred` | Rigid camera-to-world `(N,4,4)`; precomputed localization uses meters and all-NaN matrices for failed queries |
| `pose_pairs` | Optional integer `(M,2)` camera indices; default evaluates all unordered pairs |
| `points_pred`, `points_gt` | `(P,3)` / `(G,3)`, common frame unless explicit camera alignment; GT can instead be generated from calibrated depth |
| `accuracy_mask`, `completeness_mask` | Optional boolean vector for the predicted/GT query points of the respective nearest-neighbor direction; reference trees still use full clouds |
| `runtime_seconds` | Nonnegative durations when scoring precomputed runtime |

Live localization uses view 0 as the query and the rest as retrieved reference
views. Reference depth/calibration supplies metric world coordinates. Use
undistorted images and matching intrinsics; this adapter does not perform
image retrieval or lens undistortion. It reuses reciprocal pointmap matching
from DUSt3R and `dust3r_visloc.localization.run_pnp`. It never feeds the query
ground-truth pose to the model. For an official 7Scenes/Cambridge experiment,
use the original dataset/retrieval path in the repo's visual-localization
runner or prepare records with that exact protocol.

## Metrics and limitations

- **Depth:** AbsRel, strict ratio accuracy at 1.25, strict inlier ratio at 1.03
  (percent). Summary averages views equally. Monocular uses a repeated input
  and reports AbsRel/δ; multi-view uses optimized camera depth (or refined
  world points transformed back to each camera) and reports AbsRel/inlier
  ratio. Set `inference.depth_method` to `confidence_fusion` for the
  paper-style alternative: align same-camera pair depths to the most confident
  pair on overlapping valid pixels, then average using their confidence.
  A depth-only fusion run does not run the global optimizer. Median alignment
  to GT is per view and defaults on only for multi-view.
  Invalid predictions on GT-valid pixels fail the view rather than being dropped.
- **Reconstruction:** mean predicted→GT accuracy, GT→predicted completeness,
  and their mean. Summary weights scenes equally. Live point clouds use the
  optimizer's confidence mask and the dataset mask when available. The
  optional camera alignment fits a positive scale, rotation and translation
  from corresponding camera poses; none is applied by default. Distances
  remain in the declared cloud unit. For live reconstruction-only runs,
  `cloud_alignment: fixed_cameras` fixes ground-truth camera poses, focal
  lengths and principal points during global optimization (requires square
  pixels and zero skew). For exact DTU results supply externally
  prepared geometry/masks and use the official alignment, sampling and
  filtering protocol; the generic camera alignment is not DTU alignment.
- **Relative pose:** RRA@15, RTA@15 and joint mAA@30, pooled over evaluated
  pairs. The default uses directed translation and integrates joint accuracy
  exactly; the optional discrete method averages thresholds 1 through 30.
  Zero baselines count as translation failures and are reported. The CO3D
  template follows the paper's view count, but not its exact PoseDiffusion
  split or implementation. Ground-truth pose conditioning is rejected for
  relative pose and localization.
- **Localization:** median camera-center distance (cm) and rotation geodesic
  error (degrees), pooled over queries. PnP failures contribute infinite
  error; JSON represents nonfinite results as null and reports failure counts.
- **Runtime:** mean of synchronized live executions, after configured warmups.
  Times include prediction and enabled alignment/refinement/PnP but exclude
  input loading and export. These are not directly comparable to paper
  timings from different hardware or operation boundaries.

Exact RobustMVD, PoseDiffusion, DTU and visual-localization results require
their reference splits, preprocessing and aggregation. The evaluator does not
download or infer those benchmark protocols. Inputs with externally produced
predictions or benchmark-aligned data can use the NPZ scoring path.

## Outputs

- `config.resolved.json`: evaluated settings with absolute paths.
- `summary.json`: pooled results, protocol/hardware metadata, warnings and errors.
- `summary.csv`, `per_record.csv`, `report.md`: summary and per-record tables.
- Per-record `data.npz`: input arrays, raw predictions, aligned/scored arrays
  where applicable, per-pair pose errors and timing samples.
- Per-record `preview.png`: RGB/depth panels or camera-center preview when available.
- Per-record `prediction.ply` / `ground_truth.ply`: geometry when available.

Disable per-record exports under `exports.arrays`, `exports.pictures`,
or `exports.geometry`. Missing geometry or pictures are logged as warnings,
not replaced with fabricated data.
