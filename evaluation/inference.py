"""Live DUSt3R inference and benchmark input preparation."""
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.ray_model import AsymmetricCroCo3DRayStereo
from dust3r.refinement import MultiViewPointRefinement, refine_scene
from dust3r.utils.device import collate_with_cat, to_cpu
from dust3r.utils.geometry import depthmap_to_absolute_camera_coordinates, find_reciprocal_matches

from .metrics import fuse_depths, poses


def load_model(config, device):
    model_type = AsymmetricCroCo3DStereo if config["type"] == "dust3r" else AsymmetricCroCo3DRayStereo
    if "checkpoint" in config:
        path = Path(config["checkpoint"])
        if not path.is_file():
            raise FileNotFoundError(f"model.checkpoint: {path}")
        if config["type"] == "dust3r":
            # The upstream local loader expects full training checkpoints.
            with torch.serialization.safe_globals([Namespace]):
                model = model_type.from_pretrained(str(path))
        else:
            model = model_type.from_pretrained(str(path))
    else:
        model = model_type.from_pretrained(config["hub_id"])
    return model.to(device).eval()


def load_refiner(config, device):
    path = Path(config["checkpoint"])
    if not path.is_file():
        raise FileNotFoundError(f"model.refinement.checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    args = checkpoint.get("args", {})
    options = {key: args[key] for key in ("positional_encoding", "patch_size", "embed_dim",
                                         "num_heads", "depth") if key in args}
    options.update(config.get("options", {}))
    model = MultiViewPointRefinement(**options)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def model_views(record, model, *, allow_gt_pose=False):
    images = record.get("rgb")
    if images is None or images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError("live inference needs rgb as uint8 (N, H, W, 3)")
    height, width = images.shape[1:3]
    patch = model.patch_embed.patch_size
    ph, pw = (patch, patch) if isinstance(patch, int) else patch
    if height % ph or width % pw:
        raise ValueError(f"dataset.resolution {(width, height)} must be divisible by model patch size {(pw, ph)}")
    ray = isinstance(model, AsymmetricCroCo3DRayStereo)
    needs_pose = ray and model.pos_embed in {"RayRoPE", "G-Ray+RayRoPE"}
    if ray and ("intrinsics_gt" not in record or record["intrinsics_gt"].shape != (len(images), 3, 3)):
        raise ValueError("ray model requires intrinsics_gt (N, 3, 3) matching rgb")
    if needs_pose:
        if not allow_gt_pose:
            raise ValueError("model requires camera poses; set model.allow_gt_pose=true for an explicitly pose-conditioned run")
        if "poses_gt" not in record or len(poses(record["poses_gt"], "poses_gt")) != len(images):
            raise ValueError("pose-conditioned ray model requires poses_gt (N, 4, 4) matching rgb")
    result = []
    for index, image in enumerate(images):
        tensor = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 127.5 - 1
        view = dict(img=tensor, idx=index, instance=str(index), true_shape=np.int32([[height, width]]))
        if ray:
            view["camera_intrinsics"] = torch.from_numpy(record["intrinsics_gt"][index:index + 1])
        if needs_pose:
            view["camera_pose"] = torch.from_numpy(record["poses_gt"][index:index + 1])
        result.append(view)
    return result


def predict_depth(model, views, device, batch_size, *, use_amp=False):
    output = inference([(view, view) for view in views], model, device, batch_size, verbose=False, use_amp=use_amp)
    prediction = output["pred1"]
    return {"depth_pred": prediction["pts3d"][..., 2].numpy(),
            "pointmaps_pred": prediction["pts3d"].numpy(), "confidence": prediction["conf"].numpy()}


@torch.no_grad()
def infer_pairs_with_cached_encoder(pairs, model, device, batch_size, *, use_amp=False):
    """Encode each stock DUSt3R view once; keep pair direction and decoder unchanged."""
    encoded = {}
    predictions = []
    with torch.amp.autocast("cuda", enabled=use_amp):
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            for pair in batch:
                for view in pair:
                    index = view["idx"]
                    if index not in encoded:
                        shape = torch.as_tensor(view["true_shape"])
                        feat, pos, _ = model._encode_image(view["img"].to(device), shape)
                        encoded[index] = (feat, pos, shape)
            first, second = zip(*batch)
            sides = [tuple(torch.cat(items) for items in zip(*(encoded[view["idx"]] for view in side)))
                     for side in (first, second)]
            (f1, p1, shape1), (f2, p2, shape2) = sides
            dec1, dec2 = model._decoder(f1, p1, f2, p2)
            with torch.amp.autocast("cuda", enabled=False):
                pred1 = model._downstream_head(1, [token.float() for token in dec1], shape1)
                pred2 = model._downstream_head(2, [token.float() for token in dec2], shape2)
            pred2["pts3d_in_other_view"] = pred2.pop("pts3d")
            predictions.append({"pred1": pred1, "pred2": pred2})
    first, second = zip(*pairs)
    return {"view1": collate_with_cat(first), "view2": collate_with_cat(second),
            **to_cpu(collate_with_cat(predictions))}


def predict_scene(model, views, device, config, refiner=None, *, fuse_only=False, fixed_cameras=None):
    if len(views) < 2:
        raise ValueError("multi-view inference requires at least two views")
    graph = config["scene_graph"]
    if graph.startswith("oneref-") and int(graph.split("-")[1]) >= len(views):
        raise ValueError(f"inference.scene_graph {graph} selects a view outside this scene")
    pairs = make_pairs(views, scene_graph=graph, symmetrize=True)
    if not pairs:
        raise ValueError("inference.scene_graph did not produce any pairs")
    if config.get("cache_encoder"):
        output = infer_pairs_with_cached_encoder(pairs, model, device, config["batch_size"],
                                                 use_amp=config.get("amp", False))
    else:
        output = inference(pairs, model, device, config["batch_size"], verbose=False,
                           **({"use_amp": True} if config.get("amp") else {}))
    fused = None
    if config["depth_method"] == "confidence_fusion":
        prediction = output["pred1"]
        index = np.asarray(output["view1"]["idx"])
        depth = prediction["pts3d"][..., 2].numpy()
        confidence = prediction["conf"].numpy()
        fused = np.stack([fuse_depths(depth[index == i], confidence[index == i]) for i in range(len(views))])
        if fuse_only:
            return {"depth_pred": fused}
    mode = GlobalAlignerMode.PointCloudOptimizer
    with torch.enable_grad():
        scene = global_aligner(output, device=device, mode=mode, verbose=False,
                               optimize_pp=fixed_cameras is not None)
        initialization = "mst"
        if fixed_cameras is not None:
            k, p = fixed_cameras
            p = poses(p, "poses_gt")
            if (k.shape != (len(views), 3, 3) or len(p) != len(views)
                    or not np.isfinite(k).all() or (k[:, 0, 0] <= 0).any()
                    or not np.allclose(k[:, 0, 0], k[:, 1, 1], rtol=1e-4)
                    or not np.allclose(k[:, 0, 1], 0) or not np.allclose(k[:, 1, 0], 0)):
                raise ValueError("fixed_cameras requires matching poses and square-pixel, zero-skew intrinsics")
            scene.preset_pose(p.astype(np.float32))
            scene.preset_focal(k[:, 0, 0].astype(np.float32))
            scene.preset_principal_point(k[:, :2, 2].astype(np.float32))
            initialization = "known_poses"
        scene.compute_global_alignment(init=initialization, niter=config["iterations"],
                                       schedule="cosine", lr=config["learning_rate"])
    with torch.no_grad():
        pointmaps = refine_scene(scene, refiner) if refiner is not None else scene.get_pts3d()
        points = np.stack([p.detach().cpu().numpy() for p in pointmaps])
        camera_poses = scene.get_im_poses().detach().cpu().numpy()
        if refiner is None:
            depth = np.stack([p.detach().cpu().numpy() for p in scene.get_depthmaps()])
        else:
            # World points to camera-space Z, not world Z or Euclidean range.
            depth = np.einsum("nhwc,nc->nhw", points - camera_poses[:, None, None, :3, 3],
                              camera_poses[:, :3, 2])
        mask = np.stack([m.detach().cpu().numpy() for m in scene.get_masks()])
        return {"depth_pred": depth if fused is None else fused, "pointmaps_pred": points, "poses_pred": camera_poses,
                "intrinsics_pred": scene.get_intrinsics().detach().cpu().numpy(), "cloud_mask": mask}


def gt_pointmaps(record):
    for key in ("depth_gt", "intrinsics_gt", "poses_gt"):
        if key not in record:
            raise ValueError(f"missing {key}: GT world geometry requires depth, intrinsics and camera-to-world poses")
    depth, intrinsics, camera_poses = (record[k] for k in ("depth_gt", "intrinsics_gt", "poses_gt"))
    camera_poses = poses(camera_poses, "poses_gt")
    if depth.ndim != 3 or intrinsics.shape != (len(depth), 3, 3) or len(camera_poses) != len(depth):
        raise ValueError("depth_gt (N,H,W), intrinsics_gt and poses_gt must describe the same views")
    valid = np.isfinite(depth) & (depth > 0)
    if "valid_mask" in record:
        if record["valid_mask"].shape != depth.shape:
            raise ValueError("valid_mask must match depth_gt")
        valid &= record["valid_mask"].astype(bool)
    points = np.stack([depthmap_to_absolute_camera_coordinates(d, k, p)[0]
                       for d, k, p in zip(depth, intrinsics, camera_poses)])
    return points, valid


def align_cloud(points, prediction, target):
    """Fit positive scale/translation of camera centers after averaging orientation alignment."""
    p, g = poses(prediction, "poses_pred"), poses(target, "poses_gt")
    if p.shape != g.shape or len(p) < 2:
        raise ValueError("camera alignment requires at least two corresponding poses")
    rotation_candidates = g[:, :3, :3] @ p[:, :3, :3].transpose(0, 2, 1)
    u, _, vh = np.linalg.svd(rotation_candidates.mean(axis=0))
    r = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    p, g = p[:, :3, 3] @ r.T, g[:, :3, 3]
    centered = p - p.mean(axis=0)
    denominator = np.square(centered).sum()
    if denominator <= np.finfo(float).tiny:
        raise ValueError("camera alignment has no predicted baseline")
    scale = np.sum(centered * (g - g.mean(axis=0))) / denominator
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("camera alignment could not recover a positive scale")
    translation = g.mean(axis=0) - scale * p.mean(axis=0)
    return scale * (points @ r.T) + translation


def localize(model, views, record, device, config, seed):
    try:
        from dust3r_visloc.localization import run_pnp
    except ModuleNotFoundError as exc:
        if exc.name != "quaternion":
            raise
        raise ImportError("live localization requires numpy-quaternion from requirements_optional.txt") from exc

    if len(views) < 2:
        raise ValueError("localization needs query view 0 and at least one retrieved reference")
    references = {key: record[key][1:] for key in ("intrinsics_gt", "poses_gt")}
    if "reference_depth" in record:
        references["depth_gt"] = record["reference_depth"]
        if "reference_valid_mask" in record:
            references["valid_mask"] = record["reference_valid_mask"]
    else:
        references["depth_gt"] = record["depth_gt"][1:]
        if "valid_mask" in record:
            references["valid_mask"] = record["valid_mask"][1:]
    target, valid = gt_pointmaps(references)
    # Coordinates are already in the resized OpenCV pixel convention; K was resized with RGB.
    h, w = target.shape[1:3]
    if target.shape[:3] != (len(views) - 1, *record["rgb"].shape[1:3]):
        raise ValueError("localization reference depth must cover all reference RGB views at the same resolution")
    xy = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1)
    points_2d, points_3d = [], []
    for index in range(1, len(views)):
        result = inference([(views[0], views[index])], model, device, 1, verbose=False,
                           **({"use_amp": True} if config.get("amp") else {}))
        pred = result["pred1"]["pts3d"][0].numpy()
        ref = result["pred2"]["pts3d_in_other_view"][0].numpy()
        p = (result["pred1"]["conf"][0].numpy() >= config["confidence"]) & np.isfinite(pred).all(axis=-1)
        r = (result["pred2"]["conf"][0].numpy() >= config["confidence"]) & np.isfinite(ref).all(axis=-1)
        reference_points = target[index - 1]
        r &= valid[index - 1] & np.isfinite(reference_points).all(axis=-1)
        if p.any() and r.any():
            reciprocal, nearest, _ = find_reciprocal_matches(pred[p], ref[r])
            points_2d.append(xy[p][nearest[reciprocal]])
            points_3d.append(reference_points[r][reciprocal])
    success, pose = False, None
    if points_2d:
        pixels, xyz = np.concatenate(points_2d), np.concatenate(points_3d)
        if len(pixels) > config["pnp_max_points"]:
            selected = np.random.default_rng(seed).choice(len(pixels), config["pnp_max_points"], replace=False)
            pixels, xyz = pixels[selected], xyz[selected]
        success, pose = run_pnp(pixels.astype(np.float32), xyz.astype(np.float32),
                                record["intrinsics_gt"][0], mode="cv2",
                                reprojectionError=config["pnp_reprojection_px"], img_size=[w, h])
    if not success:
        pose = np.full((4, 4), np.nan)
    return {"poses_pred": pose[None], "poses_gt": record["poses_gt"][:1]}
