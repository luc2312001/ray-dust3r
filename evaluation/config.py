"""JSON config resolution and preflight validation."""
import json
import re
from pathlib import Path

from .clouds import CLOUD_SUFFIXES


TASKS = {"monocular_depth", "multiview_depth", "reconstruction", "relative_pose",
         "localization", "runtime"}
DEFAULTS = {
    "device": "cpu",
    "model": {"type": "precomputed", "allow_gt_pose": False},
    "dataset": {"split": "test", "seed": 0, "views": 2, "resolution": [224, 224],
                "mask_background": True, "workers": 0},
    "inference": {"batch_size": 1, "amp": False, "cache_encoder": False, "scene_graph": "complete",
                  "iterations": 100, "depth_method": "global",
                  "learning_rate": 0.01, "confidence": 3.0, "pnp_max_points": 100000,
                  "pnp_reprojection_px": 5.0, "warmup": 0, "repeats": 1},
    "metrics": {"monocular_alignment": "none", "multiview_alignment": "median",
                "cloud_alignment": "none", "cloud_unit": "m", "distance_cutoff": None,
                "translation_sign_invariant": False, "maa": "continuous"},
    "exports": {"arrays": True, "compress_arrays": True, "pictures": True, "geometry": True, "preview_views": 3},
}


def load_config(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        supplied = json.load(stream)
    if not isinstance(supplied, dict):
        raise ValueError("config root must be a JSON object")
    allowed = {
        "model": {"checkpoint", "hub_id", "refinement"},
        "dataset": {"type", "files", "root", "scenes", "exclude_scenes", "limit", "cloud_pairs", "ground_truth_clouds",
                    "one-sequence-each",
                    "reconstruction"},
    }
    unknown = supplied.keys() - DEFAULTS.keys() - {"tasks", "output_dir"}
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")
    config = dict(supplied)
    for section, default in DEFAULTS.items():
        if not isinstance(default, dict):
            config.setdefault(section, default)
            continue
        overrides = supplied.get(section, {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{section} must be an object")
        unknown = overrides.keys() - default.keys() - allowed.get(section, set())
        if unknown:
            raise ValueError(f"unknown {section} keys: {', '.join(sorted(unknown))}")
        config[section] = {**default, **overrides}

    def choice(value, options, field):
        if value not in options:
            raise ValueError(f"{field} must be one of {', '.join(sorted(options))}")

    def resolve(value, field):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field} must be a nonempty path string")
        return str((path.parent / value).resolve())

    def cloud_path(value, field):
        filename = Path(resolve(value, field))
        if filename.suffix.lower() not in CLOUD_SUFFIXES:
            raise ValueError(f"{field}: expected .ply, .xyz or .npy: {filename}")
        if not filename.is_file():
            raise FileNotFoundError(f"{field}: {filename}")
        return str(filename)

    tasks = config.get("tasks")
    if (not isinstance(tasks, list) or not tasks or any(not isinstance(task, str) for task in tasks)
            or len(set(tasks)) != len(tasks) or set(tasks) - TASKS):
        raise ValueError(f"tasks must be a nonempty list of distinct values from {', '.join(sorted(TASKS))}")
    if {"monocular_depth", "multiview_depth"} <= set(tasks):
        raise ValueError("run monocular_depth and multiview_depth in separate configs")
    config["output_dir"] = resolve(config.get("output_dir"), "output_dir")

    model, dataset, inf, metrics, exports = (config[key] for key in
                                              ("model", "dataset", "inference", "metrics", "exports"))
    choice(model["type"], {"dust3r", "ray", "precomputed"}, "model.type")
    choice(dataset.get("type"), {"npz", "processed_co3d", "point_clouds"}, "dataset.type")
    if dataset["workers"] and dataset["type"] != "processed_co3d":
        raise ValueError("dataset.workers is only supported for processed_co3d")
    if "one-sequence-each" in dataset and (
            dataset["type"] != "processed_co3d" or type(dataset["one-sequence-each"]) is not bool):
        raise ValueError("dataset.one-sequence-each must be a boolean for processed_co3d datasets")
    if "reconstruction" in dataset:
        reconstruction = dataset["reconstruction"]
        if (dataset["type"] != "processed_co3d" or "reconstruction" not in tasks
                or not isinstance(reconstruction, dict)
                or set(reconstruction) - {"style", "ground_truth", "model_to_world", "registration"}
                or reconstruction.get("style") != "co3d"
                or reconstruction.get("ground_truth") not in {"depth", "gazebo_models"}):
            raise ValueError("dataset.reconstruction expects style=co3d and ground_truth=depth or gazebo_models")
        if reconstruction["ground_truth"] == "gazebo_models":
            if "ground_truth_clouds" in dataset or metrics["cloud_unit"] != "m":
                raise ValueError("gazebo_models uses meters and cannot be combined with ground_truth_clouds")
        elif {"model_to_world", "registration"} & reconstruction.keys() or "ground_truth_clouds" in dataset:
            raise ValueError("ground_truth=depth cannot be combined with model transforms or external clouds")
        if not isinstance(reconstruction.get("model_to_world", {}), dict):
            raise ValueError("dataset.reconstruction.model_to_world must map category/sequence to 4x4 transforms")
        choice(reconstruction.get("registration", "manual"), {"manual", "depth_icp"},
               "dataset.reconstruction.registration")
    if (model["type"] != "precomputed" and ("localization" in tasks or "monocular_depth" in tasks)
            and len(set(tasks) - {"runtime"}) > 1):
        raise ValueError("live localization and monocular inference need separate runs from other geometry tasks")
    sources = [key for key in ("checkpoint", "hub_id") if key in model]
    if model["type"] == "precomputed":
        if sources or "refinement" in model or dataset["type"] not in {"npz", "point_clouds"}:
            raise ValueError("precomputed mode needs dataset.type=npz or point_clouds and no model weights")
    else:
        if len(sources) != 1:
            raise ValueError("live model needs exactly one of model.checkpoint or model.hub_id")
        if "checkpoint" in model:
            model["checkpoint"] = resolve(model["checkpoint"], "model.checkpoint")
            if not Path(model["checkpoint"]).is_file():
                raise FileNotFoundError(f"model.checkpoint: {model['checkpoint']}")
        elif not isinstance(model["hub_id"], str) or not model["hub_id"]:
            raise ValueError("model.hub_id must be a nonempty string")
    if "refinement" in model:
        refiner = model["refinement"]
        if ("localization" in tasks or "monocular_depth" in tasks
                or not isinstance(refiner, dict) or set(refiner) - {"checkpoint", "options"}
                or not isinstance(refiner.get("options", {}), dict)):
            raise ValueError("model.refinement requires a checkpoint and is only for aligned multi-view inference")
        refiner["checkpoint"] = resolve(refiner.get("checkpoint"), "model.refinement.checkpoint")
        if not Path(refiner["checkpoint"]).is_file():
            raise FileNotFoundError(f"model.refinement.checkpoint: {refiner['checkpoint']}")
    if "ground_truth_clouds" in dataset:
        mapping = dataset["ground_truth_clouds"]
        if (dataset["type"] == "point_clouds" or "reconstruction" not in tasks
                or not isinstance(mapping, dict) or not mapping):
            raise ValueError("dataset.ground_truth_clouds maps NPZ stems or category/sequence names to cloud files")
        dataset["ground_truth_clouds"] = {
            key: cloud_path(value, f"dataset.ground_truth_clouds[{key!r}]") for key, value in mapping.items()
        }
    if "cloud_pairs" in dataset and dataset["type"] != "point_clouds":
        raise ValueError("dataset.cloud_pairs is only used with dataset.type=point_clouds")
    if dataset["type"] == "point_clouds":
        if model["type"] != "precomputed" or tasks != ["reconstruction"] or metrics["cloud_alignment"] != "none":
            raise ValueError("point_clouds mode scores already-aligned clouds using precomputed reconstruction only")
        pairs = dataset.get("cloud_pairs")
        if not isinstance(pairs, list) or not pairs:
            raise ValueError("dataset.cloud_pairs must list objects with prediction and ground_truth paths")
        resolved = []
        for index, pair in enumerate(pairs):
            if not isinstance(pair, dict) or pair.keys() != {"prediction", "ground_truth"}:
                raise ValueError(f"dataset.cloud_pairs[{index}] requires prediction and ground_truth")
            resolved.append({key: cloud_path(value, f"dataset.cloud_pairs[{index}].{key}")
                             for key, value in pair.items()})
        dataset["cloud_pairs"] = resolved
    elif dataset["type"] == "npz":
        files = dataset.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError("dataset.files must list one or more NPZ paths")
        dataset["files"] = [resolve(file, "dataset.files") for file in files]
        for file in dataset["files"]:
            if not Path(file).is_file():
                raise FileNotFoundError(f"dataset.files: {file}")
        unknown_clouds = set(dataset.get("ground_truth_clouds", {})) - {Path(file).stem for file in dataset["files"]}
        if unknown_clouds:
            raise ValueError(f"dataset.ground_truth_clouds has unknown NPZ stems: {sorted(unknown_clouds)}")
    else:
        dataset["root"] = resolve(dataset.get("root"), "dataset.root")
        if not isinstance(dataset["split"], str) or not re.fullmatch(r"[\w-]+", dataset["split"]):
            raise ValueError("dataset.split must be a split name such as test")
        split = Path(dataset["root"]) / f"selected_seqs_{dataset['split']}.json"
        if not split.is_file():
            raise FileNotFoundError(f"dataset.root/split: {split}")
        for field in ("scenes", "exclude_scenes"):
            if field in dataset and (not isinstance(dataset[field], list)
                    or not all(isinstance(scene, str) for scene in dataset[field])):
                raise ValueError(f"dataset.{field} must list category/sequence strings")
    for name, value, minimum in (
        ("dataset.views", dataset["views"], 1), ("dataset.seed", dataset["seed"], 0),
        ("dataset.workers", dataset["workers"], 0),
        ("dataset.limit", dataset.get("limit", 1), 1), ("inference.batch_size", inf["batch_size"], 1),
        ("inference.iterations", inf["iterations"], 1), ("inference.warmup", inf["warmup"], 0),
        ("inference.repeats", inf["repeats"], 1), ("inference.pnp_max_points", inf["pnp_max_points"], 5),
        ("exports.preview_views", exports["preview_views"], 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for name, value in (
        ("model.allow_gt_pose", model["allow_gt_pose"]),
        ("dataset.mask_background", dataset["mask_background"]),
        ("inference.amp", inf["amp"]),
        ("inference.cache_encoder", inf["cache_encoder"]),
        ("metrics.translation_sign_invariant", metrics["translation_sign_invariant"]),
        *((f"exports.{key}", exports[key]) for key in ("arrays", "compress_arrays", "pictures", "geometry")),
    ):
        if type(value) is not bool:
            raise ValueError(f"{name} must be true or false")
    resolution = dataset["resolution"]
    if not isinstance(resolution, list) or len(resolution) != 2 or any(type(n) is not int or n < 1 for n in resolution):
        raise ValueError("dataset.resolution must be [width, height] with positive integer dimensions")
    if not isinstance(inf["scene_graph"], str) or not re.fullmatch(
            r"complete|(?:swin|logwin)-[1-9]\d*(?:-noncyclic)?|oneref-\d+", inf["scene_graph"]):
        raise ValueError("inference.scene_graph must be complete, swin-N, logwin-N or oneref-N")
    if not isinstance(config["device"], str) or not re.fullmatch(r"cpu|cuda(?::\d+)?|mps", config["device"]):
        raise ValueError("device must be cpu, cuda, cuda:N or mps")
    if inf["amp"] and (not config["device"].startswith("cuda") or model["type"] == "precomputed"):
        raise ValueError("inference.amp is only supported for live CUDA inference")
    if inf["cache_encoder"] and (model["type"] != "dust3r" or {"monocular_depth", "localization"} & set(tasks)):
        raise ValueError("inference.cache_encoder requires stock DUSt3R scene inference")
    for key in ("monocular_alignment", "multiview_alignment"):
        choice(metrics[key], {"median", "none"}, f"metrics.{key}")
    choice(inf["depth_method"], {"global", "confidence_fusion"}, "inference.depth_method")
    if inf["depth_method"] == "confidence_fusion" and (
            "multiview_depth" not in tasks or "refinement" in model or model["type"] == "precomputed"):
        raise ValueError("confidence_fusion is for live multiview_depth without a refiner")
    choice(metrics["cloud_alignment"], {"none", "cameras", "fixed_cameras"}, "metrics.cloud_alignment")
    if metrics["cloud_alignment"] == "fixed_cameras" and (
            model["type"] == "precomputed" or set(tasks) - {"reconstruction", "runtime"}
            or "reconstruction" not in tasks):
        raise ValueError("fixed_cameras is for live reconstruction-only evaluation; it is not a pose or depth benchmark")
    choice(metrics["cloud_unit"], {"m", "mm", "cm", "arbitrary"}, "metrics.cloud_unit")
    choice(metrics["maa"], {"continuous", "discrete"}, "metrics.maa")
    for name, value in (
        ("metrics.distance_cutoff", metrics["distance_cutoff"]),
        ("inference.learning_rate", inf["learning_rate"]), ("inference.confidence", inf["confidence"]),
        ("inference.pnp_reprojection_px", inf["pnp_reprojection_px"]),
    ):
        if name == "metrics.distance_cutoff" and value is None:
            continue
        if type(value) not in {int, float} or not 0 < value < float("inf"):
            raise ValueError(f"{name} must be a positive finite number")
    if "localization" in tasks and model["allow_gt_pose"]:
        raise ValueError("localization must never receive the ground-truth query pose")
    if model["allow_gt_pose"] and "relative_pose" in tasks:
        raise ValueError("relative_pose must not provide ground-truth poses to the evaluated model")
    return config
