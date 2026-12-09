"""Evaluate a resolved config and export reproducible per-record and aggregate results."""
import json
import logging
import platform
import time
import zlib
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from tqdm import tqdm

from . import metrics
from .data import records
from .report import export_record, write_json, write_table


LOGGER = logging.getLogger("evaluation")

REQUIRED = {
    "monocular_depth": ("depth_gt", "depth_pred"),
    "multiview_depth": ("depth_gt", "depth_pred"),
    "relative_pose": ("poses_gt", "poses_pred"),
    "localization": ("poses_gt", "poses_pred"),
    "runtime": ("runtime_seconds",),
}


def check_record(record, config):
    live = config["model"]["type"] != "precomputed"
    missing = set()
    for task in config["tasks"]:
        needed = REQUIRED.get(task, ())
        if live:
            needed = tuple(key for key in needed if key.endswith("_gt"))
        missing.update(key for key in needed if key not in record)
    if live and "rgb" not in record:
        missing.add("rgb")
    if "localization" in config["tasks"] and live:
        if "intrinsics_gt" not in record:
            missing.add("intrinsics_gt")
        if "reference_depth" not in record and "depth_gt" not in record:
            missing.add("reference_depth (or depth_gt)")
    if "reconstruction" in config["tasks"]:
        if not live and "points_pred" not in record:
            missing.add("points_pred")
        if "points_gt" not in record:
            missing.update(key for key in ("depth_gt", "intrinsics_gt", "poses_gt") if key not in record)
        if config["metrics"]["cloud_alignment"] in {"cameras", "fixed_cameras"}:
            if "poses_gt" not in record:
                missing.add("poses_gt")
            if not live and "poses_pred" not in record:
                missing.add("poses_pred")
            if config["metrics"]["cloud_alignment"] == "fixed_cameras" and "intrinsics_gt" not in record:
                missing.add("intrinsics_gt")
    if missing:
        raise ValueError(f"missing record field(s): {', '.join(sorted(missing))}; see evaluation/README.md")


def prepare_clouds(record, options):
    uses_depth_reference = "points_gt" not in record
    if uses_depth_reference:
        from .inference import gt_pointmaps
        points, valid = gt_pointmaps(record)
        record["pointmaps_gt"] = points
        record["points_gt"] = points[valid]
    if "points_pred" not in record:
        points = record["pointmaps_pred"]
        mask = record["cloud_mask"].astype(bool)
        if uses_depth_reference and "valid_mask" in record:
            if record["valid_mask"].shape != mask.shape:
                raise ValueError("valid_mask must match predicted pointmap shape for reconstruction")
            mask &= record["valid_mask"].astype(bool)
        record["points_pred"] = points[mask]
    prediction = metrics.point_cloud(record["points_pred"], "points_pred")
    if options["cloud_alignment"] == "cameras":
        from .inference import align_cloud
        prediction = align_cloud(prediction, record["poses_pred"], record["poses_gt"])
    record["points_pred_scored"] = prediction
    return prediction, record["points_gt"]


def score_record(name, record, config):
    options = config["metrics"]
    rows, errors, distributions = [], [], {}

    def add(task, values, index=None):
        rows.append({"record": name, "task": task, "view": index, **values})

    for task in config["tasks"]:
        try:
            if task.endswith("_depth"):
                prediction, target = (record[key] for key in ("depth_pred", "depth_gt"))
                if prediction.ndim == 2:
                    prediction = prediction[None]
                if target.ndim == 2:
                    target = target[None]
                if prediction.shape != target.shape or target.ndim != 3 or not len(target):
                    raise ValueError("depth_pred and depth_gt must have matching (N,H,W) or (H,W) shapes")
                mask = record.get("valid_mask")
                if mask is not None:
                    if mask.ndim == 2:
                        mask = mask[None]
                    if mask.shape != target.shape:
                        raise ValueError("valid_mask must match depth_gt")
                alignment = options["monocular_alignment" if task == "monocular_depth" else "multiview_alignment"]
                scored = np.full(target.shape, np.nan)
                for i, (p, g) in enumerate(zip(prediction, target)):
                    try:
                        result = metrics.depth_metrics(p, g, mask[i] if mask is not None else None,
                                                       alignment=alignment)
                    except ValueError as exc:
                        errors.append({"record": name, "task": task, "view": i, "error": str(exc)})
                        continue
                    scored[i] = p * result["depth_scale"]
                    add(task, result, i)
                record["depth_scored"] = scored
            elif task == "reconstruction":
                prediction, target = prepare_clouds(record, options)
                reconstruction = metrics.reconstruction_metrics(
                    prediction, target, distance_cutoff=options["distance_cutoff"],
                    accuracy_mask=record.get("accuracy_mask"), completeness_mask=record.get("completeness_mask"))
                if "model_registration_residual_m" in record:
                    median, p90 = record["model_registration_residual_m"]
                    reconstruction.update(registration_median_m=median, registration_p90_m=p90)
                add(task, reconstruction)
            elif task == "relative_pose":
                rotation, translation = metrics.relative_pose_errors(
                    record["poses_pred"], record["poses_gt"], record.get("pose_pairs"),
                    sign_invariant=options["translation_sign_invariant"])
                add(task, metrics.relative_pose_summary(rotation, translation, maa=options["maa"]))
                record["relative_rotation_deg"] = rotation
                record["relative_translation_deg"] = translation
                distributions[task] = (rotation, translation)
            elif task == "localization":
                translation, rotation = metrics.absolute_pose_errors(record["poses_pred"], record["poses_gt"])
                add(task, metrics.localization_summary(translation, rotation))
                record["localization_translation_cm"] = translation
                record["localization_rotation_deg"] = rotation
                distributions[task] = (translation, rotation)
            elif task == "runtime":
                seconds = np.atleast_1d(np.asarray(record["runtime_seconds"], dtype=float))
                if seconds.ndim != 1 or not len(seconds) or not (np.isfinite(seconds) & (seconds >= 0)).all():
                    raise ValueError("runtime_seconds must be nonempty finite nonnegative durations")
                add(task, {"runtime_seconds": float(seconds.mean()), "repetitions": len(seconds)})
                distributions[task] = (seconds,)
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            errors.append({"record": name, "task": task, "error": str(exc)})
    return rows, errors, distributions


def aggregate(rows, distributions, config):
    result = []
    for task in config["tasks"]:
        values = [row for row in rows if row["task"] == task]
        summary = {"task": task, "records": len({row["record"] for row in values})}
        if not values:
            summary["status"] = "unavailable"
        elif task.endswith("_depth"):
            keys = ("abs_rel_pct", "delta_1_25_pct" if task == "monocular_depth" else "inlier_1_03_pct")
            summary.update({key: float(np.mean([row[key] for row in values])) for key in keys})
            summary["views"] = len(values)
        elif task == "reconstruction":
            summary.update({key: float(np.mean([row[key] for row in values]))
                            for key in ("accuracy", "completeness", "overall")})
            summary["unit"] = config["metrics"]["cloud_unit"]
        else:
            arrays = [np.concatenate(parts) for parts in zip(*distributions[task])]
            if task == "relative_pose":
                summary.update(metrics.relative_pose_summary(*arrays, maa=config["metrics"]["maa"]))
            elif task == "localization":
                summary.update(metrics.localization_summary(*arrays))
            else:
                summary.update(runtime_seconds=float(arrays[0].mean()), repetitions=len(arrays[0]))
        result.append(summary)
    return result


def evaluate(config, *, validate_only=False, resume=False):
    live = config["model"]["type"] != "precomputed"
    tasks = config["tasks"]
    minimum = 1 if "monocular_depth" in tasks else 2
    directory = Path(config["output_dir"])
    metadata = {"platform": platform.platform(), "processor": platform.processor(), "device": config["device"],
                "protocol": "generic metrics; not official benchmark reproduction",
                "runtime_scope": "prediction + alignment/refinement/PnP if enabled; excludes load and exports"
                if live else "externally supplied"}
    run_warnings, errors, rows = [], [], []
    distributions = defaultdict(list)

    def warning(message):
        run_warnings.append(message)
        LOGGER.warning(message)

    if resume and validate_only:
        raise ValueError("cannot resume a validation-only run")
    previous_run = False
    if not validate_only:
        directory.mkdir(parents=True, exist_ok=True)
        config_file = directory / "config.resolved.json"
        if config_file.exists():
            if not resume:
                raise ValueError(f"output_dir already contains an evaluation: {directory}; use --continue "
                                 "or choose a new output_dir")
            saved = json.loads(config_file.read_text(encoding="utf-8"))
            # Worker count only changes prefetching, not the evaluated records.
            def comparable(settings):
                return {**settings, "dataset": {key: value for key, value in settings["dataset"].items()
                                                if key != "workers"},
                        "exports": {key: value for key, value in settings["exports"].items()
                                    if key != "compress_arrays"},
                        "inference": {"amp": False, "cache_encoder": False, **settings["inference"]}}
            if comparable(saved) != comparable(config):
                raise ValueError("cannot continue: the resolved config differs from the existing run")
            previous_run = True
            if (directory / "summary.json").is_file():
                metadata.update(json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                                .get("metadata", {}))
        else:
            write_json(config_file, config)

    if config["model"]["allow_gt_pose"]:
        warning("Ground-truth pose conditioning was enabled: do not compare this as uncalibrated DUSt3R.")
    if "reconstruction" in tasks:
        warning("Reconstruction uses generic NN metrics; official DTU sampling/observation rules are not automatic.")
    for scene in config["dataset"].get("exclude_scenes", []):
        warning(f"Scene excluded by dataset.exclude_scenes: {scene}")
    for pair in config["dataset"].get("cloud_pairs", []):
        if pair["prediction"] == pair["ground_truth"]:
            warning("Prediction and ground truth are the same cloud file; scores are only a self-check.")
    if config["metrics"]["cloud_alignment"] == "fixed_cameras":
        warning("Reconstruction fixes GT cameras in the optimizer after network inference.")

    backend = model = refiner = None
    seen = reused = inferred = 0
    def skip_completed(name):
        return previous_run and (directory / name / "evaluation.completed.json").is_file()

    progress = tqdm(records(config["dataset"], minimum, skip_input=skip_completed),
                    desc="Validating" if validate_only else "Evaluating",
                    unit="record", dynamic_ncols=True)
    progress.set_postfix_str("loading input")
    for name, record in progress:
        seen += 1
        progress.set_postfix_str(f"checking {name}")
        try:
            record_dir = directory / name
            checkpoint = record_dir / "evaluation.completed.json"
            if previous_run and checkpoint.is_file():
                progress.set_postfix_str(f"reusing record {seen}")
                completed = json.loads(checkpoint.read_text(encoding="utf-8"))
                rows.extend(completed["rows"])
                run_warnings.extend(completed["warnings"])
                metadata.update(completed["metadata"])
                for task, values in completed["samples"].items():
                    distributions[task].append(tuple(np.array([np.inf if item is None else item for item in sample])
                                                     for sample in values))
                reused += 1
                continue
            if isinstance(record, Exception):
                raise record
            check_record(record, config)
            if "model_registration_residual_m" in record:
                median, p90 = record["model_registration_residual_m"]
                warning(f"{name}: asset placement estimated from GT depth by rigid ICP "
                        f"(median {median:.4g} m, p90 {p90:.4g} m); not a known simulator pose")
            if validate_only:
                LOGGER.info("%s: required fields available", name)
                continue
            reused_arrays = False
            if previous_run and (record_dir / "data.npz").is_file():
                try:
                    with np.load(record_dir / "data.npz", allow_pickle=False) as archive:
                        cached = dict(archive)
                    if "frame_ids" in record and not np.array_equal(record["frame_ids"], cached.get("frame_ids")):
                        raise ValueError("saved frame selection differs")
                    cached_rows, cached_failures, cached_samples = score_record(name, cached, config)
                    if not cached_failures and {row["task"] for row in cached_rows} == set(tasks):
                        progress.set_postfix_str(f"recovering saved predictions ({seen})")
                        record = cached
                        reused_arrays = True
                        reused += 1
                except (OSError, ValueError, EOFError, BadZipFile, zlib.error) as exc:
                    LOGGER.warning("%s: cannot read saved arrays; rerunning: %s", name, exc)
            if live and not reused_arrays:
                if backend is None:
                    progress.set_postfix_str("loading model")
                    import cv2
                    from . import inference as backend
                    torch = backend.torch
                    device = torch.device(config["device"])
                    if device.type == "cuda" and not torch.cuda.is_available():
                        raise ValueError("CUDA unavailable; set device to cpu or install CUDA-enabled PyTorch")
                    if device.type == "mps" and not torch.backends.mps.is_available():
                        raise ValueError("MPS unavailable; set device to cpu")
                    torch.manual_seed(config["dataset"]["seed"])
                    cv2.setRNGSeed(config["dataset"]["seed"] % (2 ** 31))
                    model = backend.load_model(config["model"], device)
                    if "refinement" in config["model"]:
                        refiner = backend.load_refiner(config["model"]["refinement"], device)
                    metadata.update(torch=str(torch.__version__),
                                    precision="CUDA AMP" if config["inference"].get("amp") else "float32",
                                    evaluated_model=type(model).__name__, encoding=model.pos_embed)
                    if device.type == "cuda":
                        metadata["accelerator"] = torch.cuda.get_device_name(device)
                if model is None:
                    raise ValueError("model initialization failed; check the first error in the report")
                views = backend.model_views(record, model, allow_gt_pose=config["model"]["allow_gt_pose"])
                settings = config["inference"]
                metadata.setdefault("resolutions_wh", [])
                resolution = list(record["rgb"].shape[1:3][::-1])
                if resolution not in metadata["resolutions_wh"]:
                    metadata["resolutions_wh"].append(resolution)

                def predict():
                    if "monocular_depth" in tasks:
                        return backend.predict_depth(model, views, device, settings["batch_size"],
                                                     use_amp=settings.get("amp", False))
                    if "localization" in tasks:
                        return backend.localize(model, views, record, device, settings, config["dataset"]["seed"])
                    fixed = None
                    if config["metrics"]["cloud_alignment"] == "fixed_cameras":
                        fixed = record["intrinsics_gt"], record["poses_gt"]
                    return backend.predict_scene(
                        model, views, device, settings, refiner, fixed_cameras=fixed,
                        fuse_only=set(tasks) <= {"multiview_depth", "runtime"},
                    )

                def sync():
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elif device.type == "mps":
                        torch.mps.synchronize()

                progress.set_postfix_str(f"{device} inference; reused={reused}, inferred={inferred}")
                if "runtime" in tasks:
                    for _ in range(settings["warmup"]):
                        predict()
                    durations = []
                    for _ in range(settings["repeats"]):
                        sync()
                        start = time.perf_counter()
                        prediction = predict()
                        sync()
                        durations.append(time.perf_counter() - start)
                    record["runtime_seconds"] = np.asarray(durations)
                else:
                    prediction = predict()
                if "localization" in tasks:
                    record["reference_poses_gt"] = record["poses_gt"][1:]
                record.update(prediction)
                inferred += 1

            progress.set_postfix_str(f"scoring record {seen}")
            scored, failures, samples = ((cached_rows, cached_failures, cached_samples) if reused_arrays
                                        else score_record(name, record, config))
            warning_start = len(run_warnings)
            rows.extend(scored)
            errors.extend(failures)
            for failure in failures:
                LOGGER.error("%s [%s]: %s", name, failure["task"], failure["error"])
            for row in scored:
                if row.get("degenerate_pairs"):
                    warning(f"{name}: {row['degenerate_pairs']} zero-baseline pairs counted as translation failures")
                if row.get("failed_queries"):
                    warning(f"{name}: {row['failed_queries']} localization query failures retained in the median")
            for task, values in samples.items():
                distributions[task].append(values)
            progress.set_postfix_str(f"exporting record {seen}")
            for issue in export_record(record_dir, record, config["exports"]):
                warning(f"{name}: {issue}")
            if not failures:
                temporary = checkpoint.with_suffix(".tmp")
                write_json(temporary, {"rows": scored, "warnings": run_warnings[warning_start:],
                                       "samples": {task: [sample.tolist() for sample in values]
                                                   for task, values in samples.items()},
                                       "metadata": metadata})
                temporary.replace(checkpoint)
        except (ValueError, OSError, RuntimeError, KeyError, ImportError, IndexError, AssertionError) as exc:
            description = f"{type(exc).__name__}: {exc}"
            LOGGER.error("%s: %s", name, description)
            errors.append({"record": name, "error": description})
        finally:
            progress.set_postfix_str(f"reused={reused}, inferred={inferred}, errors={len(errors)}", refresh=False)

    if not seen:
        raise ValueError("no evaluation records found")
    if validate_only:
        LOGGER.info("Validated %d records; %d errors", seen, len(errors))
        return not errors
    summaries = aggregate(rows, distributions, config)
    LOGGER.info("Reused %d records; ran inference for %d records", reused, inferred)
    summary_path = directory / "summary.json"
    write_json(summary_path, {"metadata": metadata, "records": seen, "metrics": summaries,
                              "warnings": run_warnings, "errors": errors})
    write_table(directory / "summary.csv", summaries)
    write_table(directory / "per_record.csv", rows)
    lines = ["# Evaluation results", "", "| Task | Metric | Value |", "|---|---|---:|"]
    for summary in summaries:
        for key, value in summary.items():
            if key == "task":
                continue
            display = f"{value:.6g}" if isinstance(value, float) and np.isfinite(value) else value
            lines.append(f"| {summary['task']} | {key} | {display} |")
    lines.extend(["", f"{seen} records · {len(run_warnings)} warnings · {len(errors)} errors",
                  "", "See summary.json for protocol, warnings, and errors."])
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("Report: %s", summary_path)
    return not errors
