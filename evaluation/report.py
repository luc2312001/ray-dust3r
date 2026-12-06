"""Portable numeric, table, image and geometry exports."""
import csv
import json
import math
from pathlib import Path

import numpy as np


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, data):
    path.write_text(json.dumps(clean_json(data), allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_table(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_ply(path, points, colors=None):
    points = np.asarray(points)
    if points.shape[-1:] != (3,):
        raise ValueError(f"{path.name}: expected XYZ coordinates")
    points = points.reshape(-1, 3)
    valid = np.isfinite(points).all(axis=1)
    if colors is not None:
        colors = np.asarray(colors).reshape(-1, 3)[valid]
    points = points[valid]
    dtype = [(axis, "<f4") for axis in "xyz"]
    if colors is not None:
        dtype += [(name, "u1") for name in ("red", "green", "blue")]
    vertices = np.empty(len(points), dtype=dtype)
    for axis, values in zip("xyz", points.T):
        vertices[axis] = values
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header.extend(f"property float {axis}" for axis in "xyz")
    if colors is not None:
        for name, values in zip(("red", "green", "blue"), colors.T):
            vertices[name] = values
            header.append(f"property uchar {name}")
    with path.open("wb") as stream:
        stream.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        vertices.tofile(stream)


def save_picture(path, record, max_views):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panels = [(name, record[key]) for name, key in (
        ("RGB", "rgb"), ("GT depth", "depth_gt"), ("Prediction (scored scale)", "depth_scored"),
    ) if key in record]
    if not panels:
        if not any(key in record for key in ("poses_gt", "poses_pred", "points_gt", "points_pred")):
            return False
        figure = Figure(figsize=(6, 5), constrained_layout=True)
        FigureCanvasAgg(figure)
        ax = figure.add_subplot(projection="3d")
        for key in ("poses_gt", "poses_pred"):
            if key in record:
                centers = np.asarray(record[key]).reshape(-1, 4, 4)[:, :3, 3]
                ax.plot(*centers.T, marker="o", label=key)
        for key in ("points_gt", "points_pred_scored" if "points_pred_scored" in record else "points_pred"):
            if key in record:
                cloud = np.asarray(record[key]).reshape(-1, 3)
                ax.scatter(*cloud[::max(1, len(cloud) // 10000)].T, s=1, alpha=0.5, label=key)
        ax.set(xlabel="X", ylabel="Y", zlabel="Z", title="Geometry and camera centers")
        ax.legend()
        figure.savefig(path, dpi=130)
        return True

    panels = [(name, a[None] if name != "RGB" and a.ndim == 2 else a) for name, a in panels]
    views = min(max_views, min(len(a) for _, a in panels))
    figure = Figure(figsize=(3 * len(panels), 2.7 * views), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(views, len(panels), squeeze=False)
    for index in range(views):
        gt = next((a[index] for name, a in panels if name == "GT depth"), None)
        selected = gt[np.isfinite(gt) & (gt > 0)] if gt is not None else np.array([])
        limits = {"vmin": 0, "vmax": np.percentile(selected, 98)} if len(selected) else {}
        for ax, (name, array) in zip(axes[index], panels):
            image = array[index]
            if name == "RGB":
                ax.imshow(image)
            else:
                ax.imshow(np.ma.masked_where(~np.isfinite(image) | (image <= 0), image),
                          cmap="viridis", **limits)
            ax.set_title(f"{name} · view {index}")
            ax.axis("off")
    figure.savefig(path, dpi=130)
    return True


def export_record(directory, record, config):
    directory.mkdir(parents=True, exist_ok=True)
    skipped = []
    if config["arrays"]:
        temporary = directory / "data.tmp.npz"
        save_arrays = np.savez_compressed if config.get("compress_arrays", True) else np.savez
        save_arrays(temporary, **record)
        temporary.replace(directory / "data.npz")
    if config["geometry"]:
        written = False
        for filename, keys in (
            ("prediction", ("points_pred_scored", "points_pred", "pointmaps_pred")),
            ("ground_truth", ("points_gt", "pointmaps_gt")),
        ):
            key = next((key for key in keys if key in record), None)
            if key is None:
                continue
            xyz = record[key]
            rgb = record.get("rgb")
            colors = rgb if rgb is not None and rgb.shape == xyz.shape and xyz.ndim == 4 else None
            save_ply(directory / f"{filename}.ply", xyz, colors)
            written = True
        if not written:
            skipped.append("geometry export requires pointmaps or XYZ clouds")
    if config["pictures"] and not save_picture(directory / "preview.png", record, config["preview_views"]):
        skipped.append("picture export requires RGB, depth or camera poses")
    return skipped
