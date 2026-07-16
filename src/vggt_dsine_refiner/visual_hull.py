"""Multi-view visual-hull carrier using VGGT cameras and foreground masks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .mesh_io import TriangleMesh
from .persisted_vggt import PersistedVggtRun
from .vggt_carrier import _mesh_metrics, _unproject_sample, warp_mask_to_model_grid


@dataclass(frozen=True)
class VisualHullResult:
    raw_mesh: TriangleMesh
    printable_mesh: TriangleMesh
    report: dict[str, object]


def _grid_dimensions(low: np.ndarray, high: np.ndarray, voxels_longest: int) -> tuple[np.ndarray, float]:
    extents = np.asarray(high, dtype=np.float64) - np.asarray(low, dtype=np.float64)
    voxel_size = float(max(extents) / max(voxels_longest - 1, 1))
    dimensions = np.ceil(extents / voxel_size).astype(np.int64) + 1
    return dimensions, voxel_size


def carve_visual_hull(
    low: np.ndarray,
    high: np.ndarray,
    cameras: list[object],
    masks: list[np.ndarray],
    *,
    voxels_longest: int,
    allowed_contradictions: int,
    batch_size: int = 750_000,
) -> tuple[np.ndarray, float]:
    """Return a boolean occupancy grid constrained by every silhouette."""

    if len(cameras) != len(masks) or not cameras:
        raise ValueError("camera and silhouette lists must align")
    if not 0 <= allowed_contradictions < len(cameras):
        raise ValueError("allowed contradictions must be smaller than the view count")
    dimensions, voxel_size = _grid_dimensions(low, high, voxels_longest)
    total = int(np.prod(dimensions))
    occupancy = np.zeros(total, dtype=bool)
    required = len(cameras) - allowed_contradictions
    ny, nz = int(dimensions[1]), int(dimensions[2])
    yz = ny * nz
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        linear = np.arange(start, stop, dtype=np.int64)
        ix = linear // yz
        remainder = linear - ix * yz
        iy = remainder // nz
        iz = remainder - iy * nz
        points = np.column_stack((ix, iy, iz)) * voxel_size + low
        support = np.zeros(len(points), dtype=np.uint8)
        possible = np.full(len(points), len(cameras), dtype=np.uint8)
        for camera, mask in zip(cameras, masks):
            active = support + possible >= required
            if not active.any():
                break
            indices = np.flatnonzero(active)
            uv, _, in_front = camera.project(points[indices])
            x = np.rint(uv[:, 0]).astype(np.int64)
            y = np.rint(uv[:, 1]).astype(np.int64)
            inside = (
                in_front
                & (x >= 0)
                & (x < camera.width)
                & (y >= 0)
                & (y < camera.height)
            )
            accepted = np.zeros(len(indices), dtype=bool)
            visible_indices = np.flatnonzero(inside)
            accepted[visible_indices] = mask[y[visible_indices], x[visible_indices]]
            support[indices[accepted]] += 1
            possible[indices] -= 1
        occupancy[start:stop] = support >= required
    return occupancy.reshape(tuple(int(item) for item in dimensions)), voxel_size


def build_visual_hull(
    run: PersistedVggtRun,
    masks_dir: str | Path,
    *,
    voxels_longest: int = 384,
    mask_dilate_px: int = 2,
    allowed_contradictions: int = 1,
    bounds_padding_fraction: float = 0.05,
    smoothing_iterations: int = 5,
) -> VisualHullResult:
    """Carve and extract one watertight COLMAP-free silhouette carrier."""

    import pymeshfix
    from scipy.ndimage import binary_dilation
    from skimage.measure import marching_cubes
    import trimesh

    if voxels_longest < 128 or mask_dilate_px < 0:
        raise ValueError("invalid visual-hull resolution or mask dilation")
    started = time.monotonic()
    masks_root = Path(masks_dir).resolve()
    masks = []
    bounds_points = []
    frame_reports = []
    for frame in run.frames:
        mask_path = masks_root / frame.frame_name
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        with Image.open(mask_path) as image:
            source_mask = np.asarray(image.convert("L")) > 127
        mask = warp_mask_to_model_grid(
            source_mask,
            frame.square_pad_coords,
            run.model_height,
            run.model_width,
        )
        if mask_dilate_px:
            mask = binary_dilation(mask, iterations=mask_dilate_px)
        depth = np.asarray(np.load(frame.depth_path), dtype=np.float32)
        confidence = np.asarray(np.load(frame.confidence_path), dtype=np.float32)
        valid = mask & np.isfinite(depth) & (depth > 0) & np.isfinite(confidence) & (confidence >= 1)
        bounds_points.append(
            _unproject_sample(
                depth,
                valid,
                frame.camera.intrinsic,
                frame.camera.world_to_camera,
                stride=4,
            )
        )
        masks.append(mask)
        frame_reports.append(
            {
                "frame_name": frame.frame_name,
                "silhouette_fraction": float(mask.mean()),
            }
        )
    points = np.concatenate(bounds_points)
    low, high = np.quantile(points, (0.002, 0.998), axis=0)
    diagonal = float(np.linalg.norm(high - low))
    padding = diagonal * bounds_padding_fraction
    low = low - padding
    high = high + padding
    occupancy, voxel_size = carve_visual_hull(
        low,
        high,
        [frame.camera for frame in run.frames],
        masks,
        voxels_longest=voxels_longest,
        allowed_contradictions=allowed_contradictions,
    )
    if not occupancy.any():
        raise RuntimeError("visual-hull carving produced no occupied voxels")
    touches_boundary = bool(
        occupancy[0].any()
        or occupancy[-1].any()
        or occupancy[:, 0].any()
        or occupancy[:, -1].any()
        or occupancy[:, :, 0].any()
        or occupancy[:, :, -1].any()
    )
    if touches_boundary:
        raise RuntimeError("visual hull touches its metric bounds; increase bounds padding")
    vertices, faces, _, _ = marching_cubes(
        occupancy.astype(np.uint8),
        level=0.5,
        spacing=(voxel_size, voxel_size, voxel_size),
        allow_degenerate=False,
    )
    vertices += low
    raw = TriangleMesh(vertices.copy(), faces.astype(np.int64)).validated()
    raw_metrics = _mesh_metrics(raw)
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    pieces = list(mesh.split(only_watertight=False))
    if pieces:
        mesh = max(pieces, key=lambda item: item.area)
    if smoothing_iterations:
        trimesh.smoothing.filter_taubin(
            mesh,
            lamb=0.35,
            nu=0.36,
            iterations=smoothing_iterations,
        )
    meshfix_used = False
    if not mesh.is_watertight or mesh.body_count != 1:
        fixer = pymeshfix.MeshFix(mesh.vertices.copy(), mesh.faces.copy())
        fixer.repair(joincomp=True, remove_smallest_components=False)
        mesh = trimesh.Trimesh(fixer.points, fixer.faces, process=True)
        meshfix_used = True
    trimesh.repair.fix_normals(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError("visual-hull carrier failed topology gate")
    mesh.apply_scale(1.0 / float(max(mesh.extents)))
    bounds = mesh.bounds
    mesh.apply_translation(
        (
            -(bounds[0, 0] + bounds[1, 0]) / 2,
            -(bounds[0, 1] + bounds[1, 1]) / 2,
            -bounds[0, 2],
        )
    )
    printable = TriangleMesh(mesh.vertices.copy(), mesh.faces.copy()).validated()
    dimensions = list(occupancy.shape)
    report = {
        "schema_version": 1,
        "stage": "build_vggt_visual_hull",
        "status": "succeeded",
        "colmap_used": False,
        "settings": {
            "voxels_longest": voxels_longest,
            "mask_dilate_px": mask_dilate_px,
            "allowed_contradictions": allowed_contradictions,
            "bounds_padding_fraction": bounds_padding_fraction,
            "smoothing_iterations": smoothing_iterations,
        },
        "carving": {
            "grid_dimensions": dimensions,
            "grid_voxels": int(occupancy.size),
            "occupied_voxels": int(occupancy.sum()),
            "occupied_fraction": float(occupancy.mean()),
            "voxel_size": voxel_size,
            "bounds_low": low.tolist(),
            "bounds_high": high.tolist(),
            "frames": frame_reports,
        },
        "raw": raw_metrics,
        "repair": {
            "meshfix_used": meshfix_used,
            "smoothing_applied": bool(smoothing_iterations),
        },
        "printable": _mesh_metrics(printable),
        "elapsed_seconds": time.monotonic() - started,
    }
    return VisualHullResult(raw, printable, report)
