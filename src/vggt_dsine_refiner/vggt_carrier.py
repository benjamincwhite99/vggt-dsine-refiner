"""COLMAP-free carrier construction from persisted VGGT depths and cameras."""

from __future__ import annotations

from dataclasses import dataclass
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .mesh_io import TriangleMesh
from .persisted_vggt import PersistedVggtRun


@dataclass(frozen=True)
class CarrierResult:
    raw_mesh: TriangleMesh
    printable_mesh: TriangleMesh
    report: dict[str, object]


def warp_mask_to_model_grid(
    mask: np.ndarray,
    square_pad_coords: np.ndarray,
    model_height: int,
    model_width: int,
    target_size: int = 1024,
) -> np.ndarray:
    """Reproduce VGGT's scale-to-fit, square-pad, then model-resize transform."""

    source = np.asarray(mask, dtype=bool)
    if source.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    x1, y1, x2, y2, width, height = np.asarray(square_pad_coords, dtype=float)
    if (int(width), int(height)) != (source.shape[1], source.shape[0]):
        raise ValueError("mask dimensions do not match VGGT square-pad metadata")
    new_width = max(int(round(x2 - x1)), 1)
    new_height = max(int(round(y2 - y1)), 1)
    resized = Image.fromarray(source.astype(np.uint8) * 255).resize(
        (new_width, new_height), Image.Resampling.NEAREST
    )
    canvas = Image.new("L", (target_size, target_size), 0)
    canvas.paste(resized, (int(round(x1)), int(round(y1))))
    final = canvas.resize((model_width, model_height), Image.Resampling.NEAREST)
    return np.asarray(final) > 0


def warp_image_to_model_grid(
    image: Image.Image,
    square_pad_coords: np.ndarray,
    model_height: int,
    model_width: int,
    target_size: int = 1024,
) -> Image.Image:
    """Reproduce VGGT's image transform without stretching object geometry."""

    source = image.convert("RGB")
    x1, y1, x2, y2, width, height = np.asarray(square_pad_coords, dtype=float)
    if (int(width), int(height)) != source.size:
        raise ValueError("image dimensions do not match VGGT square-pad metadata")
    resized = source.resize(
        (max(int(round(x2 - x1)), 1), max(int(round(y2 - y1)), 1)),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    canvas.paste(resized, (int(round(x1)), int(round(y1))))
    return canvas.resize((model_width, model_height), Image.Resampling.LANCZOS)


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.asarray(mask, dtype=bool)
    try:
        from scipy.ndimage import binary_erosion

        return binary_erosion(mask, iterations=radius)
    except ImportError:
        result = np.asarray(mask, dtype=bool).copy()
        for _ in range(radius):
            padded = np.pad(result, 1, mode="constant")
            result = np.logical_and.reduce(
                [padded[y : y + result.shape[0], x : x + result.shape[1]]
                 for y in range(3) for x in range(3)]
            )
        return result


def _unproject_sample(
    depth: np.ndarray, valid: np.ndarray, intrinsic: np.ndarray, world_to_camera: np.ndarray,
    stride: int = 3,
) -> np.ndarray:
    y, x = np.indices(depth.shape)
    sampled = valid & (y % stride == 0) & (x % stride == 0)
    z = depth[sampled]
    pixels = np.column_stack((x[sampled], y[sampled], np.ones(len(z))))
    camera_points = (pixels @ np.linalg.inv(intrinsic).T) * z[:, None]
    rotation = world_to_camera[:3, :3]
    translation = world_to_camera[:3, 3]
    return (camera_points - translation) @ rotation


def _unproject_valid(
    depth: np.ndarray, valid: np.ndarray, intrinsic: np.ndarray, world_to_camera: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.nonzero(valid)
    z = depth[y, x]
    pixels = np.column_stack((x, y, np.ones(len(z))))
    camera_points = (pixels @ np.linalg.inv(intrinsic).T) * z[:, None]
    rotation = world_to_camera[:3, :3]
    translation = world_to_camera[:3, 3]
    world = (camera_points - translation) @ rotation
    return world, np.column_stack((y, x))


def cross_view_consistency_masks(
    prepared: list[tuple[object, np.ndarray, np.ndarray]],
    tolerance: float,
    min_support_views: int,
) -> tuple[list[np.ndarray], list[dict[str, object]]]:
    """Keep pixels whose 3D point agrees with independent VGGT depth views."""

    if tolerance <= 0 or min_support_views < 1:
        raise ValueError("invalid cross-view consistency settings")
    results = []
    reports = []
    for source_index, (source_frame, source_depth, source_valid) in enumerate(prepared):
        points, coordinates = _unproject_valid(
            source_depth,
            source_valid,
            source_frame.camera.intrinsic,
            source_frame.camera.world_to_camera,
        )
        support = np.zeros(len(points), dtype=np.int16)
        for target_index, (target_frame, target_depth, target_valid) in enumerate(prepared):
            if target_index == source_index:
                continue
            uv, projected_depth, in_front = target_frame.camera.project(points)
            x = np.rint(uv[:, 0]).astype(np.int64)
            y = np.rint(uv[:, 1]).astype(np.int64)
            inside = (
                in_front
                & (x >= 0)
                & (x < target_frame.camera.width)
                & (y >= 0)
                & (y < target_frame.camera.height)
            )
            indices = np.nonzero(inside)[0]
            if not len(indices):
                continue
            target_supported = target_valid[y[indices], x[indices]]
            indices = indices[target_supported]
            if not len(indices):
                continue
            residual = np.abs(target_depth[y[indices], x[indices]] - projected_depth[indices])
            support[indices[residual <= tolerance]] += 1
        consistent = np.zeros_like(source_valid)
        keep = support >= min_support_views
        consistent[coordinates[keep, 0], coordinates[keep, 1]] = True
        results.append(consistent)
        reports.append(
            {
                "frame_name": source_frame.frame_name,
                "pre_consistency_fraction": float(source_valid.mean()),
                "post_consistency_fraction": float(consistent.mean()),
                "support_p50": float(np.median(support)) if len(support) else 0.0,
                "support_p95": float(np.quantile(support, 0.95)) if len(support) else 0.0,
            }
        )
    return results, reports


def _mesh_metrics(mesh) -> dict[str, object]:
    import trimesh

    value = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    return {
        "vertices": int(len(value.vertices)),
        "triangles": int(len(value.faces)),
        "components": int(value.body_count),
        "watertight": bool(value.is_watertight),
        "winding_consistent": bool(value.is_winding_consistent),
        "area": float(value.area),
        "volume": float(value.volume),
        "extents": [float(item) for item in value.extents],
    }


def build_vggt_carrier(
    run: PersistedVggtRun,
    masks_dir: str | Path,
    *,
    confidence_threshold: float = 1.0,
    voxels_across_diagonal: int = 768,
    sdf_trunc_multiplier: float = 4.0,
    mask_erode_px: int = 1,
    min_component_area_fraction: float = 0.002,
    consistency_min_views: int = 0,
    consistency_tolerance_fraction: float = 0.02,
) -> CarrierResult:
    """Fuse dense, foreground-bounded VGGT depth into a repaired float-TSDF carrier."""

    import open3d as o3d
    import pymeshfix
    import trimesh

    if confidence_threshold < 1 or voxels_across_diagonal < 128:
        raise ValueError("invalid dense VGGT fusion settings")
    started = time.monotonic()
    masks_root = Path(masks_dir).resolve()
    prepared = []
    bounds_points = []
    pooled_depth = []
    per_frame = []
    for frame in run.frames:
        mask_path = masks_root / frame.frame_name
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        with Image.open(mask_path) as image:
            original_mask = np.asarray(image.convert("L")) > 127
        mask = warp_mask_to_model_grid(
            original_mask,
            frame.square_pad_coords,
            run.model_height,
            run.model_width,
        )
        mask = _erode(mask, mask_erode_px)
        depth = np.asarray(np.load(frame.depth_path), dtype=np.float32)
        confidence = np.asarray(np.load(frame.confidence_path), dtype=np.float32)
        valid = (
            mask
            & np.isfinite(depth)
            & (depth > 0)
            & np.isfinite(confidence)
            & (confidence >= confidence_threshold)
        )
        if valid.mean() < 0.005:
            raise RuntimeError(f"too little dense VGGT support for {frame.frame_name}")
        filtered = np.where(valid, depth, 0).astype(np.float32)
        prepared.append((frame, filtered, valid))
        bounds_points.append(
            _unproject_sample(
                depth, valid, frame.camera.intrinsic, frame.camera.world_to_camera
            )
        )
        pooled_depth.append(depth[valid])
        per_frame.append(
            {
                "frame_name": frame.frame_name,
                "mask_fraction": float(mask.mean()),
                "valid_fraction": float(valid.mean()),
                "confidence_inside_mask_p50": float(np.median(confidence[mask])),
            }
        )
    initial_points = np.concatenate(bounds_points)
    initial_low, initial_high = np.quantile(initial_points, (0.01, 0.99), axis=0)
    initial_diagonal = float(np.linalg.norm(initial_high - initial_low))
    consistency_reports: list[dict[str, object]] = []
    consistency_tolerance = initial_diagonal * consistency_tolerance_fraction
    if consistency_min_views > 0:
        consistent_masks, consistency_reports = cross_view_consistency_masks(
            prepared, consistency_tolerance, consistency_min_views
        )
        updated = []
        bounds_points = []
        pooled_depth = []
        for (frame, depth, _), consistent in zip(prepared, consistent_masks):
            if consistent.mean() < 0.003:
                raise RuntimeError(
                    f"cross-view consistency rejected too much of {frame.frame_name}"
                )
            filtered = np.where(consistent, depth, 0).astype(np.float32)
            updated.append((frame, filtered, consistent))
            bounds_points.append(
                _unproject_sample(
                    depth,
                    consistent,
                    frame.camera.intrinsic,
                    frame.camera.world_to_camera,
                )
            )
            pooled_depth.append(depth[consistent])
        prepared = updated
    points = np.concatenate(bounds_points)
    low, high = np.quantile(points, (0.01, 0.99), axis=0)
    diagonal = float(np.linalg.norm(high - low))
    voxel_length = diagonal / voxels_across_diagonal
    sdf_trunc = voxel_length * sdf_trunc_multiplier
    depth_trunc = float(np.quantile(np.concatenate(pooled_depth), 0.995))
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )
    dummy = o3d.geometry.Image(
        np.zeros((run.model_height, run.model_width, 3), dtype=np.uint8)
    )
    for frame, filtered, _ in prepared:
        depth_image = o3d.geometry.Image(np.ascontiguousarray(filtered))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            dummy,
            depth_image,
            depth_scale=1.0,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False,
        )
        intrinsic = o3d.camera.PinholeCameraIntrinsic()
        k = frame.camera.intrinsic
        intrinsic.set_intrinsics(
            run.model_width,
            run.model_height,
            float(k[0, 0]),
            float(k[1, 1]),
            float(k[0, 2]),
            float(k[1, 2]),
        )
        volume.integrate(rgbd, intrinsic, frame.camera.world_to_camera)
    extracted = volume.extract_triangle_mesh()
    vertices = np.asarray(extracted.vertices)
    faces = np.asarray(extracted.triangles)
    if len(faces) == 0:
        raise RuntimeError("dense VGGT TSDF extraction produced an empty mesh")
    raw = TriangleMesh(vertices.copy(), faces.copy()).validated()
    raw_metrics = _mesh_metrics(raw)

    merged = trimesh.Trimesh(vertices, faces, process=True)
    pieces = list(merged.split(only_watertight=False))
    if pieces:
        largest_area = max(piece.area for piece in pieces)
        kept = [piece for piece in pieces if piece.area >= largest_area * min_component_area_fraction]
        merged = trimesh.util.concatenate(kept)
    trimesh.repair.fill_holes(merged)
    meshfix_used = False
    if not merged.is_watertight or merged.body_count != 1:
        fixer = pymeshfix.MeshFix(merged.vertices.copy(), merged.faces.copy())
        fixer.repair(joincomp=True, remove_smallest_components=False)
        repaired = trimesh.Trimesh(fixer.points, fixer.faces, process=True)
        if repaired.area < 0.65 * merged.area:
            raise RuntimeError("VGGT carrier repair removed too much measured surface")
        merged = repaired
        meshfix_used = True
    trimesh.repair.fix_normals(merged)
    if not merged.is_watertight or not merged.is_winding_consistent:
        raise RuntimeError("VGGT-only printable carrier failed topology gate")
    scale = 1.0 / float(max(merged.extents))
    merged.apply_scale(scale)
    bounds = merged.bounds
    merged.apply_translation(
        (-(bounds[0, 0] + bounds[1, 0]) / 2,
         -(bounds[0, 1] + bounds[1, 1]) / 2,
         -bounds[0, 2])
    )
    printable = TriangleMesh(merged.vertices.copy(), merged.faces.copy()).validated()
    report = {
        "schema_version": 1,
        "stage": "build_vggt_only_carrier",
        "status": "succeeded",
        "colmap_used": False,
        "settings": {
            "confidence_threshold": confidence_threshold,
            "voxels_across_diagonal": voxels_across_diagonal,
            "sdf_trunc_multiplier": sdf_trunc_multiplier,
            "mask_erode_px": mask_erode_px,
            "min_component_area_fraction": min_component_area_fraction,
            "consistency_min_views": consistency_min_views,
            "consistency_tolerance_fraction": consistency_tolerance_fraction,
        },
        "fusion": {
            "masked_scene_diagonal": diagonal,
            "voxel_length": voxel_length,
            "sdf_trunc": sdf_trunc,
            "depth_trunc": depth_trunc,
            "per_frame": per_frame,
            "consistency_tolerance": consistency_tolerance,
            "consistency": consistency_reports,
        },
        "raw": raw_metrics,
        "repair": {
            "meshfix_used": meshfix_used,
            "smoothing_applied": False,
        },
        "printable": _mesh_metrics(printable),
        "elapsed_seconds": time.monotonic() - started,
    }
    return CarrierResult(raw, printable, report)
