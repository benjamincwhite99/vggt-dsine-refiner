"""Watertight reconstruction from VGGT points oriented by DSINE normals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .contracts import Camera
from .geometry import camera_normals_to_world, normalize_vectors
from .mesh_io import TriangleMesh
from .persisted_vggt import PersistedVggtRun
from .vggt_carrier import _erode, _mesh_metrics, _unproject_valid, warp_mask_to_model_grid


@dataclass(frozen=True)
class OrientedCarrierResult:
    point_cloud: np.ndarray
    point_normals: np.ndarray
    raw_mesh: TriangleMesh
    repaired_mesh: TriangleMesh
    printable_mesh: TriangleMesh
    report: dict[str, object]


def orient_dsine_normals(
    normals_camera: np.ndarray,
    points_world: np.ndarray,
    camera_center_world: np.ndarray,
    rotation_world_to_camera: np.ndarray,
) -> np.ndarray:
    """Convert DSINE normals to outward world normals using the viewing direction."""

    predicted = normalize_vectors(np.asarray(normals_camera, dtype=np.float64))
    world = camera_normals_to_world(predicted, rotation_world_to_camera)
    toward_camera = camera_center_world[None, :] - np.asarray(points_world, dtype=np.float64)
    toward_camera = normalize_vectors(toward_camera)
    agreement = np.sum(world * toward_camera, axis=-1)
    world[agreement < 0] *= -1
    return normalize_vectors(world)


def _camera_center(world_to_camera: np.ndarray) -> np.ndarray:
    rotation = world_to_camera[:3, :3]
    translation = world_to_camera[:3, 3]
    return -translation @ rotation


def _normalize_print_mesh(mesh):
    scale = 1.0 / float(max(mesh.extents))
    mesh.apply_scale(scale)
    bounds = mesh.bounds
    mesh.apply_translation(
        (
            -(bounds[0, 0] + bounds[1, 0]) / 2,
            -(bounds[0, 1] + bounds[1, 1]) / 2,
            -bounds[0, 2],
        )
    )
    return mesh


def depth_normals_camera(depth: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    """Estimate camera-space normals from the same depth grid used for fusion."""

    depth = np.asarray(depth, dtype=np.float64)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    height, width = depth.shape
    rows, columns = np.indices((height, width), dtype=np.float64)
    points = np.stack(
        (
            (columns - intrinsic[0, 2]) * depth / intrinsic[0, 0],
            (rows - intrinsic[1, 2]) * depth / intrinsic[1, 1],
            depth,
        ),
        axis=-1,
    )
    tangent_v, tangent_u = np.gradient(points, axis=(0, 1))
    return normalize_vectors(np.cross(tangent_v, tangent_u))


def build_oriented_carrier(
    run: PersistedVggtRun,
    masks_dir: str | Path,
    normals_dir: str | Path,
    *,
    depth_observations_dir: str | Path | None = None,
    confidence_threshold: float = 3.0,
    mask_erode_px: int = 2,
    depth_median_size: int = 5,
    point_voxels_across_diagonal: int = 256,
    poisson_depth: int = 10,
    poisson_scale: float = 1.05,
    density_trim_quantile: float = 0.01,
    outlier_std_ratio: float = 3.0,
    normal_source: str = "dsine",
) -> OrientedCarrierResult:
    """Build a COLMAP-free surface from VGGT positions and DSINE orientations."""

    import open3d as o3d
    import pymeshfix
    from scipy.ndimage import median_filter
    import trimesh

    if confidence_threshold < 0:
        raise ValueError("confidence_threshold must be non-negative")
    if mask_erode_px < 0 or depth_median_size < 1 or depth_median_size % 2 == 0:
        raise ValueError("invalid mask erosion or depth median size")
    if point_voxels_across_diagonal < 64 or not 6 <= poisson_depth <= 12:
        raise ValueError("invalid oriented reconstruction resolution")
    if not 0 <= density_trim_quantile < 0.2:
        raise ValueError("density trim quantile must be in [0, 0.2)")
    if normal_source not in {"dsine", "depth"}:
        raise ValueError("normal_source must be 'dsine' or 'depth'")

    started = time.monotonic()
    masks_root = Path(masks_dir).resolve()
    normals_root = Path(normals_dir).resolve()
    observations_root = (
        Path(depth_observations_dir).resolve() if depth_observations_dir is not None else None
    )
    points_per_view = []
    normals_per_view = []
    frame_reports = []
    for frame in run.frames:
        mask_path = masks_root / frame.frame_name
        normal_path = normals_root / f"{Path(frame.frame_name).stem}.npy"
        if not mask_path.is_file() or (normal_source == "dsine" and not normal_path.is_file()):
            raise FileNotFoundError(f"missing mask or DSINE normal map: {mask_path}, {normal_path}")
        with Image.open(mask_path) as image:
            source_mask = np.asarray(image.convert("L")) > 127
        model_mask = warp_mask_to_model_grid(
            source_mask,
            frame.square_pad_coords,
            run.model_height,
            run.model_width,
        )
        predicted = None
        if normal_source == "dsine":
            predicted = np.asarray(np.load(normal_path), dtype=np.float64)
            if predicted.shape != (run.model_height, run.model_width, 3):
                raise ValueError(f"DSINE grid mismatch for {frame.frame_name}: {predicted.shape}")
        if observations_root is None:
            raw_depth = np.asarray(np.load(frame.depth_path), dtype=np.float32)
            confidence = np.asarray(np.load(frame.confidence_path), dtype=np.float32)
            intrinsic = frame.camera.intrinsic
            world_to_camera = frame.camera.world_to_camera
            depth_source = "vggt"
        else:
            observation_path = observations_root / f"{Path(frame.frame_name).stem}.npz"
            if not observation_path.is_file():
                raise FileNotFoundError(observation_path)
            with np.load(observation_path) as observation:
                raw_depth = np.asarray(observation["depth"], dtype=np.float32)
                confidence = np.asarray(observation["confidence"], dtype=np.float32)
                intrinsic = np.asarray(observation["intrinsic"], dtype=np.float64)
                world_to_camera = np.asarray(observation["world_to_camera"], dtype=np.float64)
            depth_source = "da3_vggt_conditioned"
        height, width = raw_depth.shape
        camera = Camera(
            frame.frame_name,
            width,
            height,
            intrinsic,
            world_to_camera,
        ).validated()
        if observations_root is not None:
            model_mask = np.asarray(
                Image.fromarray(source_mask.astype(np.uint8) * 255).resize(
                    (width, height), Image.Resampling.NEAREST
                )
            ) > 0
        elif model_mask.shape != raw_depth.shape:
            model_mask = np.asarray(
                Image.fromarray(model_mask.astype(np.uint8) * 255).resize(
                    (width, height), Image.Resampling.NEAREST
                )
            ) > 0
        if predicted is not None and predicted.shape[:2] != raw_depth.shape:
            from scipy.ndimage import zoom

            predicted = zoom(
                predicted,
                (height / predicted.shape[0], width / predicted.shape[1], 1),
                order=1,
            )
            predicted = normalize_vectors(predicted)
        mask = _erode(model_mask, mask_erode_px)
        depth = median_filter(raw_depth, size=depth_median_size, mode="nearest")
        if predicted is None:
            predicted = depth_normals_camera(depth, camera.intrinsic)
        valid = (
            mask
            & np.isfinite(depth)
            & (depth > 0)
            & np.isfinite(confidence)
            & (confidence >= confidence_threshold)
            & np.isfinite(predicted).all(axis=-1)
            & (np.linalg.norm(predicted, axis=-1) > 1e-6)
        )
        if valid.mean() < 0.005:
            raise RuntimeError(f"too little oriented VGGT support for {frame.frame_name}")
        points, coordinates = _unproject_valid(
            depth,
            valid,
            camera.intrinsic,
            camera.world_to_camera,
        )
        selected_normals = predicted[coordinates[:, 0], coordinates[:, 1]]
        world_normals = orient_dsine_normals(
            selected_normals,
            points,
            _camera_center(camera.world_to_camera),
            camera.rotation_world_to_camera,
        )
        points_per_view.append(points)
        normals_per_view.append(world_normals)
        frame_reports.append(
            {
                "frame_name": frame.frame_name,
                "valid_pixels": int(valid.sum()),
                "valid_fraction": float(valid.mean()),
                "depth_filter": f"median_{depth_median_size}",
                "depth_source": depth_source,
                "normal_source": normal_source,
            }
        )

    points = np.concatenate(points_per_view)
    normals = np.concatenate(normals_per_view)
    low, high = np.quantile(points, (0.01, 0.99), axis=0)
    diagonal = float(np.linalg.norm(high - low))
    voxel_size = diagonal / point_voxels_across_diagonal

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.normals = o3d.utility.Vector3dVector(normals)
    cloud = cloud.voxel_down_sample(voxel_size)
    before_outlier_count = len(cloud.points)
    if outlier_std_ratio > 0 and before_outlier_count >= 32:
        cloud, _ = cloud.remove_statistical_outlier(
            nb_neighbors=20,
            std_ratio=outlier_std_ratio,
        )
    cloud.normalize_normals()
    merged_points = np.asarray(cloud.points).copy()
    merged_normals = np.asarray(cloud.normals).copy()
    if len(merged_points) < 1000:
        raise RuntimeError("oriented point fusion retained too few samples")

    reconstructed, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud,
        depth=poisson_depth,
        scale=poisson_scale,
        linear_fit=False,
        n_threads=-1,
    )
    densities = np.asarray(densities)
    vertices = np.asarray(reconstructed.vertices)
    triangles = np.asarray(reconstructed.triangles)
    raw = TriangleMesh(vertices.copy(), triangles.copy()).validated()
    raw_metrics = _mesh_metrics(raw)

    if density_trim_quantile > 0:
        cutoff = float(np.quantile(densities, density_trim_quantile))
        reconstructed.remove_vertices_by_mask(densities < cutoff)
    measured_low, measured_high = np.quantile(merged_points, (0.002, 0.998), axis=0)
    padding = diagonal * 0.025
    reconstructed = reconstructed.crop(
        o3d.geometry.AxisAlignedBoundingBox(measured_low - padding, measured_high + padding)
    )
    merged = trimesh.Trimesh(
        np.asarray(reconstructed.vertices),
        np.asarray(reconstructed.triangles),
        process=True,
    )
    pieces = list(merged.split(only_watertight=False))
    if pieces:
        merged = max(pieces, key=lambda item: item.area)
    trimesh.repair.fill_holes(merged)
    meshfix_used = False
    if not merged.is_watertight or merged.body_count != 1:
        fixer = pymeshfix.MeshFix(merged.vertices.copy(), merged.faces.copy())
        fixer.repair(joincomp=True, remove_smallest_components=False)
        merged = trimesh.Trimesh(fixer.points, fixer.faces, process=True)
        meshfix_used = True
    trimesh.repair.fix_normals(merged)
    if not merged.is_watertight or not merged.is_winding_consistent:
        raise RuntimeError("oriented VGGT+DSINE carrier failed topology gate")
    repaired = TriangleMesh(merged.vertices.copy(), merged.faces.copy()).validated()
    normalized = _normalize_print_mesh(merged.copy())
    printable = TriangleMesh(normalized.vertices.copy(), normalized.faces.copy()).validated()
    report = {
        "schema_version": 1,
        "stage": "build_vggt_dsine_oriented_carrier",
        "status": "succeeded",
        "colmap_used": False,
        "settings": {
            "confidence_threshold": confidence_threshold,
            "mask_erode_px": mask_erode_px,
            "depth_median_size": depth_median_size,
            "point_voxels_across_diagonal": point_voxels_across_diagonal,
            "poisson_depth": poisson_depth,
            "poisson_scale": poisson_scale,
            "density_trim_quantile": density_trim_quantile,
            "outlier_std_ratio": outlier_std_ratio,
            "depth_source": "vggt" if observations_root is None else "da3_vggt_conditioned",
            "normal_source": normal_source,
        },
        "oriented_points": {
            "raw_count": int(len(points)),
            "voxel_downsampled_count": before_outlier_count,
            "retained_count": int(len(merged_points)),
            "masked_scene_diagonal": diagonal,
            "voxel_size": voxel_size,
            "frames": frame_reports,
        },
        "raw": raw_metrics,
        "repair": {"meshfix_used": meshfix_used},
        "repaired_native": _mesh_metrics(repaired),
        "printable": _mesh_metrics(printable),
        "elapsed_seconds": time.monotonic() - started,
    }
    return OrientedCarrierResult(merged_points, merged_normals, raw, repaired, printable, report)
