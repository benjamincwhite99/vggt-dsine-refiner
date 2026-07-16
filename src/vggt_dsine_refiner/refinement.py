"""Turn one predicted normal map into anchored world-space observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import Camera
from .geometry import (
    angular_error_degrees,
    calibrate_normal_sign,
    camera_normals_to_world,
)
from .integration import IntegrationResult, integrate_perspective_normals


@dataclass(frozen=True)
class RefinedView:
    integration: IntegrationResult
    normals_camera: np.ndarray
    normals_world: np.ndarray
    confidence: np.ndarray
    positions_world: np.ndarray
    displacement_world: np.ndarray
    normal_displacement: np.ndarray
    angular_difference_degrees: np.ndarray
    sign: int
    sign_agreement: float


def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square binary erosion without an image-processing dependency."""

    source = np.asarray(mask, dtype=bool)
    if source.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if radius < 0:
        raise ValueError("erosion radius cannot be negative")
    result = source.copy()
    height, width = source.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = np.zeros_like(source)
            y0 = max(0, dy)
            y1 = min(height, height + dy)
            x0 = max(0, dx)
            x1 = min(width, width + dx)
            shifted[y0:y1, x0:x1] = source[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
            result &= shifted
    return result


def refine_view_from_normals(
    camera: Camera,
    predicted_normals_camera: np.ndarray,
    base_depth: np.ndarray,
    base_positions_world: np.ndarray,
    base_normals_camera: np.ndarray,
    hit_mask: np.ndarray,
    *,
    erosion_radius: int = 2,
    anchor_weight: float = 0.05,
    angular_scale_degrees: float = 45.0,
) -> RefinedView:
    """Integrate one normal map and back-project its depth residual."""

    camera = camera.validated()
    predicted = np.asarray(predicted_normals_camera, dtype=np.float64)
    base_depth = np.asarray(base_depth, dtype=np.float64)
    base_positions = np.asarray(base_positions_world, dtype=np.float64)
    reference = np.asarray(base_normals_camera, dtype=np.float64)
    hits = np.asarray(hit_mask, dtype=bool)
    expected_grid = (camera.height, camera.width)
    if predicted.shape != (*expected_grid, 3):
        raise ValueError(f"predicted normals must have shape {(*expected_grid, 3)}")
    if base_depth.shape != expected_grid or hits.shape != expected_grid:
        raise ValueError("depth and hit mask must align to the camera grid")
    if base_positions.shape != (*expected_grid, 3) or reference.shape != predicted.shape:
        raise ValueError("base positions and normals must align to the camera grid")
    if angular_scale_degrees <= 0:
        raise ValueError("angular_scale_degrees must be positive")

    finite_predicted = np.isfinite(predicted).all(axis=-1)
    predicted_lengths = np.linalg.norm(predicted, axis=-1)
    valid = hits & finite_predicted & (predicted_lengths > 1e-8) & (base_depth > 0)
    valid = erode_mask(valid, erosion_radius)
    corrected, sign, agreement = calibrate_normal_sign(predicted, reference, valid)
    angle = angular_error_degrees(corrected, reference, oriented=True)
    confidence = np.exp(-np.square(angle / angular_scale_degrees))
    confidence[~valid] = 0.0

    integrated = integrate_perspective_normals(
        corrected,
        camera.intrinsic,
        base_depth,
        confidence=confidence,
        valid_mask=valid,
        anchor_weight=anchor_weight,
    )
    y, x = np.indices(expected_grid, dtype=np.float64)
    uv = np.stack((x + 0.5, y + 0.5), axis=-1)
    positions = np.zeros_like(base_positions)
    integrated_valid = integrated.valid_mask
    positions[integrated_valid] = camera.unproject(
        uv[integrated_valid], integrated.depth[integrated_valid]
    )
    displacement = np.zeros_like(base_positions)
    displacement[integrated_valid] = positions[integrated_valid] - base_positions[integrated_valid]
    base_normals_world = camera_normals_to_world(
        reference, camera.rotation_world_to_camera
    )
    scalar_displacement = np.zeros(expected_grid, dtype=np.float64)
    scalar_displacement[integrated_valid] = np.sum(
        displacement[integrated_valid] * base_normals_world[integrated_valid], axis=-1
    )
    normals_world = camera_normals_to_world(corrected, camera.rotation_world_to_camera)
    return RefinedView(
        integration=integrated,
        normals_camera=corrected,
        normals_world=normals_world,
        confidence=confidence,
        positions_world=positions,
        displacement_world=displacement,
        normal_displacement=scalar_displacement,
        angular_difference_degrees=angle,
        sign=sign,
        sign_agreement=agreement,
    )
