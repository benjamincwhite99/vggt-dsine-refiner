"""Coordinate transforms and perspective normal constraints."""

from __future__ import annotations

import numpy as np


def normalize_vectors(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > eps)


def camera_normals_to_world(normals_camera: np.ndarray, rotation_world_to_camera: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation_world_to_camera, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError("rotation_world_to_camera must be 3x3")
    return normalize_vectors(np.asarray(normals_camera, dtype=np.float64) @ rotation)


def world_normals_to_camera(normals_world: np.ndarray, rotation_world_to_camera: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation_world_to_camera, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError("rotation_world_to_camera must be 3x3")
    return normalize_vectors(np.asarray(normals_world, dtype=np.float64) @ rotation.T)


def calibrate_normal_sign(
    predicted: np.ndarray,
    reference: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float]:
    """Choose one global sign from robust agreement with trusted base normals."""

    predicted = normalize_vectors(predicted)
    reference = normalize_vectors(reference)
    if predicted.shape != reference.shape or predicted.shape[-1] != 3:
        raise ValueError("predicted and reference normals must align")
    valid = np.isfinite(predicted).all(-1) & np.isfinite(reference).all(-1)
    valid &= (np.linalg.norm(predicted, axis=-1) > 0) & (np.linalg.norm(reference, axis=-1) > 0)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    if not valid.any():
        raise ValueError("normal sign calibration has no valid overlap")
    median_dot = float(np.median(np.sum(predicted[valid] * reference[valid], axis=-1)))
    sign = 1 if median_dot >= 0 else -1
    return predicted * sign, sign, abs(median_dot)


def angular_error_degrees(a: np.ndarray, b: np.ndarray, oriented: bool = True) -> np.ndarray:
    a = normalize_vectors(a)
    b = normalize_vectors(b)
    if a.shape != b.shape:
        raise ValueError("normal arrays must align")
    dots = np.sum(a * b, axis=-1)
    if not oriented:
        dots = np.abs(dots)
    return np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))


def perspective_log_depth_gradients(
    normals_camera: np.ndarray,
    intrinsic: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert camera normals to d(log Z)/du and d(log Z)/dv.

    The result is invariant to flipping every normal, but callers must still
    calibrate orientation before cross-view normal fusion.
    """

    normals = normalize_vectors(normals_camera)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    if normals.ndim != 3 or normals.shape[-1] != 3:
        raise ValueError("normals_camera must have shape HxWx3")
    if intrinsic.shape != (3, 3):
        raise ValueError("intrinsic must be 3x3")
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    if fx <= 0 or fy <= 0:
        raise ValueError("focal lengths must be positive")
    height, width = normals.shape[:2]
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u)), axis=-1)
    denominator = np.sum(normals * rays, axis=-1)
    valid = np.isfinite(normals).all(-1) & (np.linalg.norm(normals, axis=-1) > 0)
    valid &= np.abs(denominator) > eps
    grad_u = np.zeros((height, width), dtype=np.float64)
    grad_v = np.zeros((height, width), dtype=np.float64)
    grad_u[valid] = -normals[..., 0][valid] / (fx * denominator[valid])
    grad_v[valid] = -normals[..., 1][valid] / (fy * denominator[valid])
    return grad_u, grad_v, valid
