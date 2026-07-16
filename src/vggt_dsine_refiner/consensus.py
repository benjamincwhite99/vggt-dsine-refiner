"""Robust world-normal consensus after views have been surface-associated."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import angular_error_degrees, normalize_vectors


@dataclass(frozen=True)
class NormalConsensus:
    normals_world: np.ndarray
    confidence: np.ndarray
    support_count: np.ndarray
    angular_median_degrees: np.ndarray


def fuse_world_normals(
    normals_world: np.ndarray,
    weights: np.ndarray,
    max_angle_degrees: float = 20.0,
    min_support: int = 2,
) -> NormalConsensus:
    """Fuse VxNx3 associated observations and reject angular outliers."""

    normals = normalize_vectors(normals_world)
    weights = np.asarray(weights, dtype=np.float64)
    if normals.ndim != 3 or normals.shape[-1] != 3:
        raise ValueError("normals_world must have shape VxNx3")
    if weights.shape != normals.shape[:2]:
        raise ValueError("weights must have shape VxN")
    if max_angle_degrees <= 0 or not 1 <= min_support <= normals.shape[0]:
        raise ValueError("invalid consensus thresholds")
    valid = np.isfinite(normals).all(-1) & (np.linalg.norm(normals, axis=-1) > 0)
    valid &= np.isfinite(weights) & (weights > 0)
    initial = normalize_vectors(np.sum(normals * np.where(valid, weights, 0)[..., None], axis=0))
    angles = angular_error_degrees(normals, np.broadcast_to(initial, normals.shape))
    accepted = valid & (angles <= max_angle_degrees)
    accepted_weights = np.where(accepted, weights, 0.0)
    fused = normalize_vectors(np.sum(normals * accepted_weights[..., None], axis=0))
    support = accepted.sum(axis=0).astype(np.int32)
    angular_median = np.full(normals.shape[1], np.inf, dtype=np.float64)
    confidence = np.zeros(normals.shape[1], dtype=np.float64)
    for sample in range(normals.shape[1]):
        if support[sample] > 0:
            accepted_angles = angular_error_degrees(
                normals[accepted[:, sample], sample],
                np.broadcast_to(fused[sample], (support[sample], 3)),
            )
            angular_median[sample] = float(np.median(accepted_angles))
        if support[sample] >= min_support:
            support_term = 1.0 - np.exp(-support[sample] / 3.0)
            dispersion_term = max(0.0, 1.0 - angular_median[sample] / max_angle_degrees)
            confidence[sample] = support_term * dispersion_term
        else:
            fused[sample] = 0
    return NormalConsensus(fused, confidence, support, angular_median)
