"""Sparse perspective normal integration anchored to a base depth render."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import perspective_log_depth_gradients


@dataclass(frozen=True)
class IntegrationResult:
    depth: np.ndarray
    log_depth_residual: np.ndarray
    valid_mask: np.ndarray
    equation_count: int
    solver_iterations: int
    solver_residual_norm: float


def integrate_perspective_normals(
    normals_camera: np.ndarray,
    intrinsic: np.ndarray,
    base_depth: np.ndarray,
    confidence: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    anchor_weight: float = 0.05,
) -> IntegrationResult:
    """Integrate a normal field while preserving VGGT low-frequency depth.

    This is deliberately a linear research baseline. Robust discontinuity
    penalties and component-specific boundary anchors belong in later phases.
    """

    normals = np.asarray(normals_camera, dtype=np.float64)
    base = np.asarray(base_depth, dtype=np.float64)
    if normals.shape[:2] != base.shape or normals.shape[-1] != 3:
        raise ValueError("normal and base-depth grids must align")
    if anchor_weight <= 0:
        raise ValueError("anchor_weight must be positive")
    if confidence is None:
        confidence = np.ones_like(base)
    confidence = np.asarray(confidence, dtype=np.float64)
    if confidence.shape != base.shape or not np.isfinite(confidence).all():
        raise ValueError("confidence must be finite and align with base_depth")
    if np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("confidence must be in [0, 1]")

    grad_u, grad_v, gradient_valid = perspective_log_depth_gradients(normals, intrinsic)
    valid = gradient_valid & np.isfinite(base) & (base > 0) & (confidence > 0)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    if not valid.any():
        raise ValueError("normal integration has no valid pixels")

    index = np.full(base.shape, -1, dtype=np.int64)
    index[valid] = np.arange(valid.sum())
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    rhs: list[float] = []

    def add_edge(p: tuple[int, int], q: tuple[int, int], gradient: float) -> None:
        weight = float(np.sqrt(min(confidence[p], confidence[q])))
        if weight <= 0:
            return
        row = len(rhs)
        rows.extend((row, row))
        cols.extend((int(index[p]), int(index[q])))
        values.extend((-weight, weight))
        rhs.append(weight * gradient)

    height, width = base.shape
    for y in range(height):
        for x in range(width - 1):
            p, q = (y, x), (y, x + 1)
            if valid[p] and valid[q]:
                add_edge(p, q, 0.5 * (grad_u[p] + grad_u[q]))
    for y in range(height - 1):
        for x in range(width):
            p, q = (y, x), (y + 1, x)
            if valid[p] and valid[q]:
                add_edge(p, q, 0.5 * (grad_v[p] + grad_v[q]))

    anchor_scale = np.sqrt(anchor_weight)
    base_log = np.log(base[valid])
    valid_coordinates = np.argwhere(valid)
    for local_index, (y, x) in enumerate(valid_coordinates):
        weight = anchor_scale * float(np.sqrt(confidence[y, x]))
        row = len(rhs)
        rows.append(row)
        cols.append(local_index)
        values.append(weight)
        rhs.append(weight * float(base_log[local_index]))

    unknown_count = int(valid.sum())
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import lsqr

        system = coo_matrix(
            (values, (rows, cols)), shape=(len(rhs), unknown_count)
        ).tocsr()
        solution = lsqr(system, np.asarray(rhs), atol=1e-9, btol=1e-9, iter_lim=2000)
        solved_log = solution[0]
        iterations = int(solution[2])
        residual_norm = float(solution[3])
    except ImportError:
        # Portable proof path for tiny analytic grids. Real image grids require
        # the sparse SciPy implementation declared in pyproject.toml.
        if unknown_count > 4096:
            raise RuntimeError(
                "SciPy is required to integrate more than 4096 valid pixels"
            ) from None
        system = np.zeros((len(rhs), unknown_count), dtype=np.float64)
        np.add.at(system, (np.asarray(rows), np.asarray(cols)), np.asarray(values))
        solved_log, _, _, _ = np.linalg.lstsq(system, np.asarray(rhs), rcond=None)
        iterations = 1
        residual_norm = float(np.linalg.norm(system @ solved_log - np.asarray(rhs)))
    solved_depth = np.zeros_like(base)
    solved_depth[valid] = np.exp(solved_log)
    residual = np.zeros_like(base)
    residual[valid] = solved_log - base_log
    return IntegrationResult(
        depth=solved_depth,
        log_depth_residual=residual,
        valid_mask=valid,
        equation_count=len(rhs),
        solver_iterations=iterations,
        solver_residual_norm=residual_norm,
    )
