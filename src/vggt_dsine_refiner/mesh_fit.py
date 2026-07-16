"""Multi-view displacement consensus and bounded subdivided-mesh fitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np

from .geometry import normalize_vectors
from .mesh_io import TriangleMesh


@dataclass(frozen=True)
class Subdivision:
    mesh: TriangleMesh
    parent_edges: np.ndarray


@dataclass(frozen=True)
class FitResult:
    mesh: TriangleMesh
    base_vertices: np.ndarray
    displacement: np.ndarray
    supporting_views: np.ndarray
    max_displacement: float


def subdivide_midpoint(mesh: TriangleMesh) -> Subdivision:
    """Split every triangle into four while sharing edge-midpoint vertices."""

    mesh = mesh.validated()
    faces = mesh.faces
    edge_rows = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    sorted_edges = np.sort(edge_rows, axis=1)
    unique_edges, inverse = np.unique(sorted_edges, axis=0, return_inverse=True)
    edge_vertices = len(mesh.vertices) + np.arange(len(unique_edges), dtype=np.int64)
    edge_ids = edge_vertices[inverse].reshape(3, len(faces)).T
    midpoints = 0.5 * (mesh.vertices[unique_edges[:, 0]] + mesh.vertices[unique_edges[:, 1]])
    vertices = np.vstack((mesh.vertices, midpoints))
    a, b, c = faces.T
    ab, bc, ca = edge_ids.T
    children = np.vstack(
        (
            np.column_stack((a, ab, ca)),
            np.column_stack((ab, b, bc)),
            np.column_stack((ca, bc, c)),
            np.column_stack((ab, bc, ca)),
        )
    )
    return Subdivision(TriangleMesh(vertices, children).validated(), edge_ids)


def _subtriangle_coordinates(
    parent_faces: np.ndarray,
    parent_edges: np.ndarray,
    face_id: np.ndarray,
    barycentric: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map parent-triangle barycentrics to one-level child triangle coordinates."""

    parent_vertices = parent_faces[face_id]
    edge_vertices = parent_edges[face_id]
    a, b, c = barycentric.T
    vertex_ids = np.empty((len(face_id), 3), dtype=np.int64)
    local = np.empty_like(barycentric, dtype=np.float64)
    region_a = a >= 0.5
    region_b = (~region_a) & (b >= 0.5)
    region_c = (~region_a) & (~region_b) & (c >= 0.5)
    center = ~(region_a | region_b | region_c)
    vertex_ids[region_a] = np.column_stack(
        (parent_vertices[region_a, 0], edge_vertices[region_a, 0], edge_vertices[region_a, 2])
    )
    local[region_a] = np.column_stack(
        (2 * a[region_a] - 1, 2 * b[region_a], 2 * c[region_a])
    )
    vertex_ids[region_b] = np.column_stack(
        (edge_vertices[region_b, 0], parent_vertices[region_b, 1], edge_vertices[region_b, 1])
    )
    local[region_b] = np.column_stack(
        (2 * a[region_b], 2 * b[region_b] - 1, 2 * c[region_b])
    )
    vertex_ids[region_c] = np.column_stack(
        (edge_vertices[region_c, 2], edge_vertices[region_c, 1], parent_vertices[region_c, 2])
    )
    local[region_c] = np.column_stack(
        (2 * a[region_c], 2 * b[region_c], 2 * c[region_c] - 1)
    )
    vertex_ids[center] = np.column_stack(
        (edge_vertices[center, 0], edge_vertices[center, 1], edge_vertices[center, 2])
    )
    local[center] = np.column_stack(
        (
            a[center] + b[center] - c[center],
            b[center] + c[center] - a[center],
            c[center] + a[center] - b[center],
        )
    )
    return vertex_ids, np.clip(local, 0.0, 1.0)


def vertex_normals(mesh: TriangleMesh) -> np.ndarray:
    mesh = mesh.validated()
    triangles = mesh.vertices[mesh.faces]
    area_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(mesh.vertices)
    for corner in range(3):
        np.add.at(normals, mesh.faces[:, corner], area_normals)
    return normalize_vectors(normals)


def fit_subdivided_displacements(
    mesh: TriangleMesh,
    observation_paths: list[str | Path],
    *,
    min_views: int = 2,
    max_displacement_fraction: float = 0.01,
    smoothing_iterations: int = 2,
    smoothing_weight: float = 0.2,
) -> FitResult:
    """Robustly combine per-view scalar offsets on a one-level subdivision."""

    mesh = mesh.validated()
    if min_views < 1 or not observation_paths:
        raise ValueError("at least one observation and one supporting view are required")
    if not 0 < max_displacement_fraction <= 0.1:
        raise ValueError("max_displacement_fraction must be in (0, 0.1]")
    if smoothing_iterations < 0 or not 0 <= smoothing_weight <= 1:
        raise ValueError("invalid smoothing settings")
    subdivision = subdivide_midpoint(mesh)
    vertex_count = len(subdivision.mesh.vertices)
    diagonal = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    max_displacement = diagonal * max_displacement_fraction
    per_view = []
    for path in observation_paths:
        with np.load(path) as observation:
            valid = np.asarray(observation["valid_mask"], dtype=bool)
            face_id = np.asarray(observation["face_id"], dtype=np.int64)[valid]
            barycentric = np.asarray(observation["barycentric"], dtype=np.float64)[valid]
            confidence = np.asarray(observation["confidence"], dtype=np.float64)[valid]
            displacement = np.asarray(observation["normal_displacement"], dtype=np.float64)[valid]
        keep = (
            (face_id >= 0)
            & (face_id < len(mesh.faces))
            & np.isfinite(barycentric).all(axis=-1)
            & np.isfinite(confidence)
            & np.isfinite(displacement)
            & (confidence > 0)
        )
        if not keep.any():
            per_view.append(np.full(vertex_count, np.nan))
            continue
        vertex_ids, local = _subtriangle_coordinates(
            mesh.faces, subdivision.parent_edges, face_id[keep], barycentric[keep]
        )
        clipped = np.clip(displacement[keep], -max_displacement, max_displacement)
        weights = local * confidence[keep, None]
        weight_sum = np.bincount(
            vertex_ids.ravel(), weights=weights.ravel(), minlength=vertex_count
        )
        value_sum = np.bincount(
            vertex_ids.ravel(),
            weights=(weights * clipped[:, None]).ravel(),
            minlength=vertex_count,
        )
        values = np.full(vertex_count, np.nan)
        supported = weight_sum > 1e-12
        values[supported] = value_sum[supported] / weight_sum[supported]
        per_view.append(values)
    stacked = np.asarray(per_view)
    supporting_views = np.isfinite(stacked).sum(axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        displacement = np.nanmedian(stacked, axis=0)
    supported = supporting_views >= min_views
    displacement[~supported] = 0.0
    displacement = np.clip(displacement, -max_displacement, max_displacement)

    if smoothing_iterations and supported.any():
        edges = np.vstack(
            (
                subdivision.mesh.faces[:, [0, 1]],
                subdivision.mesh.faces[:, [1, 2]],
                subdivision.mesh.faces[:, [2, 0]],
            )
        )
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        for _ in range(smoothing_iterations):
            totals = np.zeros(vertex_count)
            counts = np.zeros(vertex_count)
            np.add.at(totals, edges[:, 0], displacement[edges[:, 1]])
            np.add.at(totals, edges[:, 1], displacement[edges[:, 0]])
            np.add.at(counts, edges[:, 0], 1)
            np.add.at(counts, edges[:, 1], 1)
            neighbor_mean = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
            displacement[supported] = (
                (1 - smoothing_weight) * displacement[supported]
                + smoothing_weight * neighbor_mean[supported]
            )
            displacement[~supported] = 0.0
    normals = vertex_normals(subdivision.mesh)
    displaced_vertices = subdivision.mesh.vertices + normals * displacement[:, None]
    fitted = TriangleMesh(displaced_vertices, subdivision.mesh.faces).validated()
    return FitResult(
        fitted,
        subdivision.mesh.vertices.copy(),
        displacement,
        supporting_views,
        max_displacement,
    )


def write_binary_stl(path: str | Path, mesh: TriangleMesh) -> Path:
    """Write an indexed triangle mesh as binary STL."""

    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh = mesh.validated()
    triangles = mesh.vertices[mesh.faces]
    normals = normalize_vectors(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    )
    record_dtype = np.dtype(
        [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
    )
    records = np.zeros(len(mesh.faces), dtype=record_dtype)
    records["normal"] = normals.astype(np.float32)
    records["vertices"] = triangles.astype(np.float32)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(b"VGGT+DSINE bounded refinement".ljust(80, b"\0"))
        handle.write(np.asarray([len(records)], dtype="<u4").tobytes())
        handle.write(records.tobytes())
    temporary.replace(path)
    return path


def topology_counts(mesh: TriangleMesh) -> dict[str, int | bool]:
    mesh = mesh.validated()
    edges = np.vstack(
        (mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]])
    )
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = int(np.sum(counts == 1))
    nonmanifold = int(np.sum(counts > 2))
    return {
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.faces),
        "boundary_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "watertight_edge_test": boundary == 0 and nonmanifold == 0,
    }
