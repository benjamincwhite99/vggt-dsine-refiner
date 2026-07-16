from pathlib import Path

import numpy as np

from vggt_dsine_refiner.mesh_fit import (
    fit_subdivided_displacements,
    subdivide_midpoint,
    topology_counts,
    write_binary_stl,
)
from vggt_dsine_refiner.mesh_io import TriangleMesh


def _single_triangle() -> TriangleMesh:
    return TriangleMesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[0, 1, 2]]),
    ).validated()


def test_midpoint_subdivision_has_shared_edge_vertices() -> None:
    mesh = TriangleMesh(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float),
        np.array([[0, 1, 2], [1, 3, 2]]),
    )
    subdivision = subdivide_midpoint(mesh)
    assert len(subdivision.mesh.vertices) == 9
    assert len(subdivision.mesh.faces) == 8
    shared = subdivision.parent_edges[0, 1]
    assert shared == subdivision.parent_edges[1, 2]


def test_two_view_consensus_displaces_subdivided_triangle(tmp_path: Path) -> None:
    mesh = _single_triangle()
    for index, value in enumerate((0.02, 0.022)):
        np.savez(
            tmp_path / f"view{index}.npz",
            valid_mask=np.array([[True]]),
            face_id=np.array([[0]]),
            barycentric=np.array([[[0.8, 0.1, 0.1]]]),
            confidence=np.array([[1.0]]),
            normal_displacement=np.array([[value]]),
        )
    result = fit_subdivided_displacements(
        mesh,
        [tmp_path / "view0.npz", tmp_path / "view1.npz"],
        min_views=2,
        max_displacement_fraction=0.02,
        smoothing_iterations=0,
    )
    assert len(result.mesh.faces) == 4
    assert np.max(result.displacement) > 0
    assert np.max(result.displacement) <= result.max_displacement
    output = write_binary_stl(tmp_path / "result.stl", result.mesh)
    assert output.stat().st_size == 84 + 50 * 4
    assert topology_counts(result.mesh)["boundary_edges"] == 6
