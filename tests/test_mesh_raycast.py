import struct
from pathlib import Path
import tempfile

import numpy as np

from vggt_dsine_refiner.contracts import Camera
from vggt_dsine_refiner.mesh_io import TriangleMesh, load_binary_triangle_ply
from vggt_dsine_refiner.raycast import render_exact_ray_hits


def test_binary_ply_reader_loads_triangle() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "triangle.ply"
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            "element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
            "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        ).encode("ascii")
        body = struct.pack("<9fB3i", -0.5, -0.5, 2.0, 0.5, -0.5, 2.0, 0.0, 0.5, 2.0, 3, 0, 1, 2)
        path.write_bytes(header + body)
        mesh = load_binary_triangle_ply(path)
        assert mesh.vertices.shape == (3, 3)
        np.testing.assert_array_equal(mesh.faces, [[0, 1, 2]])


def test_exact_raycast_returns_perspective_hit() -> None:
    mesh = TriangleMesh(
        vertices=np.array([[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.0, 0.5, 2.0]]),
        faces=np.array([[0, 1, 2]]),
    )
    camera = Camera(
        "view.png",
        5,
        5,
        np.array([[4.0, 0.0, 2.5], [0.0, 4.0, 2.5], [0.0, 0.0, 1.0]]),
        np.eye(4),
    )
    render = render_exact_ray_hits(mesh, camera)
    assert render.face_id[2, 2] == 0
    np.testing.assert_allclose(render.depth[2, 2], 2.0)
    np.testing.assert_allclose(render.positions_world[2, 2], [0.0, 0.0, 2.0])
    np.testing.assert_allclose(render.barycentric[2, 2].sum(), 1.0)
