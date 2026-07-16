import numpy as np

from vggt_dsine_refiner.oriented_carrier import depth_normals_camera, orient_dsine_normals


def test_dsine_normals_are_oriented_toward_camera() -> None:
    points = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]])
    predicted = np.array([[0.0, 0.0, 1.0], [-0.2, 0.0, 0.98]])
    result = orient_dsine_normals(
        predicted,
        points,
        np.zeros(3),
        np.eye(3),
    )
    toward_camera = -points / np.linalg.norm(points, axis=-1, keepdims=True)
    assert np.all(np.sum(result * toward_camera, axis=-1) > 0)


def test_depth_normals_camera_faces_camera_for_front_plane() -> None:
    depth = np.full((5, 7), 2.0)
    intrinsic = np.array([[100.0, 0.0, 3.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]])
    normals = depth_normals_camera(depth, intrinsic)
    np.testing.assert_allclose(normals[..., :2], 0.0, atol=1e-12)
    np.testing.assert_allclose(normals[..., 2], -1.0, atol=1e-12)
