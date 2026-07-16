import numpy as np

from vggt_dsine_refiner.geometry import (
    calibrate_normal_sign,
    camera_normals_to_world,
    perspective_log_depth_gradients,
    world_normals_to_camera,
)


def test_normal_rotation_round_trip() -> None:
    angle = np.radians(37.0)
    rotation = np.array(
        [[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]]
    )
    camera = np.array([[0.2, -0.1, 0.97], [-0.3, 0.4, 0.86]])
    world = camera_normals_to_world(camera, rotation)
    recovered = world_normals_to_camera(world, rotation)
    expected = camera / np.linalg.norm(camera, axis=-1, keepdims=True)
    np.testing.assert_allclose(recovered, expected, atol=1e-10)


def test_sign_calibration_flips_inverted_predictions() -> None:
    reference = np.zeros((4, 5, 3))
    reference[..., 2] = 1.0
    corrected, sign, agreement = calibrate_normal_sign(-reference, reference)
    assert sign == -1
    assert agreement == 1.0
    np.testing.assert_allclose(corrected, reference)


def test_perspective_gradient_matches_analytic_plane() -> None:
    height, width = 9, 11
    intrinsic = np.array([[120.0, 0.0, 5.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]])
    normal = np.array([0.2, -0.1, 1.0])
    normal /= np.linalg.norm(normal)
    normals = np.broadcast_to(normal, (height, width, 3)).copy()
    grad_u, grad_v, valid = perspective_log_depth_gradients(normals, intrinsic)
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack(((u - 5.0) / 120.0, (v - 4.0) / 100.0, np.ones_like(u)), axis=-1)
    denominator = rays @ normal
    np.testing.assert_allclose(grad_u[valid], (-normal[0] / (120.0 * denominator))[valid])
    np.testing.assert_allclose(grad_v[valid], (-normal[1] / (100.0 * denominator))[valid])
