import numpy as np

from vggt_dsine_refiner.integration import integrate_perspective_normals


def test_fronto_parallel_normals_preserve_constant_base_depth() -> None:
    height, width = 12, 16
    normals = np.zeros((height, width, 3))
    normals[..., 2] = 1.0
    base = np.full((height, width), 2.5)
    intrinsic = np.array([[150.0, 0.0, 7.5], [0.0, 150.0, 5.5], [0.0, 0.0, 1.0]])
    result = integrate_perspective_normals(normals, intrinsic, base)
    np.testing.assert_allclose(result.depth, base, atol=1e-8)
    np.testing.assert_allclose(result.log_depth_residual, 0.0, atol=1e-8)
    assert result.equation_count > height * width


def test_masked_components_remain_anchored_independently() -> None:
    normals = np.zeros((4, 8, 3))
    normals[..., 2] = 1.0
    base = np.zeros((4, 8))
    base[:, :3] = 2.0
    base[:, 5:] = 4.0
    mask = base > 0
    intrinsic = np.array([[80.0, 0.0, 3.5], [0.0, 80.0, 1.5], [0.0, 0.0, 1.0]])
    result = integrate_perspective_normals(normals, intrinsic, base, valid_mask=mask)
    np.testing.assert_allclose(result.depth[:, :3], 2.0, atol=1e-8)
    np.testing.assert_allclose(result.depth[:, 5:], 4.0, atol=1e-8)
    assert np.all(result.depth[:, 3:5] == 0)


def test_tilted_plane_shape_is_recovered_from_exact_normals() -> None:
    height, width = 12, 16
    intrinsic = np.array([[120.0, 0.0, 7.5], [0.0, 120.0, 5.5], [0.0, 0.0, 1.0]])
    normal = np.array([0.25, -0.12, 1.0])
    normal /= np.linalg.norm(normal)
    normals = np.broadcast_to(normal, (height, width, 3)).copy()
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack(
        ((u - 7.5) / 120.0, (v - 5.5) / 120.0, np.ones_like(u)), axis=-1
    )
    plane_offset = 2.0 * normal[2]
    expected = plane_offset / (rays @ normal)
    result = integrate_perspective_normals(
        normals, intrinsic, np.full((height, width), 2.0), anchor_weight=1e-4
    )
    # Normal integration has one depth gauge; compare after robust scale alignment.
    scale = np.median(expected / result.depth)
    relative_error = np.abs(result.depth * scale - expected) / expected
    assert np.quantile(relative_error, 0.95) < 5e-5
