import numpy as np

from vggt_dsine_refiner.contracts import Camera
from vggt_dsine_refiner.refinement import erode_mask, refine_view_from_normals


def _camera(height: int, width: int) -> Camera:
    return Camera(
        frame_name="synthetic.png",
        width=width,
        height=height,
        intrinsic=np.array(
            [[120.0, 0.0, width / 2], [0.0, 120.0, height / 2], [0.0, 0.0, 1.0]]
        ),
        world_to_camera=np.eye(4),
    ).validated()


def test_erode_mask_removes_silhouette_band() -> None:
    mask = np.zeros((7, 7), dtype=bool)
    mask[1:6, 1:6] = True
    eroded = erode_mask(mask, 1)
    expected = np.zeros_like(mask)
    expected[2:5, 2:5] = True
    np.testing.assert_array_equal(eroded, expected)


def test_fronto_parallel_refinement_preserves_mesh_surface() -> None:
    height, width = 8, 10
    camera = _camera(height, width)
    normals = np.zeros((height, width, 3))
    normals[..., 2] = 1.0
    depth = np.full((height, width), 2.0)
    y, x = np.indices((height, width), dtype=np.float64)
    uv = np.stack((x + 0.5, y + 0.5), axis=-1)
    positions = camera.unproject(uv.reshape(-1, 2), depth.ravel()).reshape(height, width, 3)
    result = refine_view_from_normals(
        camera,
        -normals,
        depth,
        positions,
        normals,
        np.ones((height, width), dtype=bool),
        erosion_radius=0,
    )
    assert result.sign == -1
    np.testing.assert_allclose(result.integration.depth, depth, atol=1e-8)
    np.testing.assert_allclose(result.displacement_world, 0.0, atol=1e-8)
    np.testing.assert_allclose(result.normal_displacement, 0.0, atol=1e-8)
