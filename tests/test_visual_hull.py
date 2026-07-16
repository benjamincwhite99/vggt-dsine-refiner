import numpy as np

from vggt_dsine_refiner.visual_hull import _grid_dimensions


def test_visual_hull_grid_preserves_aspect_ratio() -> None:
    dimensions, voxel_size = _grid_dimensions(
        np.zeros(3),
        np.array([1.0, 0.5, 0.25]),
        101,
    )
    np.testing.assert_array_equal(dimensions, [101, 51, 26])
    assert voxel_size == 0.01
