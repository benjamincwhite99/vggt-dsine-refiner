import numpy as np

from vggt_dsine_refiner.consensus import fuse_world_normals


def test_consensus_rejects_one_angular_outlier() -> None:
    normals = np.array(
        [
            [[0.0, 0.0, 1.0]],
            [[0.02, 0.0, 0.9998]],
            [[-0.01, 0.01, 0.9999]],
            [[1.0, 0.0, 0.0]],
        ]
    )
    result = fuse_world_normals(normals, np.ones((4, 1)), max_angle_degrees=20.0, min_support=3)
    assert result.support_count[0] == 3
    assert result.confidence[0] > 0
    assert result.normals_world[0, 2] > 0.999
