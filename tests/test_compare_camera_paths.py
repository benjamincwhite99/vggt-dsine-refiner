import numpy as np

from workers.compare_camera_paths import align_similarity


def test_similarity_alignment_recovers_scaled_rotated_points() -> None:
    source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    rotation = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    target = 2.5 * source @ rotation + np.array([3.0, -2.0, 1.0])
    recovered_rotation, scale, translation = align_similarity(source, target)
    np.testing.assert_allclose(scale * source @ recovered_rotation + translation, target)
    assert np.isclose(scale, 2.5)
