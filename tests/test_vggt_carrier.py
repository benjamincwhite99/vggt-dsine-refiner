import numpy as np

from vggt_dsine_refiner.vggt_carrier import warp_mask_to_model_grid


def test_square_pad_mask_warp_preserves_centered_landscape_shape() -> None:
    source = np.ones((50, 100), dtype=bool)
    coordinates = np.array([0, 256, 1024, 768, 100, 50])
    warped = warp_mask_to_model_grid(source, coordinates, 512, 512)
    assert not warped[:120].any()
    assert warped[128:384].all()
    assert not warped[392:].any()


def test_square_pad_mask_warp_rejects_wrong_source_dimensions() -> None:
    source = np.ones((50, 100), dtype=bool)
    coordinates = np.array([0, 256, 1024, 768, 101, 50])
    try:
        warp_mask_to_model_grid(source, coordinates, 512, 512)
    except ValueError as error:
        assert "dimensions" in str(error)
    else:
        raise AssertionError("expected mismatched mask dimensions to fail")
