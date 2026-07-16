import json
from pathlib import Path
import tempfile

import numpy as np

from vggt_dsine_refiner.persisted_vggt import PersistedVggtRun, model_intrinsic_to_original


def test_model_intrinsic_is_unpadded_to_original_pixels() -> None:
    model = np.array([[200.0, 0.0, 256.0], [0.0, 200.0, 256.0], [0.0, 0.0, 1.0]])
    padding = np.array([0.0, 256.0, 1024.0, 768.0, 100.0, 50.0])
    original = model_intrinsic_to_original(model, padding, 512, 512)
    np.testing.assert_allclose(
        original,
        [[39.0625, 0.0, 50.0], [0.0, 39.0625, 25.0], [0.0, 0.0, 1.0]],
    )


def test_persisted_vggt_import_validates_and_writes_manifest() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / "envelope"
        (root / "input_images").mkdir(parents=True)
        (root / "predictions" / "depth").mkdir(parents=True)
        (root / "predictions" / "confidence").mkdir(parents=True)
        (root / "native_vggt.ply").write_bytes(b"ply\nend_header\n")
        (root / "input_images" / "f_000001.png").write_bytes(b"image-placeholder")
        np.save(root / "predictions" / "depth" / "f_000001.npy", np.ones((3, 4), np.float32))
        np.save(
            root / "predictions" / "confidence" / "f_000001.npy",
            np.full((3, 4), 5.0, np.float32),
        )
        cameras = {
            "frame_names": ["f_000001.png"],
            "image_size": [3, 4],
            "extrinsics": [np.eye(4)[:3].tolist()],
            "intrinsics": [[[10.0, 0.0, 2.0], [0.0, 10.0, 1.5], [0.0, 0.0, 1.0]]],
            "square_pad_coords": [[0.0, 0.0, 4.0, 3.0, 4.0, 3.0]],
        }
        (root / "predictions" / "cameras.json").write_text(json.dumps(cameras))
        run = PersistedVggtRun.load(root)
        assert len(run.frames) == 1
        output = Path(temporary) / "manifest.json"
        run.write_manifest(output)
        manifest = json.loads(output.read_text())
        assert manifest["kind"] == "persisted_vggt_input"
        assert manifest["frame_count"] == 1
        assert manifest["frames"][0]["depth"]["shape"] == [3, 4]
