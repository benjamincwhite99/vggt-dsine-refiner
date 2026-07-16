"""Run a fresh, standalone VGGT envelope without COLMAP registration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image


def select_evenly(paths: list[Path], maximum: int) -> list[Path]:
    if len(paths) <= maximum:
        return paths
    indices = np.linspace(0, len(paths) - 1, maximum).round().astype(int)
    return [paths[index] for index in sorted(set(indices))]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vggt-code-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--confidence-threshold", type=float, default=3.0)
    args = parser.parse_args()
    started = time.monotonic()
    output = args.output_dir.resolve()
    images_dir = output / "input_images"
    predictions_dir = output / "predictions"
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        path
        for path in args.frames_dir.resolve().iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    selected = select_evenly(paths, args.max_frames)
    if len(selected) < 3:
        raise RuntimeError("VGGT envelope requires at least three frames")
    for source in selected:
        shutil.copy2(source, images_dir / source.name)

    sys.path.insert(0, str(args.vggt_code_dir.resolve()))
    from vggt_cameras import warp_mask_through_square_pad
    from vggt_fusion import integrate_tsdf
    from vggt_infer import infer_from_frame_dir

    inference_started = time.monotonic()
    predictions = infer_from_frame_dir(
        images_dir,
        predictions_dir,
        max_frames=None,
        precision="auto",
        emit_point_maps=False,
    )
    inference_seconds = time.monotonic() - inference_started
    masks = []
    for name, coordinates in zip(
        predictions.frame_names,
        predictions.square_pad_coords,
    ):
        mask_path = args.masks_dir.resolve() / name
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        with Image.open(mask_path) as image:
            source_mask = np.asarray(image.convert("L")) > 127
        masks.append(
            warp_mask_through_square_pad(
                source_mask,
                coordinates,
                int(predictions.image_size[0]),
            )
        )
    fusion_started = time.monotonic()
    mesh, fusion = integrate_tsdf(
        predictions.depth_maps,
        predictions.confidence_maps,
        predictions.extrinsics,
        predictions.intrinsics,
        predictions.image_size,
        cfg={
            "confidence_mode": "absolute",
            "confidence_threshold": args.confidence_threshold,
            "min_valid_ratio": 0.005,
            "erode_px": 1,
            "use_existing_mask": True,
        },
        existing_masks=masks,
    )
    fusion_seconds = time.monotonic() - fusion_started
    import open3d as o3d

    native_path = output / "native_vggt.ply"
    if not o3d.io.write_triangle_mesh(str(native_path), mesh):
        raise RuntimeError("failed to write fresh VGGT native mesh")
    report = {
        "schema_version": 1,
        "stage": "fresh_vggt_envelope",
        "status": "succeeded",
        "colmap_used": False,
        "frames": predictions.frame_names,
        "frame_count": len(predictions.frame_names),
        "checkpoint": "facebook/VGGT-1B-Commercial",
        "confidence_threshold": args.confidence_threshold,
        "native_mesh": str(native_path),
        "native_vertices": int(len(mesh.vertices)),
        "native_triangles": int(len(mesh.triangles)),
        "fusion": {key: value for key, value in fusion.items() if key != "per_frame"},
        "timings": {
            "vggt_inference_seconds": inference_seconds,
            "diagnostic_tsdf_seconds": fusion_seconds,
            "total_seconds": time.monotonic() - started,
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
