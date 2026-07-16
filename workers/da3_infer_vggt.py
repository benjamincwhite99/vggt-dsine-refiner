"""Run Depth Anything 3 conditioned only on persisted VGGT cameras."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from vggt_dsine_refiner.persisted_vggt import PersistedVggtRun, model_intrinsic_to_original


def calibrated_confidence(raw: np.ndarray) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float32)
    finite = np.isfinite(value)
    result = np.zeros_like(value)
    if not finite.any():
        return result
    low, high = np.percentile(value[finite], [5, 95])
    if high <= low + 1e-12:
        result[finite] = 1.0 if high > 0 else 0.0
    else:
        result[finite] = np.clip((value[finite] - low) / (high - low), 0, 1)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envelope", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="depth-anything/DA3-BASE")
    parser.add_argument("--process-resolution", type=int, default=504)
    args = parser.parse_args()
    run = PersistedVggtRun.load(args.envelope)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    import torch
    from depth_anything_3.api import DepthAnything3

    started = time.monotonic()
    model = DepthAnything3.from_pretrained(args.checkpoint)
    model = model.to(device=torch.device("cuda")).eval()
    loaded_seconds = time.monotonic() - started
    inference_started = time.monotonic()
    prediction = model.inference(
        image=[str(frame.image_path) for frame in run.frames],
        extrinsics=np.stack([frame.camera.world_to_camera for frame in run.frames]),
        intrinsics=np.stack(
            [
                model_intrinsic_to_original(
                    frame.camera.intrinsic,
                    frame.square_pad_coords,
                    run.model_height,
                    run.model_width,
                )
                for frame in run.frames
            ]
        ),
        align_to_input_ext_scale=True,
        process_res=args.process_resolution,
        ref_view_strategy="middle",
        export_format="mini_npz",
    )
    depth = np.asarray(prediction.depth, dtype=np.float32)
    raw_confidence = np.asarray(prediction.conf, dtype=np.float32)
    intrinsics = np.asarray(prediction.intrinsics, dtype=np.float64)
    if depth.ndim == 4 and depth.shape[0] == 1:
        depth = depth[0]
        raw_confidence = raw_confidence[0]
        intrinsics = intrinsics[0]
    if depth.shape[0] != len(run.frames) or raw_confidence.shape != depth.shape:
        raise RuntimeError("DA3 returned misaligned VGGT-conditioned arrays")
    inference_seconds = time.monotonic() - inference_started
    frames = []
    for index, frame in enumerate(run.frames):
        stem = Path(frame.frame_name).stem
        path = output / f"{stem}.npz"
        confidence = calibrated_confidence(raw_confidence[index])
        np.savez_compressed(
            path,
            depth=depth[index],
            confidence=confidence,
            raw_confidence=raw_confidence[index],
            intrinsic=intrinsics[index],
            world_to_camera=frame.camera.world_to_camera,
        )
        frames.append(
            {
                "frame_name": frame.frame_name,
                "artifact": str(path),
                "shape": list(depth[index].shape),
                "depth_p50": float(np.median(depth[index])),
                "confidence_p50": float(np.median(confidence)),
            }
        )
    report = {
        "schema_version": 1,
        "stage": "da3_inference_vggt_conditioned",
        "status": "succeeded",
        "colmap_used": False,
        "checkpoint": args.checkpoint,
        "process_resolution": args.process_resolution,
        "frames": frames,
        "timings": {
            "model_load_seconds": loaded_seconds,
            "inference_seconds": inference_seconds,
            "total_seconds": time.monotonic() - started,
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
