"""Research-only DSINE inference adapter.

This file imports an external DSINE checkout. It does not vendor DSINE code or
weights. Running it requires the operator to have separately accepted the
official DSINE license and supplied an eligible checkout and checkpoint.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from pathlib import PureWindowsPath
import sys
import time

import numpy as np


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _portable_input_path(value: str) -> Path:
    """Translate a persisted Windows artifact path when running inside WSL."""

    direct = Path(value)
    if direct.is_file() or os.name == "nt":
        return direct
    windows = PureWindowsPath(value)
    if windows.drive and windows.drive.endswith(":"):
        return Path("/mnt") / windows.drive[0].lower() / Path(*windows.parts[1:])
    return direct


def _load_model(dsine_root: Path, checkpoint: Path, device_name: str):
    import torch

    sys.path.insert(0, str(dsine_root))
    config_path = dsine_root / "projects" / "dsine" / "experiments" / "exp001_cvpr2024" / "dsine.txt"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    # Upstream pins EXPERIMENT_DIR to /home/gwangbin. Override the module
    # constant before projects.dsine.config imports it by value.
    import projects

    projects.EXPERIMENT_DIR = str(dsine_root / ".runtime")
    previous_argv = sys.argv
    try:
        sys.argv = ["dsine_infer", str(config_path), "--ckpt_path", str(checkpoint)]
        import projects.dsine.config as config

        arguments = config.get_args(test=True)
    finally:
        sys.argv = previous_argv
    from models.dsine.v02 import DSINE_v02
    import utils.utils as dsine_utils

    device = torch.device(device_name)
    model = DSINE_v02(arguments).to(device)
    model = dsine_utils.load_checkpoint(str(checkpoint), model)
    model.eval()
    return model, device


def run(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as functional
    from PIL import Image

    input_index = json.loads(args.input_index.read_text(encoding="utf-8"))
    output_dir = args.output_dir.resolve()
    normals_dir = output_dir / "normals"
    normals_dir.mkdir(parents=True, exist_ok=True)
    model, device = _load_model(args.dsine_root.resolve(), args.checkpoint.resolve(), args.device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    reports = []
    frames = input_index["frames"][: args.max_frames] if args.max_frames else input_index["frames"]
    with torch.inference_mode():
        for frame in frames:
            started = time.monotonic()
            output_path = normals_dir / f"{Path(frame['frame_name']).stem}.npy"
            if args.resume and output_path.is_file():
                normals = np.load(output_path, mmap_mode="r")
                if normals.shape == (*input_index["model_grid"], 3):
                    report = {
                        "frame_name": frame["frame_name"],
                        "shape": list(normals.shape),
                        "finite_fraction": float(np.isfinite(normals).all(axis=-1).mean()),
                        "elapsed_seconds": 0.0,
                        "status": "reused",
                        "normal_path": str(output_path),
                    }
                    reports.append(report)
                    print(json.dumps(report), flush=True)
                    continue
            image_path = _portable_input_path(frame["image_path"])
            image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
            height, width = image.shape[:2]
            pad_left = (32 - width % 32) % 32 // 2
            pad_right = (32 - width % 32) % 32 - pad_left
            pad_top = (32 - height % 32) % 32 // 2
            pad_bottom = (32 - height % 32) % 32 - pad_top
            tensor = functional.pad(
                tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0
            )
            tensor = (tensor - mean) / std
            intrinsic = torch.tensor(frame["intrinsic"], dtype=torch.float32, device=device).unsqueeze(0)
            intrinsic[:, 0, 2] += pad_left
            intrinsic[:, 1, 2] += pad_top
            prediction = model(tensor, intrins=intrinsic)[-1]
            prediction = prediction[:, :, pad_top : pad_top + height, pad_left : pad_left + width]
            normals = prediction[0].permute(1, 2, 0).float().cpu().numpy()
            normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
            np.save(output_path, normals.astype(np.float32))
            report = {
                "frame_name": frame["frame_name"],
                "shape": list(normals.shape),
                "finite_fraction": float(np.isfinite(normals).all(axis=-1).mean()),
                "elapsed_seconds": time.monotonic() - started,
                "status": "succeeded",
                "normal_path": str(output_path),
            }
            reports.append(report)
            print(json.dumps(report), flush=True)
    output_index = {
        "schema_version": 1,
        "stage": "dsine_inference",
        "producer": "baegwangbin/DSINE:exp001_cvpr2024:v02",
        "license_mode": "NON_COMMERCIAL_RESEARCH_ONLY",
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint.resolve()),
        "frames": reports,
    }
    (output_dir / "index.json").write_text(json.dumps(output_index, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsine-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--resume", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
