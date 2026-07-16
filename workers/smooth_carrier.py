"""Topology-preserving Taubin smoothing for a watertight native carrier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def metrics(mesh) -> dict[str, object]:
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "components": int(mesh.body_count),
        "area": float(mesh.area),
        "volume": float(mesh.volume),
        "extents": [float(value) for value in mesh.extents],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--lambda-filter", type=float, default=0.5)
    parser.add_argument("--nu", type=float, default=0.53)
    args = parser.parse_args()
    if args.iterations < 1:
        raise ValueError("iterations must be positive")

    import trimesh
    from trimesh.smoothing import filter_taubin

    started = time.monotonic()
    mesh = trimesh.load(args.input.resolve(), force="mesh", process=True)
    before = metrics(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError("carrier must be watertight and winding-consistent before smoothing")
    filter_taubin(
        mesh,
        lamb=args.lambda_filter,
        nu=args.nu,
        iterations=args.iterations,
    )
    after = metrics(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError("smoothing broke carrier topology")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output)
    report = {
        "schema_version": 1,
        "stage": "smooth_native_carrier",
        "status": "succeeded",
        "colmap_used": False,
        "input": str(args.input.resolve()),
        "output": str(output),
        "settings": {
            "iterations": args.iterations,
            "lambda_filter": args.lambda_filter,
            "nu": args.nu,
        },
        "before": before,
        "after": after,
        "elapsed_seconds": time.monotonic() - started,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
