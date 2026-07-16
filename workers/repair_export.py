"""Fail-closed printable STL repair for a fitted native-VGGT candidate."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _metrics(mesh) -> dict[str, object]:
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


def run(args: argparse.Namespace) -> int:
    import pymeshfix
    import trimesh

    source = args.input.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(source, force="mesh", process=True)
    before_native = _metrics(mesh)

    alignment = json.loads(args.alignment_report.read_text(encoding="utf-8"))["transform"]
    if alignment["source_frame"] != "VGGT_NATIVE" or alignment["target_frame"] != "COLMAP_WORLD":
        raise ValueError("alignment report must map VGGT_NATIVE to COLMAP_WORLD")
    transform = np.asarray(alignment["matrix"], dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("alignment transform must be 4x4")
    mesh.apply_transform(transform)
    before_repair = _metrics(mesh)
    faces_before_cleanup = len(mesh.faces)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    faces_after_cleanup = len(mesh.faces)
    trimesh.repair.fill_holes(mesh)

    meshfix_used = False
    if not mesh.is_watertight or mesh.body_count != 1:
        fixer = pymeshfix.MeshFix(mesh.vertices.copy(), mesh.faces.copy())
        fixer.repair(joincomp=True, remove_smallest_components=False)
        repaired = trimesh.Trimesh(fixer.points, fixer.faces, process=True)
        if repaired.area < 0.5 * mesh.area or len(repaired.faces) < 0.5 * len(mesh.faces):
            raise RuntimeError("MeshFix removed more than half of the candidate surface")
        mesh = repaired
        meshfix_used = True
    trimesh.repair.fix_normals(mesh)
    after_repair = _metrics(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError(f"printable STL gate failed after repair: {after_repair}")

    scale = args.target_max_extent / float(max(mesh.extents))
    mesh.apply_scale(scale)
    low, high = mesh.bounds
    mesh.apply_translation((-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]))
    normalized = _metrics(mesh)
    temporary = output.with_suffix(output.suffix + ".tmp")
    mesh.export(temporary, file_type="stl")
    temporary.replace(output)
    reloaded = trimesh.load(output, force="mesh", process=True)
    final = _metrics(reloaded)
    if not reloaded.is_watertight or not reloaded.is_winding_consistent:
        output.unlink(missing_ok=True)
        raise RuntimeError(f"exported STL failed reload gate: {final}")
    report = {
        "schema_version": 1,
        "stage": "repair_and_export_printable_stl",
        "status": "succeeded",
        "input": str(source),
        "input_sha256": _hash(source),
        "output": str(output),
        "output_sha256": _hash(output),
        "transform": alignment,
        "normalization": {
            "target_max_extent": args.target_max_extent,
            "scale": scale,
            "output_frame": "OUTPUT_NORMALIZED",
            "units": "normalized",
        },
        "repair": {
            "degenerate_or_duplicate_faces_removed": faces_before_cleanup - faces_after_cleanup,
            "meshfix_used": meshfix_used,
            "smoothing_applied": False,
        },
        "before_native": before_native,
        "before_repair_colmap": before_repair,
        "after_repair_colmap": after_repair,
        "normalized": normalized,
        "final_reload": final,
    }
    report_path = output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--alignment-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-max-extent", type=float, default=1.0)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
