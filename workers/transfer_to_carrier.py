"""Transfer only supported VGGT/DSINE residuals to a watertight print carrier."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _normalize(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 1e-12)


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
    area_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    result = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(result, faces[:, corner], area_normals)
    return _normalize(result)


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
    import trimesh

    carrier_path = args.carrier.resolve()
    carrier = trimesh.load(carrier_path, force="mesh", process=True)
    if not carrier.is_watertight or not carrier.is_winding_consistent:
        raise RuntimeError("the print carrier must already be watertight and winding-consistent")
    before = _metrics(carrier)
    with np.load(args.source_fit) as source:
        base_vertices = np.asarray(source["base_vertices"], dtype=np.float64)
        source_faces = np.asarray(source["faces"], dtype=np.int64)
        source_displacement = np.asarray(source["displacement"], dtype=np.float64)
        source_views = np.asarray(source["supporting_views"], dtype=np.int64)
    alignment = json.loads(args.alignment_report.read_text(encoding="utf-8"))["transform"]
    matrix = np.asarray(alignment["matrix"], dtype=np.float64)
    linear = matrix[:3, :3]
    translation = matrix[:3, 3]
    aligned = base_vertices @ linear.T + translation
    source_scale = args.target_max_extent / float(np.max(np.ptp(aligned, axis=0)))
    aligned *= source_scale
    low, high = aligned.min(axis=0), aligned.max(axis=0)
    aligned += np.array((-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]))
    similarity_scale = float(np.cbrt(abs(np.linalg.det(linear)))) * source_scale
    source_normals = _normalize(_vertex_normals(base_vertices, source_faces) @ linear.T)
    source_scalar = source_displacement * similarity_scale

    distances, nearest = cKDTree(aligned).query(carrier.vertices, k=1, workers=-1)
    carrier_normals = np.asarray(carrier.vertex_normals, dtype=np.float64)
    normal_dot = np.sum(source_normals[nearest] * carrier_normals, axis=-1)
    supported = (
        (distances <= args.max_match_distance)
        & (source_views[nearest] >= args.min_views)
        & (np.abs(normal_dot) >= args.min_normal_dot)
    )
    offsets = np.zeros(len(carrier.vertices), dtype=np.float64)
    offsets[supported] = source_scalar[nearest[supported]] * normal_dot[supported]
    offsets = np.clip(offsets, -args.max_displacement, args.max_displacement)

    if args.smoothing_iterations > 0 and supported.any():
        edges = np.asarray(carrier.edges_unique, dtype=np.int64)
        for _ in range(args.smoothing_iterations):
            totals = np.zeros(len(offsets))
            counts = np.zeros(len(offsets))
            np.add.at(totals, edges[:, 0], offsets[edges[:, 1]])
            np.add.at(totals, edges[:, 1], offsets[edges[:, 0]])
            np.add.at(counts, edges[:, 0], 1)
            np.add.at(counts, edges[:, 1], 1)
            means = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
            offsets[supported] = (
                (1 - args.smoothing_weight) * offsets[supported]
                + args.smoothing_weight * means[supported]
            )
            offsets[~supported] = 0.0
    carrier.vertices = carrier.vertices + carrier_normals * offsets[:, None]
    after = _metrics(carrier)
    if not carrier.is_watertight or not carrier.is_winding_consistent:
        raise RuntimeError("topology-preserving transfer unexpectedly broke the carrier gate")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    carrier.export(temporary, file_type="stl")
    temporary.replace(output)
    reloaded = trimesh.load(output, force="mesh", process=True)
    final = _metrics(reloaded)
    if not reloaded.is_watertight or not reloaded.is_winding_consistent:
        output.unlink(missing_ok=True)
        raise RuntimeError("reloaded carrier STL failed topology gate")
    values = np.abs(offsets[supported])
    report = {
        "schema_version": 1,
        "stage": "transfer_dsine_residual_to_print_carrier",
        "status": "succeeded",
        "carrier": str(carrier_path),
        "carrier_sha256": _hash(carrier_path),
        "source_fit": str(args.source_fit.resolve()),
        "output": str(output),
        "output_sha256": _hash(output),
        "settings": {
            "min_views": args.min_views,
            "max_match_distance": args.max_match_distance,
            "min_normal_dot": args.min_normal_dot,
            "max_displacement": args.max_displacement,
            "smoothing_iterations": args.smoothing_iterations,
            "smoothing_weight": args.smoothing_weight,
        },
        "mapping": {
            "supported_vertex_fraction": float(supported.mean()),
            "match_distance_p50": float(np.median(distances[supported])) if supported.any() else None,
            "match_distance_p95": float(np.quantile(distances[supported], 0.95)) if supported.any() else None,
            "displacement_abs_p50": float(np.median(values)) if len(values) else 0.0,
            "displacement_abs_p95": float(np.quantile(values, 0.95)) if len(values) else 0.0,
            "displacement_abs_max": float(values.max()) if len(values) else 0.0,
        },
        "before": before,
        "after": after,
        "final_reload": final,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carrier", type=Path, required=True)
    parser.add_argument("--source-fit", type=Path, required=True)
    parser.add_argument("--alignment-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-max-extent", type=float, default=1.0)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--max-match-distance", type=float, default=0.02)
    parser.add_argument("--min-normal-dot", type=float, default=0.5)
    parser.add_argument("--max-displacement", type=float, default=0.005)
    parser.add_argument("--smoothing-iterations", type=int, default=2)
    parser.add_argument("--smoothing-weight", type=float, default=0.2)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
