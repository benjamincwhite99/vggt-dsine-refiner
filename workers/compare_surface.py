"""Compare a VGGT-native candidate to the HQ surface through camera alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_camera_paths import align_similarity, camera_center
from vggt_dsine_refiner.persisted_vggt import PersistedVggtRun


def _largest(mesh):
    pieces = list(mesh.split(only_watertight=False))
    return max(pieces, key=lambda item: item.area) if pieces else mesh


def _sample(mesh, count: int, seed: int) -> np.ndarray:
    import trimesh

    state = np.random.get_state()
    np.random.seed(seed)
    try:
        points, _ = trimesh.sample.sample_surface(mesh, count)
    finally:
        np.random.set_state(state)
    return points


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envelope", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200_000)
    args = parser.parse_args()
    import pycolmap
    from scipy.spatial import cKDTree
    import trimesh

    run = PersistedVggtRun.load(args.envelope)
    reconstruction = pycolmap.Reconstruction(str(args.reference_model.resolve()))
    reference = {}
    for image in reconstruction.images.values():
        transform = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        matrix = np.eye(4)
        matrix[:3] = transform.matrix()
        reference[image.name] = matrix
    common = [frame for frame in run.frames if frame.frame_name in reference]
    source_centers = np.stack([camera_center(frame.camera.world_to_camera) for frame in common])
    target_centers = np.stack([camera_center(reference[frame.frame_name]) for frame in common])
    rotation, scale, translation = align_similarity(source_centers, target_centers)

    candidate = _largest(trimesh.load(args.candidate, force="mesh", process=True))
    baseline = _largest(trimesh.load(args.baseline, force="mesh", process=True))
    candidate.vertices = scale * np.asarray(candidate.vertices) @ rotation + translation
    candidate.remove_unreferenced_vertices()
    diagonal = float(np.linalg.norm(baseline.extents))
    candidate_points = _sample(candidate, args.samples, 17)
    baseline_points = _sample(baseline, args.samples, 23)
    candidate_to_baseline = cKDTree(baseline_points).query(candidate_points, workers=-1)[0]
    baseline_to_candidate = cKDTree(candidate_points).query(baseline_points, workers=-1)[0]

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    baseline_scale = 1.0 / float(max(baseline.extents))
    baseline_bounds = baseline.bounds.copy()
    shift = np.array(
        [
            -(baseline_bounds[0, 0] + baseline_bounds[1, 0]) / 2,
            -(baseline_bounds[0, 1] + baseline_bounds[1, 1]) / 2,
            -baseline_bounds[0, 2],
        ]
    )
    for name, mesh in (("candidate_aligned", candidate), ("baseline", baseline)):
        vertices = (np.asarray(mesh.vertices) + shift) * baseline_scale
        np.savez_compressed(
            output / f"{name}.npz",
            vertices=vertices.astype(np.float32),
            faces=np.asarray(mesh.faces, dtype=np.int32),
        )
    report = {
        "alignment": {
            "common_cameras": len(common),
            "scale": scale,
            "rotation": rotation.tolist(),
            "translation": translation.tolist(),
        },
        "baseline": {
            "vertices": int(len(baseline.vertices)),
            "triangles": int(len(baseline.faces)),
            "extents": baseline.extents.tolist(),
            "diagonal": diagonal,
        },
        "candidate": {
            "vertices": int(len(candidate.vertices)),
            "triangles": int(len(candidate.faces)),
            "extents": candidate.extents.tolist(),
        },
        "surface_distance_fraction_baseline_diagonal": {
            "candidate_to_baseline_p50": float(np.median(candidate_to_baseline) / diagonal),
            "candidate_to_baseline_p95": float(np.quantile(candidate_to_baseline, 0.95) / diagonal),
            "baseline_to_candidate_p50": float(np.median(baseline_to_candidate) / diagonal),
            "baseline_to_candidate_p95": float(np.quantile(baseline_to_candidate, 0.95) / diagonal),
            "symmetric_mean": float(
                (candidate_to_baseline.mean() + baseline_to_candidate.mean()) / (2 * diagonal)
            ),
        },
        "artifacts": {
            "candidate_aligned": str(output / "candidate_aligned.npz"),
            "baseline": str(output / "baseline.npz"),
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
