"""Diagnostic similarity-aligned comparison of VGGT and reference cameras."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vggt_dsine_refiner.persisted_vggt import PersistedVggtRun


def camera_center(world_to_camera: np.ndarray) -> np.ndarray:
    rotation = world_to_camera[:3, :3]
    translation = world_to_camera[:3, 3]
    return -rotation.T @ translation


def optical_axis(world_to_camera: np.ndarray) -> np.ndarray:
    return np.array([0.0, 0.0, 1.0]) @ world_to_camera[:3, :3]


def align_similarity(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    centered_source = source - source_mean
    centered_target = target - target_mean
    covariance = centered_source.T @ centered_target
    left, singular, right = np.linalg.svd(covariance)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    scale = float(singular.sum() / np.sum(centered_source**2))
    translation = target_mean - scale * source_mean @ rotation
    return rotation, scale, translation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envelope", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    args = parser.parse_args()
    import pycolmap

    run = PersistedVggtRun.load(args.envelope)
    reconstruction = pycolmap.Reconstruction(str(args.reference_model.resolve()))
    reference = {}
    for image in reconstruction.images.values():
        transform = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        matrix = np.eye(4)
        matrix[:3] = transform.matrix()
        reference[image.name] = matrix
    common = [frame for frame in run.frames if frame.frame_name in reference]
    if len(common) < 3:
        raise RuntimeError("fewer than three common VGGT/reference cameras")
    source_centers = np.stack([camera_center(frame.camera.world_to_camera) for frame in common])
    target_centers = np.stack([camera_center(reference[frame.frame_name]) for frame in common])
    rotation, scale, translation = align_similarity(source_centers, target_centers)
    aligned = scale * source_centers @ rotation + translation
    errors = np.linalg.norm(aligned - target_centers, axis=-1)
    path_extent = float(np.linalg.norm(np.ptp(target_centers, axis=0)))
    angles = []
    per_frame = []
    for frame, source_center, target_center, error in zip(
        common,
        aligned,
        target_centers,
        errors,
    ):
        source_axis = optical_axis(frame.camera.world_to_camera) @ rotation
        target_axis = optical_axis(reference[frame.frame_name])
        cosine = np.clip(
            np.dot(source_axis, target_axis)
            / (np.linalg.norm(source_axis) * np.linalg.norm(target_axis)),
            -1,
            1,
        )
        angle = float(np.degrees(np.arccos(cosine)))
        angles.append(angle)
        per_frame.append(
            {
                "frame_name": frame.frame_name,
                "center_error": float(error),
                "center_error_fraction_path": float(error / path_extent),
                "optical_axis_error_degrees": angle,
                "aligned_vggt_center": source_center.tolist(),
                "reference_center": target_center.tolist(),
            }
        )
    report = {
        "common_frames": len(common),
        "similarity_scale": scale,
        "path_extent": path_extent,
        "center_error_p50": float(np.median(errors)),
        "center_error_p95": float(np.quantile(errors, 0.95)),
        "center_error_fraction_path_p50": float(np.median(errors) / path_extent),
        "center_error_fraction_path_p95": float(np.quantile(errors, 0.95) / path_extent),
        "optical_axis_error_degrees_p50": float(np.median(angles)),
        "optical_axis_error_degrees_p95": float(np.quantile(angles, 0.95)),
        "frames": per_frame,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
