"""Deterministic same-camera grayscale renderer for candidate comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from vggt_dsine_refiner.contracts import Camera
from vggt_dsine_refiner.mesh_io import TriangleMesh
from vggt_dsine_refiner.raycast import render_exact_ray_hits


def load_mesh(path: Path) -> TriangleMesh:
    if path.suffix.lower() == ".npz":
        with np.load(path) as payload:
            return TriangleMesh(payload["vertices"], payload["faces"]).validated()
    import trimesh

    loaded = trimesh.load(path, force="mesh", process=True)
    return TriangleMesh(np.asarray(loaded.vertices), np.asarray(loaded.faces)).validated()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--view-axis", choices=("x", "y", "z"), default="z")
    args = parser.parse_args()
    mesh = load_mesh(args.mesh)
    low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    center = 0.5 * (low + high)
    directions = {
        "x": np.array((-1.0, 0.0, 0.0)),
        "y": np.array((0.0, -1.0, 0.0)),
        "z": np.array((0.0, 0.0, -1.0)),
    }
    world_up = (
        np.array((0.0, 1.0, 0.0))
        if args.view_axis == "z"
        else np.array((0.0, 0.0, 1.0))
    )
    forward = directions[args.view_axis]
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward))
    centered = mesh.vertices - center
    camera_plane = centered @ rotation[:2].T
    plane_extent = np.ptp(camera_plane, axis=0)
    distance = 2.5 * float(max(high - low))
    focal = 0.82 * args.size * distance / max(float(plane_extent.max()), 1e-6)
    camera_center = center - forward * distance
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation
    extrinsic[:3, 3] = -rotation @ camera_center
    intrinsic = np.array(
        [[focal, 0.0, args.size / 2], [0.0, focal, args.size / 2], [0.0, 0.0, 1.0]]
    )
    camera = Camera("evaluation", args.size, args.size, intrinsic, extrinsic).validated()
    rendered = render_exact_ray_hits(mesh, camera)
    valid = rendered.valid_mask
    light = np.array((-0.35, -0.45, -1.0))
    light /= np.linalg.norm(light)
    diffuse = np.abs(np.sum(rendered.normals_camera * light, axis=-1))
    shade = 0.25 + 0.7 * diffuse
    if valid.any():
        depth = rendered.depth[valid]
        depth_relief = (np.median(depth) - rendered.depth) / max(np.ptp(depth), 1e-8)
        shade += 0.08 * np.clip(depth_relief, -1, 1)
    image = np.full((args.size, args.size, 3), 248, dtype=np.uint8)
    gray = np.clip(shade * 255, 0, 255).astype(np.uint8)
    image[valid] = np.stack((gray[valid], gray[valid], gray[valid]), axis=-1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(args.output)
    print({"output": str(args.output.resolve()), "visible_pixels": int(valid.sum())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
