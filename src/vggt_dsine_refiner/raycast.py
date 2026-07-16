"""Deterministic perspective-correct mesh rasterization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import Camera
from .geometry import normalize_vectors
from .mesh_io import TriangleMesh


@dataclass(frozen=True)
class RayHitBuffer:
    depth: np.ndarray
    face_id: np.ndarray
    barycentric: np.ndarray
    positions_world: np.ndarray
    normals_camera: np.ndarray

    @property
    def valid_mask(self) -> np.ndarray:
        return self.face_id >= 0


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
    return normalize_vectors(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    )


def render_exact_ray_hits(mesh: TriangleMesh, camera: Camera) -> RayHitBuffer:
    """Rasterize exact world hits using perspective-correct barycentrics."""

    mesh = mesh.validated()
    camera = camera.validated()
    uv, vertex_depth, projected_valid = camera.project(mesh.vertices)
    height, width = camera.height, camera.width
    depth = np.full((height, width), np.inf, dtype=np.float64)
    face_id = np.full((height, width), -1, dtype=np.int32)
    barycentric = np.zeros((height, width, 3), dtype=np.float64)
    positions = np.zeros((height, width, 3), dtype=np.float64)
    normals_camera = np.zeros((height, width, 3), dtype=np.float64)
    normals_world = _face_normals(mesh.vertices, mesh.faces)
    face_normals_camera = normals_world @ camera.rotation_world_to_camera.T

    for face_index, vertex_ids in enumerate(mesh.faces):
        if not projected_valid[vertex_ids].all():
            continue
        projected = uv[vertex_ids]
        x0 = max(0, int(np.floor(projected[:, 0].min())))
        x1 = min(width - 1, int(np.ceil(projected[:, 0].max())))
        y0 = max(0, int(np.floor(projected[:, 1].min())))
        y1 = min(height - 1, int(np.ceil(projected[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        denominator = (
            (projected[1, 1] - projected[2, 1]) * (projected[0, 0] - projected[2, 0])
            + (projected[2, 0] - projected[1, 0]) * (projected[0, 1] - projected[2, 1])
        )
        if abs(denominator) < 1e-12:
            continue
        xs, ys = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float64) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float64) + 0.5,
        )
        alpha = (
            (projected[1, 1] - projected[2, 1]) * (xs - projected[2, 0])
            + (projected[2, 0] - projected[1, 0]) * (ys - projected[2, 1])
        ) / denominator
        beta = (
            (projected[2, 1] - projected[0, 1]) * (xs - projected[2, 0])
            + (projected[0, 0] - projected[2, 0]) * (ys - projected[2, 1])
        ) / denominator
        gamma = 1.0 - alpha - beta
        inside = (alpha >= -1e-8) & (beta >= -1e-8) & (gamma >= -1e-8)
        if not inside.any():
            continue
        screen_weights = np.stack((alpha, beta, gamma), axis=-1)
        inverse_depth_weight = screen_weights / vertex_depth[vertex_ids]
        inverse_depth_sum = inverse_depth_weight.sum(axis=-1)
        valid = inside & (inverse_depth_sum > 0)
        candidate_depth = np.divide(
            1.0,
            inverse_depth_sum,
            out=np.full_like(inverse_depth_sum, np.inf),
            where=valid,
        )
        depth_region = depth[y0 : y1 + 1, x0 : x1 + 1]
        update = valid & (candidate_depth < depth_region)
        if not update.any():
            continue
        corrected = np.divide(
            inverse_depth_weight,
            inverse_depth_sum[..., None],
            out=np.zeros_like(inverse_depth_weight),
            where=inverse_depth_sum[..., None] > 0,
        )
        depth_region[update] = candidate_depth[update]
        face_id[y0 : y1 + 1, x0 : x1 + 1][update] = face_index
        barycentric[y0 : y1 + 1, x0 : x1 + 1][update] = corrected[update]
        hit_positions = corrected @ mesh.vertices[vertex_ids]
        positions[y0 : y1 + 1, x0 : x1 + 1][update] = hit_positions[update]
        normals_camera[y0 : y1 + 1, x0 : x1 + 1][update] = face_normals_camera[face_index]
    depth[face_id < 0] = 0.0
    return RayHitBuffer(depth, face_id, barycentric, positions, normals_camera)


def render_tensor_ray_hits(mesh: TriangleMesh, camera: Camera) -> RayHitBuffer:
    """Raycast the same buffers with Open3D's accelerated tensor scene."""

    import open3d as o3d

    mesh = mesh.validated()
    camera = camera.validated()
    legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices),
        o3d.utility.Vector3iVector(mesh.faces),
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))

    rows, columns = np.indices((camera.height, camera.width), dtype=np.float64)
    directions_camera = np.stack(
        (
            (columns + 0.5 - camera.intrinsic[0, 2]) / camera.intrinsic[0, 0],
            (rows + 0.5 - camera.intrinsic[1, 2]) / camera.intrinsic[1, 1],
            np.ones_like(columns),
        ),
        axis=-1,
    )
    directions_world = directions_camera @ camera.rotation_world_to_camera
    rotation = camera.world_to_camera[:3, :3]
    translation = camera.world_to_camera[:3, 3]
    camera_center = -translation @ rotation
    origins = np.broadcast_to(camera_center, directions_world.shape)
    rays = np.concatenate((origins, directions_world), axis=-1).astype(np.float32)
    hits = scene.cast_rays(o3d.core.Tensor(rays))

    t_hit = hits["t_hit"].numpy().astype(np.float64)
    primitive_ids = hits["primitive_ids"].numpy().astype(np.int64)
    valid = np.isfinite(t_hit) & (primitive_ids >= 0) & (primitive_ids < len(mesh.faces))
    face_id = np.full((camera.height, camera.width), -1, dtype=np.int32)
    face_id[valid] = primitive_ids[valid].astype(np.int32)
    depth = np.zeros_like(t_hit)
    depth[valid] = t_hit[valid]

    positions = np.zeros((*t_hit.shape, 3), dtype=np.float64)
    positions[valid] = origins[valid] + t_hit[valid, None] * directions_world[valid]
    primitive_uvs = hits["primitive_uvs"].numpy().astype(np.float64)
    barycentric = np.zeros((*t_hit.shape, 3), dtype=np.float64)
    barycentric[..., 1:] = primitive_uvs
    barycentric[..., 0] = 1.0 - primitive_uvs.sum(axis=-1)
    barycentric[~valid] = 0.0

    normals_world = hits["primitive_normals"].numpy().astype(np.float64)
    normals_camera = normals_world @ camera.rotation_world_to_camera.T
    normals_camera[~valid] = 0.0
    return RayHitBuffer(depth, face_id, barycentric, positions, normals_camera)
