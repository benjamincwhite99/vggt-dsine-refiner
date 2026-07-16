"""Minimal binary PLY reader for persisted VGGT triangle meshes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


_PLY_DTYPES = {
    "char": "i1",
    "uchar": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "float": "<f4",
    "double": "<f8",
}


@dataclass(frozen=True)
class TriangleMesh:
    vertices: np.ndarray
    faces: np.ndarray
    vertex_normals: np.ndarray | None = None

    def validated(self) -> "TriangleMesh":
        vertices = np.asarray(self.vertices, dtype=np.float64)
        faces = np.asarray(self.faces, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape Nx3")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces must have shape Mx3")
        if not np.isfinite(vertices).all() or np.any((faces < 0) | (faces >= len(vertices))):
            raise ValueError("mesh contains invalid vertices or face indices")
        normals = None
        if self.vertex_normals is not None:
            normals = np.asarray(self.vertex_normals, dtype=np.float64)
            if normals.shape != vertices.shape:
                raise ValueError("vertex normals must align with vertices")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "vertex_normals", normals)
        return self


def load_binary_triangle_ply(path: str | Path) -> TriangleMesh:
    path = Path(path)
    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError("not a PLY file")
        vertex_count = face_count = None
        current_element = None
        vertex_properties: list[tuple[str, str]] = []
        face_list_types: tuple[str, str] | None = None
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("truncated PLY header")
            fields = line.decode("ascii").strip().split()
            if not fields:
                continue
            if fields[0] == "format" and fields[1] != "binary_little_endian":
                raise ValueError("only binary little-endian PLY is supported")
            if fields[0] == "element":
                current_element = fields[1]
                if current_element == "vertex":
                    vertex_count = int(fields[2])
                elif current_element == "face":
                    face_count = int(fields[2])
            elif fields[0] == "property" and current_element == "vertex":
                if fields[1] == "list":
                    raise ValueError("list-valued vertex properties are unsupported")
                vertex_properties.append((fields[2], fields[1]))
            elif fields[0] == "property" and current_element == "face" and fields[1] == "list":
                face_list_types = (fields[2], fields[3])
            elif fields[0] == "end_header":
                break
        if vertex_count is None or face_count is None or face_list_types is None:
            raise ValueError("PLY must contain vertex and face elements")
        try:
            vertex_dtype = np.dtype(
                [(name, _PLY_DTYPES[value_type]) for name, value_type in vertex_properties]
            )
            count_dtype = np.dtype(_PLY_DTYPES[face_list_types[0]])
            index_dtype = np.dtype(_PLY_DTYPES[face_list_types[1]])
        except KeyError as exc:
            raise ValueError(f"unsupported PLY scalar type: {exc.args[0]}") from exc
        vertices_raw = np.fromfile(handle, dtype=vertex_dtype, count=vertex_count)
        if len(vertices_raw) != vertex_count:
            raise ValueError("truncated PLY vertex data")
        vertices = np.column_stack([vertices_raw[name] for name in ("x", "y", "z")])
        normal_names = ("nx", "ny", "nz")
        normals = None
        if all(name in vertices_raw.dtype.names for name in normal_names):
            normals = np.column_stack([vertices_raw[name] for name in normal_names])

        # VGGT/Open3D meshes are triangular. Reading a packed structured array
        # avoids a Python loop over ~130k faces while still verifying every count.
        packed_dtype = np.dtype(
            [("count", count_dtype), ("indices", index_dtype, (3,))], align=False
        )
        faces_raw = np.fromfile(handle, dtype=packed_dtype, count=face_count)
        if len(faces_raw) != face_count or not np.all(faces_raw["count"] == 3):
            raise ValueError("PLY face data is truncated or contains non-triangles")
        faces = np.asarray(faces_raw["indices"], dtype=np.int64)
    return TriangleMesh(vertices, faces, normals).validated()
