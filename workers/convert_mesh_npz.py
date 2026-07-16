"""Convert a mesh artifact into the prototype's indexed NPZ format."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mesh = trimesh.load(args.mesh, force="mesh", process=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int32),
    )
    print(
        {
            "output": str(args.output.resolve()),
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.faces)),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
