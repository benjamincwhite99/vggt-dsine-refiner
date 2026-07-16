"""Command line entry point for inspectable prototype stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .mesh_fit import fit_subdivided_displacements, topology_counts, write_binary_stl
from .mesh_io import load_binary_triangle_ply
from .oriented_carrier import build_oriented_carrier
from .persisted_vggt import PersistedVggtRun
from .raycast import render_exact_ray_hits, render_tensor_ray_hits
from .refinement import refine_view_from_normals
from .vggt_carrier import build_vggt_carrier, warp_image_to_model_grid
from .visual_hull import build_visual_hull


def _import_vggt(args: argparse.Namespace) -> int:
    run = PersistedVggtRun.load(args.envelope)
    output = run.write_manifest(args.output, args.source_video)
    print(
        json.dumps(
            {
                "status": "succeeded",
                "stage": "import_vggt",
                "frames": len(run.frames),
                "model_grid": [run.model_height, run.model_width],
                "manifest": str(output),
            },
            indent=2,
        )
    )
    return 0


def _render_vggt(args: argparse.Namespace) -> int:
    run = PersistedVggtRun.load(args.envelope)
    mesh_path = args.mesh_path.resolve() if args.mesh_path else run.mesh_path
    mesh = load_binary_triangle_ply(mesh_path)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = run.frames[: args.max_frames] if args.max_frames else run.frames
    reports = []
    render = render_tensor_ray_hits if args.raycaster == "tensor" else render_exact_ray_hits
    for frame in frames:
        stem = Path(frame.frame_name).stem
        artifact_path = output_dir / f"{stem}.npz"
        report_path = output_dir / f"{stem}.json"
        if args.resume and artifact_path.is_file() and report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            required = {"frame_name", "depth_abs_p50", "depth_abs_p95", "artifact"}
            if required.issubset(report):
                reports.append(report)
                print(json.dumps({"frame": frame.frame_name, "status": "reused"}))
                continue
        started = time.monotonic()
        hit = render(mesh, frame.camera)
        np.savez_compressed(
            artifact_path,
            depth=hit.depth.astype(np.float32),
            face_id=hit.face_id,
            barycentric=hit.barycentric.astype(np.float32),
            positions_world=hit.positions_world.astype(np.float32),
            normals_camera=hit.normals_camera.astype(np.float32),
        )
        predicted_depth = np.load(frame.depth_path, mmap_mode="r")
        overlap = hit.valid_mask & np.isfinite(predicted_depth) & (predicted_depth > 0)
        absolute = np.abs(hit.depth[overlap] - predicted_depth[overlap])
        report = {
            "frame_name": frame.frame_name,
            "status": "succeeded",
            "elapsed_seconds": time.monotonic() - started,
            "render_valid_fraction": float(hit.valid_mask.mean()),
            "overlap_fraction": float(overlap.mean()),
            "depth_abs_p50": float(np.median(absolute)) if len(absolute) else None,
            "depth_abs_p95": float(np.quantile(absolute, 0.95)) if len(absolute) else None,
            "artifact": str(artifact_path),
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        reports.append(report)
        print(json.dumps({"frame": frame.frame_name, "status": "succeeded"}))
    index = {
        "schema_version": 1,
        "stage": "render_vggt_ray_hits",
        "coordinate_frame": "VGGT_NATIVE",
        "frame_count": len(reports),
        "mesh_path": str(mesh_path),
        "raycaster": args.raycaster,
        "frames": reports,
    }
    index_path = output_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "succeeded", "index": str(index_path)}, indent=2))
    return 0


def _prepare_dsine(args: argparse.Namespace) -> int:
    run = PersistedVggtRun.load(args.envelope)
    output_dir = args.output_dir.resolve()
    image_dir = output_dir / "images"
    intrinsic_dir = output_dir / "intrinsics"
    image_dir.mkdir(parents=True, exist_ok=True)
    intrinsic_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for frame in run.frames:
        stem = Path(frame.frame_name).stem
        image_path = image_dir / f"{stem}.png"
        intrinsic_path = intrinsic_dir / f"{stem}.txt"
        with Image.open(frame.image_path) as source:
            warp_image_to_model_grid(
                source,
                frame.square_pad_coords,
                run.model_height,
                run.model_width,
            ).save(image_path)
        intrinsic = frame.camera.intrinsic
        intrinsic_path.write_text(
            "{:.12g} {:.12g} {:.12g} {:.12g}\n".format(
                intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
            ),
            encoding="utf-8",
        )
        frames.append(
            {
                "frame_name": frame.frame_name,
                "image_path": str(image_path),
                "intrinsic_path": str(intrinsic_path),
                "intrinsic": intrinsic.tolist(),
                "output_normal_path": str(output_dir / "normals" / f"{stem}.npy"),
            }
        )
    index = {
        "schema_version": 1,
        "stage": "prepare_dsine_inputs",
        "model_grid": [run.model_height, run.model_width],
        "camera_convention": "OPENCV_RIGHT_DOWN_FORWARD",
        "frame_count": len(frames),
        "frames": frames,
    }
    index_path = output_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "succeeded", "index": str(index_path)}, indent=2))
    return 0


def _integrate_dsine(args: argparse.Namespace) -> int:
    run = PersistedVggtRun.load(args.envelope)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for frame in run.frames:
        stem = Path(frame.frame_name).stem
        normal_path = args.normals_dir.resolve() / f"{stem}.npy"
        hit_path = args.ray_hits_dir.resolve() / f"{stem}.npz"
        if not normal_path.is_file():
            raise FileNotFoundError(f"missing DSINE normal map: {normal_path}")
        if not hit_path.is_file():
            raise FileNotFoundError(f"missing VGGT ray-hit artifact: {hit_path}")
        normals = np.load(normal_path)
        with np.load(hit_path) as hits:
            result = refine_view_from_normals(
                frame.camera,
                normals,
                hits["depth"],
                hits["positions_world"],
                hits["normals_camera"],
                hits["face_id"] >= 0,
                erosion_radius=args.erosion_radius,
                anchor_weight=args.anchor_weight,
                angular_scale_degrees=args.angular_scale_degrees,
            )
            face_id = hits["face_id"].copy()
            barycentric = hits["barycentric"].copy()
        artifact_path = output_dir / f"{stem}.npz"
        np.savez_compressed(
            artifact_path,
            face_id=face_id,
            barycentric=barycentric.astype(np.float32),
            valid_mask=result.integration.valid_mask,
            integrated_depth=result.integration.depth.astype(np.float32),
            log_depth_residual=result.integration.log_depth_residual.astype(np.float32),
            normals_camera=result.normals_camera.astype(np.float32),
            normals_world=result.normals_world.astype(np.float32),
            confidence=result.confidence.astype(np.float32),
            positions_world=result.positions_world.astype(np.float32),
            displacement_world=result.displacement_world.astype(np.float32),
            normal_displacement=result.normal_displacement.astype(np.float32),
            angular_difference_degrees=result.angular_difference_degrees.astype(np.float32),
        )
        valid = result.integration.valid_mask
        displacement = np.abs(result.normal_displacement[valid])
        angle = result.angular_difference_degrees[valid]
        report = {
            "frame_name": frame.frame_name,
            "status": "succeeded",
            "valid_pixels": int(valid.sum()),
            "sign": result.sign,
            "sign_agreement": result.sign_agreement,
            "angle_p50_degrees": float(np.median(angle)),
            "angle_p95_degrees": float(np.quantile(angle, 0.95)),
            "normal_displacement_abs_p50": float(np.median(displacement)),
            "normal_displacement_abs_p95": float(np.quantile(displacement, 0.95)),
            "solver_iterations": result.integration.solver_iterations,
            "solver_residual_norm": result.integration.solver_residual_norm,
            "artifact": str(artifact_path),
        }
        reports.append(report)
        (output_dir / f"{stem}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report), flush=True)
    index = {
        "schema_version": 1,
        "stage": "integrate_dsine_normals",
        "coordinate_frame": "VGGT_NATIVE",
        "frame_count": len(reports),
        "settings": {
            "erosion_radius": args.erosion_radius,
            "anchor_weight": args.anchor_weight,
            "angular_scale_degrees": args.angular_scale_degrees,
        },
        "frames": reports,
    }
    index_path = output_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "succeeded", "index": str(index_path)}, indent=2))
    return 0


def _fit_mesh(args: argparse.Namespace) -> int:
    run = PersistedVggtRun.load(args.envelope)
    mesh_path = args.mesh_path.resolve() if args.mesh_path else run.mesh_path
    mesh = load_binary_triangle_ply(mesh_path)
    observations_dir = args.observations_dir.resolve()
    paths = [observations_dir / f"{Path(frame.frame_name).stem}.npz" for frame in run.frames]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing integrated observations: {missing}")
    result = fit_subdivided_displacements(
        mesh,
        paths,
        min_views=args.min_views,
        max_displacement_fraction=args.max_displacement_fraction,
        smoothing_iterations=args.smoothing_iterations,
        smoothing_weight=args.smoothing_weight,
    )
    output = write_binary_stl(args.output, result.mesh)
    indexed_path = output.with_suffix(".npz")
    np.savez_compressed(
        indexed_path,
        base_vertices=result.base_vertices.astype(np.float32),
        fitted_vertices=result.mesh.vertices.astype(np.float32),
        faces=result.mesh.faces.astype(np.int32),
        displacement=result.displacement.astype(np.float32),
        supporting_views=result.supporting_views.astype(np.int16),
    )
    supported = result.supporting_views >= args.min_views
    report = {
        "schema_version": 1,
        "stage": "fit_subdivided_mesh",
        "status": "succeeded",
        "coordinate_frame": "VGGT_NATIVE",
        "source_mesh": str(mesh_path),
        "output_stl": str(output),
        "indexed_fit": str(indexed_path),
        "topology": topology_counts(result.mesh),
        "settings": {
            "min_views": args.min_views,
            "max_displacement_fraction": args.max_displacement_fraction,
            "smoothing_iterations": args.smoothing_iterations,
            "smoothing_weight": args.smoothing_weight,
        },
        "supported_vertex_fraction": float(supported.mean()),
        "max_displacement_native_units": result.max_displacement,
        "applied_displacement_abs_p50": (
            float(np.median(np.abs(result.displacement[supported]))) if supported.any() else 0.0
        ),
        "applied_displacement_abs_p95": (
            float(np.quantile(np.abs(result.displacement[supported]), 0.95))
            if supported.any()
            else 0.0
        ),
    }
    report_path = output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _build_vggt_carrier(args: argparse.Namespace) -> int:
    run = PersistedVggtRun.load(args.envelope)
    result = build_vggt_carrier(
        run,
        args.masks_dir,
        confidence_threshold=args.confidence_threshold,
        voxels_across_diagonal=args.voxels_across_diagonal,
        sdf_trunc_multiplier=args.sdf_trunc_multiplier,
        mask_erode_px=args.mask_erode_px,
        min_component_area_fraction=args.min_component_area_fraction,
        consistency_min_views=args.consistency_min_views,
        consistency_tolerance_fraction=args.consistency_tolerance_fraction,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "carrier_raw.ply"
    printable_path = output_dir / "carrier_printable.stl"
    indexed_path = output_dir / "carrier_printable.npz"
    import open3d as o3d

    raw_o3d = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(result.raw_mesh.vertices),
        o3d.utility.Vector3iVector(result.raw_mesh.faces),
    )
    if not o3d.io.write_triangle_mesh(str(raw_path), raw_o3d):
        raise RuntimeError("failed to write raw VGGT carrier")
    from .mesh_fit import write_binary_stl

    write_binary_stl(printable_path, result.printable_mesh)
    np.savez_compressed(
        indexed_path,
        vertices=result.printable_mesh.vertices.astype(np.float32),
        faces=result.printable_mesh.faces.astype(np.int32),
    )
    report = dict(result.report)
    report["artifacts"] = {
        "raw_mesh": str(raw_path),
        "printable_stl": str(printable_path),
        "indexed_mesh": str(indexed_path),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _build_oriented_carrier(args: argparse.Namespace) -> int:
    run = PersistedVggtRun.load(args.envelope)
    result = build_oriented_carrier(
        run,
        args.masks_dir,
        args.normals_dir,
        depth_observations_dir=args.depth_observations_dir,
        confidence_threshold=args.confidence_threshold,
        mask_erode_px=args.mask_erode_px,
        depth_median_size=args.depth_median_size,
        point_voxels_across_diagonal=args.point_voxels_across_diagonal,
        poisson_depth=args.poisson_depth,
        poisson_scale=args.poisson_scale,
        density_trim_quantile=args.density_trim_quantile,
        outlier_std_ratio=args.outlier_std_ratio,
        normal_source=args.normal_source,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    points_path = output_dir / "oriented_points.npz"
    raw_path = output_dir / "carrier_raw.ply"
    repaired_path = output_dir / "carrier_repaired_native.ply"
    printable_path = output_dir / "carrier_printable.stl"
    indexed_path = output_dir / "carrier_printable.npz"
    np.savez_compressed(
        points_path,
        points=result.point_cloud.astype(np.float32),
        normals=result.point_normals.astype(np.float32),
    )
    import open3d as o3d

    raw_o3d = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(result.raw_mesh.vertices),
        o3d.utility.Vector3iVector(result.raw_mesh.faces),
    )
    if not o3d.io.write_triangle_mesh(str(raw_path), raw_o3d):
        raise RuntimeError("failed to write oriented raw carrier")
    repaired_o3d = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(result.repaired_mesh.vertices),
        o3d.utility.Vector3iVector(result.repaired_mesh.faces),
    )
    if not o3d.io.write_triangle_mesh(str(repaired_path), repaired_o3d):
        raise RuntimeError("failed to write repaired native carrier")
    from .mesh_fit import write_binary_stl

    write_binary_stl(printable_path, result.printable_mesh)
    np.savez_compressed(
        indexed_path,
        vertices=result.printable_mesh.vertices.astype(np.float32),
        faces=result.printable_mesh.faces.astype(np.int32),
    )
    report = dict(result.report)
    report["artifacts"] = {
        "oriented_points": str(points_path),
        "raw_mesh": str(raw_path),
        "repaired_native_mesh": str(repaired_path),
        "printable_stl": str(printable_path),
        "indexed_mesh": str(indexed_path),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _build_visual_hull(args: argparse.Namespace) -> int:
    run = PersistedVggtRun.load(args.envelope)
    result = build_visual_hull(
        run,
        args.masks_dir,
        voxels_longest=args.voxels_longest,
        mask_dilate_px=args.mask_dilate_px,
        allowed_contradictions=args.allowed_contradictions,
        bounds_padding_fraction=args.bounds_padding_fraction,
        smoothing_iterations=args.smoothing_iterations,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "carrier_raw.npz"
    printable_path = output_dir / "carrier_printable.stl"
    indexed_path = output_dir / "carrier_printable.npz"
    np.savez_compressed(
        raw_path,
        vertices=result.raw_mesh.vertices.astype(np.float32),
        faces=result.raw_mesh.faces.astype(np.int32),
    )
    from .mesh_fit import write_binary_stl

    write_binary_stl(printable_path, result.printable_mesh)
    np.savez_compressed(
        indexed_path,
        vertices=result.printable_mesh.vertices.astype(np.float32),
        faces=result.printable_mesh.faces.astype(np.int32),
    )
    report = dict(result.report)
    report["artifacts"] = {
        "raw_mesh": str(raw_path),
        "printable_stl": str(printable_path),
        "indexed_mesh": str(indexed_path),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vggt-dsine-refiner")
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser(
        "import-vggt", help="validate and manifest a persisted VGGT envelope"
    )
    importer.add_argument("--envelope", type=Path, required=True)
    importer.add_argument("--source-video", type=Path)
    importer.add_argument("--output", type=Path, required=True)
    importer.set_defaults(handler=_import_vggt)
    renderer = commands.add_parser(
        "render-vggt", help="render exact ray-hit buffers for a persisted VGGT envelope"
    )
    renderer.add_argument("--envelope", type=Path, required=True)
    renderer.add_argument("--mesh-path", type=Path)
    renderer.add_argument("--raycaster", choices=("exact", "tensor"), default="exact")
    renderer.add_argument("--output-dir", type=Path, required=True)
    renderer.add_argument("--max-frames", type=int)
    renderer.add_argument("--resume", action="store_true")
    renderer.set_defaults(handler=_render_vggt)
    preparer = commands.add_parser(
        "prepare-dsine", help="resize persisted VGGT images and write exact DSINE intrinsics"
    )
    preparer.add_argument("--envelope", type=Path, required=True)
    preparer.add_argument("--output-dir", type=Path, required=True)
    preparer.set_defaults(handler=_prepare_dsine)
    integrator = commands.add_parser(
        "integrate-dsine",
        help="integrate DSINE float normal maps into anchored 3D observations",
    )
    integrator.add_argument("--envelope", type=Path, required=True)
    integrator.add_argument("--normals-dir", type=Path, required=True)
    integrator.add_argument("--ray-hits-dir", type=Path, required=True)
    integrator.add_argument("--output-dir", type=Path, required=True)
    integrator.add_argument("--erosion-radius", type=int, default=2)
    integrator.add_argument("--anchor-weight", type=float, default=0.05)
    integrator.add_argument("--angular-scale-degrees", type=float, default=45.0)
    integrator.set_defaults(handler=_integrate_dsine)
    fitter = commands.add_parser(
        "fit-mesh",
        help="fuse integrated observations onto a bounded one-level mesh subdivision",
    )
    fitter.add_argument("--envelope", type=Path, required=True)
    fitter.add_argument("--mesh-path", type=Path)
    fitter.add_argument("--observations-dir", type=Path, required=True)
    fitter.add_argument("--output", type=Path, required=True)
    fitter.add_argument("--min-views", type=int, default=2)
    fitter.add_argument("--max-displacement-fraction", type=float, default=0.01)
    fitter.add_argument("--smoothing-iterations", type=int, default=2)
    fitter.add_argument("--smoothing-weight", type=float, default=0.2)
    fitter.set_defaults(handler=_fit_mesh)
    carrier = commands.add_parser(
        "build-vggt-carrier",
        help="build a watertight COLMAP-free carrier from masked VGGT depths",
    )
    carrier.add_argument("--envelope", type=Path, required=True)
    carrier.add_argument("--masks-dir", type=Path, required=True)
    carrier.add_argument("--output-dir", type=Path, required=True)
    carrier.add_argument("--confidence-threshold", type=float, default=1.0)
    carrier.add_argument("--voxels-across-diagonal", type=int, default=768)
    carrier.add_argument("--sdf-trunc-multiplier", type=float, default=4.0)
    carrier.add_argument("--mask-erode-px", type=int, default=1)
    carrier.add_argument("--min-component-area-fraction", type=float, default=0.002)
    carrier.add_argument("--consistency-min-views", type=int, default=0)
    carrier.add_argument("--consistency-tolerance-fraction", type=float, default=0.02)
    carrier.set_defaults(handler=_build_vggt_carrier)
    oriented = commands.add_parser(
        "build-oriented-carrier",
        help="build a watertight COLMAP-free carrier from VGGT points and DSINE normals",
    )
    oriented.add_argument("--envelope", type=Path, required=True)
    oriented.add_argument("--masks-dir", type=Path, required=True)
    oriented.add_argument("--normals-dir", type=Path, required=True)
    oriented.add_argument("--normal-source", choices=("dsine", "depth"), default="dsine")
    oriented.add_argument("--depth-observations-dir", type=Path)
    oriented.add_argument("--output-dir", type=Path, required=True)
    oriented.add_argument("--confidence-threshold", type=float, default=3.0)
    oriented.add_argument("--mask-erode-px", type=int, default=2)
    oriented.add_argument("--depth-median-size", type=int, default=5)
    oriented.add_argument("--point-voxels-across-diagonal", type=int, default=256)
    oriented.add_argument("--poisson-depth", type=int, default=10)
    oriented.add_argument("--poisson-scale", type=float, default=1.05)
    oriented.add_argument("--density-trim-quantile", type=float, default=0.01)
    oriented.add_argument("--outlier-std-ratio", type=float, default=3.0)
    oriented.set_defaults(handler=_build_oriented_carrier)
    hull = commands.add_parser(
        "build-visual-hull",
        help="build a watertight COLMAP-free silhouette carrier from VGGT cameras",
    )
    hull.add_argument("--envelope", type=Path, required=True)
    hull.add_argument("--masks-dir", type=Path, required=True)
    hull.add_argument("--output-dir", type=Path, required=True)
    hull.add_argument("--voxels-longest", type=int, default=384)
    hull.add_argument("--mask-dilate-px", type=int, default=2)
    hull.add_argument("--allowed-contradictions", type=int, default=1)
    hull.add_argument("--bounds-padding-fraction", type=float, default=0.05)
    hull.add_argument("--smoothing-iterations", type=int, default=5)
    hull.set_defaults(handler=_build_visual_hull)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
