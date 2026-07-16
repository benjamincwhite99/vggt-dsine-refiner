"""Fresh single-video VGGT + bounded DSINE worker with no COLMAP execution."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def extract_frames(video: Path, output: Path, count: int) -> dict[str, object]:
    started = time.monotonic()
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    total = int(streams[0]["nb_read_frames"])
    if total < count:
        raise RuntimeError(f"video contains only {total} frames; requested {count}")
    indices = np.linspace(0, total - 1, count).round().astype(int)
    expression = "+".join(f"eq(n\\,{int(index)})" for index in indices)
    output.mkdir(parents=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-vf",
            f"select={expression}",
            "-fps_mode",
            "vfr",
            str(output / "f_%06d.png"),
        ],
        check=True,
    )
    frames = sorted(output.glob("*.png"))
    if len(frames) != count:
        raise RuntimeError(f"ffmpeg extracted {len(frames)} frames instead of {count}")
    return {
        "video_frames": total,
        "selected_indices": indices.tolist(),
        "output_frames": len(frames),
        "elapsed_seconds": time.monotonic() - started,
    }


def generate_masks(frames: Path, output: Path) -> dict[str, object]:
    from rembg import new_session, remove

    started = time.monotonic()
    output.mkdir(parents=True)
    session = new_session("isnet-general-use")
    areas = {}
    paths = sorted(frames.glob("*.png"))
    for index, path in enumerate(paths, 1):
        with Image.open(path) as image:
            mask = np.asarray(remove(image.convert("RGB"), session=session, only_mask=True)) > 127
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / path.name)
        areas[path.name] = float(mask.mean())
        print(f"[masks] {index}/{len(paths)} {path.name} area={areas[path.name]:.4f}", flush=True)
    return {
        "model": "rembg:isnet-general-use",
        "frames": len(paths),
        "area_fraction_p50": float(np.median(list(areas.values()))),
        "elapsed_seconds": time.monotonic() - started,
    }


def run_stage(
    name: str,
    command: list[str],
    repo: Path,
    logs: Path,
    environment: dict[str, str],
) -> dict[str, object]:
    started = time.monotonic()
    log_path = logs / f"{name}.log"
    print(f"[{name}] starting", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=repo,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            print(f"[{name}] {line}", end="", flush=True)
        return_code = process.wait()
    elapsed = time.monotonic() - started
    if return_code:
        raise RuntimeError(f"stage {name} failed with exit code {return_code}; see {log_path}")
    print(f"[{name}] completed in {elapsed:.3f}s", flush=True)
    return {"status": "succeeded", "elapsed_seconds": elapsed, "log": str(log_path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vggt-code-dir", type=Path, required=True)
    parser.add_argument("--dsine-root", type=Path, required=True)
    parser.add_argument("--dsine-checkpoint", type=Path, required=True)
    parser.add_argument("--frame-count", type=int, default=48)
    args = parser.parse_args()
    started = time.monotonic()
    repo = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"fresh run output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir()
    frames = output / "frames"
    masks = output / "masks"
    # Preserve the virtualenv entrypoint. Resolving this symlink would select
    # bare /usr/bin/python and silently drop the environment's packages.
    python = Path(sys.executable)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repo / "src")
    report: dict[str, object] = {
        "schema_version": 1,
        "stage": "video_to_vggt_dsine_500k",
        "status": "running",
        "colmap_used": False,
        "cumvs_used": False,
        "openmvs_used": False,
        "video": str(args.video.resolve()),
        "video_sha256": file_hash(args.video.resolve()),
        "frame_count": args.frame_count,
        "stages": {},
    }
    try:
        report["stages"]["extract_frames"] = extract_frames(
            args.video.resolve(), frames, args.frame_count
        )
        report["stages"]["generate_masks"] = generate_masks(frames, masks)
        envelope = output / "vggt_envelope"
        report["stages"]["vggt"] = run_stage(
            "vggt",
            [
                str(python),
                "workers/run_vggt_envelope.py",
                "--frames-dir",
                str(frames),
                "--masks-dir",
                str(masks),
                "--output-dir",
                str(envelope),
                "--vggt-code-dir",
                str(args.vggt_code_dir.resolve()),
                "--max-frames",
                str(args.frame_count),
            ],
            repo,
            logs,
            environment,
        )
        dsine_input = output / "dsine_input"
        report["stages"]["prepare_dsine"] = run_stage(
            "prepare_dsine",
            [
                str(python),
                "-m",
                "vggt_dsine_refiner.cli",
                "prepare-dsine",
                "--envelope",
                str(envelope),
                "--output-dir",
                str(dsine_input),
            ],
            repo,
            logs,
            environment,
        )
        dsine_output = output / "dsine_output"
        report["stages"]["dsine"] = run_stage(
            "dsine",
            [
                str(python),
                "workers/dsine_infer.py",
                "--dsine-root",
                str(args.dsine_root.resolve()),
                "--checkpoint",
                str(args.dsine_checkpoint.resolve()),
                "--input-index",
                str(dsine_input / "index.json"),
                "--output-dir",
                str(dsine_output),
                "--device",
                "cuda",
            ],
            repo,
            logs,
            environment,
        )
        carrier = output / "carrier"
        report["stages"]["carrier"] = run_stage(
            "carrier",
            [
                str(python),
                "-m",
                "vggt_dsine_refiner.cli",
                "build-oriented-carrier",
                "--envelope",
                str(envelope),
                "--masks-dir",
                str(masks),
                "--normals-dir",
                str(dsine_output / "normals"),
                "--normal-source",
                "depth",
                "--output-dir",
                str(carrier),
                "--confidence-threshold",
                "3",
                "--mask-erode-px",
                "2",
                "--depth-median-size",
                "5",
                "--point-voxels-across-diagonal",
                "256",
                "--poisson-depth",
                "10",
                "--density-trim-quantile",
                "0.01",
            ],
            repo,
            logs,
            environment,
        )
        ray_hits = output / "ray_hits"
        report["stages"]["project_carrier"] = run_stage(
            "project_carrier",
            [
                str(python),
                "-m",
                "vggt_dsine_refiner.cli",
                "render-vggt",
                "--envelope",
                str(envelope),
                "--mesh-path",
                str(carrier / "carrier_repaired_native.ply"),
                "--raycaster",
                "tensor",
                "--output-dir",
                str(ray_hits),
            ],
            repo,
            logs,
            environment,
        )
        observations = output / "integrated_dsine"
        report["stages"]["integrate_dsine"] = run_stage(
            "integrate_dsine",
            [
                str(python),
                "-m",
                "vggt_dsine_refiner.cli",
                "integrate-dsine",
                "--envelope",
                str(envelope),
                "--normals-dir",
                str(dsine_output / "normals"),
                "--ray-hits-dir",
                str(ray_hits),
                "--output-dir",
                str(observations),
                "--erosion-radius",
                "2",
                "--anchor-weight",
                "0.05",
                "--angular-scale-degrees",
                "45",
            ],
            repo,
            logs,
            environment,
        )
        smoothed = output / "carrier_taubin_30.ply"
        report["stages"]["smooth_carrier"] = run_stage(
            "smooth_carrier",
            [
                str(python),
                "workers/smooth_carrier.py",
                "--input",
                str(carrier / "carrier_repaired_native.ply"),
                "--output",
                str(smoothed),
                "--iterations",
                "30",
            ],
            repo,
            logs,
            environment,
        )
        fitted = output / "fitted_native.stl"
        report["stages"]["fit_residual"] = run_stage(
            "fit_residual",
            [
                str(python),
                "-m",
                "vggt_dsine_refiner.cli",
                "fit-mesh",
                "--envelope",
                str(envelope),
                "--mesh-path",
                str(smoothed),
                "--observations-dir",
                str(observations),
                "--output",
                str(fitted),
                "--min-views",
                "3",
                "--max-displacement-fraction",
                "0.005",
                "--smoothing-iterations",
                "8",
                "--smoothing-weight",
                "0.5",
            ],
            repo,
            logs,
            environment,
        )
        final = output / "model_500k_printable.stl"
        native = output / "model_500k_native.ply"
        report["stages"]["export_500k"] = run_stage(
            "export_500k",
            [
                str(python),
                "workers/export_printable_native.py",
                "--input",
                str(fitted),
                "--native-output",
                str(native),
                "--output",
                str(final),
                "--target-triangles",
                "500000",
            ],
            repo,
            logs,
            environment,
        )
        report["status"] = "succeeded"
        report["output_stl"] = str(final)
        report["output_stl_sha256"] = file_hash(final)
        report["native_mesh"] = str(native)
        report["total_elapsed_seconds"] = time.monotonic() - started
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["total_elapsed_seconds"] = time.monotonic() - started
        raise
    finally:
        (output / "run_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
