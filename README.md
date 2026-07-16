# VGGT + DSINE Surface Refiner

Standalone research prototype for testing whether per-view monocular surface
normals can add reliable shallow relief to a fast VGGT object mesh.

## Status

The Phoenix research prototype now runs end to end from the persisted VGGT run:
exact ray hits, 12 WSL/CUDA DSINE maps, perspective normal integration, bounded
multi-view fusion, and topology-preserving residual transfer to the known-good
500K print carrier. It is not yet a production worker or a demonstrated quality
win over the carrier.

`workers/run_video_to_stl.py` also provides a fresh, immutable single-video
orchestrator for the same VGGT plus bounded-DSINE path. The orchestrator is
implemented but is not GPU-runtime-qualified by this commit.

The central design rule is:

> A predicted normal is an orientation constraint, not a 3D point.

The prototype therefore integrates each DSINE normal map into a perspective
depth field anchored to the VGGT render. Only then does it back-project 3D
observations, check cross-view agreement, and fit a subdivided mesh.

```text
ordinary phone video
        |
        v
VGGT mesh + cameras + depth/confidence
        |
        +---- render base depth, normals, visibility and ray hits
        |
DSINE float normals + uncertainty
        |
        v
perspective normal integration, anchored to VGGT depth
        |
        v
world-space points/normals from each view
        |
        v
multi-view consensus and confidence gates
        |
        v
adaptive subdivision + bounded surface fit
        |
        v
held-out geometry tests and printable mesh
```

## Hard boundaries

- Customer input remains one ordinary phone video.
- VGGT owns low-frequency shape, pose, visibility, and scale convention.
- DSINE may contribute only supported mid/high-frequency residuals.
- No refined result is re-voxelized through a uniform 256 binary SDF.
- Single-view normal evidence is diagnostic, not authoritative geometry.
- DSINE is evaluation-only until its commercial licensing is resolved.

## Repository layout

- `docs/ARCHITECTURE.md` — coordinate frames, artifacts, solver, and interfaces.
- `docs/EXPERIMENT-PLAN.md` — synthetic proof, real A/B, metrics, and gates.
- `docs/DECISIONS.md` — design decisions and rejected shortcuts.
- `src/vggt_dsine_refiner/` — model-independent geometry kernels and contracts.
- `workers/` — external inference adapters and immutable pipeline entry points.
- `tests/` — CPU-only tests using analytic cameras and normal fields.

## Local development

```powershell
python -m pip install -e ".[dev]"
python -m pytest
```

The first executable milestone is a synthetic tilted-plane and relief test in
which exact camera-space normals are integrated back to depth without any model
inference. See `docs/EXPERIMENT-PLAN.md`.

## Run a fresh single-video prototype

The output directory must be new or empty. The worker records source hashes,
stage logs, timings, and the final STL hash in `run_report.json`:

```powershell
.\.venv\Scripts\python.exe workers\run_video_to_stl.py `
  --video path\to\capture.MOV `
  --output-dir artifacts\runs\phoenix-vggt-dsine-001 `
  --vggt-code-dir vendor\vggt `
  --dsine-root vendor\DSINE `
  --dsine-checkpoint checkpoints\dsine.pt `
  --frame-count 48
```

## Import an existing VGGT run

The importer validates the exact model-grid cameras, depth, confidence, images,
mesh, and optional source video, then writes an immutable hash-bearing manifest:

```powershell
python -m vggt_dsine_refiner import-vggt `
  --envelope path\to\vggt_envelope\envelope `
  --source-video path\to\capture.MOV `
  --output artifacts\phoenix\input-manifest.json
```

Render exact model-grid ray hits for normal-map association:

```powershell
python -m vggt_dsine_refiner render-vggt `
  --envelope path\to\vggt_envelope\envelope `
  --output-dir artifacts\phoenix\ray_hits `
  --resume
```

Prepare the exact 518×518 RGB and intrinsic files consumed by the external,
research-only DSINE adapter:

```powershell
python -m vggt_dsine_refiner prepare-dsine `
  --envelope path\to\vggt_envelope\envelope `
  --output-dir artifacts\phoenix\dsine_input
```

## Reproduce the Phoenix prototype

With the existing Ubuntu WSL environment, authorized DSINE checkout, and
checkpoint in place:

```powershell
& ".\Run Phoenix Prototype.ps1"
```

The accepted conservative output is
`artifacts/phoenix/exports/phoenix_dsine_carrier_v2_conservative.stl`.
The direct repaired VGGT-envelope candidate is retained only as a rejected
ablation: it was watertight but visibly worse because it inherited hundreds of
fragmented VGGT surface patches.

`workers/dsine_infer.py` deliberately requires a separately obtained DSINE
checkout and checkpoint. Supplying those files confirms that the operator—not
this repository—has reviewed and accepted the official DSINE license.
