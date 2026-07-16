# VGGT plus DSINE refiner guidance

## Purpose

This standalone research repository tests whether multi-view monocular normals can add bounded, supported relief to an existing VGGT/carrier mesh. It is not a production worker and does not own the main reconstruction graph.

## Hard boundaries

- Customer input remains one ordinary phone video.
- VGGT owns low-frequency shape, pose, visibility, and scale convention.
- DSINE normals are orientation constraints, not measured 3D points.
- Keep the verified 500K print mesh as the final carrier unless a benchmark proves a safer replacement.
- Do not re-voxelize the accepted result through the uniform 256 binary SDF.
- DSINE is research-only until licensing is cleared.

## Repository hygiene

- Commit `src/`, `tests/`, `workers/`, launchers, dependency manifests, and authored docs.
- Never commit `.venv/`, `artifacts/`, `checkpoints/`, `vendor/`, caches, generated meshes, images, arrays, or videos.
- Preserve exact input/output manifests and hashes in reports rather than copying large artifacts into Git.

## Validation

- Run CPU tests with the repository environment: `python -m pytest -q`.
- Run `ruff check src tests workers` for source changes.
- Do not launch DSINE inference or the Phoenix PowerShell prototype unless the user explicitly requests a runtime job.
- Report held-out geometry and printability evidence separately from qualitative appearance.

## Documentation

- `README.md` states current capability and reproduction commands.
- `docs/ARCHITECTURE.md` owns interfaces and coordinate frames.
- `docs/DECISIONS.md` owns accepted boundaries and rejected shortcuts.
- `docs/EXPERIMENT-PLAN.md` owns evaluation gates.
