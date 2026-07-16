# Experiment plan

## Success definition

The prototype succeeds only if it adds repeatable geometry—not merely a more
detailed-looking normal map—while preserving the VGGT base shape.

## Phase 0: CPU analytic proof

Build deterministic synthetic scenes with known cameras:

1. Fronto-parallel plane: integration must leave constant depth unchanged.
2. Tilted plane: recovered log-depth gradients must match the analytic plane.
3. Sinusoidal relief: recover amplitude and phase from exact normals.
4. Two depth-discontinuous patches: masked components must not bleed together.
5. Multi-view outlier: one corrupted normal view must be rejected by consensus.

Required outputs are depth-error maps, angular-error maps, solver residuals, and
the recovered displacement layer. No GPU or model checkpoint is involved.

Exit gate:

- no coordinate/sign ambiguity;
- stable solution for every connected mask component;
- exact-normal recovery error is far below the intended printable detail size;
- corrupted-view test moves less than the configured cap.

## Phase 1: DSINE observation audit

Run DSINE without deforming a mesh. Use 12-24 sharp, coverage-selected frames
from one ordinary phone video.

For every base-mesh patch, record:

- number of visible DSINE observations;
- DSINE uncertainty distribution;
- angular difference from the VGGT rendered normal;
- cross-view world-normal dispersion;
- distance to mask and occlusion boundaries;
- projected pixel footprint and incidence angle.

Produce heatmaps before deciding thresholds. If supposedly flat areas show
large, view-dependent normal variation, stop before surface fitting.

## Phase 2: controlled A/B

Run four branches from the identical VGGT base and cameras:

| Branch | Purpose |
|---|---|
| A: VGGT base | quality and silhouette baseline |
| B: subdivided VGGT, zero residual | topology/control baseline |
| C: one-view DSINE integration | demonstrates single-view failure modes |
| D: multi-view DSINE integration | actual candidate |

Keep the DSINE-derived layer bounded and do not invoke the uniform binary SDF.

## Measurements

Automatic:

- held-out silhouette IoU and boundary distance;
- held-out DSINE normal angular error on views excluded from fitting;
- VGGT/independent depth residual regression;
- cross-view depth and normal dispersion;
- symmetric distance from the VGGT base, split by supported/prior-only regions;
- flat-region roughness and high-frequency spectral energy;
- components, watertightness, winding, boundaries, and self-intersections;
- triangle count and feature size relative to intended print resolution.

Human:

- identical untextured clay renders;
- cross-sections through flat and detailed regions;
- one resin/FDM print only after automatic gates pass.

## Promotion gate

Promote the worker beyond research only if all are true:

1. Held-out normal agreement improves on supported regions.
2. Held-out silhouette and depth do not regress beyond calibrated variance.
3. Prior-only surface motion remains negligible.
4. Flat-region roughness does not increase.
5. Improvements repeat across at least three different objects and captures.
6. A blind clay-render review prefers the candidate for real geometry detail.
7. Dependency and checkpoint licenses are approved for the intended use.

## Build order

1. Geometry contracts and camera/normal transforms.
2. Perspective log-depth gradient kernel and sparse integrator.
3. Synthetic relief generator and reports.
4. Persisted VGGT-run importer.
5. DSINE subprocess adapter with uncertainty output.
6. Exact mesh ray-hit renderer.
7. Multi-view association and robust consensus.
8. Bounded adaptive surface fitter.
9. Held-out evaluator and real-object A/B.
