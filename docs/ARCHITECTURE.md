# Prototype architecture

## Objective

Test one narrow claim:

> On an already-correct VGGT object mesh, do independent DSINE predictions add
> repeatable printable relief that is absent from the VGGT surface?

This is not a replacement reconstruction backend. It is a residual refiner.

## Worker boundary

The eventual worker consumes a persisted VGGT run rather than importing the
existing `colmap-trellis` package:

```text
inputs/
  frames/                     original selected RGB frames
  masks/                      masks in the same pixel grids
  base_mesh.ply
  cameras.json                per-frame K and OpenCV world-to-camera transform
  vggt_depth/*.npy
  vggt_confidence/*.npy

artifacts/
  dsine/<frame>/normals.npy   float32 H x W x 3, never an encoded PNG
  dsine/<frame>/uncertainty.npy
  renders/<frame>.npz         depth, normal, face ID, barycentric/ray hit
  integrated/<frame>.npz      depth, residual, confidence, solver diagnostics
  evidence/surface.npz        fused world points/normals and source view IDs
  layers/mid_frequency.npy
  layers/high_frequency.npy
  candidates/refined.ply
  reports/metrics.json
  manifest.json
```

The standalone boundary keeps model environments independent and makes every
geometry-bearing artifact inspectable.

## Coordinate conventions

- `K` is valid for the exact RGB/normal-map pixel grid.
- Camera transforms are OpenCV world-to-camera matrices: X right, Y down, Z forward.
- A VGGT rotation is `R_cw`; camera normals become world normals with `R_cw.T`.
- Translation never applies to normals.
- Normal sign is calibrated per run against trusted rendered base normals.
- All dense arrays carry a frame name, width, height, coordinate frame, and producer ID.

The sign calibration is mandatory because a visually encoded normal-map PNG is
not a trustworthy coordinate contract.

## Why ray projection is not displacement

Rasterizing the base mesh identifies the triangle and initial 3D ray hit for a
normal pixel. The DSINE vector changes the desired tangent orientation but does
not specify a new point along the camera ray. If the current hit is passed to a
point-to-plane fitter as the measured point, its displacement residual is zero.

The missing operation is normal integration.

## Perspective normal integration

For pixel `(u, v)`, define the camera ray

```text
r = ((u - cx) / fx, (v - cy) / fy, 1)
```

and camera-space point `P = Z r`. For predicted normal `n`, orthogonality of
`n` to the two surface tangents gives constraints on log depth:

```text
d(log Z)/du = -nx / (fx * dot(n, r))
d(log Z)/dv = -ny / (fy * dot(n, r))
```

The solver minimizes confidence-weighted finite-difference error against those
gradients plus a low-weight anchor to the VGGT log-depth render:

```text
E(l) = sum_edges w ||D l - g_dsine||^2
     + lambda_anchor sum_pixels a ||l - log(Z_vggt)||^2
```

Invalid, silhouette-boundary, grazing-angle, occluded, or high-uncertainty
pixels are removed before solving. Disconnected components each require an
anchor. The first implementation uses sparse least squares; later experiments
may use discontinuity-aware robust penalties.

## Multi-view fusion

Each integrated depth map is back-projected with its camera. Observations are
associated with base-mesh faces using the render's exact ray hit. Evidence is
accepted only when independent views agree in both position and world normal.

Initial research defaults, to be calibrated rather than promoted blindly:

- minimum support: 3 views for authoritative displacement;
- maximum incidence: 65 degrees from front-facing;
- erode object masks before integration;
- reject cross-view angular outliers before averaging;
- cap each frequency layer relative to object diagonal and printer resolution.

## Surface update

Phase one fits fused measured 3D points with robust point-to-plane residuals.
Topology is subdivided only where projected sampling and accepted evidence
justify it. The surface objective must include:

- measured point-to-plane data;
- low-frequency tether to VGGT;
- Laplacian-change or ARAP regularization;
- silhouette protection near true boundaries;
- per-scale displacement caps;
- prior-only motion reporting.

The output retains separate base, mid-frequency, and high-frequency layers.

## Interfaces

Model adapters remain thin and replaceable:

```python
class BaseReconstructor:
    def reconstruct(frames, masks) -> BaseRun: ...

class NormalPredictor:
    def predict(image, intrinsic) -> NormalObservation: ...

class Raycaster:
    def render(mesh, camera) -> RayHitBuffer: ...

class NormalIntegrator:
    def integrate(observation, base_depth) -> IntegratedDepth: ...

class EvidenceFuser:
    def fuse(integrated_views, ray_hits) -> SurfaceEvidence: ...

class SurfaceRefiner:
    def refine(base_mesh, evidence) -> RefinedMesh: ...
```

No adapter is allowed to hide resizing, cropping, normal sign, or coordinate transforms.
