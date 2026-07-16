# Design decisions

## D001 — standalone repository

The prototype is isolated from `colmap-trellis`. Integration happens through
versioned files so VGGT, DSINE, and geometry optimization can use separate
environments and be benchmarked independently.

## D002 — integrate normals before mesh fitting

Accepted. DSINE normals are converted into anchored per-view depth fields and
then 3D points. Directly treating a ray/base-mesh hit as a measured point gives
the existing point-to-plane solver a zero residual.

## D003 — perspective formulation

Accepted. Frankot-Chellappa's basic orthographic assumptions are not the worker
contract. Phone video and VGGT cameras require intrinsics-aware perspective
normal integration.

## D004 — VGGT remains the low-frequency authority

Accepted. DSINE is monocular and may encode learned or appearance-driven bias.
It can modify bounded, independently supported residual layers only.

## D005 — no uniform final SDF

Accepted. Re-voxelizing through the current uniform 256 binary SDF would impose
the same terrace/detail ceiling this prototype is intended to test.

## D006 — uncertainty is part of the model contract

Accepted. A colorized normal PNG without float vectors, uncertainty, exact
intrinsics, and preprocessing metadata is not valid evidence.

## D007 — DSINE is research-only

Accepted pending a commercial license. The repository must keep the normal
predictor behind an interface so an eligible alternative can replace it.

## D008 - the existing 500K print mesh is the final carrier

Accepted after the Phoenix A/B. The direct subdivided VGGT candidate retained
14,238 boundary edges and 412 connected patches. PyMeshFix made it watertight,
but its same-camera render was visibly worse than the existing 500K mesh.

Only close, normal-consistent DSINE residuals with at least three-view support
are transferred to the watertight carrier. The carrier retains authority over
silhouette, topology, volume, and unsupported regions. The conservative cap is
0.002 in a unit-height output frame.

This is a valid running prototype, not proof that DSINE improves final quality.
Held-out-view and print-scale surface metrics must beat the unchanged carrier
before this residual layer becomes a production default.
