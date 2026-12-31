# ADR-0019 — Bound the Cartesian interpolation links by their coordinates

**Status** Accepted for [#330](https://github.com/KasenDing/CabinRIR/issues/330)

## Context

The offline wave check needs all eight interpolation corners and every incident stencil link to stay in cabin air. Adding a link length to the interpolation cube diagonal assumes that the link could extend the diagonal. That bound rejects the outward [door speaker probe](../specs/pffdtd_scene.md#record-gradients-at-both-endpoints) on the finest supported Cartesian grid.

## Decision

Require a point inside the cabin and a nearest-surface distance strictly greater than √6 *h* on Cartesian grids. Here *h* is the physical grid spacing. Each corner differs from the point by at most *h* on each axis. Each of its six links extends **one** coordinate by at most another *h*. Every point on every link therefore lies within a ball of radius √(2² + 1² + 1²) *h*. This ball stays inside the verified air volume even at a concave wall.

Equality can occur at a grid node. The opposite interpolation corner can have zero weight and still reach this radius along an outward link. Test all corners and keep the strict inequality.

## Consequences

Both excitation orders use the same bound. Check each gradient offset at its own position. The FCC lattice has a different cube and diagonal links, so retain its existing check. The worker still verifies the voxelized boundary, the actual interpolation nodes and weights, and source–monitor overlap. Passing the geometric check alone establishes neither voxelization accuracy nor the validity of a device model.
