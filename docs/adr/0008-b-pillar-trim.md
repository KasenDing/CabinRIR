# ADR-0008 — Optional B-pillar trim at the side windows

**Status** Accepted for [#161](https://github.com/KasenDing/CabinRIR/issues/161)

## Context

The interior records a pillar width, but the side windows currently run from the windshield to the rear glass without a break. Width alone cannot establish how much air the trim displaces. On the coupe the midpoint between the first two row references falls aft of the rear roof edge. A vertical post there would miss the roof. Existing presets also underpin published acoustic comparisons.

## Decision

Use an optional `interior.b_pillar_depth` in meters. Omission preserves the original geometry and serialized spec. A positive depth projects a symmetric pair of trim surfaces toward the cabin center along Y. The field travels with the cabin spec through scene builds and response metadata. Empty shell builds continue to omit trim.

Center each sill footprint at the midpoint of the nominal first and second row X coordinates. Use `pillar_width` along X at the sill. Seat adjustments leave this location fixed. Select a roof chord near that midpoint and keep the whole top attachment on that chord, allowing the pillar to rake and its width to vary. Reuse chord endpoints to avoid short roof edges. This choice ties the top shape to the faceted roof. It is a synthetic approximation for comparison at a fixed roof resolution.

Move the side patch into the air region, shorten the headliner over it and expose the sill cap and the two returns. Use `door_panel` for the exposed side trim, retaining the existing material vocabulary. Verify the closed inward surface, triangle sizes and distances to seats and occupants with the same checks as the original interior. Reject an incompatible shape or placement instead of silently changing the requested depth or moving a seat.

## Consequences

The caller can vary the side obstruction independently of the seating layout. The accepted depth depends on the vehicle, acoustic resolution and clearances. The construction omits the below-sill structure and the A and C pillars. Neither the shape nor the trim material has been surveyed on a specific vehicle.
