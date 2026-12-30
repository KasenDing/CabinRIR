# ADR-0002 — Right-handed cabin coordinates

**Status** Accepted

## Context

The original guide called the rearward, leftward, upward axes right-handed.
Rearward × leftward points down. Using those directions in a right-handed CAD
system would mirror the cabin or reverse triangle winding.

## Decision

Keep the floor origin below the windshield base, positive row distances toward
the rear (+X) and height above the floor (+Z). Use **vehicle right for +Y** as
seen by a passenger facing forward. This gives +X × +Y = +Z. Switching X to
forward would also work, but would negate all specified row positions.

## Consequences

An illustrative left-hand-drive seat at `(0.9, -0.35, 0.4)` m is left of the
centerline. Azimuth increases from the rear (0°) toward vehicle right (+90°).
The forward direction is −X (180°).

For inputs using the original directions, negate Y for positions and direction
vectors. Reverse triangle winding when reflecting a mesh to preserve its
inward normals. No released presets or meshes require migration.
