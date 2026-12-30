# ADR-0006 — Optional seat centers across the cabin

**Status** Accepted for [#131](https://github.com/KasenDing/CabinRIR/issues/131)

## Context

The default two-seat span follows the console width. Three seats have fixed spacing. Neither rule can reproduce both nominal transverse spans in the [GM crew cab drawings](../context/VEHICLE_CHECKS.md#crew-cab-seat-centers). Changing the console to move a seat would also change the reflecting surfaces.

## Decision

Accept an optional flat `interior.seat_center_y` array of absolute center coordinates in meters, ordered like the occupant mask. Use one value per seat and strictly increasing Y within each row. Keep the [cabin axes](0002-cabin-coordinate-frame.md) and preserve the original calculation when omitted. Resolve the centers in the lightweight layout so both the comparison script and the CAD builder use the same coordinates.

## Consequences

The field supports asymmetric rows. It moves a seat and its occupant together, leaving the console and body-mounted devices fixed. Validation can check centers against shoulder width. A full build still has to verify seat, occupant and cabin clearances. Matching a nominal transverse span alone cannot establish vertical hip position, upholstery geometry or air volume.
