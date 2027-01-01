# ADR-0030 — Keep internal screens at their measured interfaces

**Status** Accepted for [#470](https://github.com/KasenDing/CabinRIR/issues/470)

## Context

A [headliner tube comparison](../context/MATERIAL_CHECKS.md#which-side-of-the-foam-holds-the-screen) reports different absorption after a membrane and foam exchange positions under a fabric face. A resistance added at the cabin face would use the same surface velocity in both constructions.

## Decision

Represent an [internal stationary screen](../specs/material_impedance_spec.md#place-a-resistive-screen-inside-the-lining) as a local pressure jump at continuous normal air velocity. With state (pressure, *Z*₀ times normal velocity), its transfer matrix has unit diagonal, upper right *R*ₛ / *Z*₀ and lower left zero. Preserve the existing order, porous first layer and separation between sheets. Leave coincident mixed sheets outside the model because their mechanical coupling is unspecified.

## Consequences

A positive resistance dissipates energy. At the end of the fixed layers it raises the minimum real part of the load by *R*ₛ, so the [passive backing check](../specs/material_impedance_spec.md#can-changing-the-backing-explain-the-sweep) must retain it. A lossless mass there shifts only reactance. The [shared gap check](0027-shared-rear-gap.md) retains both kinds of sheet. Motion, pore inertia and bonding need separate evidence before applying this approximation to a vehicle.
