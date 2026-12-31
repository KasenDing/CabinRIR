# ADR-0021 — Represent the air space behind a permeable textile

**Status** Accepted for [#354](https://github.com/KasenDing/CabinRIR/issues/354)

## Context

The [nonwoven tube tests](../context/MATERIAL_CHECKS.md#does-the-sheet-move-in-the-tube) put a sheet directly in front of an air space. Adding a porous layer to meet the stack contract would introduce losses and phase shifts absent from the fixture.

## Decision

Allow a [rigid air gap](../specs/material_impedance_spec.md#textile-over-a-rigid-air-gap) as the entire backing of a stationary or moving permeable sheet. The sheet provides the dissipation. A bare cavity and a cavity behind a lossless sealed membrane would lack this mechanism. Keep both outside the profile options. Use local reaction, as in a tube or an array of independent compartments.

Carry pressure and normal velocity together when evaluating reflection and absorption. At each half-wave multiple the wall imposes zero velocity at the sheet. The resulting pressure reflection is +1 before scattering, even though the impedance is unbounded.

## Consequences

The same models can reproduce the tube comparison and run in a sampled profile. A request for finite impedance at a pole fails. The discrete wave fit also checks for poles between samples. No artificial damping or inferred garment parameters enter the calculation.
