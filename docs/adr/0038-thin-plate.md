# ADR-0038 — Include plate bending in the angular response

**Status** Accepted for [#530](https://github.com/KasenDing/CabinRIR/issues/530). Extends [ADR-0031](0031-mass-law-panel.md).

## Context

For a homogeneous pane the incident wave can excite a bending wave with the same tangential wavenumber. A mass-law panel omits this coincidence even if its surface mass is exact. Room-to-room loss alone cannot determine damping or reflection phase.

## Decision

Use a separate [thin plate](../specs/material_impedance_spec.md#thin-plate) with positive flexural rigidity. Keep the identical exterior air and the normal-incidence branch of the mass-law panel. Evaluate bending only for an explicit plane wave. For diffuse loss, split the angular integral at coincidence so the quadrature samples both sides of the transmission peak.

## Consequences

The model transfers energy into the exterior without dissipation. Its spatial coupling cannot be represented by one local wave boundary. Keep the [finite impulse checks](../specs/early_reflections.md#render-finite-early-impulses) in force even when the angular spectrum conserves power. A failed passband check rules out that finite response. [Single-pane results](../context/MATERIAL_CHECKS.md#where-does-a-single-pane-lose-insulation) do not supply effective rigidity for a laminate.
