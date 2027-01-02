# ADR-0042 — Separate two radiating sheets by an air gap

**Status** Accepted for [#586](https://github.com/KasenDing/CabinRIR/issues/586). Extends [ADR-0031](0031-mass-law-panel.md).

## Context

The [Camry lower trim and inner door sheet](../context/MATERIAL_CHECKS.md#how-does-door-trim-spacing-affect-transmission) provide two surface masses and a variable separation. Combining the masses discards the phase across the gap. A porous stack would require data for another exposed layer.

## Decision

Give the [double panel](../specs/material_impedance_spec.md#double-panel) its own boundary type. Retain the normal load for local reaction. For extended reaction propagate through the gap at the incident angle, with a single outgoing plane wave behind the second sheet. Keep the porous stack input and termination rules unchanged.

## Consequences

The lossless assembly removes energy from the cabin by transmission alone. The gap belongs to the boundary model and introduces no new mesh cells. The single-sheet mass-law export shortcut does not apply. Check any local wave fit separately. At oblique incidence the resonance can require a [longer path record](../specs/early_reflections.md#extend-a-filtered-path).
