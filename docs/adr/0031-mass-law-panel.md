# ADR-0031 — Account for outgoing sound behind a mass-law panel

**Status** Accepted for [#472](https://github.com/KasenDing/CabinRIR/issues/472). Extends [ADR-0011](0011-extended-reaction.md) and [ADR-0024](0024-diffuse-extended-reaction.md).

## Context

A normal-incidence mass and resistance branch can represent a limp pane radiating into air at one air state. Reusing that branch at every angle holds the exterior impedance fixed. In the grazing limit this predicts a pressure reflection of −1. For an infinite panel with identical air on both sides the outgoing wave instead approaches full transmission.

## Decision

Use a separate [mass-law boundary](../specs/material_impedance_spec.md#mass-law-panel) with one surface mass. Recompute the exterior load from the supplied air. Use the normal impedance by default. With extended reaction on this tag, conserve tangential wavenumber across the two half-spaces. Use the resulting oblique reflection for early paths and integrate the transmitted power analytically for diffuse areas. The exterior is already the termination, so the panel stands alone.

## Consequences

The cabin loses transmitted energy. Scattering redistributes only the reflected part. No exterior signal or return path is generated. The wave export retains its local approximation. [Laminate measurements](../context/MATERIAL_CHECKS.md#when-does-the-heavier-pane-transmit-more-sound) show where mass alone misses changes in transmission. The model leaves seals, curvature, bending, damping and finite panel modes unresolved.
