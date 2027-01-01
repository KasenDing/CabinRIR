# ADR-0039 — Separate bending loss from transmission

**Status** Accepted for [#532](https://github.com/KasenDing/CabinRIR/issues/532). Extends [ADR-0038](0038-thin-plate.md).

## Context

At coincidence the elastic plate transmits all incident power. When bending dissipates energy, only part of the power missing from the reflection reaches the exterior. Using the entire deficit would underestimate transmission loss.

## Decision

Offer a separate [Kelvin–Voigt plate](../specs/material_impedance_spec.md#viscous-bending-loss). Add a bending moment proportional to the rate of change of curvature. For fixed real tangential wavenumber $k$, the pressure jump per velocity is $m's + D k^4/s + B k^4$. Each term has nonnegative real part for $\operatorname{Re}s > 0$. This gives a causal, passive law for each spatial mode without assuming a constant complex stiffness at all frequencies.

## Consequences

The bending loss factor $\omega B/D$ grows with frequency. Check the frequency and temperature range of the data before choosing $B$. Leave presets, the normal-incidence wave fit and [finite path checks](../specs/early_reflections.md#locate-a-failed-finite-path) unchanged. Passing a rendering check cannot calibrate a pane.
