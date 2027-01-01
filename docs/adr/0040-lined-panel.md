# ADR-0040 — Let a lined panel radiate into exterior air

**Status** Accepted for [#538](https://github.com/KasenDing/CabinRIR/issues/538). Extends [ADR-0016](0016-stack-termination.md) and [ADR-0031](0031-mass-law-panel.md).

## Context

The [dash insulator experiment](../context/MATERIAL_CHECKS.md#dashboard-transmission-and-reflection) measures power reaching the far side of a lined steel panel. A terminal impedance fit can reproduce the normal load at one air state. It leaves the outgoing field unknown.

## Decision

Allow a [mass-law panel behind a stack](../specs/material_impedance_spec.md#specify-the-load-behind-a-lining). Add the panel pressure jump to a single outgoing wave in identical air. Propagate the pressure and normal velocity back to the exposed face, keeping the same numerical scale on the outgoing pressure. This preserves phase and gives the transmitted fraction even when the lining dissipates energy.

## Consequences

The cabin still uses the reflected field. Transmission is a separate diagnostic. The exterior has no return path. The rigid wall remains the default and fitted loads remain local. Bending plates would require a different angular load and quadrature near coincidence, so they still stand alone.
