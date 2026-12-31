# ADR-0022 — Headrest width and speaker spacing

**Status** Accepted for [#358](https://github.com/KasenDing/CabinRIR/issues/358)

## Context

The generic sedan has a wider [gap between headrests](../context/VEHICLE_CHECKS.md#front-headrests-in-the-camry) than the reference model even though the seats are closer together. Moving a seat to change the gap also moves the occupant. Scaling a headrest speaker pair with the foam would change the array under test.

## Decision

Keep each headrest centered on its seat. Accept one optional width or one width per seat in [occupant mask order](../specs/parametric_cabin_spec.md#individual-seats). Use the same resolved widths for the solids, span comparisons and speaker placement checks. Retain the 0.18 m default and the fixed 0.13 m separation of the two point sources.

## Consequences

Width can vary independently of seat position and array geometry. A narrow headrest may pass the mesh checks yet be too small for the speaker pair. Reject that placement only when requested. Wider headrests leave less exposed backrest on each side and may require finer spatial resolution. Keep the chosen target explicit.
