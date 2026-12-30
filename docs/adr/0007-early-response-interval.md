# ADR-0007 — Explicit design interval for early reflections

**Status** Accepted for [#133](https://github.com/KasenDing/CabinRIR/issues/133)

## Context

Some [tube comparisons](../context/MATERIAL_CHECKS.md) cover only part of the default 200–7000 Hz design interval. Extending impedance or directional data to fill missing frequencies changes the physical inputs. Automatically selecting different intervals for different paths would also make coherent summation and array comparisons unreliable.

## Decision

Accept one optional design interval in integer Hz for the entire early batch. Restrict it to the existing 200–7000 Hz range. Leave at least 200 Hz per transition and keep the passband inside 400–6000 Hz. Center the two filter cutoffs in those transitions. Preserve the default cutoffs, common delay and path checks. Use the existing [HDF5 fields](../specs/rir_tensor.md#filtered-early-responses) to record both intervals.

## Consequences

A contributor can supply narrower data without extrapolation. Reflections and directional gains must still cover the full design grid. Use the same interval for all conditions in a comparison. Narrowing the filter sacrifices bandwidth and can change peak shape and time resolution. The wave drive and hybrid crossover are unchanged.
