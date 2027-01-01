# ADR-0035 — Retain longer filtered paths on the same drive clock

**Status** Accepted for [#504](https://github.com/KasenDing/CabinRIR/issues/504)

## Context

A measured off-axis spectrum divided by the front response can require more time than the measured impulse itself. At 1 m the published BRAS Genelec side response failed the 80 ms check even at an exact bearing. Increasing the [ray capture](0034-sofa-ray-sources.md) alone leaves the direct filter unchanged.

## Decision

Let the caller extend the 80 ms pressure record for the whole array. Count from drive start, including flight time and 15 ms latency. Stay below the 500 ms synthesis period after rounding. Preserve the original complex target and the passband and stopband checks. Never extend a single channel automatically.

For CPU rays, require the capture to hold the filtered direct record. Keep the two durations independent so a longer stochastic simulation preserves the direct-path settings. Save the extended duration in [HDF5](../specs/rir_tensor.md#filtered-early-responses).

## Consequences

Longer records cost memory and change the spacing of finite-record DFT bins. The hybrid and wave paths keep their 80 ms contract. The [BRAS check](../specs/early_reflections.md#extend-a-filtered-path) tests the published filters. Verify the time origin and padding of other measurements separately.
