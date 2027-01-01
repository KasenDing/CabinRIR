# ADR-0034 — Separate SOFA pressure and ray energy

**Status** Accepted for [#500](https://github.com/KasenDing/CabinRIR/issues/500)

## Context

The CPU solver uses an order-zero image for direct sound and energy histograms for reflections. Converting unit impulses with the pyroomacoustics 0.11.1 measured pattern sampler gives launch weights from 0.878 to 1.205 across the two sample rates. CabinRIR uses ratios relative to local +X, where unity pressure must give unit energy in every band.

## Decision

Evaluate the complex ratio on each deterministic launch bearing in the source frame, then square its magnitude at each octave center. Cache those weights for all [scattering passes](0012-octave-scattering.md). Retain the [angular limits](0028-sofa-rings.md) and optional [phase center](0029-sofa-phase-center.md).

When any source uses SOFA, use the image calculation for visibility and suppress its scalar pressure. Synthesize visible direct paths once with the early renderer's complex transfer and common drive filter. Apply the same filter to the stochastic reflected pressure. Include every channel in this convention to keep relative arrival times, even for speakers without files. Leave arrays without SOFA on the original timing convention.

## Consequences

The [SOFA array](../specs/cpu_ray_tracing.md#trace-a-sofa-source) retains 15 ms of filter latency and has a 400–6000 Hz passband. It needs both the direct synthesis grid and the native octave centers. A center value approximates energy across an octave. The stochastic tail has no per-path phase or directional group delay. Use the complex early renderer for coherent specular paths.
