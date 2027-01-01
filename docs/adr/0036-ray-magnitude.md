# ADR-0036 — Interpolate magnitudes for reflected SOFA rays on request

**Status** Accepted for [#506](https://github.com/KasenDing/CabinRIR/issues/506)

## Context

The [CPU ray solver](0034-sofa-ray-sources.md) needs power at each launch. Neighboring pressure samples can have similar magnitudes but opposite phases. Averaging them can predict silence where the source radiates strongly. A known [phase center](0029-sofa-phase-center.md) can explain some phase changes.

## Decision

Keep complex interpolation as the default. Offer a second calculation for reflected SOFA rays only. With the same nonnegative [ring weights](0028-sofa-rings.md), interpolate the magnitudes of the measured pressure ratios, then square the result at each octave center. Preserve exact measurements and the +X reference. Record the choice in [ray metadata](../specs/rir_tensor.md#cpu-ray-scattering).

On two [BRAS loudspeakers](../specs/cpu_ray_tracing.md#choose-how-to-interpolate-ray-energy), averaging either magnitudes or powers reduced aggregate error. Averaging magnitudes gave smaller area-weighted errors at 8 and 16 kHz on both 10° grids. Averaging powers sometimes won with equal weights per direction. Keep one opt-in alternative until we have broader evidence.

## Consequences

Magnitude interpolation can fill a physical null. It cannot reduce launch energy relative to the complex average with the same weights, even if the latter is phase aligned. Direct sound and coherent early reflections still need the signed complex pressure. Neither method changes angular coverage or recovers missing samples.
