# ADR-0043 — Keep the point impulse inside the fitted material band

**Status** Accepted for [#590](https://github.com/KasenDing/CabinRIR/issues/590). Related to [early reflections](0007-early-response-interval.md). Extended by [ADR-0044](0044-hybrid-wave-band.md) for gradients and hybrid arrays.

## Context

Six tags in the [seven-zone comparison](https://github.com/KasenDing/CabinRIR/issues/4#issuecomment-8295036448) have source records starting at 500 Hz. The default wave drive passes frequencies down to 400 Hz. Fitting only from 500 Hz while keeping that drive would use the boundary outside its checked interval.

## Decision

Use one explicit [design band](../specs/pffdtd_scene.md#choose-a-shared-material-band) for the whole point batch. Check every exposed fit against that band and use it to place both filter transitions. Validate it again in the isolated worker and on return. Keep the 2 kHz grid ceiling, source weights, 15 ms latency and resampling clocks fixed.

The default filter is unchanged. Narrower bands use a stronger Kaiser taper because the two filters' ripple can add. For example, with a 500–901 Hz design band the original taper exceeds the 0.00006 complex error budget near 700 Hz.

## Consequences

The caller can compare installations on the same grid without extrapolating a material or silently changing the band between runs. Narrowing the passband can broaden peaks in time. The reference burst, gradient and hybrid paths retain their original design band.
