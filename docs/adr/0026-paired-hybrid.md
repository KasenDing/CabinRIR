# ADR-0026 — Keep the mixed derivative in hybrid playback

**Status** Accepted for [#410](https://github.com/KasenDing/CabinRIR/issues/410)

## Context

A source and microphone can both be directional. Even where the two individual gradient projections vanish, a small displacement of the source can change the microphone gradient. Multiplying two single-ended responses would require dividing by the scalar pressure, which can be zero.

## Decision

When both sides have a directional device, capture [both probe sets together](0018-paired-wave-gradients.md). After restoring physical channel order, project the first and mixed derivatives onto the source and microphone axes. Apply the [native integrator](0025-directional-hybrid.md) once to each first derivative and twice to the mixed derivative. Mix before resampling. Keep both local gains on each early path, including in reverse excitation order.

Keep the HDF5 v1 clock and store both weights in physical order with `wave.gradient_endpoint="both"`. Retain the scalar or single-ended solve when one or both sides are entirely omnidirectional.

## Consequences

Each device now needs seven valid probes on a Cartesian grid. The full batch stores 49 scalar traces per pair before differentiation. The second integration depends on the first time moment of the band drive as well as its mean. Check the residual after a complete pulse separately from truncation of a cabin response. The experiment uses fixed finite records with zero prehistory. It gives no DC or arbitrary broadband calibration.
