# ADR-0018 — Record mixed derivatives for two directional endpoints

**Status** Accepted for [#328](https://github.com/KasenDing/CabinRIR/issues/328)

## Context

An ideal first-order source and microphone each combine pressure with a directional derivative. Applying both operators to one Green function requires the derivative of the source gradient with respect to microphone position. Two separate [single-endpoint captures](0013-wave-gradients.md) lack this term. It can be nonzero even when both individual projections vanish.

## Decision

Expand both endpoints into center and six one-cell offsets in one Cartesian point batch. Restore physical order before taking centered differences. Keep pressure, both first derivatives and the nine source-by-receiver mixed derivatives on the native clock. Project the two axes independently, with each dipole contributing its own factor of 1 / (i k). Retain the [existing frequency bins and latency](../specs/rendering.md#rotate-a-first-order-wave-pattern).

## Consequences

Rotation about fixed points reuses the capture. With S sources and M microphones the batch records 49 S M traces and retains 16 S M. Automatic direction needs 7 min(S, M) drives. Use the cheaper single-endpoint capture when the other device is omnidirectional. Every offset must pass the same air and interpolation checks, which can rule out locations close to trim.

The result describes ideal patterns over a finite record. Measured device responses, FCC stencils and directional hybrid output need separate checks.
