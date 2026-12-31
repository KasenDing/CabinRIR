# ADR-0025 — Integrate one physical gradient for hybrid playback

**Status** Accepted for [#408](https://github.com/KasenDing/CabinRIR/issues/408)

## Context

The [Cartesian probe batch](0013-wave-gradients.md) records the variation of pressure with source or microphone position. Its frequency-domain pattern check divides a windowed gradient by i*k* on a limited set of bins. Inverting those bins would impose a periodic record, allowing a late reflection to affect the start. Hybrid playback needs finite pressure weights on the [common drive clock](0004-coherent-crossover.md).

## Decision

For one directional side, project the physical gradient onto each device's local +X axis. With zero initial field and the zero-DC band drive, apply 1/(i*k*) by integrating in time and multiplying by the sound speed. Use sixth-order Adams–Moulton quadrature on the native grid, including the resampler lookahead. Combine the result with pressure before resampling. This retains the original latency and the wave field's near-field contribution.

Use the same pressure weight and orientation for each specular path in the plane-wave approximation. In a reciprocal solve, exchange the early patterns with their poses. Differentiate the wave field only after restoring physical channel order. Keep the crossover filters, array clock and [HDF5 v1](0003-rir-tensor-hdf5.md) contract.

## Consequences

Every channel on the differentiated side needs seven valid probes. Automatic excitation uses the expanded counts. A wholly omnidirectional array keeps the original scalar solve. The finite capture may cut off a nonzero tail. The two branches can disagree near a device or a pattern null. Keep the overlap check and report those limits. Two directional sides require [mixed derivatives](0018-paired-wave-gradients.md) and independent validation of a second integration.
