# ADR-0004 — Complementary FIR crossover on a shared clock

**Status** Accepted for [#12](https://github.com/KasenDing/CabinRIR/issues/12)

## Context

The wave and ray paths use different representations of the same geometry. An independent time shift on every microphone can remove the physical delay between microphones. An energy histogram cannot establish a propagation phase. The current stochastic CPU ray tail and the short PFFDTD reference burst do not provide a pair of calibrated broadband pressure responses.

## Decision

Provide an offline, array-level operation for coherent, level-matched responses on a common sample clock. Keep physical source and receiver order. Select one alignment from a corresponding pair of isolated broadband references in the overlap around the crossover. The references must represent the same physical path, excitation and pressure convention. Fit unwrapped cross-phase versus frequency for the common solver timing offset and reject poor phase agreement. Preserve physical propagation delays. A positive offset means the wave reference arrives later. A caller with a known offset can supply it directly.

Apply the same correction to every channel. Split the responses with a real, symmetric low-pass FIR and its delayed-impulse complement. Correct the low branch's fractional offset with a windowed sinc and handle integer offsets by delaying the earlier branch. Return the full linear convolution and its common integer latency. Preserve both ends for inspection. Do not fit levels, resample, crop or wrap around the record.

## Consequences

Adding both branches for identical aligned inputs reconstructs the original samples after a known delay. The finite fractional-delay approximation only needs to be accurate where the low branch contributes. The explicit latency lets a later adapter establish time zero before writing [RIRTensor v1](0003-rir-tensor-hdf5.md). That adapter must also verify positions, direction, speed of sound, passband coverage and normalization.

A common delay cannot fix path-dependent dispersion or changes in occlusion. Those discrepancies require grid and geometry validation. Estimating the delay from one reverberant channel and forcing the whole array to match it could hide such differences. Keep reference selection explicit and validate the other paths independently before claiming full hybrid performance.
