# ADR-0012 — Group CPU ray paths by scattering fractions

**Status** Accepted for [#267](https://github.com/KasenDing/CabinRIR/issues/267)

## Context

The energy-table API accepts different scattering fractions by octave. A single outgoing direction sampled with mean scattering couples later reflections across bands. Even a fully absorbed octave can change the reflected energy in another band.

## Decision

Trace once per distinct scattering column of the exposed surfaces, restarting the same seed. For each pass repeat that column across the native octave grid and keep the complete absorption table. Copy only the matching energy rows, preserving receiver, source and time indices. Let pyroomacoustics compute line of sight and synthesize pressure once. Record multiple groups in the solver metadata.

## Consequences

Existing single-pass cases keep their native numerical path. Varying scattering can increase ray work by the number of octave bands. Summing independently synthesized RIRs would duplicate direct sound and change the stochastic pressure sequence. The adapter depends on the backend's omnidirectional energy histogram layout. Test that interface against single-pass references before updating the dependency.
