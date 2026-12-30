# ADR-0005 — Continuous passive fits for complex impedance measurements

**Status** Accepted for [#123](https://github.com/KasenDing/CabinRIR/issues/123)

## Context

A tube measurement can provide both magnitude and phase of surface impedance for a specific mounting. A table of absorption coefficients loses the phase. Independent interpolation of real and imaginary values provides no causal time-domain model. PFFDTD coefficients already incorporate a specific solver time step and air normalization.

## Decision

Represent a fitted complete surface as [passive parallel branches](../specs/material_impedance_spec.md#fit-a-complex-impedance-sweep) in SI units with a mandatory frequency interval. Keep the continuous model in the material profile. Fit directly to pressure reflection from complex impedance and test held-out samples against the same absolute error budget. Preserve the existing assembly source and scattering fields. Continue to require a limp membrane for the current leather preset.

## Consequences

The same profile can supply pressure reflections, absorption and seeded draws. Only calibration and wave conversion require SciPy. A [discrete boundary](../specs/pffdtd_boundary.md) needs a separate fit and error check on each clock. No additional HDF5 fields are required. Branch parameters may be nonunique. They describe the assembled boundary and do not identify constituent layers or a distribution across vehicles.
