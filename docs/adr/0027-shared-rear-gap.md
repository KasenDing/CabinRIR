# ADR-0027 — Check one rear cavity across a sweep

**Status** Accepted for [#412](https://github.com/KasenDing/CabinRIR/issues/412)

## Context

A lossless rear cavity against a rigid wall can realize any reactive load at one frequency. The depth that realizes it depends on frequency. The [independent backing check](../specs/material_impedance_spec.md#can-changing-the-backing-explain-the-sweep) can therefore report zero error at every point even for an impossible mounting.

## Decision

When the caller supplies a depth range, bound the minimum peak reflection error over one common depth per file. Carry every fixed layer through the transfer matrix, including a final air layer or sheet. For an absorption interval, compare only reflection magnitudes. For a complex sweep, compare complex reflections at the corrected face.

Use the continuous range of each frequency response on a depth interval to bound its best error. Subdivide the most promising intervals and compare with actual evaluations. Report the lower bound and a tested depth with its error. Keep the decision on the saved model separate.

## Numerical check

At depth *h*, a rigidly terminated air layer presents a state proportional to (cos *kh*, *j* sin *kh*) for pressure and normalized velocity. Propagate it through the fixed layers to reflected and incident pressure. For complex data subtract the target times incident pressure from reflected pressure. For absorption data keep reflected pressure unchanged.

Write the resulting numerator and denominator as two real matrices *N* and *D* acting on **x** = (cos *kh*, sin *kh*), with rows for real and imaginary parts. The quantity of interest is ‖Nx‖ / ‖Dx‖. Over a half wavelength its extrema are the singular values of *N D*⁻¹. Map the right singular vectors back through *D*⁻¹ to find the two directions. On a shorter interval check the endpoints and each extremum that occurs inside. This avoids a uniform depth grid that can miss narrow peaks.

For each frequency, find the distance between the resulting range and the target interval (zero for complex data). The maximum of these distances bounds the shared peak from below. An actual depth bounds the minimum from above. The [implementation](../../src/cabinrir/materials/_backing.py) splits the interval with the smallest lower bound until the bounds differ by at most 10⁻⁷ in pressure ratio. These are floating-point estimates. Reserve 10⁻⁹ on the lower side for roundoff. Reject ill-conditioned cases when machine epsilon times the condition number of *D*, scaled by the number of half wavelengths up to the maximum depth (at least one), exceeds this allowance. Report failure if 4096 refinements do not resolve the range.

## Consequences

The calculation can exclude a mounting under the assumed layer properties, air and plane. Several depths can give the same error. A compatible depth cannot verify an installed cavity, recover a measured phase from absorption or replace repeated measurements. The original profile, solver inputs and defaults stay unchanged.
