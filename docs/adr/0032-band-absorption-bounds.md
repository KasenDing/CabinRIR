# ADR-0032 — Test a facing against band absorption with an unknown backing

**Status** Accepted for [#480](https://github.com/KasenDing/CabinRIR/issues/480)

## Context

A chamber reports absorption of a whole assembly. A mismatch with the rigid-backed model leaves open whether a different backing could explain it. The measurement supplies neither a normal reflection phase nor a unique angle of incidence.

## Decision

Keep the first N layers fixed. At each sampled frequency and direction map every passive rear impedance into a disk of front pressure reflections. For incidence cosine *u*, form reflected and incident pressure from *up* − *Z*₀*v* and *up* + *Z*₀*v*, where *v* is normal velocity. Under local reaction propagate normally within the lining. Under extended reaction conserve tangential wavenumber through the layers as in [ADR-0024](0024-diffuse-extended-reaction.md).

For disk center *C* and radius *r*, the largest magnitude is |*C*| + *r* and the smallest is max(0, |*C*| − *r*). Subtract their squares from one to bound absorption before scattering. For diffuse incidence integrate each limit with weight 2*u* over 0 to 1. Report the lowest lower limit and highest upper limit over the sampled band alongside the saved model.

## Consequences

Independent loads at each frequency and direction enlarge the possibilities. Overlap cannot identify a realizable backing or [one common air gap](0027-shared-rear-gap.md). The limits apply to the sampled model under the chosen incidence assumption. Finite edges, uneven coverage and measurement filters can change a chamber result. The check leaves profiles, solver inputs and pointwise sweep comparisons unchanged.
