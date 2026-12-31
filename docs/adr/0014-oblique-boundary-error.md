# ADR-0014 — Budget local reflection error over incidence angle

**Status** Accepted for [#277](https://github.com/KasenDing/CabinRIR/issues/277)

## Context

A small absolute error in the admittance of a nearly rigid seat can change its grazing reflection much more than its normal reflection. The existing normal-incidence budget remains useful when reproducing an experiment.

## Decision

Make the wider check optional. At each sampled frequency let *A* be the discrete normalized admittance, *Y* the target and *u* the incidence cosine. Under local reaction the pressure reflection is (*u* − *Y*) / (*u* + *Y*). Its absolute complex error and the error's logarithmic slope with respect to *u* are

```text
e(u) = 2u |A − Y| / (|u + A| |u + Y|)
d log e / d log u = 1 − Re[u/(u + A) + u/(u + Y)]
```

For passive, finite, nonzero *Y*, Re[*u*/(*u* + *Y*)] increases from zero to one and equals one half at *u* = |*Y*|. The same holds for *A*. The peak therefore lies between the two magnitudes, clipped at one. Bisect the slope in log cosine for 48 steps to resolve near-grazing maxima without choosing an angular grid. Equal admittances give zero error at every angle.

Keep the original coefficients if they pass. Otherwise retry once from the same passive initialization, holding *u* = min(|*Y*|, 1) fixed at each training frequency. This maximizes the sensitivity 2*u* / |*u* + *Y*|² to a small admittance perturbation. Cube the complex residual in hundredths so the least-squares cost emphasizes large errors as |100 Δ*R*|⁶. Recompute the actual angular maximum independently on the refined frequency grid. Reject a result over budget even if the optimizer reports convergence.

## Consequences

The retry can increase the [normal-incidence error](../specs/pffdtd_boundary.md#check-oblique-incidence). Record the acceptance scope with each exported fit. Frequency sampling can still miss narrow peaks. This check isolates the time-discrete approximation of one local model. [Extended reaction](0011-extended-reaction.md), scattering, spatial discretization and experimental accuracy require separate checks.
