# ADR-0017 — Check a measured impedance fit over incidence angle

**Status** Accepted for [#326](https://github.com/KasenDing/CabinRIR/issues/326)

## Context

The [continuous fit](0005-complex-impedance.md) uses normal-incidence measurements. A locally reacting model uses that same impedance at every angle. Near grazing, two impedances with similar normal reflections can predict very different oblique reflections. The [wave boundary check](0014-oblique-boundary-error.md) starts from the fitted model, so it cannot detect this earlier error.

## Decision

Keep the default normal-incidence budget. In the optional wider check, compare the continuous model with the measured impedance using the same plane-wave law on both sides. Maximize over incidence cosine at each sampled frequency using ADR-0014. Apply the same scope to the change on removing an unresolved branch. Removing the last branch leaves a rigid surface, so the limiting difference as the cosine approaches zero is two.

First finish the normal fit, including any reductions in branch count needed to resolve resonances. Keep it if it passes the wider training and branch checks. Otherwise retry with the angular objective from ADR-0014 and the original branch limit. Reduce the branch count again if needed. Only primary training rows may affect this choice. A failure on withheld frequencies or repeat acquisitions prevents export without changing the model.

## Consequences

Record the error scope separately from the measurement convention. The wider check bounds the effect of approximating sampled impedance under local reaction. It cannot establish that reaction law, supply measured angular data, resolve every peak between observations or certify a later discrete-wave fit.
