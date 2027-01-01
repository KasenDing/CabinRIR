# ADR-0041 — Select reaction at an early reflection patch

**Status** Accepted for [#544](https://github.com/KasenDing/CabinRIR/issues/544)

## Context

The [dashboard and console](../specs/parametric_cabin_spec.md#dashboard-and-center-console) share one material tag. A porous lining may support lateral propagation while the surrounding resistive model has no such mode. The tag selection in [ADR-0011](0011-extended-reaction.md) applies to both profiles in [ADR-0037](0037-local-material-profile.md).

## Decision

Allow an explicit `local` or `extended` reaction on the existing box. Resolve the material and reaction independently at each covered hit. Validate extended reaction against the selected entry. Other hits keep their tag settings. Equal tags may use a single profile when the patch sets the reaction, so one can vary just that assumption.

Store only an explicit choice as `material_patch.reaction` in [early metadata](../specs/rir_tensor.md#filtered-early-responses). Omission preserves tag inheritance and earlier records. Older replay code rejects the new field.

## Consequences

The model still evaluates an infinite plane at each hit. The box introduces no edge diffraction or coupling between hits. Geometry, travel times, surface tags, wave boundaries and ray energy remain unchanged.
