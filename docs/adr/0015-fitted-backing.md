# ADR-0015 — Use a passive fit as a terminal backing

**Status** Accepted for [#301](https://github.com/KasenDing/CabinRIR/issues/301)

## Context

An uncovered cushion or lining can be measured in its fixture before applying a facing. Fitting the complete covered specimen would use the observation we want to predict. A single normal-incidence measurement also cannot identify a unique set of porous parameters.

## Decision

Allow a [continuous passive fit](0005-complex-impedance.md) in the existing `backing` field of one thin facing. It describes the full load behind that facing at the contact plane. The same model at the top level still describes the whole assembly. The branches have SI units and a mandatory band in both positions.

A contact sheet adds its pressure drop at the same normal velocity. The sum remains passive and causal. A terminal fit supplies no propagation constant or transmission model, so it cannot occupy an internal layer of a stack or support extended reaction. Use the existing `backing_source` to identify a separately characterized substrate.

## Consequences

Hold the backing model fixed for a prediction. Check the [combined frequency limits](../specs/material_impedance_spec.md#use-a-fitted-bare-backing) and include the backing branch centers when testing the discrete boundary. The pressure measurement alone cannot tell us if installation changed the support, compressed the cushion or moved the reference plane. Keep those checks with the experiment.
