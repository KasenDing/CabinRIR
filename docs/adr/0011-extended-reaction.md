# ADR-0011 — Select extended reaction per surface in the early renderer

**Status** Accepted for [#266](https://github.com/KasenDing/CabinRIR/issues/266)

## Context

Two installations can have the same normal-incidence impedance and different oblique reflections. Continuous layers can carry sound along the interface. Partitioning the cavity can suppress that propagation. A normal tube sweep alone cannot decide which assumption applies.

## Decision

Keep local reaction as the default. Allow the forward early renderer to select surface tags for the [continuous-layer calculation](../specs/material_impedance_spec.md#plane-waves-in-continuous-porous-layers) at each visible hit. This requires a porous equivalent fluid or stack. Keep material sources, scattering and frequency limits intact. Record the selected tags as optional [HDF5 solver metadata](0003-rir-tensor-hdf5.md).

## Consequences

The same construction can be tested under both assumptions. The extended model treats each hit as a plane wave on parallel, laterally infinite layers. It does not resolve edges or couple separate hits. The local wave boundary and the diffuse energy approximation have different assumptions. Keep this option out of the hybrid and energy solvers until those assumptions can be reconciled.
