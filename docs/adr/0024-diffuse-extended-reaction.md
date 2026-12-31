# ADR-0024 — Compare diffuse absorption under two reaction assumptions

**Status** Accepted for [#402](https://github.com/KasenDing/CabinRIR/issues/402)

## Context

The [early renderer](0011-extended-reaction.md) can allow sound to propagate along a lining. A chamber measurement averages over incident directions. Integrating the renderer's specular gain would count energy scattered out of the specular path as absorption.

## Decision

Keep local reaction as the default for [diffuse absorption and equivalent area](../specs/material_impedance_spec.md#diffuse-absorption-area). Allow the same rigid-backed porous layers and optional facing as the early renderer, selected by exposed surface. Use the same projected impedance at each incidence angle. Integrate the absorbed fraction before scattering, weighting by projected flux and solid angle. Refine each frequency separately and report failure if successive estimates do not settle.

## Consequences

The comparison assumes isotropic incidence on laterally infinite layers. Finite edges, cavity partitions and shadowing can change the result. The numerical stopping criterion cannot rule out missed narrow peaks. This offline calculation leaves the CPU ray inputs, wave boundary export, hybrid solver and stored profiles unchanged.
