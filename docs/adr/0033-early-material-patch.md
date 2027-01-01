# ADR-0033 — Select a material at an early reflection point

**Status** Accepted for [#482](https://github.com/KasenDing/CabinRIR/issues/482)

## Context

[Kaplanis et al. (2017), p. 1461](https://users.aalto.fi/~ktlokki/Publs/JASMAN_vol_141_iss_3_1459_1.pdf#page=3) changed a region of the ceiling above the front seats. A single triangle can span both treated and untreated areas. Replacing its material everywhere can change paths that miss the treatment.

## Decision

Allow one optional axis-aligned box in [cabin coordinates](0002-cabin-coordinate-frame.md) for early reflections. For each visible hit of the specified geometric tag inside the box, use a second entry from the same profile. Include the box faces within the existing 10⁻⁹ m position tolerance. Preserve the geometric hit and record the material tag used for its gain. Apply the selected material's frequency checks, scattering and reaction rule at that hit.

In early HDF5 metadata save the selection and count each affected path once per pair and order. Material counts follow the applied entries. With no patch the existing metadata and assignment stay unchanged.

## Consequences

The box selects points on existing faces. It adds no solid, thickness, path or edge diffraction. Trace geometry, mesh seams and the minimum feature size rule stay unchanged. A different solver would need its own treatment of partial coverage. Keep the option out of wave, stochastic ray and hybrid renders.
