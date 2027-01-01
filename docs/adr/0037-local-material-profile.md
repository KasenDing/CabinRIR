# ADR-0037 — Use a second material profile inside an early reflection patch

**Status** Accepted for [#512](https://github.com/KasenDing/CabinRIR/issues/512)

## Context

A mat can cover one footwell while the surrounding carpet stays exposed. Both constructions belong to the same surface tag. [ADR-0033](0033-early-material-patch.md) selects a different tag in the base profile, so comparing two carpets would displace an unrelated material.

## Decision

Allow one optional second profile on the existing patch. At each covered hit read the selected entry, including its sources and scattering, from that profile. At every other hit use the base profile. Allow equal tags only with an explicit second profile. The extended reaction selection still applies by tag across profiles.

Keep the base profile in `material_spec`. Store the optional second profile inside `material_patch.profile` so a replay never has to resolve a filename or merge unrelated source IDs. Preserve existing metadata when the option is omitted. Count patch involvement from the hit selection, including when both tags match.

## Consequences

This adds one profile to treated early records. The mesh, geometric tags and arrival times stay fixed. The footprint cannot represent the height of a mat, edge diffraction or a transition between layers. Wave, ray and hybrid renders remain unchanged.
