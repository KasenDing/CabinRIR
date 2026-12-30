# ADR-0009 — Optional A-pillar trim at the windshield

**Status** Accepted for [#168](https://github.com/KasenDing/CabinRIR/issues/168)

## Context

The front pillar microphones follow the glass. A response using the uninterrupted glass corner has no surface representing the trim between those panes. A new obstruction can remove valid microphone positions. Existing device coordinates and reference renders must remain reproducible.

## Decision

Clip both front corners of the dashboard top when `interior.a_pillar_depth` is present. Use the existing `pillar_width` along X and the requested depth along Y at the sill. Join each diagonal to the corresponding windshield corner at the roof with a single planar triangle tagged `door_panel`. This removes one tetrahedron per side and preserves the roof stations and the [B-pillar attachments](0008-b-pillar-trim.md).

The shape tapers to a point at the roof edge. There is no opening behind the trim. Check the two removed legs as well as the edges and altitudes on the remaining mesh. Keep both microphone poses fixed and check their distance to the built surface for the selected solver grid.

## Consequences

Empty shells and presets without a depth retain their original geometry. The dimensions live in the saved spec. The analytic change in volume and glass area is independent of roof discretization. This simplification omits the finite upper cross section, curved trim, recesses and structure below the sill. It has no surveyed vehicle or measured material calibration.
