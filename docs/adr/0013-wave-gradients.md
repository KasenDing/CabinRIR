# ADR-0013 — Differentiate at the physical wave endpoint

**Status** Accepted for [#270](https://github.com/KasenDing/CabinRIR/issues/270)

## Context

A pressure gradient depends on which point moves. The scalar Green function obeys reciprocity in this stationary medium, but exchanging its arguments also exchanges the argument to differentiate. In a cabin, moving the source need not give the negative of moving the microphone.

## Decision

Expand the chosen endpoint into its center and six Cartesian neighbors one grid step away. Run one ordinary scalar batch. Compare the expanded counts when picking an excitation direction. Restore physical point order before taking centered differences. Report the center trace, the derivative in cabin coordinates and all excitation diagnostics. Keep pressure and gradient on the same native and output clocks.

## Consequences

One excitation can record many gradients. Forcing the opposite direction can require seven drives per differentiated point. All probes must clear surfaces and preserve valid interpolation stencils. Using the grid spacing gives a fixed physical step at each resolution and avoids treating the slope inside one trilinear interpolation cell as the local field gradient. The centered difference itself introduces [measurable spatial error](../specs/pffdtd_scene.md#record-a-pressure-gradient).

The result supplies one first derivative at one endpoint. Modeling two directional endpoints together would also require mixed derivatives or another directional basis. FCC uses a different lattice and needs a separate stencil check.
