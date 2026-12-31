# ADR-0023 — Preserve air spaces inside a lining

**Status** Accepted for [#370](https://github.com/KasenDing/CabinRIR/issues/370)

## Context

Two porous layers can enclose an air space. Moving the same depth behind both layers changes the load on the rear layer. This affects both the pressure and normal velocity reaching the cabin face.

## Decision

Allow a lossless [air layer](../specs/material_impedance_spec.md#place-air-between-layers) inside a porous stack. Use the caller's air and propagate the same pressure and velocity state as in the adjoining layers. Require a porous first layer and keep `air_gap` for the space at the termination. Combine adjacent air spaces into one. This preserves the interpretation and serialization of existing stacks.

## Consequences

Layer order and thickness are part of the assembly source. The normal model assumes a common cross section. [Extended reaction](0011-extended-reaction.md) assumes lateral continuity throughout the stack. Neither model resolves cell walls, leakage or motion of the surrounding frame. A [rigid air gap behind a textile](0021-air-backed-textiles.md) remains a separate termination.
