# ADR-0016 — Specify the load at the back of a porous stack

**Status** Accepted for [#312](https://github.com/KasenDing/CabinRIR/issues/312)

## Context

A lining may face a moving panel across an air gap. A rigid wall sets normal velocity to zero. A measurement of the bare panel instead prescribes a ratio of pressure to normal velocity at the panel face. Placing that impedance at the lining face would skip propagation through both the lining and the gap.

## Decision

Add an optional [passive impedance](0005-complex-impedance.md) as the termination of a porous stack. It comes after the last layer and any air gap. Omission preserves the rigid wall and its original serialization. The stack source covers the termination and its reference plane.

As with [a contact load](0015-fitted-backing.md), a fit can terminate the system but supplies no internal propagation or angular data. Use local reaction for the combined model. Keep [extended reaction](0011-extended-reaction.md) available for rigidly terminated stacks.

## Consequences

The usable band is the intersection of all layer, load and source limits. Verify the discrete approximation against the combined surface, including at the load's branch centers. Energy removed from the cabin may include transmission through the support. The calculation gives no separate prediction of the exterior pressure.
