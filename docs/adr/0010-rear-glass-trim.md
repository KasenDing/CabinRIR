# ADR-0010 — Optional trim at the rear glass

**Status** Accepted for [#171](https://github.com/KasenDing/CabinRIR/issues/171)

## Context

The cabin envelope has one rear window meeting the side glass at each end of the sill. The rearmost post can be the C or D pillar depending on the body. There is no intermediate quarter window in this model. The air below these corners extends to the rear wall, including above a raised cargo floor where present.

## Decision

Use `interior.rear_pillar_depth` in meters for both rear corners. Measure this depth along Y on the rear glass sill. Use `pillar_width` along X on the side windows. Taper each chamfer to the corresponding existing rear eave, following the [windshield construction](0009-windshield-trim.md).

Here the bottom of each cut faces the air. Close it with a downward-facing triangle at sill height. Split the adjacent rear and side wall edges at the two points where this cap meets glass. Both the underside and the exposed chamfer use `door_panel`. Keep the roof, load floor, lower walls and device positions fixed.

## Consequences

Each corner removes a tetrahedron. The cap altitude sets an additional limit on depth and width. An otherwise valid cut can still fail the mesh or occupied-space checks. The option works independently of the front and side pillars. Omitting it preserves previous configurations. This model omits the internal structure of the post, any additional pillar before the rear window, and vehicle-specific mounting or finish.
