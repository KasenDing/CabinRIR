# ADR-0044 — Select the wave band separately for hybrid arrays

**Status** Accepted for [#603](https://github.com/KasenDing/CabinRIR/issues/603). Extends [ADR-0043](0043-wave-drive-band.md).

## Context

The [seven-zone profile](../specs/material_impedance_spec.md#combine-several-contributions) covers 500–2000 Hz. Its wave and early passbands can both span the crossover, but shortening the early interval alone still requests wave fits at 200 Hz.

## Decision

Expose the point adapter's design band for the entire wave batch, including every gradient probe. Keep the early interval independent so wider early data remain usable. Preserve both defaults. Reject either passband if it misses any of 1200–1800 Hz. Record both intervals in the existing [tensor metadata](../specs/rir_tensor.md#experimental-hybrid-responses).

## Consequences

Switching profiles never silently changes the drive. Compare materials at the same two settings. Raising the wave floor sacrifices low-frequency coverage. The grid, crossover, clocks and reference burst stay unchanged.
