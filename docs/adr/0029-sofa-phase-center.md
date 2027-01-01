# ADR-0029 — Use an optional local phase center for SOFA interpolation

**Status** Accepted for [#460](https://github.com/KasenDing/CabinRIR/issues/460)

## Context

Two measurements of the same device can have opposite phases because its acoustic center is displaced from the angular reference. The [complex average](0028-sofa-rings.md) can then produce a null between two equal-magnitude measurements. The displacement and sound speed must come from the measurement setup. A gain null alone does not identify either.

## Decision

Keep exact lookup and ordinary ring interpolation unchanged by default. Accept an explicit local offset **d** in metres and measurement speed *c* in m/s per SOFA channel. In the far field a unit bearing **n** toward the other endpoint shortens the path by **n** · **d**. For exp(+*jωt*), multiply each supporting complex ratio at **nᵢ** by exp(+*jω* (**n** − **nᵢ**) · **d** / *c*) before the usual weighted sum. This removes the modeled phase at the sample and restores it at the query. The on-axis reference cancels. Use the same sign for radiation and reception. Return exact samples directly.

Store the method and per-channel parameters in the optional early-response interpolation metadata. Keep the v1 HDF5 layout, file hashes, pose origins and digital clock unchanged.

## Consequences

This is a plane-wave approximation to the measurement geometry. It cannot correct a change of clock between rings, fit frequency-dependent phase centers or replace missing coverage. It leaves the cabin propagation distance and absolute device calibration alone. Applying the same displacement to the path endpoints would count it twice. Check both level and phase on withheld measurements before adopting an offset.
