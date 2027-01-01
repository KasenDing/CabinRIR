# ADR-0028 — Bound SOFA interpolation on measured rings

**Status** Accepted for [#418](https://github.com/KasenDing/CabinRIR/issues/418)

## Context

The early renderer needs local bearings for each direct and reflected path. A measured transducer rarely samples all of them. Substituting the nearest direction can introduce abrupt changes. Averaging magnitudes would discard the phase needed for coherent path summation.

## Decision

Keep exact lookup as the default. For patterns sampled on elevation rings, let the caller set a maximum great-circle distance to each supporting sample. Interpolate on-axis-relative complex pressure in azimuth on each bracketing ring, then in elevation. This uses at most four nonnegative weights that sum to one. Work in the local frame before summing paths. Require a measured +X reference and exact frequency bins.

Reject missing coverage and azimuth gaps of at least half a circle. Near a pole a small spherical distance can still span a large unsampled azimuth sector. A measured pole itself has no preferred azimuth. The [early tensor](../specs/rir_tensor.md#filtered-early-responses) keeps one policy for its SOFA files and preserves the per-channel file digests.

## Consequences

For [front-pole measurements](../specs/rendering.md#front-pole-loudspeaker-measurements), explicitly choose local +X as the pole per channel. SOFA bearings alone can describe several ring layouts. Inferring the pole from them can silently change the contributing neighbors. Only the interpolation coordinates change. The physical pose and phase advance still use the original local axes.

Opposite complex gains can cancel. A timing mismatch between measurements can therefore create a false null. The [held-out rings](../specs/rendering.md#hold-out-entire-elevation-rings) show larger high-percentile level errors than nearest lookup despite lower median complex error. The angular limit controls coverage only. No delay correction, frequency interpolation, arbitrary point-cloud triangulation or wave-source approximation is implied.
