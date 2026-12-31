# ADR-0020 — Preserve a passive branch's resonance on the wave clock

**Status** Accepted for [#332](https://github.com/KasenDing/CabinRIR/issues/332)

## Context

A [continuous surface fit](0005-complex-impedance.md) can contain a narrow resonance between the 121 frequencies used to fit the wave boundary. Even the [angular retry](0014-oblique-boundary-error.md) can miss it. Simply dividing all three physical coefficients by the solver air impedance shifts the center because the trapezoidal update warps frequency.

## Decision

Keep the existing searches in order. If they exceed the error budget, try one direct conversion for a complete passive surface that fits the branch limit. A load beneath a facing or inside a stack describes only part of the boundary and cannot supply this conversion.

For each in-band resonance let ω₀ = √(K/M), x = ω₀ Δt / 2 and Z₀ = ρ₀ c₀. Use

```text
D = M cos²(x) / Z₀
E = R / Z₀
F = K (sin(x) / x)² / Z₀
```

With Ω = 2 tan(ω Δt / 2) / Δt the discrete reactance DΩ − F/Ω vanishes at ω₀. Its derivative there is 2D sec²(x) = 2M/Z₀. The mapping preserves the center, resistance and local reactance slope of that branch. The slope determines how quickly the response changes on either side. For branches without an in-band resonance, retain (M, R, K) / Z₀. This also avoids evaluating trigonometric corrections above Nyquist.

## Consequences

The conversion preserves passivity. It does not generally match the sum of branches at any one frequency. Check the full response again on the requested band and incidence range using the [same acceptance test](../specs/pffdtd_boundary.md#fit-and-acceptance). A tighter budget can still fail. Neither the conversion nor the choice of candidate uses the original measurements. Compare the final coefficients with those observations independently.
