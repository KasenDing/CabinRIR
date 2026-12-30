# Specification: Automotive Acoustic Material Impedance & Calibration

This specification defines the baseline acoustic material parameters, causal impedance models, domain randomization bounds, and in-situ calibration protocol for CabinRIR (`src/cabinrir/materials/` and `src/cabinrir/calibration/`).

## 1. Acoustic Absorption Balance in Passenger Cabins

Published automotive sound-package breakdowns indicate that interior absorption is dominated by seats and porous trim rather than hard surfaces:

- **Seats**: ~47%
- **Headliner**: ~17%
- **Floor carpet**: ~9%
- **Door panels**: ~9%
- **Rear package tray**: ~7%
- **Glass & hard trim**: remainder (~11%)

For a typical European wagon cabin (21.68 m² interior surface area), switching from fabric seats to leather seats lowers average 1 kHz absorption from ᾱ ≈ 0.41 (*T*<sub>60</sub> ≈ 58 ms) to ᾱ ≈ 0.35 (*T*<sub>60</sub> ≈ 68 ms), increasing the reverberant sound pressure level by ~1.1 dB.

## 2. Seven-Zone Reference Material Table

| Zone Tag | Typical α @ 1 kHz | Recommended Boundary Model | Physical Parameter Ranges (SI Units) | High-Freq Scattering *s* |
| :--- | :--- | :--- | :--- | :--- |
| `glass_windshield` / `glass_side_rear` | `0.03` (`0.01–0.05`) | Hard resistive α (mid/high *f*); optional low-*f* panel compliance (< 300 Hz) | Constant α ∈ [0.01, 0.05] | `0.10 – 0.15` |
| `seat_fabric` | `0.89` (unoccupied) | **Miki** or **JCA** equivalent fluid over rigid backing | Open-cell PU foam: ϕ ∈ [0.90, 0.995], σ ∈ [10,000, 32,000] Pa·s/m² (flexible PU ~10k–16k), *h* ∈ [0.05, 0.12] m | `0.45 – 0.70` |
| `seat_leather` | `0.61` (unoccupied) | **Complex surface impedance *Z*<sub>n</sub>(*f*)** (impervious/micro-perforated skin + foam mass-spring resonance) | Measured complex impedance curve or limp-membrane + Miki/JCA backing | `0.40 – 0.65` |
| `headliner` | `0.60` (13 mm molded glass fiber) | **Miki (Qunli foam)** or **JCA** | ϕ ≈ 0.99, σ ∈ [10,500, 16,800] Pa·s/m², *h* ∈ [0.013, 0.025] m, α<sub>∞</sub> ≈ 1.01 | `0.20 – 0.35` |
| `carpet` | `0.18–0.42` (6–12 mm); up to `0.6–0.8` (luxury) | **Miki (fiber)** or **JCA** multi-layer felt/pad | Fiber felt: ϕ ≈ 0.96, σ ∈ [5,300, 12,800] Pa·s/m², *h* ∈ [0.006, 0.020] m; dense PU pad: ϕ ∈ [0.77, 0.88], σ ∈ [72,000, 124,000] Pa·s/m² | `0.25 – 0.45` |
| `dashboard_trim` / `door_panel` | Hard plastic `0.02–0.06`; soft-touch trim `~0.18` | Constant or octave-band resistive α | α ∈ [0.02, 0.20] depending on soft-touch/fabric insert share | `0.20 – 0.40` |
| `occupant` | Octave bands (125–4k Hz): `0.29 / 0.43 / 0.51 / 0.68 / 0.71 / 0.73` (Sabine units/person) | Equivalent porous clothing layer + rigid body core | Sampled across light (summer) to heavy (winter) clothing ranges | `0.70 – 0.80` |

*Primary references: COMSOL Car Cabin Acoustics Tutorial (App ID 15013); DTU Forum Acusticum 2023 Porous Compilation; del Rey et al. (Applied Acoustics, 2012); John & Wang SEA Carpet Study; Farina (I3DA 2021); MDPI Applied Sciences (2024).*

## 3. Causal Impedance Requirement

Direct inversion of scalar absorption α(*f*) into complex surface impedance *Z*<sub>n</sub>(*f*) is ill-posed because reflection phase is discarded, causing severe modal frequency errors below 500 Hz.

- **Miki Model (1990)** is preferred over classic Delany–Bazley (1970) because Miki enforces positive real impedance and causality at low frequencies. Always check the validity range (0.01 < *f* / σ < 1.00).
- **Johnson–Champoux–Allard (JCA)** five-parameter model (ϕ, σ, α<sub>∞</sub>, Λ, Λ') should be used when richer viscous/thermal dissipation data are available. Do **not** mix individual JCA parameters borrowed from incompatible papers.
- **Time-Domain FDTD Export**: Convert analytical *Z*<sub>n</sub>(*f*) curves into passive, stable digital boundary filters (e.g., pole-residue vector fitting) compatible with `PFFDTD`.

**Example for the Miki range check.** Take an illustrative fabric seat foam with σ = 16,000 Pa·s/m². Substituting frequency in Hz and resistivity in Pa·s/m² into the rule above gives 160 < *f* < 16,000 Hz. The 125 Hz band falls below the range, 250 Hz is inside it and both endpoints are excluded. This example tests the bounds only and supplies no measured impedance data.

## 4. Domain Randomization & In-Situ Calibration Without an Impedance Tube

1. **Physically Bounded Domain Randomization (ML Training)**:
   - Sample porous parameters (σ, ϕ, *h*) within the physical bounds of Section 2 rather than sampling uncorrelated per-band α(*f*) values.
   - Guarantees causal phase, realistic cross-band correlation, and broad vehicle-to-vehicle generalization.
2. **In-Situ Calibration (Real-Vehicle Alignment)**:
   - When targeting a specific vehicle or validating against `In-Car McVAMPIRE`, optimize the 7-zone (σ, *h*) parameters via metaheuristics (GA/PSO) or differentiable reflection rendering (e.g., `DiffRIR`) to minimize a multi-term loss over octave-band *T*<sub>60</sub>, EDT, DRR, and low-frequency modal transfer-function error.
