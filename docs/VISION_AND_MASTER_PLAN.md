# Vision and release goals

<a name="vision-long-horizon-master-plan--anti-drift-guardrails-v01--v10"></a>
<a name="1-long-horizon-north-star"></a>

CabinRIR aims to be an MIT-licensed reference for automotive acoustics. On one workstation, a researcher should be able to vary cabin geometry, occupants and devices, predict the sound at every microphone and test whether those predictions improve speech systems in real cars. The aim is coherent phase across microphones over the full speech band, including diffraction around seats, headrests and occupants.

For work on `main`, start with the [current milestone](ROADMAP.md#current-milestone), [v2.0 Technical Report](TECHNICAL_REPORT.md), [implemented interfaces](ARCHITECTURE.md), [release history](../CHANGELOG.md), and [completed checks](COMPLETED_CHECKS.md). All `v0.1`–`v2.0` milestones shipped in `v2.0.0`; active follow-up work is tracked under [post-`v2.0` follow-up research](ROADMAP.md#post-v20-follow-up-research).

<a name="2-six-anti-drift-guardrails-non-negotiable-red-lines"></a>

## Design principles

| Guardrail | How to check it |
| --- | --- |
| 1. Resolve acoustically relevant geometry | Keep the envelope, seats, headrests, dashboard, console and occupants. Apply the [minimum feature size](specs/parametric_cabin_spec.md#1-coordinate-frame-and-minimum-feature-size) `c0 / (4 * target_transition_hz)`. Represent unresolved trim through scattering (`s ≥ 0.1`). |
| 2. Preserve phase and causality | Model standing waves and diffraction at low frequencies. Use physical models or passive fits with nonnegative resistance for [impedance](specs/material_impedance_spec.md). Scalar absorption alone cannot determine phase. |
| 3. Check multiple vehicles | Keep the parametric generator independent of any single measured vehicle. Include [CCSA geometry](context/VEHICLE_CHECKS.md) and [In-Car McVAMPIRE](context/IN_CAR_MCVAMPIRE.md) checks at each minor release. |
| 4. Verify the hybrid response | Hybrid solver PRs must pass the reciprocity threshold (error below −40 dB), automated group-delay alignment and octave-band energy continuity checks across the target 1.5–4.0 kHz crossover range. |
| 5. Keep impulse responses linear | Model speaker distortion, noise and time variation separately from the [linear array](specs/rir_tensor.md). See [playback](specs/playback.md) and [noise](specs/noise.md). |
| 6. Keep the validator lightweight and the core MIT-compatible | Isolate CAD and solvers in [optional dependencies](../pyproject.toml). Review [third-party terms](context/ECOSYSTEM_SURVEY.md) and keep large assets outside Git. |

<a name="3-release-train-v01--v10"></a>

## Release goals

| Release | Status | Capability and acceptance criteria | Related issues & PRs |
| --- | --- | --- | --- |
| **`v0.1` — Geometry and materials** | Shipped (`v1.0.0`) | Generate tagged, watertight cabins from [JSON or YAML](specs/parametric_cabin_spec.md) for six body classes, including coupled cargo, individual seats, dashboard, console and occupants. Verify seven zones of causal impedance models (Miki, JCA and leather assemblies), literature-sourced defaults and SI-bounded material sampling. | [sedan (#2)](https://github.com/KasenDing/CabinRIR/issues/2), [layouts (#3)](https://github.com/KasenDing/CabinRIR/issues/3), [shells (#10)](https://github.com/KasenDing/CabinRIR/issues/10), [interiors (#11)](https://github.com/KasenDing/CabinRIR/issues/11), [materials (#4)](https://github.com/KasenDing/CabinRIR/issues/4), [randomization (#7)](https://github.com/KasenDing/CabinRIR/issues/7), [vehicle checks (#15)](https://github.com/KasenDing/CabinRIR/issues/15) · PRs `#611`, `#612` |
| **`v0.2` — CPU baseline** | Shipped (`v1.0.0`) | Run [CPU ray tracing](specs/cpu_ray_tracing.md#run-a-synthetic-example) on generated meshes. Store arrays in HDF5 (`RIRTensor` v1). Support McVAMPIRE downloads and octave-band metrics (T60, EDT, DRR, C50 and MSC). | [measurements (#5)](https://github.com/KasenDing/CabinRIR/issues/5), [CPU baseline (#6)](https://github.com/KasenDing/CabinRIR/issues/6) |
| **`v0.3` — Hybrid GPU solver** | Shipped (`v1.0.0`) | Run PFFDTD on CUDA (`solvers-gpu`) with 11-band passive boundary fits and reciprocal pressure and gradient batches. Align phase and delay at 1.5–4.0 kHz crossovers with deterministic Green-normalized diffuse tails. Audit AcoustiX and check closed Camry cavity volumes against CCSA. | [wave solver and crossover (#12)](https://github.com/KasenDing/CabinRIR/issues/12) · PRs `#613`, `#615` |
| **`v0.4` — Devices and playback** | Shipped (`v1.0.0`) | Render overhead, pillar, headrest and phone arrays with SOFA source and microphone patterns. Model loudspeaker nonlinearity, clipping and road, wind and HVAC noise at different speeds for echo cancellation. | [rendering and augmentation (#13)](https://github.com/KasenDing/CabinRIR/issues/13) · PR `#614` |
| **`v1.0` — Speech benchmarks** | Shipped (`v1.0.0`) | Evaluate multi-vehicle GPU sim-to-real AEC (ERLE, PESQ, SDR) and 4-mic beamforming (SIR, WER/CER) on real In-Car McVAMPIRE, Microsoft AEC-Challenge, and synchronized live AISHELL-5 recordings. Freeze `v1.0.0` schemas, metadata, and documentation. | [sim-to-real benchmark (#13)](https://github.com/KasenDing/CabinRIR/issues/13) · PRs `#614`, `#616`, `#617` |
| **`v2.0` — HF physics, LTV & scale** | Shipped (`v2.0.0`) | Directivity-coupled $Q(f)$ & two-zone + ISO 9613-1 diffuse decay, McVAMPIRE 3D TDOA & M13 diagnostics, double-talk-aware neural AEC & target-conditioned MVDR (`Dev`/`Eval1`), 4-GPU batch factory & single-vs-double Pareto, dynamic LTV rendering, bidirectional 14-speed ICC & 8-seat multi-mic KWS, and consolidated Technical Report. | [#618](https://github.com/KasenDing/CabinRIR/issues/618), [#619](https://github.com/KasenDing/CabinRIR/issues/619), [#620](https://github.com/KasenDing/CabinRIR/issues/620), [#621](https://github.com/KasenDing/CabinRIR/issues/621) · PRs `#622`–`#627` |

See [CHANGELOG.md](../CHANGELOG.md) for the `v2.0.0` summary, [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) for consolidated verified results, and [ROADMAP.md](ROADMAP.md#post-v20-follow-up-research) for open post-`v2.0` research tracks.

<a name="4-module-convergence--parallel-handoff-architecture"></a>
<a name="5-governance--autonomy-guidelines-for-contributors"></a>

## Maintaining the contracts

Use the [implementation map](ARCHITECTURE.md#1-end-to-end-pipeline) to follow a change from a cabin preset to microphone signals. Keep changes small and verifiable on CPU. Write an [architecture decision](adr/) before changing the coordinate frame, surface tags, HDF5 schema or crossover strategy.

Separate analytical estimates, simulations and measurements when [recording a result](../CONTRIBUTING.md#where-to-record-a-change). When a milestone passes, link its evidence and promote the next deliverable in the [roadmap](ROADMAP.md) in the same PR.
