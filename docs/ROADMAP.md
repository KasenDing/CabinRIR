# CabinRIR Roadmap

Our goal is to generate reproducible, physically grounded multi-channel cabin impulse responses on a single workstation and validate them against real vehicles.

## Current milestone

**Build a traceable seven-zone material library** ([#4](https://github.com/KasenDing/CabinRIR/issues/4)). The [illustrative profile](../configs/materials/illustrative_cabin.json) covers every surface tag. [Passenger-car measurements](context/MATERIAL_CHECKS.md#passenger-car-floor-and-roof-measurements) show discrepancies at both the floor and roof. A headliner with a roughly 50 mm installed cavity gives different reflection phase in the car and in the tube.

Compare [repeat measurements](specs/material_impedance_spec.md#check-a-second-measurement-before-export) of complex impedance at one marked floor or roof site. Record [layer order](context/MATERIAL_CHECKS.md#which-side-of-the-foam-holds-the-screen), backing, gap, reference plane, air properties and usable band. [Verify the runs](specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) before and after export. [Separate remounts, other sites and other cars](context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car).

- [ ] Verify the remaining trim, seat, clothing and scattering inputs against primary sources. Record which [illustrative layer assumptions](specs/material_impedance_spec.md#what-the-example-establishes) hold for an installed assembly.
- [ ] Publish the sourced default profile and compare its impedance and absorption to reference data over the common valid bands.

### Where to start

For a small contribution, [trace one material input or test one dimension](../CONTRIBUTING.md#first-contributions). The [quickstart](../README.md#quickstart) runs on CPU. Choose an open question below or [find a completed check by topic](COMPLETED_CHECKS.md).

| Open question | What you can run today |
| --- | --- |
| [#4](https://github.com/KasenDing/CabinRIR/issues/4) Which layer properties apply after installation? | [Compare absorption and sources for all nine tags](specs/material_impedance_spec.md#2-seven-zone-reference-material-table), [trace paths by material](specs/early_reflections.md#which-paths-use-a-material) or test [three trim changes on one array](specs/material_impedance_spec.md#run-the-trim-comparison). |
| [#7](https://github.com/KasenDing/CabinRIR/issues/7) What variation is supported across vehicles? | Check [parameter combinations](specs/material_impedance_spec.md#check-parameters-from-the-same-specimen) and [each candidate against its measurement](specs/material_impedance_spec.md#check-each-candidate-against-its-own-measurement) before sampling. A population still needs verification. |
| [#15](https://github.com/KasenDing/CabinRIR/issues/15) Which cabin dimensions and enclosed volumes are comparable? | [Check synthetic volumes](context/VEHICLE_CHECKS.md#synthetic-air-volumes) and [measured point spans](context/VEHICLE_CHECKS.md#check-point-spans-before-registration). Vehicle model terms and registration remain open. |
| [#12](https://github.com/KasenDing/CabinRIR/issues/12) Which acoustic features can a solver reproduce? | Test [mouth turns](context/EARLY_WINDOWS.md#does-turning-a-cardioid-predict-the-measured-level-change), [early energy](context/EARLY_WINDOWS.md#do-cpu-rays-close-the-energy-gap), [rigid MPV modes](specs/wave_grid.md#drive-the-rigid-mpv) or [omitted microphone sites](context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site). |
| [#13](https://github.com/KasenDing/CabinRIR/issues/13) How well do simulated paths transfer to speech tasks? | [Render the configured array](../README.md#simulate-the-configured-array), then review the [echo](context/ECHO_REPLAY.md) and [beamforming](context/BEAMFORMING.md) comparisons with measured paths. |

The [CPU array](specs/cpu_ray_tracing.md#trace-the-configured-array) uses a synthetic material profile at 16 or 48 kHz. The [two-microphone control](specs/cpu_ray_tracing.md#compare-two-hatchback-configurations) adds [metrics](specs/rir_metrics.md) with uniform coefficients. The [measured reference](context/IN_CAR_MCVAMPIRE.md#measured-results) covers relative geometry and acoustic descriptors.

## Phase 0 — Foundation, Context & Governance

The [project setup](COMPLETED_CHECKS.md#project-setup) includes the [engineering guide](../AGENTS.md) and [contribution guide](../CONTRIBUTING.md).

### Ongoing outreach

- [x] Publish initial `good first issue` tickets for geometry and materials. Maintainers continue engineering work regardless of ticket assignment.

## Phase 1 — Cabin Geometry

All six vehicle classes have [watertight, tagged cabin presets](COMPLETED_CHECKS.md#cabin-geometry). [#15](https://github.com/KasenDing/CabinRIR/issues/15) tracks registration and comparison with real vehicles.

- [ ] Locate the exposed glass and carpet relative to the [Camry structural reference](context/VEHICLE_CHECKS.md#how-far-behind-the-glass-are-the-front-headrests). Document closures at the [footwells](context/VEHICLE_CHECKS.md#does-the-camry-mesh-enclose-passenger-air) and [rear shelf](context/VEHICLE_CHECKS.md#does-the-rear-shelf-separate-the-trunk) and list retained solids before comparing air volumes.

## Phase 2 — Causal Acoustic Material Library & Calibration

The [material and calibration checks](COMPLETED_CHECKS.md#materials-and-calibration) cover causal constructions for seven zones. [#4](https://github.com/KasenDing/CabinRIR/issues/4) tracks the default profile and [#7](https://github.com/KasenDing/CabinRIR/issues/7) tracks the evidence for sampling across vehicles.

- [ ] Publish `configs/materials/default_automotive_materials.json` covering glass, fabric seats, leather seats, headliner, carpet, plastic/soft trim, and seated occupants
- [ ] Source a population of compatible automotive constructions including clothing variations. Document the supported mounting conditions and frequency ranges before enabling default draws.
- [ ] Verify the array placement and reflected arrivals against surveyed dimensions before fitting multiple material parameters.

## Phase 3 — Hybrid Wave + Ray-Tracing Solver Pipeline

The [experimental hybrid](specs/crossover.md#render-an-experimental-hybrid-array) runs on CPU. The [simulation checks](COMPLETED_CHECKS.md#simulation) cover wave propagation, ray tracing and crossover. The goal in [#12](https://github.com/KasenDing/CabinRIR/issues/12) is full-band multichannel generation at 16 and 48 kHz on a single GPU.

- [ ] Extend the CPU experiment to a calibrated wave response with 11-band passive boundaries, GPU execution and HDF5 extraction.
- [ ] Check [ray energy interpolation](specs/cpu_ray_tracing.md#choose-how-to-interpolate-ray-energy) against independently measured directions and evaluate AcoustiX for phase-preserving GPU ray tracing.
- [ ] Apply the crossover to calibrated wave and phase-preserving ray responses. Check path-dependent offsets and preserve the emission time in HDF5.
- [ ] Verification gate: reciprocity error < −40 dB, smooth crossover energy/phase continuity, and modal comparison against a cleaned CCSA vehicle anchor

## Phase 4 — Multi-Device Rendering & Speech ML Benchmarks

The [rendering and speech checks](COMPLETED_CHECKS.md#rendering-and-speech) include playback through measured paths. [#13](https://github.com/KasenDing/CabinRIR/issues/13) tracks transfer to in-car echo cancellation, beamforming, communication and keyword spotting.

- [ ] Validate speech mouth and microphone patterns on measured devices. Check the contribution of higher orders on measured arrays and account for diffuse energy.
- [ ] Evaluate on synchronized live in-car AEC and beamforming recordings. Check transfer to held-out vehicles and trained speech systems, including speech quality and recognition error ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
