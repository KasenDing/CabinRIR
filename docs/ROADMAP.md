# CabinRIR Roadmap

Generate reproducible, physically grounded multichannel cabin impulse responses on one workstation and validate them against real vehicles.

## Current milestone

**Build a traceable seven-zone material library** ([#4](https://github.com/KasenDing/CabinRIR/issues/4)). The [example](../configs/materials/illustrative_cabin.json) covers all nine tags. [In-car measurements](context/MATERIAL_CHECKS.md#passenger-car-floor-and-roof-measurements) show discrepancies at the floor and roof.

Next, [repeat a complex impedance measurement](specs/material_impedance_spec.md#check-a-second-measurement-before-export) at one marked floor or roof site. Record [layer order](context/MATERIAL_CHECKS.md#which-side-of-the-foam-holds-the-screen), backing, gap, reference plane, air properties and usable band. [Verify both runs](specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) before and after export. [Separate remounts, sites and cars](context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car).

- [ ] Verify the remaining trim, seat, clothing and scattering inputs against primary sources. Record which [illustrative layer assumptions](specs/material_impedance_spec.md#what-the-example-establishes) hold for an installed assembly.
- [ ] Publish the sourced default profile and compare its impedance and absorption to reference data over the common valid bands.

### Where to start

Try the [CPU quickstart](../README.md#quickstart), [trace one input or test one dimension](../CONTRIBUTING.md#first-contributions), or [find a completed check](COMPLETED_CHECKS.md).

| Open issue | What to check |
| --- | --- |
| [#4](https://github.com/KasenDing/CabinRIR/issues/4) Installed layers | [Assemble all seven zones](specs/material_impedance_spec.md#combine-several-contributions), then compare with [illustrative absorption](specs/material_impedance_spec.md#2-seven-zone-reference-material-table) or [reflections by material](specs/early_reflections.md#which-paths-use-a-material). |
| [#7](https://github.com/KasenDing/CabinRIR/issues/7) Vehicle variation | Check [parameter combinations](specs/material_impedance_spec.md#check-parameters-from-the-same-specimen) and [each candidate against its measurement](specs/material_impedance_spec.md#check-each-candidate-against-its-own-measurement). |
| [#15](https://github.com/KasenDing/CabinRIR/issues/15) Cabin dimensions | Check [synthetic volumes](context/VEHICLE_CHECKS.md#synthetic-air-volumes) or inspect [measured spans](context/VEHICLE_CHECKS.md#check-point-spans-before-registration) before registration. |
| [#12](https://github.com/KasenDing/CabinRIR/issues/12) Acoustic predictions | Test [mouth turns](context/EARLY_WINDOWS.md#does-turning-a-cardioid-predict-the-measured-level-change), [early energy](context/EARLY_WINDOWS.md#do-cpu-rays-close-the-energy-gap), [rigid MPV modes](specs/wave_grid.md#drive-the-rigid-mpv) or [omitted microphone sites](context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site). |
| [#13](https://github.com/KasenDing/CabinRIR/issues/13) Speech tasks | [Render the array](../README.md#simulate-the-configured-array) and compare [echo cancellation](context/ECHO_REPLAY.md) and [beamforming](context/BEAMFORMING.md) on measured paths. |

For baselines, see the [CPU array](specs/cpu_ray_tracing.md#trace-the-configured-array), [two-microphone control](specs/cpu_ray_tracing.md#compare-two-hatchback-configurations), [metrics](specs/rir_metrics.md) and [measured paths](context/IN_CAR_MCVAMPIRE.md#measured-results).

## Phase 0 — Foundation, Context & Governance

The [project setup](COMPLETED_CHECKS.md#project-setup) includes the [engineering guide](../AGENTS.md) and [contribution guide](../CONTRIBUTING.md).

### Ongoing outreach

- [x] Publish initial `good first issue` tickets for geometry and materials. Maintainers continue engineering work regardless of ticket assignment.

## Phase 1 — Cabin Geometry

The [six cabin presets](COMPLETED_CHECKS.md#cabin-geometry) need real-vehicle comparisons after registration ([#15](https://github.com/KasenDing/CabinRIR/issues/15)).

- [ ] Locate the exposed glass and carpet relative to the [Camry structural reference](context/VEHICLE_CHECKS.md#how-far-behind-the-glass-are-the-front-headrests). Document closures at the [footwells](context/VEHICLE_CHECKS.md#does-the-camry-mesh-enclose-passenger-air) and [rear shelf](context/VEHICLE_CHECKS.md#does-the-rear-shelf-separate-the-trunk) and list retained solids before comparing air volumes.

## Phase 2 — Causal Acoustic Material Library & Calibration

Use the [material and calibration checks](COMPLETED_CHECKS.md#materials-and-calibration) for [default inputs](https://github.com/KasenDing/CabinRIR/issues/4) and [sampling bounds](https://github.com/KasenDing/CabinRIR/issues/7).

- [ ] Publish `configs/materials/default_automotive_materials.json` covering glass, fabric seats, leather seats, headliner, carpet, plastic/soft trim, and seated occupants
- [ ] Source a population of compatible automotive constructions including clothing variations. Document the supported mounting conditions and frequency ranges before enabling default draws.
- [ ] Verify the array placement and reflected arrivals against surveyed dimensions before fitting multiple material parameters.

## Phase 3 — Hybrid Wave + Ray-Tracing Solver Pipeline

Extend the [CPU hybrid](specs/crossover.md#render-an-experimental-hybrid-array) and [simulation checks](COMPLETED_CHECKS.md#simulation) to full-band multichannel output at 16 and 48 kHz on one GPU ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).

- [ ] Extend the CPU experiment to a calibrated wave response with 11-band passive boundaries, GPU execution and HDF5 extraction.
- [ ] Check [ray energy interpolation](specs/cpu_ray_tracing.md#choose-how-to-interpolate-ray-energy) against independently measured directions and evaluate AcoustiX for phase-preserving GPU ray tracing.
- [ ] Apply the crossover to calibrated wave and phase-preserving ray responses. Check path-dependent offsets and preserve the emission time in HDF5.
- [ ] Verification gate: reciprocity error < −40 dB, smooth crossover energy/phase continuity, and modal comparison against a cleaned CCSA vehicle anchor

## Phase 4 — Multi-Device Rendering & Speech ML Benchmarks

Check whether [replay results](COMPLETED_CHECKS.md#rendering-and-speech) transfer to in-car echo cancellation, beamforming, communication and keyword spotting ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).

- [ ] Validate speech mouth and microphone patterns on measured devices. Check the contribution of higher orders on measured arrays and account for diffuse energy.
- [ ] Evaluate on synchronized live in-car AEC and beamforming recordings. Check transfer to held-out vehicles and trained speech systems, including speech quality and recognition error ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
