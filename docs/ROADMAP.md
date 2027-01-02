# CabinRIR Roadmap

The [CPU walkthrough](../README.md#quickstart) generates and replays an array from synthetic inputs. Use this page for pending work, [completed checks](COMPLETED_CHECKS.md) for evidence and the [release plan](VISION_AND_MASTER_PLAN.md) for longer-term goals.

## Current milestone

**Build a traceable seven-zone material library** ([#4](https://github.com/KasenDing/CabinRIR/issues/4)). The [example](../configs/materials/illustrative_cabin.json) covers all nine tags. At 1 kHz it overestimates carpet absorption and underestimates headliner absorption against [published in-car readings](context/MATERIAL_CHECKS.md#check-the-octave-bands). Keep it illustrative until the installed constructions are verified.

- **Without a vehicle**, [reproduce the discrepancy](../CONTRIBUTING.md#first-contributions), then trace one layer or scattering input to its source. [Assemble all seven zones](specs/material_impedance_spec.md#combine-several-contributions) to check their common band.
- **With a vehicle**, take [two independent complex sweeps](specs/material_impedance_spec.md#check-a-second-measurement-before-export) at one marked floor or roof site without remounting. Record [layer order](context/MATERIAL_CHECKS.md#which-side-of-the-foam-holds-the-screen), backing, gap, reference plane, air properties and usable band. [Verify both runs](specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) before and after export. [Separate remounts, sites and cars](context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car).

**Acceptance checks**

- [ ] Verify the remaining trim, seat, clothing and scattering inputs against primary sources. Record which [illustrative layer assumptions](specs/material_impedance_spec.md#what-the-example-establishes) hold for an installed assembly.
- [ ] Publish the sourced default profile and compare its impedance and absorption to reference data over the common valid bands.

### Where to start

| Open issue | Reproduce first | What still needs evidence |
| --- | --- | --- |
| [#4](https://github.com/KasenDing/CabinRIR/issues/4) Installed layers | [Check one material](specs/material_impedance_spec.md#2-seven-zone-reference-material-table) | Which layer properties and scattering values apply in the vehicle? |
| [#7](https://github.com/KasenDing/CabinRIR/issues/7) Vehicle variation | [Check each candidate](specs/material_impedance_spec.md#check-each-candidate-against-its-own-measurement) | Which [parameters vary together](specs/material_impedance_spec.md#check-parameters-from-the-same-specimen) across comparable specimens? |
| [#15](https://github.com/KasenDing/CabinRIR/issues/15) Cabin dimensions | [Check Camry closures and volumes](context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes) | Real-vehicle survey landmarks for McVAMPIRE ([#5](https://github.com/KasenDing/CabinRIR/issues/5)) and trimmed headliner/carpet offsets |
| [#12](https://github.com/KasenDing/CabinRIR/issues/12) Acoustic predictions | [Omit one group of reflections](context/EARLY_WINDOWS.md#which-reflections-change-the-loss) | Do surveyed positions explain [early arrivals](context/EARLY_WINDOWS.md#do-cpu-rays-close-the-energy-gap) and [modal patterns](context/IN_CAR_MCVAMPIRE.md#do-the-peaks-share-a-pressure-pattern)? |
| [#13](https://github.com/KasenDing/CabinRIR/issues/13) Speech tasks | Compare [echo cancellation](context/ECHO_REPLAY.md) and [beamforming](context/BEAMFORMING.md) | Do replay gains transfer to synchronized in-car speech on held-out vehicles? |

In the [minivan comparison](context/EARLY_WINDOWS.md#which-reflections-change-the-loss), omitting side and rear glass paths helped most. Direct sound alone still had lower mean loss. **Check window positions and array registration before fitting glass losses.** The [GM glass drawing](context/VEHICLE_CHECKS.md#gm-ux-van-glass-projections) can test preset dimensions but cannot identify the recorded vehicle.

## Phase 0 — Foundation, Context & Governance

The [project setup](COMPLETED_CHECKS.md#project-setup) includes the [engineering guide](../AGENTS.md) and [contribution guide](../CONTRIBUTING.md).

### Ongoing outreach

- [x] Publish initial `good first issue` tickets for geometry and materials. Maintainers continue engineering work regardless of ticket assignment.

## Phase 1 — Cabin Geometry

The [six cabin presets](COMPLETED_CHECKS.md#cabin-geometry) need real-vehicle comparisons after registration ([#15](https://github.com/KasenDing/CabinRIR/issues/15)).

- [x] Locate the cabin-facing surfaces relative to the [Camry structural reference](context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes), document explicit closures at the [footwells](context/VEHICLE_CHECKS.md#does-the-camry-mesh-enclose-passenger-air), firewall and [rear shelf](context/VEHICLE_CHECKS.md#does-the-rear-shelf-separate-the-trunk), list retained foam solids (`0.161923 m³` seats, `0.004129 m³` door trims), and compare closed passenger air volumes with discretization and closure uncertainties (explicitly documenting omitted headliner/carpet trim masses and unavailable occupied reference volume).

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
