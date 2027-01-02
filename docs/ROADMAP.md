# CabinRIR Roadmap

The [CPU walkthrough](../README.md#quickstart) generates and replays an array from synthetic inputs. Use this page for pending work, [completed checks](COMPLETED_CHECKS.md) for evidence and the [release plan](VISION_AND_MASTER_PLAN.md) for longer-term goals.

## Current milestone

**Seven-zone literature material library published** ([#4](https://github.com/KasenDing/CabinRIR/issues/4), [#7](https://github.com/KasenDing/CabinRIR/issues/7)). [configs/materials/default_automotive_materials.json](../configs/materials/default_automotive_materials.json) provides primary-literature impedance models across all nine tags over a shared **500–2000 Hz** band and resolves the illustrative 1 kHz carpet overestimation and headliner underestimation against [published in-car readings](context/MATERIAL_CHECKS.md#sourced-default-profile-versus-in-car-readings). [`automotive_material_bounds()`](specs/material_impedance_spec.md#4-sampling-material-profiles) provides a SI-bounded seven-zone candidate population (3,240 combinations) verified across 200 seeds. The older [illustrative profile](../configs/materials/illustrative_cabin.json) remains available as a wide-band control.

- **Without a vehicle**, validate the sourced default with `python -m cabinrir check-materials configs/materials/default_automotive_materials.json --coefficients --frequencies 500 1000 2000` or draw bounded multi-vehicle variations with `automotive_material_bounds()`.
- **With a vehicle**, take [two independent complex sweeps](specs/material_impedance_spec.md#check-a-second-measurement-before-export) at one marked floor or roof site without remounting to replace literature defaults with matched same-car complex impedances and measured scattering. Record [layer order](context/MATERIAL_CHECKS.md#which-side-of-the-foam-holds-the-screen), backing, gap, reference plane, air properties and usable band. [Verify both runs](specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) before and after export. [Separate remounts, sites and cars](context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car).

**Acceptance checks**

- [x] Verify the remaining trim, seat, clothing and scattering inputs against primary sources. Record which [illustrative layer assumptions](specs/material_impedance_spec.md#what-the-example-establishes) hold and what remains unmeasured (installed cavities, bending/coincidence, elastic frame motion and in-car scattering).
- [x] Publish the sourced default profile and compare its impedance and absorption to reference data over the common valid bands ([#4](https://github.com/KasenDing/CabinRIR/issues/4)).

### Where to start

| Open issue | Reproduce first | What still needs evidence |
| --- | --- | --- |
| [#4](https://github.com/KasenDing/CabinRIR/issues/4) Installed layers | [Check one material](specs/material_impedance_spec.md#2-seven-zone-reference-material-table) | Which layer properties and scattering values apply in the vehicle? |
| [#7](https://github.com/KasenDing/CabinRIR/issues/7) Vehicle variation | [Check each candidate](specs/material_impedance_spec.md#check-each-candidate-against-its-own-measurement) | Which [parameters vary together](specs/material_impedance_spec.md#check-parameters-from-the-same-specimen) across comparable specimens? |
| [#15](https://github.com/KasenDing/CabinRIR/issues/15) Cabin dimensions | [Check Camry closures and volumes](context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes) | Real-vehicle survey landmarks for McVAMPIRE ([#5](https://github.com/KasenDing/CabinRIR/issues/5)) and trimmed headliner/carpet offsets |
| [#12](https://github.com/KasenDing/CabinRIR/issues/12) Acoustic predictions | [Omit one group of reflections](context/EARLY_WINDOWS.md#which-reflections-change-the-loss) | Do surveyed positions explain [early arrivals](context/EARLY_WINDOWS.md#do-cpu-rays-close-the-energy-gap) and [modal patterns](context/IN_CAR_MCVAMPIRE.md#do-the-peaks-share-a-pressure-pattern)? |
| [#13](https://github.com/KasenDing/CabinRIR/issues/13) Speech tasks | Compare [multi-vehicle sim-to-real AEC and beamforming](context/SPEECH_BENCHMARK.md#multi-vehicle-gpu-sim-to-real-benchmarks-v04--v10) | Target-conditioned neural beamforming and double-talk-weighted AEC losses |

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

- [x] Publish `configs/materials/default_automotive_materials.json` covering glass, fabric seats, leather seats, headliner, carpet, plastic/soft trim, and seated occupants ([#4](https://github.com/KasenDing/CabinRIR/issues/4))
- [x] Source a population of compatible automotive constructions including clothing variations. Document the supported mounting conditions and frequency ranges before enabling default draws ([#7](https://github.com/KasenDing/CabinRIR/issues/7)).
- [ ] Verify the array placement and reflected arrivals against surveyed dimensions before fitting multiple material parameters.

## Phase 3 — Hybrid Wave + Ray-Tracing Solver Pipeline

Extend the [CPU hybrid](specs/crossover.md#render-an-experimental-hybrid-array) and [simulation checks](COMPLETED_CHECKS.md#simulation) to full-band multichannel output at 16 and 48 kHz on one GPU ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).

- [x] Extend the CPU experiment to a calibrated wave response with 11-band passive boundaries, compiled CUDA GPU execution (`solvers-gpu`), and HDF5 extraction ([`pffdtd_cuda.py`](../src/cabinrir/solvers/pffdtd_cuda.py), PR #613).
- [x] Evaluate [AcoustiX (`7c0ec9a`)](context/ECOSYSTEM_SURVEY.md#1-open-source-acoustic-solvers) for phase-preserving GPU ray tracing (audited & excluded due to 17.9 GHz scalar RF mapping, random ±1 non-LOS polarity flips, and additive noise) and implement native full-band high-frequency synthesis combining causal multi-order specular reflections with a deterministic Green-normalized octave-band diffuse tail ([`diffuse_tail.py`](../src/cabinrir/solvers/diffuse_tail.py)).
- [x] Apply the 1.5–4.0 kHz coherent crossover (`crossover.py`, `align_and_combine_bands`, `crossover_continuity`) with configurable full-decay duration (`duration_s`) to GPU wave and high-frequency responses, preserving emission latency in HDF5.
- [x] Verification gate: RTX 4090 GPU reciprocity ≤ −228 dB (< −40 dB gate) across 1.5, 2.5, and 4.0 kHz at 16 & 48 kHz, overlap phase/energy continuity checks, and 250 ms full-decay `sedan` / `mpv_3row` anchor comparison against In-Car McVAMPIRE V1.0 (honestly documenting unregistered array geometry and high-frequency Eyring T60 discrepancies for follow-up calibration).

## Phase 4 — Multi-Device Rendering & Speech ML Benchmarks

Check whether [replay results](COMPLETED_CHECKS.md#rendering-and-speech) transfer to in-car echo cancellation, beamforming, communication and keyword spotting ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).

- [ ] Validate speech mouth and microphone patterns on measured devices. Check the contribution of higher orders on measured arrays and account for diffuse energy.
- [x] Evaluate on synchronized live in-car AEC and beamforming recordings. Check transfer to held-out vehicles and trained speech systems, including speech quality and recognition error ([`SPEECH_BENCHMARK.md`](context/SPEECH_BENCHMARK.md#multi-vehicle-gpu-sim-to-real-benchmarks-v04--v10), [#13](https://github.com/KasenDing/CabinRIR/issues/13)).
