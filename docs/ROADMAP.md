# CabinRIR Roadmap

The [CPU walkthrough](../README.md#quickstart) generates and replays an array from synthetic inputs. Use this page for pending work, [completed checks](COMPLETED_CHECKS.md) for evidence and the [release plan](VISION_AND_MASTER_PLAN.md) for longer-term goals.

## Current milestone

**v2.0 shipped (all `v0.1`–`v2.0` milestones complete; tracking issues [#4](https://github.com/KasenDing/CabinRIR/issues/4), [#7](https://github.com/KasenDing/CabinRIR/issues/7), [#12](https://github.com/KasenDing/CabinRIR/issues/12), [#13](https://github.com/KasenDing/CabinRIR/issues/13), [#15](https://github.com/KasenDing/CabinRIR/issues/15), [#618](https://github.com/KasenDing/CabinRIR/issues/618), [#619](https://github.com/KasenDing/CabinRIR/issues/619), [#620](https://github.com/KasenDing/CabinRIR/issues/620), [#621](https://github.com/KasenDing/CabinRIR/issues/621) closed). See the [v2.0 Technical Report](TECHNICAL_REPORT.md) for the complete end-to-end synthesis.**

- **Geometry (`#15`)**: Six parametric vehicle presets plus [Camry structural cavity closures, foam solid retention, and air-volume bounds](context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes).
- **Materials (`#4`, `#7`)**: Literature-sourced 7-zone [`default_automotive_materials.json`](../configs/materials/default_automotive_materials.json) across all nine tags over a shared **500–2000 Hz** band plus SI-bounded [`automotive_material_bounds()`](specs/material_impedance_spec.md#4-sampling-material-profiles) (3,240 combinations verified across 200 seeds); [`illustrative_cabin.json`](../configs/materials/illustrative_cabin.json) retained as a wide-band control.
- **Full-band GPU hybrid solver, two-zone HF physics & multi-GPU factory (`#12`, `#620`, `#621`)**: Compiled PFFDTD CUDA GPU execution (`solvers-gpu`, 11-branch passive fits, double reciprocity ≤ −228 dB, 27-cell single-vs-double Pareto guidance), 4-GPU parallel batch factory (`batch_runner.py`, 36-job `CabinRIR-MultiVehicle-Bench`, 3.56× scaling), directivity-factor $Q(f)$ coupling, [two-zone coupled-cavity + ISO 9613-1 diffuse decay](specs/crossover.md#directivity-coupled-drr-and-two-zone-high-frequency-diffuse-decay), and [McVAMPIRE 3D TDOA / M13 polarity diagnostics](context/IN_CAR_MCVAMPIRE.md#3d-tdoa-array-registration-m13-phase-delay-physics-and-bounded-si-sensitivity).
- **Dynamic LTV rendering & real-vehicle speech ML benchmarks (`#13`, `#619`, `#621`)**: [Exact-identity periodic Hann WOLA dynamic rendering & bidirectional 14-speed ICC / 8-seat multi-mic KWS benchmarks](specs/dynamic_rir.md) plus [double-talk-aware neural AEC & distortionless target-conditioned MVDR benchmarks](context/SPEECH_BENCHMARK.md#double-talk-aware-neural-aec-and-target-conditioned-mvdr-v11) across In-Car McVAMPIRE, Microsoft AEC-Challenge, and AISHELL-5 `Dev` / `Eval1`.

### Post-v2.0 follow-up research

| Frontier (closed baseline) | Reproduce baseline first | Open scientific question |
| --- | --- | --- |
| In-situ car impedance & scattering ([#4](https://github.com/KasenDing/CabinRIR/issues/4), [#7](https://github.com/KasenDing/CabinRIR/issues/7)) | [Two-sweep installed check](specs/material_impedance_spec.md#check-a-second-measurement-before-export) and [parameter coupling](specs/material_impedance_spec.md#check-parameters-from-the-same-specimen) | Capture matched same-car double-sweep complex impedances (floor/roof without remounting) and in-car random-incidence scattering, plus cross-specimen parameter covariance |
| Registered McVAMPIRE array landmarks & high-frequency diffuse decay ([#15](https://github.com/KasenDing/CabinRIR/issues/15), [#12](https://github.com/KasenDing/CabinRIR/issues/12), [#620](https://github.com/KasenDing/CabinRIR/issues/620)) | [Two-zone diffuse & directivity Q(f) ablation](specs/crossover.md#directivity-coupled-drr-and-two-zone-high-frequency-diffuse-decay) and [3D TDOA / M13 polarity / bounded-SI diagnostics](context/IN_CAR_MCVAMPIRE.md#3d-tdoa-array-registration-m13-phase-delay-physics-and-bounded-si-sensitivity) | Two-zone + ISO 9613-1 air decay closed the 2–8 kHz T60, EDT, and C50 gaps (`45–56 ms` → `93–95 ms`), and TDOA/polarity diagnostics resolved M13's `−1` + `+92.9 µs` lag and vertical `ΔZ`/`c0` collinearity; physical survey of V-Class window/seat landmarks ([#5](https://github.com/KasenDing/CabinRIR/issues/5)) remains needed to close early spatial-phase residuals |
| Target-conditioned beamforming & double-talk AEC ([#13](https://github.com/KasenDing/CabinRIR/issues/13), [#619](https://github.com/KasenDing/CabinRIR/issues/619)) | [v1.1 double-talk AEC and target-conditioned MVDR](context/SPEECH_BENCHMARK.md#double-talk-aware-neural-aec-and-target-conditioned-mvdr-v11) | Polarity-safe DT-aware `NeuralAECNet` + causal echo-path perturbation lifted McVAMPIRE DT-SDR to `+10.58 dB` (`28/32`) and AEC-Challenge DT-PESQ to `1.338` (`28/40`), and distortionless `TargetConditionedMVDRNet` eliminated 0 dB SIR permutation ambiguity (`49.4%–61.3%` WER vs. `71.5%` `delay_sum_naive`; hybrid leads neural CER on AISHELL-5 `Dev` `59.43%` & held-out `Eval1` `59.60%`); extending training RIRs below `500 Hz` and closing the single-speaker gap vs. GCC-PHAT `delay_sum_steered` (`51.21%` / `48.93%`) remain open next steps |
| Measured device directivity & diffuse order ([#620](https://github.com/KasenDing/CabinRIR/issues/620)) | [Directional early rendering](specs/rendering.md#render-an-array-through-directional-hdf5) and [directivity-coupled two-zone diffuse tail](specs/crossover.md#directivity-coupled-drr-and-two-zone-high-frequency-diffuse-decay) | Analytic first-order/piston & SOFA/HRIR Voronoi $Q(f)$ coupling landed with `−∞ dB` GPU reciprocity; validate measured directional mouth and smartphone SOFA patterns on real multi-mic car arrays across full yaw sweeps |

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
