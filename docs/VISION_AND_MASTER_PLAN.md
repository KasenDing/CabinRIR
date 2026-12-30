# Vision, Long-Horizon Master Plan & Anti-Drift Guardrails (v0.1 → v1.0)

This document defines CabinRIR's long-horizon technical direction from foundation (`v0.1`) to a validated open-source release (`v1.0`). It exists to keep parallel teams and contributors aligned on **what CabinRIR is building, what it deliberately avoids, and how independent tracks converge without architectural drift**.

## 1. Long-Horizon North Star

By `v1.0`, CabinRIR should be the **open, MIT-licensed reference platform for parametric automotive cabin acoustics**:

- **Physically faithful across the full speech band**: Accurate low/mid-frequency standing-wave modes, seat/headrest/occupant diffraction, and coherent inter-microphone phase via GPU FDTD, seamlessly stitched with phased high-frequency ray tracing.
- **Parametric and multi-vehicle by design**: One validated YAML/JSON specification generates watertight, semantically tagged cavities across six passenger vehicle classes (`sedan`, `hatchback`, `suv`, `mpv_3row`, `pickup`, `coupe`) with tunable seat layouts, occupants, built-in speakers/mic arrays, and arbitrary smartphones.
- **Anchored to real vehicles, built for speech ML**: Quantitatively verified against real measured car RIRs (`In-Car McVAMPIRE`) and real-vehicle geometry anchors (`CCSA FE`), with reproducible downstream AEC, beamforming, ICC, and KWS benchmarks proving measurable sim-to-real gains over shoebox ISM baselines.

## 2. Six Anti-Drift Guardrails (Non-Negotiable Red Lines)

Automotive acoustic simulation projects commonly derail in six predictable ways. Every milestone, PR, and design review must enforce these guardrails:

| Drift Risk | What Going Off-Track Looks Like | CabinRIR Guardrail |
| :--- | :--- | :--- |
| **1. Cosmetic CAD bloat** | Spending months modeling steering-wheel spokes, HVAC louvers, buttons, or sculpted trims (< 2.5 cm), which collapses FDTD CFL time steps without acoustic benefit. | Enforce the acoustic detail floor (`c0 / (4 * target_transition_hz)`). Keep macro-geometry (envelope, separated seats, headrests, console, dashboard, occupants) and compensate micro-trim via high-frequency scattering (`s >= 0.1`). |
| **2. Phase-blind / non-causal shortcuts** | Falling back to energy-only ray tracing below the 300–600 Hz Schroeder frequency, or inverting scalar `α(f)` directly into complex `Z_n(f)`. | All wave-domain boundaries must come from causal physical models (`Miki`, `JCA`, limp-membrane/resonant models, or passive pole-residue fitting) with `Re(Z_n) >= 0`. Never invert scalar `α(f)` into unconstrained impedance. |
| **3. Single-car overfitting vs. zero real-car anchoring** | Either hardcoding one scraped OEM mesh (losing multi-vehicle ML generalization) or generating purely synthetic RIRs with no measurement validation. | Keep the parametric generator as the primary engine for ML diversity, and require objective `In-Car McVAMPIRE` & `CCSA` anchor checks at every minor release. |
| **4. Discontinuous hybrid stitching** | Combining voxelized FDTD and continuous ray tracing without correcting sub-voxel staircasing delay or crossover energy/phase steps. | Every hybrid solver PR must pass reciprocity error `< -40 dB`, automated group-delay alignment across `f_c ∈ [1.5, 4.0] kHz`, and smooth octave-band energy continuity. |
| **5. Conflating LTI RIRs with full AEC realism** | Treating linear RIRs as sufficient for automotive AEC, or entangling nonlinear speaker distortion and road noise inside the physical wave solver. | Keep the physical LTI `RIRTensor` pipeline pure; place loudspeaker nonlinearity, time-varying head/window perturbations, and multi-speed road/wind/HVAC noise in the dedicated post-RIR `augmentation/` layer. |
| **6. Dependency & license creep** | Pulling in AGPL (`gpuRIR`), `CC-BY-NC` (`RLR-Audio-Propagation`, `ShapeNetCore`), or `No AI` 3D assets, or breaking the lightweight CPU validator with heavy CAD/CUDA imports. | Preserve MIT core hygiene, isolate heavy libraries in optional extras (`[yaml]`, `[geometry]`, `[solvers-cpu]`, `[solvers-gpu]`), and never commit large binaries (`.wav`, `.h5`, `.stl`, `.obj`, `.sofa`) to git. |

## 3. Release Train (v0.1 → v1.0)

| Release | Core Capability & Convergence Gate | Key Tracks / Issues |
| :--- | :--- | :--- |
| **`v0.1` — Geometry & Causal Materials** | Watertight, semantically tagged parametric cabins across all 6 body classes (including coupled cargo, separated seats, dashboard/console, and seated occupants) + verified 7-zone causal Miki/JCA/leather impedance library & bounded domain randomizer. | [sedan (#2)](https://github.com/KasenDing/CabinRIR/issues/2), [layouts (#3)](https://github.com/KasenDing/CabinRIR/issues/3), [shells (#10)](https://github.com/KasenDing/CabinRIR/issues/10), [interiors (#11)](https://github.com/KasenDing/CabinRIR/issues/11), [materials (#4)](https://github.com/KasenDing/CabinRIR/issues/4), [randomization (#7)](https://github.com/KasenDing/CabinRIR/issues/7), [vehicle checks (#15)](https://github.com/KasenDing/CabinRIR/issues/15) |
| **`v0.2` — Real-Vehicle Anchors & CPU Baseline** | `In-Car McVAMPIRE` downloader + objective octave-band metric suite (`T60`, `EDT`, `DRR`, `C50`, `MSC`) + `RIRTensor` HDF5 contract + `pyroomacoustics v0.10+` CPU ray-tracing baseline running end-to-end on generated CabinRIR meshes. | [measurements (#5)](https://github.com/KasenDing/CabinRIR/issues/5), [CPU baseline (#6)](https://github.com/KasenDing/CabinRIR/issues/6) |
| **`v0.3` — Hybrid GPU Wave + Ray-Tracing Core** | `PFFDTD` CUDA adapter with 11-band passive boundary fitting + acoustic reciprocity batching (pressure & gradient recording) + phase/delay-aligned crossover stitching (`f_c ∈ [1.5, 4.0] kHz`) + optional `AcoustiX` GPU phased RT backend + CCSA geometric anchor check. | [wave solver and crossover (#12)](https://github.com/KasenDing/CabinRIR/issues/12) |
| **`v0.4` — Multi-Device Rendering & AEC Realism** | Arbitrary in-cabin device rendering (overhead/A-pillar/headrest arrays, dashboard/handheld/lap smartphones), SOFA talker/mic directivity synthesis, and modular post-RIR AEC augmentation (loudspeaker nonlinearity, clipping, multi-speed road/wind/HVAC noise). | [rendering and augmentation (#13)](https://github.com/KasenDing/CabinRIR/issues/13) |
| **`v1.0` — Open Sim-to-Real Speech ML Benchmark** | Reproducible benchmark proving measurable generalization gains of CabinRIR hybrid RIRs over shoebox ISM and pure GA baselines on real in-car AEC (ERLE/PESQ/SDR), beamforming (SIR/WER), and KWS evaluations; frozen v1.0 schemas and documentation. | [sim-to-real benchmark (#13)](https://github.com/KasenDing/CabinRIR/issues/13) |

## 4. Module Convergence & Parallel Handoff Architecture

Independent teams can advance simultaneously by respecting five frozen handoff contracts:

```text
CabinSpec (JSON/YAML, ADR-0002 right-handed frame, SI units)
   ├──► geometry/      ──► CabinShell (watertight Trimesh + per-face semantic tags)
   └──► materials/     ──► MaterialProfile (7-zone causal Z_n(f), octave α(f), scattering s)
                              │
                              ▼
                        solvers/ (PFFDTD low/mid wave + PRA/AcoustiX high GA + crossover)
                              │
                              ▼
                        RIRTensor (HDF5 / SOFA: float32 [S, M, T] + full provenance metadata)
                              ├──► calibration/  (In-Car McVAMPIRE metrics & inverse fitting)
                              └──► rendering/ & augmentation/ (SOFA directivity, devices, AEC realism)
```

## 5. Governance & Autonomy Guidelines for Contributors

1. **Small, verifiable PRs**: Prefer focused PRs (one module or capability per PR) with CPU-runnable unit tests and explicit separation of optional extras.
2. **ADR-first for contract changes**: Any change to the coordinate frame, semantic surface tag vocabulary, `RIRTensor` HDF5 schema, or crossover strategy requires an ADR under `docs/adr/NNNN-short-title.md`.
3. **Honest status reporting**: Distinguish clearly in docs and PRs between *analytical estimates*, *synthetic simulation outputs*, and *real-vehicle measurements*.
4. **Update the roadmap on completion**: Whenever a PR closes a milestone issue, check off the item in `docs/ROADMAP.md` and promote the next active milestone in the same PR.
