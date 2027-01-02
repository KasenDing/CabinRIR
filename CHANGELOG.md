# Changelog

All notable changes to **CabinRIR** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0] — 2027-01-03

Full `v2.0.0` release delivering repository hygiene, high-frequency two-zone & directivity physics, McVAMPIRE array diagnostics, double-talk-aware neural AEC & target-conditioned MVDR, multi-GPU parallel RIR batch production, dynamic LTV cabin rendering, ICC & multi-mic KWS benchmarks, and the consolidated `v2.0` Technical Report (PRs `#622`–`#627`; closed Issues `#618`, `#619`, `#620`, `#621`).

### Added
- **High-Frequency Physics & Array Diagnostics (`#620`, PR `#623`)**: Directivity-factor $Q(f)$ coupling (first-order, Morse–Ingard baffled & unbaffled circular piston, SOFA TF & `SimpleFreeFieldHRIR` spherical Voronoi quadrature) and two-zone upper-reflective/lower-porous coupled-cavity diffuse decay with ISO 9613-1 air attenuation (`diffuse_tail.py`, `hybrid_tensor.py`), plus deterministic 3D direct-arrival TDOA registration with LOMO CV, cross-frequency M13 polarity & `+92.9 µs` group-delay diagnostic, and `AUTOMOTIVE_SI_LIMITS`-bounded sensitivity (`calibration/registration.py`).
- **Multi-GPU Parallel RIR Factory & Single-Precision Pareto (`#621`, PR `#624`)**: CUDA device discovery/precision helpers (`pffdtd_cuda.py`), fault-tolerant `spawn`-isolated multi-GPU parallel RIR factory with atomic HDF5 writes, SHA-256 resume, and passivity gating (`batch_runner.py`, `scripts/build_multivehicle_bench.py`), 27-cell RTX 4090 single-vs-double Pareto verification (documenting lossless `single` on sourced mass-law profiles and the `< 50 Hz` DC-integrator failure mode on resistive profiles), and 36-job 4-GPU `CabinRIR-MultiVehicle-Bench` (3.56× speedup, 0 non-passive).
- **Double-Talk-Aware Neural AEC & Target-Conditioned MVDR (`#619`, PR `#625`)**: Strictly causal micro time-varying echo-path perturbation (`cabinrir.augmentation.echo_path`) and asymmetric/DC-blocked playback (`playback.py`), polarity-safe polar-CRM `NeuralAECNet` (lifting McVAMPIRE DT-SDR by `+15.58 dB` to `+10.584 dB` `28/32` and AEC-Challenge DT-PESQ to `1.338` `28/40`), and distortionless `TargetConditionedMVDRNet` with seek-based bilingual loaders and held-out AISHELL-5 `Eval1` evaluation (eliminating 0 dB SIR permutation ambiguity; lowest neural CER on AISHELL-5 `Dev` `59.43%` and `Eval1` `59.60%`).
- **Dynamic LTV Cabin RIR Rendering & ICC / Multi-Mic KWS Benchmarks (`#621`, PR `#626`)**: Strictly linear time-varying periodic Hann WOLA renderer with exact stationary LTI equivalence (`< 1e-12`), continuous first-order directional rotation, and per-channel physical delay-aligned translation interpolation (`src/cabinrir/rendering/dynamic.py`), plus bidirectional 14-speed ICC (`mpv_3row` & `sedan`) and 8-seat public FSDD + McVAMPIRE multi-mic KWS benchmarks (`scripts/benchmark_icc_kws.py`, `docs/specs/dynamic_rir.md`).
- **Consolidated Technical Report (`#621`, PR `#627`)**: Published [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) synthesizing all verified `v0.1`–`v2.0` physics, GPU scaling, calibration, and real-vehicle speech ML results alongside honest limitations.

### Changed
- Archived 25 completed historical single-experiment replay scripts (19 in PR `#622` + 6 remaining wave/floor/low-frequency scripts in PR `#627`) cleanly under [`scripts/archive/`](scripts/archive/) with updated imports, tests, and documentation references ([#618](https://github.com/KasenDing/CabinRIR/issues/618), [#621](https://github.com/KasenDing/CabinRIR/issues/621)).
- Registered `pytest` markers (`geometry`, `solvers_cpu`, `solvers_gpu`, `external`) in [`pyproject.toml`](pyproject.toml) and switched [`.github/workflows/checks.yml`](.github/workflows/checks.yml) to automated marker-based test discovery ([#618](https://github.com/KasenDing/CabinRIR/issues/618)).
- Bumped package version to `2.0.0` and synchronized [`README.md`](README.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/ROADMAP.md`](docs/ROADMAP.md), [`docs/COMPLETED_CHECKS.md`](docs/COMPLETED_CHECKS.md), and [`scripts/README.md`](scripts/README.md).

## [1.0.0] — 2027-01-02

First full-band, MIT-licensed release delivering core milestones `v0.1` through `v1.0` (PRs `#611`–`#617`; closed Issues `#4`, `#7`, `#12`, `#13`, `#15`).

### Geometry & Vehicle Anchors (`v0.1`)
- Parametric CadQuery cavity generator covering six vehicle classes (`sedan`, `hatchback`, `suv`, `mpv_3row`, `pickup`, `coupe`) with sealed/coupled cargo bays, dashboard, center console, A/B/rear pillar trim, individual seats, headrests, and seated occupants (Issues `#2`, `#3`, `#10`, `#11`).
- Enforced SI units, standardized right-handed cabin frame ([ADR-0002](docs/adr/0002-cabin-coordinate-frame.md)), watertight inward-manifold checks, and `c0 / (4 * target_transition_hz)` minimum feature floor.
- Located 2012 Toyota Camry detailed v5a cabin-facing surfaces, structural footwell/firewall/rear-shelf closures, retained interior foam solids, and comparable closed passenger air-volume bounds (PR `#612`, closed [#15](https://github.com/KasenDing/CabinRIR/issues/15)).

### Causal Material Library & Calibration (`v0.1`)
- Causal passive boundary models: Miki, JCA, JCAL, impervious limp membranes, permeable woven facings, stationary resistive screens, mass-law panels, ordered porous stacks with internal/rear air cavities, and passive pole-residue complex impedance fitting.
- Published literature-sourced seven-zone default profile [`configs/materials/default_automotive_materials.json`](configs/materials/default_automotive_materials.json) across all nine semantic tags over 500–2000 Hz, alongside SI-bounded `automotive_material_bounds()` (3,240 combinations verified across 200 seeds) (PR `#611`, closed [#4](https://github.com/KasenDing/CabinRIR/issues/4) and [#7](https://github.com/KasenDing/CabinRIR/issues/7)).

### CPU Ray Baseline, `RIRTensor` v1 & Measurement Anchors (`v0.2`)
- Standardized HDF5 `RIRTensor` v1 format at 16 and 48 kHz with physical `(source, receiver, sample)` channel ordering invariant under forward/reciprocal execution ([ADR-0003](docs/adr/0003-rir-tensor-hdf5.md), closed [#6](https://github.com/KasenDing/CabinRIR/issues/6)).
- Forward CPU ray-tracing baseline via `pyroomacoustics` (`solvers-cpu`) with octave-dependent scattering and first-order source rotation.
- Opt-in In-Car McVAMPIRE V1.0 checksum-verified downloader and multi-channel calibration metrics (`T60`, `EDT`, `DRR`, `C50`, `MSC`) (closed [#5](https://github.com/KasenDing/CabinRIR/issues/5)).

### Full-Band GPU Hybrid Wave + Specular + Diffuse Solver (`v0.3`)
- Integrated compiled PFFDTD CUDA GPU execution (`solvers-gpu`, CUDA 13 compatibility, up to 12 passive DEF branches including 11-band fits, double & single precision, pressure and mixed-gradient batches, GPU reciprocity ≤ −228 dB) (PR `#613`).
- Audited upstream AcoustiX (`7c0ec9a`) and excluded it from vendoring due to phase-breaking RF/random-sign handling; implemented native causal multi-order specular reflections paired with a deterministic Green-normalized octave-band diffuse tail (`diffuse_tail.py`), 1.5–4.0 kHz coherent linear-phase FIR crossover with sub-sample group-delay alignment (`align_and_combine_bands`), overlap phase/energy continuity diagnostics (`crossover_continuity`), and configurable full-decay duration (`duration_s`) with 250 ms RTX 4090 anchor comparisons against In-Car McVAMPIRE V1.0 (PR `#615`, closed [#12](https://github.com/KasenDing/CabinRIR/issues/12)).

### Multi-Device Rendering, Augmentation & Sim-to-Real Speech Benchmarks (`v0.4`–`v1.0`)
- Multi-microphone rendering for installed arrays (overhead, mirror, A-pillar, headrest) and arbitrary device poses (dashboard, handheld, lap phones) with SOFA directivity and phase-center interpolation, keeping nonlinear playback distortion and multi-speed driving noise strictly separate from linear RIRs.
- Built the multi-vehicle sim-to-real AEC and 4-mic beamforming harness (`cabinrir.augmentation.mixtures`, `scripts/generate_sim2real_corpus.py`, `scripts/run_sim2real_benchmark.py`, `scripts/train_eval_sim2real_gpu.py`) and evaluated 60 matched 3-way HDF5 tensors (`shoebox_ism`, `cpu_ga`, `cabinrir_hybrid`) on real In-Car McVAMPIRE, Microsoft AEC-Challenge, and synchronized live AISHELL-5 recordings (PRs `#614`, `#616`, closed [#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- Froze `v1.0.0` package metadata, `README.md`, and `docs/ROADMAP.md` (PR `#617`).
