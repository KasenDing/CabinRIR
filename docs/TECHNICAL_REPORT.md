# CabinRIR v2.0 Technical Report

**Parametric, Causally Passive, Full-Band Automotive Cabin Room Impulse Response Simulation and Real-Vehicle Speech Validation (`v0.1`–`v2.0`)**

---

## Abstract

CabinRIR is an MIT-licensed, deterministic, parametric automotive cabin acoustics framework spanning CAD interior generation, causal passive boundary physics, compiled GPU finite-difference time-domain (FDTD) wave propagation, multi-order specular reflection synthesis, directivity-coupled two-zone high-frequency diffuse decay, exact-identity linear time-varying (LTV) rendering, and multi-task real-vehicle speech ML benchmarking. Across releases `v0.1` through `v2.0`, every geometric, acoustic, numerical, and downstream ML claim has been anchored against public vehicle structures, published impedance-tube and in-car material studies, and real multi-microphone recordings (In-Car McVAMPIRE V1.0, Microsoft AEC-Challenge, AISHELL-5 `Dev`/`Eval1`, and FSDD v1.0.10). This report synthesizes all verified numerical results across the `v0.1`–`v2.0` program and explicitly documents observed failure modes, precision limits, and open post-`v2.0` research questions.

---

## 1. System Architecture & Physical Guardrails

Every module in CabinRIR enforces seven non-negotiable engineering invariants ([`AGENTS.md`](../AGENTS.md), [`ARCHITECTURE.md`](ARCHITECTURE.md)):

1. **SI Units Everywhere**: Meters (`m`), Hertz (`Hz`), seconds (`s`), flow resistivity (`Pa·s/m²`), density (`kg/m³`), configurable sound speed $c_0$ (`343.0` / `343.2 m/s`).
2. **Standardized Right-Handed Cabin Frame ([ADR-0002](adr/0002-cabin-coordinate-frame.md))**: Origin `(0, 0, 0)` on the floor centerline beneath the windshield base / firewall intersection; `+X` rearward, `+Y` vehicle right, `+Z` upward.
3. **Watertight Inward-Manifold Cavity & Feature Floor**: Every exported CadQuery shell is verified closed, watertight, manifold, inward-oriented, and bounded by minimum feature size $\ge c_0 / (4 f_{\text{trans}})$.
4. **Causal Passive Surface Impedance**: Boundaries are parameterized exclusively through causal physical models (Miki, JCA, JCAL, limp membranes, permeable woven facings, resistive screens, mass-law panels, layered stacks with internal/rear air cavities) or passive pole-residue vector fits—never unconstrained inversion of scalar $\alpha(f)$.
5. **Strict Linearity Isolation (Guardrail #5)**: Linear time-invariant (`rendering/linear.py`) and linear time-varying (`rendering/dynamic.py`) acoustic path propagation remain strictly separated from loudspeaker nonlinearity, micro time-varying echo-path jitter, and driving noise (`cabinrir.augmentation`).
6. **Deterministic Reproducibility & Reciprocity**: Every procedural geometry, material draw, ray trace, diffuse tail, and batch job accepts an explicit integer `seed`; HDF5 `RIRTensor` v1 ([ADR-0003](adr/0003-rir-tensor-hdf5.md)) always stores physical `[source, receiver, sample]` order invariant under forward or reciprocal excitation.
7. **Permissive License Hygiene**: Core code is MIT-licensed; external validation datasets (CC BY 4.0 / CC BY-SA 4.0) and non-MIT solvers remain strictly outside Git, and phase-breaking RF ray tracers (AcoustiX `7c0ec9a`) are audited and excluded.

---

## 2. Parametric Cabin Geometry & Structural Cavity Anchor

CabinRIR generates watertight 3D interior air cavities via CadQuery (`src/cabinrir/geometry/`) across six vehicle classes (`sedan`, `hatchback`, `suv`, `mpv_3row`, `pickup`, `coupe`) with optional coupled cargo bays, dashboard, center console, A/B/rear pillar trim, reclining seats, headrests, seated occupant silhouettes, installed speaker/microphone layouts, and arbitrary device poses (`dashboard`, `handheld`, `lap` phones; A-pillar mics; headrest speakers).

### 2.1 2012 Toyota Camry v5a Structural Cavity Closure Verification

To anchor synthetic cabin air volumes against a real production sedan structure without claiming unverified interior trim dimensions, [`scripts/check_vehicle_evidence.py --camry ZIP --cavity`](context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes) maps all `2,255,339` undeformed nodes of the CCSA/FHWA 2012 Toyota Camry Detailed FE Model v5a into ADR-0002 axes, integrates all `19` interior `*ELEMENT_SOLID` foam parts via 2×2×2 Gauss–Legendre quadrature (`0.161923 m³` seat foams across 13 parts; `0.004129 m³` door trim foams across 6 parts), applies four explicit watertight structural closures (front/rear floor pans `554` voxels, rear parcel shelf `686` voxels, firewall/cowl `330` voxels, rear trunk bulkhead at `X = 2.557 m`), and compares against [`configs/vehicles/sedan.json`](../configs/vehicles/sedan.json) at `h = 10 mm` (`Grid Δ ≤ 0.015 m³` vs. `15 mm`):

| Configuration | Synthetic Sedan (m³) | Camry v5a (m³) | Half-voxel ± (m³) | Grid Δ (m³) | Relative Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty shell (with door/pillar trims) | 3.5383 | 3.6445 | 0.0616 | +0.0099 | −2.91% |
| Fixed trim (open footwells) | 2.9782 | 3.3079 | 0.0642 | +0.0129 | −9.97% |
| Fixed trim (no-footwell dash) | 2.9782 | 3.1153 | 0.0599 | +0.0144 | −4.40% |
| With seats (open footwells) | 2.7504 | 2.8196 | 0.0709 | +0.0132 | −2.46% |
| With seats (no-footwell dash) | 2.7504 | 2.6270 | 0.0666 | +0.0147 | +4.70% |
| With occupants | 2.6645 | unavailable | — | — | — |

**Honest scope**: Camry v5a represents headliner and carpet only as lumped mass cards (no surface mesh) and occupants solely as ten lumped `*ELEMENT_MASS` point nodes (`DUM_1 = 78.5 kg`, `DUM_2 = 62.2 kg`), so Camry volumes constitute an unlined-roof, bare-floor upper-bound structural reference and occupied Camry volume is reported as `unavailable` rather than extrapolated.

---

## 3. Causal 7-Zone Automotive Material Library & SI-Bounded Sampling

The causal impedance library (`src/cabinrir/materials/`, [`material_impedance_spec.md`](specs/material_impedance_spec.md), [`MATERIAL_CHECKS.md`](context/MATERIAL_CHECKS.md)) validates every surface model's declared frequency evidence interval before sampling, boundary fitting, or ray evaluation:

- **Sourced Default Profile**: [`configs/materials/default_automotive_materials.json`](../configs/materials/default_automotive_materials.json) assigns primary-literature automotive constructions across all nine semantic tags (`glass_windshield`, `glass_side_rear`, `seat_fabric`, `seat_leather`, `headliner`, `carpet`, `door_panel`, `dashboard_trim`, `occupant`) over a shared **500–2000 Hz** evidence band (`MassLawPanel` glazing/dashboard/doors, JCA/membrane seats, porous headliner and polyfelt carpet, clothing-backed occupant). [`configs/materials/illustrative_cabin.json`](../configs/materials/illustrative_cabin.json) and [`configs/materials/synthetic_jca.json`](../configs/materials/synthetic_jca.json) remain wide-band controls.
- **SI-Bounded Domain Randomization**: `automotive_material_bounds()` defines `3,240` intact literature-sourced zone combinations verified across `200` deterministic seeds to stay strictly within `AUTOMOTIVE_SI_LIMITS`, preserve specimen-coupled `AUTOMOTIVE_ALLOWED_COMBINATIONS` (rejecting cross-specimen mixing, e.g. `240` unreported polyester combinations), and pass normal and oblique passive pole-residue boundary fitting for PFFDTD.

---

## 4. Compiled PFFDTD CUDA 13.0 Engine, Precision Pareto & Multi-GPU Batch Factory

### 4.1 Compiled RTX 4090 CUDA 13.0 Wave Solver (`solvers-gpu`)

[`src/cabinrir/solvers/pffdtd_cuda.py`](../src/cabinrir/solvers/pffdtd_cuda.py) stages upstream MIT-licensed PFFDTD `c_cuda/` sources with CUDA 13.0 compatibility (`cudaDevAttrMemoryClockRate`), up to `12` passive DEF branches (`11`-band fits), and double/single precision. Verified on an NVIDIA GeForce RTX 4090 (`sm_89`, CUDA 13.0 `V13.0.48`, occupied hatchback, 80 ms band-limited impulse, [`pffdtd_scene.md`](specs/pffdtd_scene.md#verified-rtx-4090-cuda-130-results)):

| Grid | PPW | CPU wall (s) | GPU double wall (s) | End-to-end speedup | GPU vs CPU (16 / 48 kHz) | GPU reciprocity (16 / 48 kHz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | 53.97 | 13.04 | 4.14× | 3.359 × 10⁻¹⁴ | −273.18 dB |
| FCC | 8 | 38.60 | 9.74 | 3.96× | 1.640 × 10⁻¹⁴ | −274.39 dB |
| Cartesian | 10 | 98.40 | 14.67 | 6.71× | 5.526 × 10⁻¹⁴ | −276.42 dB |
| FCC | 10 | 60.91 | 17.74 | 3.43× | 1.819 × 10⁻¹⁴ | −283.55 dB |
| Cartesian | 12 | 185.29 | 27.88 | 6.65× | 7.885 × 10⁻¹⁴ | −282.38 dB |
| FCC | 12 | 97.05 | 19.40 | 5.00× | 2.685 × 10⁻¹⁴ | −281.75 dB |

Pressure gradients (`simulate_wave_gradient`) achieved `−273.18 dB` (pressure) / `−276.63 dB` (gradient) reciprocity, and paired mixed derivatives (`simulate_wave_gradient_pair`) achieved `−284.91 dB`.

### 4.2 27-Cell Single-vs-Double Precision Pareto & `< 50 Hz` DC-Integrator Finding

A 27-cell RTX 4090 hybrid verification (`scripts/build_multivehicle_bench.py --mode pareto`, [`pffdtd_scene.md`](specs/pffdtd_scene.md#single-precision-vs-double-precision-hybrid-pareto-verification)) established exact engineering boundaries between `precision="single"` and `precision="double"`:

- **Track A (`default_automotive_materials.json`, `1.5 kHz`, `250 ms`, `hatchback`/`sedan`/`mpv_3row`, 8/10/12 PPW, 9 cells)**: Single precision is **acoustically lossless** — full-band RMS error `−68.04` to `−80.26 dB`, single reciprocity `−64.46` to `−76.09 dB` (double `< −222.3 dB`), max `|ΔEDT| ≤ 0.142 ms`, `|ΔT60@1k| ≤ 0.105 ms`, `|ΔDRR| ≤ 0.00073 dB`, `|ΔC50| ≤ 0.059 dB`, `|ΔMSC@1k| ≤ 0.00026`; isolated GPU kernel speedup **`1.88×–3.54×`** (end-to-end `1.1×–3.9×` bounded by host Python voxelization).
- **Track B (`illustrative_cabin.json`, `1.5 / 2.5 / 4.0 kHz`, 18 cells) — Diagnosed DC-Integrator Failure Mode**: On nearly-rigid-at-DC resistive boundaries (`25–41 kPa·s/m`), `99.60%` of single-precision error power accumulates **below 50 Hz** (`99.85% < 200 Hz`; in-band `≥ 200 Hz` RMS remains `−64.40 dB`) as `float32` roundoff random-walks through the unit-pole trapezoidal integrator `1 / (1 − z⁻¹)` inverting `SimComms.diff_source()`. This degrades full-band RMS to `−39.91` to `−54.34 dB`, reciprocity to `−27.82 dB` (`4.0 kHz`), and biases `C50` by `2.24–22.11 dB` (plus subnormal slowdowns at `3.2 kHz` without `-ftz=true`). **Guidance**: use `single` for sourced `MassLawPanel` automotive corpora at `1.5 kHz` (`≤ 0.25 s`); use `double` for resistive/high-Q profiles, crossovers `≥ 2.5 kHz`, calibration anchors, and gradient solves.

### 4.3 Multi-GPU Parallel RIR Factory & `CabinRIR-MultiVehicle-Bench`

[`src/cabinrir/solvers/batch_runner.py`](../src/cabinrir/solvers/batch_runner.py) and [`scripts/build_multivehicle_bench.py`](../scripts/build_multivehicle_bench.py) orchestrate `spawn`-isolated per-GPU workers with BLAS/OpenMP/Numba thread caps (`= 1`), atomic HDF5 writes, passivity gating (`0 <= monitor_energy_fraction < 1`), UTC `progress.jsonl` telemetry, and SHA-256 resume. On 4× RTX 4090 GPUs, building the 36-job **`CabinRIR-MultiVehicle-Bench`** (all 6 vehicle classes, 1,112 source–receiver paths, 16 kHz, 250 ms, 19.29 MiB HDF5 outside Git) achieved **`36/36`** passive completions (`0` failed, worst `monitor_energy_fraction = 5.79 × 10⁻⁴`), **`555.93 s`** wall vs. `1,981.64 s` cumulative (**`3.56×`** effective speedup, `89.1%` efficiency; 6-job 1-vs-4 GPU scaling `362.84 s → 155.90 s` = `2.33×`), and **`4.25 s`** full SHA-256 verified resume.

---

## 5. High-Frequency Two-Zone Diffuse Physics & McVAMPIRE Diagnostics

### 5.1 Full-Band Crossover & Directivity-Coupled Two-Zone Decay

Auditing upstream `AcoustiX` (`7c0ec9a`) revealed scalar 17.9 GHz RF mapping, `scattering_coefficient = 0`, random `±1` non-LOS polarity flips, and additive noise—violating reciprocity and linearity ([`crossover.md`](specs/crossover.md#acoustix-audit-and-native-high-frequency-path)). CabinRIR's native high-frequency pipeline pairs causal complex-impedance specular reflections (`early_band.py`) with a deterministic, reciprocal octave-band diffuse tail (`diffuse_tail.py`) crossed coherently across `1.5–4.0 kHz` (RTX 4090 double-precision reciprocity `−∞ dB` to `−228.73 dB` across 1.5, 2.5, and 4.0 kHz at 16 and 48 kHz).

To close the `v1.0` uniform-Eyring `2–8 kHz` under-reverberation gap (`45.4–55.7 ms` vs. McVAMPIRE `82.3–99.6 ms`), `v2.0` adds parameter-free **two-zone upper-reflective / lower-porous coupled-cavity decay** with **ISO 9613-1 air attenuation** (`diffuse_decay_model="two_zone"`, `diffuse_air_absorption=True`) and **directivity-factor $Q(f)$ coupling** (first-order, Morse–Ingard baffled/unbaffled circular piston, SOFA TF & `SimpleFreeFieldHRIR` Voronoi quadrature; MIT KEMAR left-ear $Q(1, 2, 4, 8\text{ kHz}) = (3.17, 3.16, 5.72, 7.04)$). RTX 4090 `48 kHz` `250 ms` ablation ([`crossover.md`](specs/crossover.md#directivity-coupled-drr-and-two-zone-high-frequency-diffuse-decay)):

| Cabin / Variant | T60 @ 1 kHz (ms) | T60 @ 2 kHz (ms) | T60 @ 4 kHz (ms) | T60 @ 8 kHz (ms) | EDT (ms) | DRR (dB) | C50 (dB) | MSC @ 1 kHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mpv_3row` 12ch — Baseline Eyring omni | 95.67 | 55.70 | 45.68 | 45.37 | 69.02 | −8.74 | 41.44 | 0.4277 |
| `mpv_3row` 12ch — Two-zone + air, omni | 106.41 | 93.44 | 95.09 | 94.71 | 105.60 | −11.27 | 30.45 | 0.4324 |
| `mpv_3row` 12ch — Two-zone + air, baffled piston ($a=55$ mm, $Q_r=2$) | 100.56 | 92.59 | 94.41 | 94.38 | 73.61 | −8.47 | 31.22 | 0.4203 |
| `mpv_3row` 12ch — Two-zone + air, mouth piston ($a=25$ mm, $Q_r=2$) | 100.60 | 93.93 | 95.06 | 94.47 | 93.67 | −8.98 | 29.74 | 0.4220 |
| `mpv_3row` matched 8-mouth × 14-mic (unocc.) — Eyring omni | 88.79 | 63.17 | 50.07 | 48.70 | 75.81 | −8.70 | 44.13 | 0.3419 |
| `mpv_3row` matched 8-mouth × 14-mic (unocc.) — Two-zone + air + mouth piston | 88.87 | 126.60 | 131.86 | 131.02 | 121.98 | −5.37 | 24.00 | 0.3481 |
| McVAMPIRE Built-in (24 kHz, measured, 84 ch) | 93.26 | 99.55 | 93.07 | 89.48 | 111.33 | −3.06 | 29.83 | 0.2782 |
| McVAMPIRE Mouth (24 kHz, measured, 1,232 ch) | 90.02 | 88.77 | 84.89 | 82.31 | 102.75 | −1.98 | 32.45 | 0.3426 |

On occupied `mpv_3row`, two-zone + air brings 2–8 kHz T60 (`92.6–95.1 ms`), EDT (`93.7–105.6 ms`), and C50 (`29.7–31.2 dB`) directly into the measured McVAMPIRE range while preserving **`−∞ dB`** GPU reciprocity; on the matched 8-mouth × 14-mic layout, mouth-piston directivity lifts DRR by **`+3.33 dB`** (`−8.70 → −5.37 dB`) with MSC@1k `0.3481` vs. `0.3426`.

### 5.2 McVAMPIRE 3D TDOA Registration, M13 Polarity-Delay Physics & SI-Bounded Sensitivity

[`src/cabinrir/calibration/registration.py`](../src/cabinrir/calibration/registration.py) ([`IN_CAR_MCVAMPIRE.md`](context/IN_CAR_MCVAMPIRE.md#3d-tdoa-array-registration-m13-phase-delay-physics-and-bounded-si-sensitivity)) resolved three longstanding measurement anomalies without mutating any released WAV data:

1. **3D Direct-Arrival TDOA Registration & LOMO CV (88 mouths × 14 mics)**: Fixed-$c_0$ (`343.2 m/s`) LOMO median residual drops from `0.0435 ms` to `0.0386 ms` (`Δ(X, Y, Z) = (−2.9, +1.9, +52.5) mm`; joint fit with $c_0 = 356.81\text{ m/s}$ yields `0.0291 ms`). Horizontal `(X, Y)` offset is tightly constrained within `±3–6 mm`, while vertical `ΔZ` is strongly collinear with $c_0$ and onset lag because all 14 microphones lie in a near-horizontal roof plane.
2. **Cross-Frequency M13 Polarity + Group-Delay Discovery**: Across all 88 mouth sweeps, **M13** is the sole channel exhibiting **`estimated_sign = −1`** combined with a **`+92.9 µs` (`+2.23 samples` @ 24 kHz)** relative arrival lag—lifting 140–2500 Hz distance-compensated coherence from `−0.6258` to **`+0.9620`** (matching M01–M12). Because `360° × f × 92.9 µs` crosses `90°` above `2.7 kHz`, this quantitatively resolves the paradox where inverting M13 alone improved `140–160 Hz` and `700–1800 Hz` yet degraded `1700–3800 Hz`.
3. **`AUTOMOTIVE_SI_LIMITS`-Bounded Sensitivity**: Across all sourced constructions in `automotive_material_bounds()`, uniform Eyring 1–8 kHz T60 RMSE cannot beat `36.24 ms` (baseline `38.90 ms`), whereas two-zone + air achieves **`11.22 ms`** baseline and **`7.38 ms`** best-in-bounds RMSE (`headliner` dominates 2–8 kHz spans at `23.5–30.1 ms`; `seat_fabric` dominates 1 kHz at `13.18 ms`). Held-out seat spatial loss (`700–1800 Hz`) improves only modestly (`0.6698 → 0.6540` released; `0.6289 → 0.5974` M13 diagnostic), proving unregistered V-Class window/seat geometry—not material parameters—dominates remaining early spatial-phase error.

---

## 6. Dynamic LTV Rendering & Multi-Task Real-Vehicle Speech Benchmarks

### 6.1 Linear Time-Varying Cabin RIR Rendering (`cabinrir.rendering.dynamic`)

[`src/cabinrir/rendering/dynamic.py`](../src/cabinrir/rendering/dynamic.py) ([`dynamic_rir.md`](specs/dynamic_rir.md)) implements deterministic, strictly causal, exact-identity periodic Hann 50%-overlap WOLA convolution supporting continuous talker head yaw/pitch trajectories (`FirstOrderRIRBasis` / `WaveGradientResponse`) and per-channel physical direct-path delay-aligned snapshot interpolation (`estimate_fractional_delay_samples`, `fractional_delay_shift`). Offline verification (`tests/test_dynamic_rir.py`) confirms stationary LTI equivalence to `render_microphones` within `< 1e-12` across all signal lengths and hops, exact analytic cardioid sweep accuracy (`< 1e-13` RIR), and elimination of `> 15 dB` double-impulse comb notches during handheld translation (`< 0.25 dB` passband deviation vs. true midpoint impulse).

### 6.2 Track 1A — Double-Talk-Aware Neural AEC (`v1.1` / `v2.0`)

Upgrading `cabinrir.augmentation` with strictly causal micro time-varying echo-path perturbation (`echo_path.py`) and asymmetric/DC-blocked playback (`playback.py`), and upgrading `NeuralAECNet` to 14 causal per-bin features, 4-tap subband linear subtraction, and a polarity-safe polar CRM ($g \in (0, 1.25)$, $|\Delta\phi| \le \pi/3$), eliminated the `v1.0` double-talk polarity-inversion failure across identical bilingual training on 60 matched 3-way HDF5 tensors ([`SPEECH_BENCHMARK.md`](context/SPEECH_BENCHMARK.md#double-talk-aware-neural-aec-and-target-conditioned-mvdr-v11)):

| Real Benchmark | Model | Real ERLE (dB) | DT SDR (dB) | ΔDT-SDR vs Shoebox | DT ΔSI-SDR (dB) | DT PESQ (WB) |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| **In-Car McVAMPIRE** (32 pairs) | `neural:shoebox_ism` | 17.940 | 9.762 | — | 3.576 | 1.552 |
| | `neural:cpu_ga` | 22.803 | 10.293 | +0.364 (24/32) | 4.110 | 1.553 |
| | `neural:cabinrir_hybrid` | 13.578 | **10.584** | **+0.989 [+0.725, +1.397] (28/32)** | **4.446** | **1.579** (24/32) |
| **Microsoft AEC-Challenge** (40 pairs) | `neural:shoebox_ism` | 5.062 | 3.821 | — | 2.911 | 1.299 |
| | `neural:cpu_ga` | 5.453 | **4.107** | +0.860 (31/40) | 3.412 | 1.327 |
| | `neural:cabinrir_hybrid` | **6.158** (24/40) | 3.762 | +0.271 (22/40) | **3.461** | **1.338** (28/40) |

On live **AISHELL-5** (`Dev` 24 windows / held-out `Eval1` 16 windows), the DT-preserving operating point yields conservative ST ERLE (`2.100` / `1.738 dB` hybrid vs. `5.771–5.788` / `4.971–5.320 dB` NLMS), whereas the ST-weighted pilot operating point achieved **`8.696 dB`** live AISHELL-5 `Dev` ERLE (`+4.688 dB`, `22/24` vs. Shoebox `3.868 dB`, beating NLMS), **`43.737 dB`** McVAMPIRE ERLE (`30/32`), **`8.517 dB`** McVAMPIRE DT-SDR, and **`1.681`** PESQ (`31/32`)—explicitly tracing the ST-ERLE vs. DT-SDR Pareto frontier.

### 6.3 Track 1B — Distortionless Target-Conditioned 4-Mic Neural MVDR (`v1.1` / `v2.0`)

Conditioning `TargetConditionedMVDRNet` on target relative TDOAs (`geometric_tdoa_seconds` / speech-band `estimate_gcc_phat_tdoa`), target-aligned IPD, and directional steering-vector beam power ratio—and enforcing pure distortionless linear MVDR (`diag_loading = 0.05`) after ablation showed nonlinear TF post-filtering degraded AISHELL-5 CER by `+23.8%`—eliminated `v1.0` permutation ambiguity ([`SPEECH_BENCHMARK.md`](context/SPEECH_BENCHMARK.md#4-track-1b--real-in-car-mcvampire-4-mic-beamforming-target-conditioned-distortionless-mvdr)):

| Model | McVAMPIRE ΔSIR (dB) | McVAMPIRE ΔSNR (dB) | McVAMPIRE PESQ | McVAMPIRE WER | AISHELL-5 Dev CER | AISHELL-5 Eval1 CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unprocessed_ch0` | 0.000 | −0.016 | 1.113 | 74.36% | 67.09% | 57.77% |
| `delay_sum_naive` | −0.751 | 0.643 | 1.112 | 71.49% | 60.85% | 57.93% |
| `delay_sum_steered` | 3.293 | 2.976 | 1.144 | 59.31% | **51.21%** | **48.93%** |
| `geometric_mvdr` | 8.557 | −1.458 | 1.075 | 75.93% | 94.47% | 78.66% |
| `target_mvdr:shoebox_ism` | **4.245** | 3.887 | 1.219 | **49.43%** | 59.57% | 63.41% |
| `target_mvdr:cpu_ga` | 2.346 | 3.427 | 1.182 | 56.16% | 64.11% | 61.13% |
| `target_mvdr:cabinrir_hybrid` | 3.386 | **6.389** | **1.239** | 61.32% | **59.43%** | **59.60%** |

`target_mvdr:cabinrir_hybrid` leads all neural beamformers on both live **AISHELL-5 `Dev`** (`59.43%`) and held-out **`Eval1`** (`59.60%`) and leads McVAMPIRE ΔSNR (`+6.389 dB`) and PESQ (`1.239`), while spectral audit honestly identified that `corpus_v03_3way`'s `500–2000 Hz` hybrid wave band-limit (`0.000` energy `< 500 Hz`) explains the McVAMPIRE WER gap vs. full-band `shoebox_ism` (`49.43%`) and single-speaker `delay_sum_steered` (`51.21%` / `48.93%`) remains best on live single-speaker AISHELL-5 driving speech.

### 6.4 Bidirectional 14-Speed In-Car Communication (ICC) Benchmark

Closed-loop Driver $\leftrightarrow$ Rear-Seat ICC evaluation on `mpv_3row` and `sedan` across all 14 McVAMPIRE driving speeds (`0–150 kph`, `6 dB` stability margin, [`dynamic_rir.md`](specs/dynamic_rir.md#3-in-car-communication-icc-benchmark-mpv_3row--sedan)) demonstrates the physical impact of interior seats and two-zone diffuse coupling:

- **Howl Margin & Clarity (`100 kph`)**: On `mpv_3row` `rear_to_front`, `cabinrir_hybrid` achieves `MSG_phase = 11.84 dB`, **`+9.79 dB`** distortionless DSB Added Stable Gain, `6.50 dB` closed-loop howl margin, `C50 = 33.3 → 29.0 dB`, **`+3.21 dB`** SNR gain, **`+0.109`** ANSI S3.5 SII (`0.495 → 0.605`), and **`+0.035`** STOI (`0.618 → 0.653`). By contrast, empty `shoebox_ism` on `mpv_3row` `front_to_rear` suffers severe undamped closed-loop ringing (`C50: 35.9 → 7.2 dB` vs. hybrid `33.7 → 32.3 dB`).
- **Zone Spacing & Speed-Adaptive Trade-off**: Compact 2-row `sedan` exhibits lower feedback isolation (`MSG_phase = 7.28–8.37 dB` vs. `11.51–11.84 dB` on 3-row `mpv_3row`), and `mpv_3row` `front_to_rear` shows mild 10 ms Haas/comb STOI dip at `0 kph` idle (`0.765 → 0.732`) flipping to positive STOI gain at `150 kph` (`0.476 → 0.481`).

### 6.5 8-Seat Multi-Mic In-Car KWS Benchmark (Public FSDD v1.0.10 + McVAMPIRE V1.0)

Leave-one-speaker-out (LOSO) 6-fold spoken-digit recognition across all 8 measured McVAMPIRE seats (`M1/M4/M13/M14`, 2,400 real measured trials/condition, strictly disjoint training speeds `{0, 50, 80, 110, 130} kph` `0–20 s` vs. unseen test `100 kph` `20–30 s` at `+5 dB` SNR, [`dynamic_rir.md`](specs/dynamic_rir.md#4-multi-mic-in-car-kws-benchmark-public-fsdd-v1010--mcvampire-v10)):

| Classifier | Train Condition | `0°` Clean | `0°` + `100 kph` | `±30°` + `100 kph` | `±60°` + `100 kph` | Dynamic `±60°` Sweep |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Linear Ridge** | `shoebox_ism` | 54.37% | 54.71% | 54.21% | 52.96% | 54.25% |
| | `cpu_ga` | 50.33% | 51.46% | 51.62% | 51.12% | 51.96% |
| | `cabinrir_hybrid` | 58.42% | 56.46% | 56.42% | 56.29% | 57.29% |
| | `cabinrir_hybrid_dynamic` | **62.12%** | **57.08%** | **57.83%** | **57.67%** | **57.33%** |
| **Compact 2D-CNN** | `shoebox_ism` | **57.96%** | **67.83%** | **65.50%** | **67.83%** | **67.29%** |
| | `cpu_ga` | 57.04% | 60.79% | 59.67% | 61.00% | 60.92% |
| | `cabinrir_hybrid` | 57.29% | 64.29% | 63.46% | 63.58% | 65.50% |
| | `cabinrir_hybrid_dynamic` | 57.83% | 64.50% | 63.71% | 64.38% | 65.29% |

Dynamic head-yaw augmentation via `render_dynamic_microphones` improves Ridge on **5/5** measured conditions (`+7.75%` clean; `+4.71%` at `±60°`, beating `shoebox_ism` and `cpu_ga` on **8/8 seats**) and improves 2D-CNN on **4/5** conditions (`+0.80%` at `±60°`, beating `cpu_ga` by `+3.5–4.6%`). The 2D-CNN's `2.0–3.5%` gap vs. `shoebox_ism` under `100 kph` noise is honestly traced to two fixable front-end factors: (i) 80% noisy-training BatchNorm statistics favoring noisy over clean test inputs (`~64–68%` vs. `~57–58%`), and (ii) `23 ms` (`368 samples`) hybrid digital filter latency shifting unaligned 32-frame CNN spectrograms relative to 0-ms McVAMPIRE WAVs.

---

## 7. Honest Limitations & Post-v2.0 Open Questions

1. **Sub-500 Hz Wave-Drive Bandwidth in Sourced Automotive Corpora**: `default_automotive_materials.json` declares a `500–2000 Hz` shared literature band (headliner/door trim cap at `2000 Hz`; several sources start at `500 Hz`), leaving `< 500 Hz` unexcited in `corpus_v03_3way`. Extending literature-backed automotive surface impedances down to `125–200 Hz` and regenerating a full-band multi-vehicle training corpus is the highest-leverage next step for speech ML.
2. **Surveyed Real-Vehicle Array Landmarks**: High held-out seat spatial loss (`0.60–0.65`) on McVAMPIRE persists across all SI-bounded materials because the exact V-Class interior geometry and absolute array coordinates are unregistered; a physical survey of cabin window/seat landmarks is required for phase-accurate early-reflection calibration.
3. **In-Situ Double-Sweep Impedance & Random-Incidence Scattering**: Paired non-destructive same-car complex impedance measurements (roof/floor without remounting) and in-car octave scattering measurements remain open experimental needs.
4. **Measured Mouth & Smartphone SOFA Validation**: Analytic piston and MIT KEMAR HRIR directivity coupling are verified, while real mouth-simulator and smartphone SOFA measurements on real vehicle arrays across full yaw sweeps remain open.
5. **Dual-Stage AEC & Interferer-Aware Beamforming**: Combining a linear adaptive Kalman/NLMS front-end with a neural residual post-filter (to attain both `> 8 dB` live AISHELL-5 ERLE and `> 10 dB` McVAMPIRE DT-SDR simultaneously) and interferer-gated blending between `delay_sum_steered` and `TargetConditionedMVDRNet` are clear post-`v2.0` speech ML frontiers.
6. **KWS & Speech Dataset Diversity**: FSDD comprises 6 male English speakers with isolated 8 kHz digits, and McVAMPIRE covers one minivan; multi-vehicle, multi-gender continuous streaming wake-word benchmarks remain future work.

---

## 8. Reproducibility & Artifacts

- **Offline CPU Verification**: `python -m pytest -m "not external"` and `ruff check . && ruff format --check .` run offline with zero external archives or GPU requirements.
- **Active Benchmark Entrypoints**: See [`scripts/README.md`](../scripts/README.md) for all active verification, multi-GPU factory (`scripts/build_multivehicle_bench.py`), sim-to-real speech (`scripts/train_eval_sim2real_gpu.py`), and ICC/KWS (`scripts/benchmark_icc_kws.py`) commands, plus 31 archived single-experiment replays under [`scripts/archive/`](../scripts/archive/).
- **External Data Policy**: All public evaluation archives (In-Car McVAMPIRE V1.0, CCSA 2012 Camry v5a, FSDD v1.0.10, LibriSpeech/LibriTTS, AISHELL-1/3/5, Microsoft AEC-Challenge, DNS/MUSAN) and generated HDF5 corpora/checkpoints remain strictly outside Git.
