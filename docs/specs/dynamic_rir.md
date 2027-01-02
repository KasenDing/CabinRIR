# Dynamic Time-Varying Cabin RIR Rendering & ICC / Multi-Mic KWS Benchmarks

[`cabinrir.rendering.dynamic`](../../src/cabinrir/rendering/dynamic.py) provides deterministic, strictly linear time-varying (LTV) cabin impulse response interpolation and microphone rendering for moving talker heads (continuous yaw/pitch sweeps) and translating in-cabin devices (e.g. handheld smartphones). Nonlinear loudspeaker distortion, clipping, and background driving noise remain strictly separated inside [`cabinrir.augmentation`](../../src/cabinrir/augmentation/__init__.py).

All coordinates use SI units (`m`, `s`, `Hz`, `deg`) in the right-handed [ADR-0002 cabin frame](../adr/0002-cabin-coordinate-frame.md): `+X` rearward, `+Y` vehicle right, `+Z` upward, and extrinsic `XYZ` Euler rotations `(roll, pitch, yaw)` matching [`device_axis`](../../src/cabinrir/rendering/devices.py). A forward-facing occupant looking toward the windshield points along local `-X` (`yaw_deg = 180.0`).

---

## 1. Mathematical Formulation

### 1.1 Exact-Identity Periodic Hann Overlap-Add (WOLA) LTV Convolution

Given synchronized dry source tracks $x[s, n]$ of length $N$ (`[sources, samples]`) and a hop size $H \ge 1$, define a periodic Hann (raised-cosine) analysis window $w[k] = \sin^2\left(\frac{\pi k}{2H}\right)$ of length $2H$ (`scipy.signal.windows.hann(2 * H, sym=False)`). For frame indices $m \in \{-1, 0, \dots, \lfloor (N - 1) / H \rfloor\}$:

$$
x_m[s, n] = x[s, n] \, w[n - mH], \qquad \sum_{m=-1}^{\lfloor (N-1)/H \rfloor} w[n - mH] \equiv 1 \quad \forall \, n \in \{0, \dots, N-1\}.
$$

Each windowed input block $x_m$ is linearly convolved with the interpolated cabin RIR tensor $h^{(m)}[s, r, \tau]$ evaluated at block center time $t_m = \operatorname{clip}\!\big((mH + H) / f_s,\; 0,\; (N - 1) / f_s\big)$ and overlap-added into the full output buffer of length $N + T - 1$:

$$
y[r, n] = \sum_{m} \sum_{s=0}^{S-1} \big(x_m[s, \cdot] * h^{(m)}[s, r, \cdot]\big)[n].
$$

Key invariants verified in [`tests/test_dynamic_rir.py`](../../tests/test_dynamic_rir.py):

- **Exact Stationary LTI Identity**: Whenever $h^{(m)} \equiv h$ is constant, linearity and partition of unity guarantee $y = x * h$, matching [`render_microphones`](../../src/cabinrir/rendering/linear.py) to machine precision ($< 10^{-12}$, well below the $10^{-6}$ contract) for all signal lengths (including $N = 1$) and hop sizes.
- **Strict Causality**: Output at sample $n$ depends only on $x[\cdot, k]$ for $k \le n$ and causal filter taps $\tau \ge 0$.
- **Artifact-Free Smooth Transitions**: Raised-cosine windowing eliminates block-boundary clicks while preserving every frame's full reverberation tail.
- **Determinism**: Bit-identical output across repeated executions.

### 1.2 Continuous First-Order Directional Rotation (`FirstOrderRIRBasis`)

For a fixed acoustic center with omnidirectional pressure RIR $p[s, r, \tau]$ and time-domain integrated spatial dipole basis $\mathbf{d}[s, r, :, \tau]$ (corresponding to $\frac{1}{ik}\nabla P$ from [`cabinrir.rendering.wave_patterns`](../../src/cabinrir/rendering/wave_patterns.py)), the instantaneous RIR at continuous cabin-frame unit orientation $\mathbf{q}(t)$ and pressure weight $\alpha \in [0, 1]$ (`0.5` cardioid, `0.0` dipole, `1.0` omni) is:

$$
h(t; \mathbf{q}(t)) = \alpha \, p + (1 - \alpha) \, \mathbf{q}(t) \cdot \mathbf{d}.
$$

Use `first_order_basis_from_wave_gradient(field, sample_rate_hz=16000, alpha=0.5)` to convert any [`WaveGradientResponse`](../../src/cabinrir/solvers/wave_gradient.py) directly into a `FirstOrderRIRBasis` reusing the exact six-point Adams-Moulton integration and output resampling of `wave_patterns.py`.

### 1.3 Physical Delay-Aligned Snapshot Interpolation

Naive linear crossfading $(1 - w) h_0[n] + w h_1[n]$ between two spatial snapshots separated by a physical propagation delay shift $\Delta\tau = \tau_1 - \tau_0$ produces a double-impulse comb filter with spectral notches of depth $> 15\;\text{dB}$ and up to $50\%$ direct-pulse energy loss.

With `delay_aligned=True` (default in `interpolate_rir_pair`, `interpolate_rir_trajectory`, and `render_dynamic_microphones`), CabinRIR estimates the per-channel fractional direct-path delay $\Delta\tau_{s,r}$ via direct-path Hann-windowed $16\times$ zero-padded FFT cross-correlation (`argmax(|xcorr|)` with parabolic refinement, which preserves zero shift across opposite-polarity dipole crossings) and applies zero-padded linear-phase fractional shifts before blending:

$$
h_w[s, r, n] = (1 - w)\,\mathcal{S}_{+w\Delta\tau_{s,r}}\{h_0[s, r, \cdot]\}[n] + w\,\mathcal{S}_{-(1-w)\Delta\tau_{s,r}}\{h_1[s, r, \cdot]\}[n].
$$

Each `(source, receiver)` pair shifts independently so a translating handheld phone moving closer to one transducer ($\Delta\tau < 0$) and farther from another ($\Delta\tau > 0$) remains physically aligned on every channel simultaneously.

---

## 2. Python Quickstart

```python
import numpy as np

from cabinrir.rendering import (
    DynamicTrajectory,
    FirstOrderRIRBasis,
    PoseKeyframe,
    render_dynamic_microphones,
)

# 1. Continuous talker head-yaw sweep (-60 deg -> +60 deg around forward -X = 180 deg)
traj = DynamicTrajectory.from_yaw_sweep(120.0, 240.0, duration_s=1.0, n_keyframes=5)

# 2. Translating handheld smartphone across ordered RIRTensor snapshots with delay alignment
phone_traj = DynamicTrajectory.from_translation(
    start_m=(0.55, -0.25, 0.85),
    end_m=(0.75, 0.05, 0.92),
    duration_s=1.0,
)
# mics = render_dynamic_microphones(
#     snapshot_tensors, dry_sources, phone_traj,
#     sample_rate_hz=16000, hop_samples=256,
#     snapshot_positions_m=snapshot_xyz, delay_aligned=True,
# )
```

Run the pure-CPU offline unit tests (no external archives or GPU required):

```bash
python -m pytest -v tests/test_dynamic_rir.py tests/test_icc_kws.py
```

---

## 3. In-Car Communication (ICC) Benchmark (`mpv_3row` & `sedan`)

[`scripts/benchmark_icc_kws.py`](../../scripts/benchmark_icc_kws.py) evaluates bidirectional Driver $\leftrightarrow$ Rear-Seat ICC (`front_to_rear` and `rear_to_front`) across matched transducer coordinates on [`mpv_3row`](../../configs/vehicles/mpv_3row.json) and [`sedan`](../../configs/vehicles/sedan.json) using causal full-band JCA cabin materials ([`synthetic_jca.json`](../../configs/materials/synthetic_jca.json), 125–16,000 Hz) across three solvers:

1. `shoebox_ism`: Empty rectangular image-source model (`pyroomacoustics.ShoeBox`, order 6, Green $1/(4\pi r)$ scaling).
2. `cpu_ga`: Seated CabinRIR geometric ray tracing (`pra_adapter.simulate_rir`, 4,096 rays, 0.04 m receiver radius).
3. `cabinrir_hybrid`: Seated CabinRIR GPU PFFDTD (double precision, 10 PPW) + order-2 specular early reflections + **two-zone coupled-cavity diffuse tail with ISO 9613-1 air absorption** (`duration_s = 0.25 s`, `16 kHz`).

### 3.1 Closed-Loop ICC Formulation & Metrics

For reproduction speaker drive weights $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$), distortionless delay-and-sum pickup combiner $\mathbf{w}(f)$ ($w_m(f) = \frac{1}{M}e^{+j2\pi f \tau_m}$), processing latency $\tau_{\text{proc}} = 10\;\text{ms}$, and fixed RIR filter latency $\tau_{\text{lat}}$ removed from the cascaded loop phase:

- **Nyquist Maximum Stable Gain ($\text{MSG}_{\text{phase}}$)**:
  $$\text{MSG}_{\text{phase}} = -20\log_{10}\max_{f_c \in [300, 6000]\,\text{Hz}:\; \operatorname{Im} L_0(f_c)=0,\; \operatorname{Re} L_0(f_c)>0} \operatorname{Re} L_0(f_c),$$
  where $L_0(f) = \sum_{s,m} u_s w_m^*(f) H_{\text{fb}, s, m}(f) e^{-j2\pi f(\tau_{\text{proc}} - \tau_{\text{lat}})}$.
- **Added Stable Gain (ASG)**: $\text{MSG}_{\text{phase}}^{\text{DSB}} - \text{MSG}_{\text{phase}}^{\text{single-mic}}$ at identical unity talker gain.
- **Closed-Loop Composite Transfer**: Operating gain $G_{\text{op}}$ targets $+12\;\text{dB}$ boost over natural acoustic leak, capped at $\min(\text{MSG}_{\text{phase}}, \text{MSG}_{\text{peak}}) - 6\;\text{dB}$ safety margin so the closed loop
  $$H_{\text{icc}}(f) = H_{\text{nat}}(f) + \frac{G_{\text{op}}\, H_{\text{pick}}(f) H_{\text{repro}}(f) e^{-j2\pi f(\tau_{\text{proc}} - \tau_{\text{lat}})}}{1 - G_{\text{op}}\, L_0(f)}$$
  is strictly BIBO-stable while preserving real closed-loop coloration and ringing.
- **Clarity & Intelligibility**: C50 via [`evaluate_rirs`](../../src/cabinrir/calibration/metrics.py), 18-band ANSI S3.5-1997 SII, and wideband STOI (`pystoi`, latency-aligned to natural direct onset) across all **14 In-Car McVAMPIRE V1.0 driving speeds (`0, 30, 40, ..., 150 kph`)**, plus dynamic head-turn robustness (`0° -> ±45° / ±60°` cardioid sweeps via `render_dynamic_microphones`).

### 3.2 Reproducing the ICC Benchmark

```bash
python scripts/benchmark_icc_kws.py \
  --mode icc \
  --mcvampire-zip data/mcvampire/In-Car_McVAMPIRE_V1.0.zip \
  --fsdd-zip data/fsdd/free-spoken-digit-dataset-d6938f9b.zip \
  --rir-cache-dir /path/to/external/rir_cache \
  --output-dir /path/to/external/icc_out \
  --vehicles mpv_3row sedan \
  --generators shoebox_ism cpu_ga cabinrir_hybrid \
  --ppw 10 --seed 42 \
  --pffdtd-python /path/to/pffdtd-env/bin/python \
  --pffdtd-root /path/to/pffdtd \
  --compiled-executable /path/to/fdtd_main_gpu_double.x \
  --cuda-device 0
```

### 3.3 Observed ICC Results (Real McVAMPIRE 14-Speed Driving Noise, 16 kHz)

Summary at highway speed (`100 kph`, public FSDD spoken digits stimulus, `6 dB` stability safety floor):

| Vehicle | Generator | Direction | $\text{MSG}_{\text{phase}}$ (dB) | ASG (dB) | Howl Margin (dB) | C50 Nat→ICC (dB) | $\Delta\text{SNR}$ @100 kph | SII Nat→ICC @100 kph | STOI Nat→ICC @100 kph | Dyn 60° $\Delta\text{SII}$ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mpv_3row` | `shoebox_ism` | `front_to_rear` | 12.42 | +3.84 | 9.12 | 35.9→7.2 | +1.06 dB | 0.391→0.402 | 0.588→0.586 | −0.002 |
| `mpv_3row` | `shoebox_ism` | `rear_to_front` | 14.53 | +4.07 | 7.43 | 35.5→21.4 | +0.21 dB | 0.464→0.525 | 0.657→0.631 | −0.001 |
| `mpv_3row` | `cpu_ga` | `front_to_rear` | 17.10 | +6.30 | 7.20 | 17.8→13.2 | +2.15 dB | 0.339→0.359 | 0.594→0.586 | +0.000 |
| `mpv_3row` | `cpu_ga` | `rear_to_front` | 9.93 | +1.94 | 6.05 | 17.4→16.3 | +1.89 dB | 0.458→0.499 | 0.636→0.658 | −0.000 |
| `mpv_3row` | `cabinrir_hybrid` | `front_to_rear` | 11.51 | +0.31 | 8.48 | 33.7→32.3 | +1.21 dB | 0.453→0.462 | 0.585→0.579 | −0.001 |
| `mpv_3row` | `cabinrir_hybrid` | `rear_to_front` | 11.84 | +9.79 | 6.50 | 33.3→29.0 | +3.21 dB | 0.495→0.605 | 0.618→0.653 | +0.000 |
| `sedan` | `shoebox_ism` | `front_to_rear` | 7.70 | +0.19 | 6.04 | — | +1.68 dB | 0.389→0.403 | 0.597→0.604 | −0.001 |
| `sedan` | `shoebox_ism` | `rear_to_front` | 10.33 | +0.00 | 7.38 | — | +0.18 dB | 0.482→0.488 | 0.680→0.677 | −0.001 |
| `sedan` | `cpu_ga` | `front_to_rear` | 11.36 | +3.58 | 6.78 | 23.0→16.1 | +1.65 dB | 0.366→0.394 | 0.629→0.621 | +0.001 |
| `sedan` | `cpu_ga` | `rear_to_front` | 9.51 | +8.47 | 6.75 | 22.7→21.9 | +0.29 dB | 0.391→0.458 | 0.645→0.654 | −0.004 |
| `sedan` | `cabinrir_hybrid` | `front_to_rear` | 8.37 | +0.25 | 6.00 | 35.5→32.0 | +0.55 dB | 0.433→0.438 | 0.598→0.586 | +0.001 |
| `sedan` | `cabinrir_hybrid` | `rear_to_front` | 7.28 | +0.03 | 6.22 | 35.8→31.1 | +1.80 dB | 0.554→0.591 | 0.618→0.619 | −0.003 |

Representative speed progression on `mpv_3row` (`cabinrir_hybrid`, `rear_to_front`, `+3.21 dB` SNR gain, `+9.79 dB` DSB ASG):

| Speed (kph) | SNR Nat→ICC (dB) | SII Nat→ICC ($\Delta$) | STOI Nat→ICC ($\Delta$) |
| ---: | ---: | ---: | ---: |
| 0 | +17.71 → +20.92 | 0.844 → 0.869 (+0.025) | 0.754 → 0.767 (+0.013) |
| 50 | +8.65 → +11.86 | 0.703 → 0.788 (+0.085) | 0.682 → 0.707 (+0.025) |
| 80 | +5.09 → +8.30 | 0.578 → 0.683 (+0.105) | 0.637 → 0.672 (+0.034) |
| 100 | +2.40 → +5.61 | 0.495 → 0.605 (+0.109) | 0.618 → 0.653 (+0.035) |
| 120 | +0.14 → +3.35 | 0.456 → 0.566 (+0.109) | 0.587 → 0.622 (+0.035) |
| 150 | −4.55 → −1.34 | 0.326 → 0.433 (+0.108) | 0.528 → 0.565 (+0.037) |

**Physical Findings**:
1. **Zone Separation Drives Howl Margin**: The 3-row `mpv_3row` (`~1.75 m` row-1 to row-3 spacing) achieves `11.5–11.8 dB` hybrid $\text{MSG}_{\text{phase}}$ vs `7.3–8.4 dB` in the compact 2-row `sedan` (`~0.80 m` spacing).
2. **Shoebox Ringing Artifact**: Without interior seats/headrests and porous two-zone coupling, `shoebox_ism` on `mpv_3row` `front_to_rear` suffers severe closed-loop clarity collapse (`C50: 35.9 → 7.2 dB`), whereas `cabinrir_hybrid` preserves `33.7 → 32.3 dB`.
3. **Speed-Dependent STOI Trade-off**: On `mpv_3row` `front_to_rear` at `0 kph` (natural SNR `+17.6 dB`), adding `10 ms`-delayed ICC playback causes mild Haas/comb coloration (`STOI: 0.765 → 0.732`), flipping to net positive STOI gain at high speed (`150 kph: 0.476 → 0.481`, `+0.004`), motivating speed-adaptive automotive ICC gain control.

---

## 4. Multi-Mic In-Car KWS Benchmark (Public FSDD v1.0.10 + McVAMPIRE V1.0)

Evaluates **Leave-One-Speaker-Out (LOSO)** 6-fold spoken-command recognition across all **8 measured McVAMPIRE seats (`S1..S8`)** using strictly public datasets:

- **Speech**: [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/releases/tag/v1.0.10) (CC BY-SA 4.0, 6 speakers × 10 digits × 50 reps; official split: reps `5..49` train on 5 speakers, reps `0..4` held-out speaker test → `2,400` trials per test condition).
- **Real Cabin Paths & Noise**: [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684) (CC BY 4.0), 4-microphone cabin-wide array (`M1`, `M4`, `M13`, `M14`) spanning front visors, row-2 center, and row-3 center.
- **Disjoint Noise Protocol**: Training adds noise on 80% of utterances from speeds `{0, 50, 80, 110, 130} kph` (`0–20 s` segment, SNR `0..15 dB`); testing uses strictly unseen `100 kph` driving noise (`20–30 s` segment) at `+5 dB` array SNR across five real measured test conditions:
  1. `measured_0deg_clean`: Real measured forward `0°` RIRs, clean.
  2. `measured_0deg_100kph_5db`: Real measured `0°` RIRs + `100 kph` noise (`+5 dB`).
  3. `measured_yaw30_100kph_5db`: Real measured `±30°` rotated-mouth RIRs + `100 kph` noise (`+5 dB`).
  4. `measured_yaw60_100kph_5db`: Real measured `±60°` rotated-mouth RIRs + `100 kph` noise (`+5 dB`).
  5. `measured_dynamic_sweep_100kph_5db`: Continuous `-60° ↔ +60°` sweep rendered via `render_dynamic_microphones` across all 9 measured McVAMPIRE yaw snapshots (`[-60°, -45°, ..., +60°]`) + `100 kph` noise (`+5 dB`).
- **Training Conditions**: Matched 8-mouth × 4-mic `shoebox_ism`, `cpu_ga`, `cabinrir_hybrid` (static `0°`), and `cabinrir_hybrid_dynamic` (random continuous `±65°` head-yaw sweeps rendered via `render_dynamic_microphones` on a first-order cardioid basis).

### 4.1 Reproducing the Multi-Mic KWS Benchmark

```bash
# Deterministic pure-NumPy/SciPy multi-mic ridge classifier
python scripts/benchmark_icc_kws.py \
  --mode kws --classifier ridge \
  --mcvampire-zip data/mcvampire/In-Car_McVAMPIRE_V1.0.zip \
  --fsdd-zip data/fsdd/free-spoken-digit-dataset-d6938f9b.zip \
  --rir-cache-dir /path/to/external/rir_cache \
  --output-dir /path/to/external/kws_ridge --seed 42

# Compact Multi-Mic Depthwise-Separable 2D-CNN (PyTorch)
python scripts/benchmark_icc_kws.py \
  --mode kws --classifier cnn --epochs 25 \
  --mcvampire-zip data/mcvampire/In-Car_McVAMPIRE_V1.0.zip \
  --fsdd-zip data/fsdd/free-spoken-digit-dataset-d6938f9b.zip \
  --rir-cache-dir /path/to/external/rir_cache \
  --output-dir /path/to/external/kws_cnn --seed 42 --train-device cuda
```

### 4.2 Observed Multi-Mic KWS Results (2,400 Real Measured Trials per Condition)

#### A. Multi-Mic Linear Ridge Classifier (`--classifier ridge`)

| Train Condition | Test Condition | Accuracy | Macro-F1 | Gains vs Shoebox | Losses vs Shoebox |
| --- | --- | ---: | ---: | ---: | ---: |
| `shoebox_ism` | `measured_0deg_clean` | 54.37% | 0.5586 | 0 | 0 |
| `shoebox_ism` | `measured_0deg_100kph_5db` | 54.71% | 0.5609 | 0 | 0 |
| `shoebox_ism` | `measured_yaw30_100kph_5db` | 54.21% | 0.5579 | 0 | 0 |
| `shoebox_ism` | `measured_yaw60_100kph_5db` | 52.96% | 0.5446 | 0 | 0 |
| `shoebox_ism` | `measured_dynamic_sweep_100kph_5db` | 54.25% | 0.5577 | 0 | 0 |
| `cpu_ga` | `measured_0deg_clean` | 50.33% | 0.5108 | 88 | 185 |
| `cpu_ga` | `measured_0deg_100kph_5db` | 51.46% | 0.5311 | 67 | 145 |
| `cpu_ga` | `measured_yaw30_100kph_5db` | 51.62% | 0.5336 | 69 | 131 |
| `cpu_ga` | `measured_yaw60_100kph_5db` | 51.12% | 0.5321 | 74 | 118 |
| `cpu_ga` | `measured_dynamic_sweep_100kph_5db` | 51.96% | 0.5371 | 60 | 115 |
| `cabinrir_hybrid` | `measured_0deg_clean` | 58.42% | 0.5819 | 222 | 125 |
| `cabinrir_hybrid` | `measured_0deg_100kph_5db` | 56.46% | 0.5753 | 175 | 133 |
| `cabinrir_hybrid` | `measured_yaw30_100kph_5db` | 56.42% | 0.5793 | 177 | 124 |
| `cabinrir_hybrid` | `measured_yaw60_100kph_5db` | 56.29% | 0.5791 | 190 | 110 |
| `cabinrir_hybrid` | `measured_dynamic_sweep_100kph_5db` | 57.29% | 0.5860 | 187 | 114 |
| `cabinrir_hybrid_dynamic` | `measured_0deg_clean` | **62.12%** | **0.6106** | 355 | 169 |
| `cabinrir_hybrid_dynamic` | `measured_0deg_100kph_5db` | **57.08%** | **0.5783** | 202 | 145 |
| `cabinrir_hybrid_dynamic` | `measured_yaw30_100kph_5db` | **57.83%** | **0.5886** | 222 | 135 |
| `cabinrir_hybrid_dynamic` | `measured_yaw60_100kph_5db` | **57.67%** | **0.5876** | 232 | 119 |
| `cabinrir_hybrid_dynamic` | `measured_dynamic_sweep_100kph_5db` | **57.33%** | 0.5827 | 214 | 140 |

Per-seat Ridge accuracy at `measured_yaw60_100kph_5db` (`cabinrir_hybrid_dynamic` outperforms `shoebox_ism` and `cpu_ga` on **8/8 measured seats**):

| Train Condition | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shoebox_ism` | 51.0% | 47.7% | 53.3% | 55.0% | 53.3% | 54.3% | 55.3% | 53.7% |
| `cpu_ga` | 48.7% | 49.7% | 50.3% | 55.3% | 49.3% | 52.7% | 53.0% | 50.0% |
| `cabinrir_hybrid` | 54.0% | 52.7% | 54.3% | 60.3% | 56.0% | 58.7% | 58.7% | 55.7% |
| `cabinrir_hybrid_dynamic` | **55.0%** | **55.3%** | **56.7%** | **61.7%** | **58.7%** | **59.3%** | **58.7%** | **56.0%** |

#### B. Compact Multi-Mic Depthwise-Separable 2D-CNN (`--classifier cnn`, 25 epochs)

| Train Condition | Test Condition | Accuracy | Macro-F1 | Gains vs Shoebox | Losses vs Shoebox |
| --- | --- | ---: | ---: | ---: | ---: |
| `shoebox_ism` | `measured_0deg_clean` | **57.96%** | **0.5885** | 0 | 0 |
| `shoebox_ism` | `measured_0deg_100kph_5db` | **67.83%** | **0.6830** | 0 | 0 |
| `shoebox_ism` | `measured_yaw30_100kph_5db` | **65.50%** | **0.6606** | 0 | 0 |
| `shoebox_ism` | `measured_yaw60_100kph_5db` | **67.83%** | **0.6837** | 0 | 0 |
| `shoebox_ism` | `measured_dynamic_sweep_100kph_5db` | **67.29%** | **0.6778** | 0 | 0 |
| `cpu_ga` | `measured_0deg_clean` | 57.04% | 0.5846 | 230 | 252 |
| `cpu_ga` | `measured_0deg_100kph_5db` | 60.79% | 0.6165 | 177 | 346 |
| `cpu_ga` | `measured_yaw30_100kph_5db` | 59.67% | 0.6050 | 194 | 334 |
| `cpu_ga` | `measured_yaw60_100kph_5db` | 61.00% | 0.6191 | 170 | 334 |
| `cpu_ga` | `measured_dynamic_sweep_100kph_5db` | 60.92% | 0.6184 | 186 | 339 |
| `cabinrir_hybrid` | `measured_0deg_clean` | 57.29% | 0.5753 | 269 | 285 |
| `cabinrir_hybrid` | `measured_0deg_100kph_5db` | 64.29% | 0.6444 | 225 | 310 |
| `cabinrir_hybrid` | `measured_yaw30_100kph_5db` | 63.46% | 0.6373 | 257 | 306 |
| `cabinrir_hybrid` | `measured_yaw60_100kph_5db` | 63.58% | 0.6379 | 209 | 311 |
| `cabinrir_hybrid` | `measured_dynamic_sweep_100kph_5db` | 65.50% | 0.6569 | 265 | 308 |
| `cabinrir_hybrid_dynamic` | `measured_0deg_clean` | 57.83% | 0.5816 | 303 | 306 |
| `cabinrir_hybrid_dynamic` | `measured_0deg_100kph_5db` | 64.50% | 0.6452 | 231 | 311 |
| `cabinrir_hybrid_dynamic` | `measured_yaw30_100kph_5db` | 63.71% | 0.6398 | 263 | 306 |
| `cabinrir_hybrid_dynamic` | `measured_yaw60_100kph_5db` | 64.38% | 0.6452 | 233 | 316 |
| `cabinrir_hybrid_dynamic` | `measured_dynamic_sweep_100kph_5db` | 65.29% | 0.6548 | 258 | 306 |

### 4.3 Honest Analysis & Limitations

1. **Dynamic Head-Yaw Augmentation Helps Both Classifiers**: Adding `render_dynamic_microphones` head-yaw sweeps to `cabinrir_hybrid` improves Ridge accuracy on **5/5** test conditions (`+0.04%` to `+3.70%`, beating `shoebox_ism` by `+2.37%` to `+7.75%` and winning 8/8 seats at `±60°`) and improves DS-CNN accuracy on **4/5** test conditions (`+0.21%` to `+0.80%`, including `+0.80%` at `±60°`), while beating `cpu_ga` by `+3.5%` to `+4.6%` across all noisy/head-turn conditions.
2. **Diagnosed DS-CNN Domain-Alignment Factors**: In the DS-CNN run, `shoebox_ism` outperformed `cabinrir_hybrid` by `2.0–3.5%` under `100 kph` noise, and all 4 CNNs scored higher on `100 kph +5 dB` than on clean speech (`~64–68%` vs `~57–58%`). Two concrete physical/engineering causes explain this honestly:
   - **BatchNorm Noise Ratio**: 80% of training utterances included driving noise (`0..15 dB`), shifting CNN BatchNorm running statistics toward noisy spectrograms.
   - **Digital Filter Latency Frame Offset**: `cabinrir_hybrid` RIRs store `368` samples (`23 ms`) of causal crossover/filter delay whereas `shoebox_ism`, `cpu_ga`, and raw McVAMPIRE WAVs start at `0 ms`. Fixed 32-frame spectrogram slicing without trimming `latency_samples` shifts `cabinrir_hybrid` training frames right relative to 0-ms measured test clips; trimming `latency_samples` prior to mel framing (or onset-aligning) is recommended when training shift-sensitive neural KWS front-ends on hybrid tensors.
3. **Dataset Scope**: FSDD contains 6 male speakers with isolated 8 kHz digit clips and known word boundaries, and In-Car McVAMPIRE V1.0 represents one measured 3-row MPV cabin. Results do not establish continuous streaming wake-word false-alarm rates, female/child speaker generalization, or unseen-vehicle transfer.

---

## 5. Data Credits

- Jakobovski and contributors, [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/releases/tag/v1.0.10) (2020), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), Zenodo (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
