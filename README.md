<p align="center">
  <img src="docs/assets/hero.jpeg" alt="CabinRIR — Parametric Automotive Cabin Acoustics" width="100%" />
</p>

<p align="center">
  <strong>Open-source, physically grounded parametric RIR simulation for automotive cabins.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563EB.svg?style=flat-square" alt="License: MIT" /></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/Stage-CPU%20baseline-D97706.svg?style=flat-square" alt="Stage: CPU baseline" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Focus-Cabin%20Acoustics-162D4C.svg?style=flat-square" alt="Focus: Cabin Acoustics" />
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#background--vision">Background &amp; Vision</a> &nbsp;&middot;&nbsp;
  <a href="#why-in-cabin-acoustics-breaks-standard-simulators">The Problem</a> &nbsp;&middot;&nbsp;
  <a href="#architecture--physical-insights">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#vehicle--material-coverage">Vehicles &amp; Materials</a> &nbsp;&middot;&nbsp;
  <a href="#roadmap">Roadmap</a> &nbsp;&middot;&nbsp;
  <a href="#contributing">Contributing</a>
</p>

<br />

## Quickstart

Validate JSON configurations for six vehicle classes with Python 3.10+ and the standard library. Optional extras add YAML input, cabin meshes, acoustic boundary models, [early array responses](#simulate-the-configured-array) and a [CPU ray-tracing example](#simulate-two-microphones-on-cpu). An [experimental hybrid array](docs/specs/crossover.md#render-an-experimental-hybrid-array) combines CPU wave propagation and early reflections for HDF5 replay. Full-band calibration remains open.

From the repository root, create a virtual environment and run the [minimal sedan example](configs/examples/sedan_envelope.json).

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m cabinrir validate configs/examples/sedan_envelope.json
```

```text
Valid sedan envelope | 1420 Hz | minimum feature size 0.06039 m
```

Try changing `target_transition_hz` in a copy of the JSON file. Doubling the frequency halves the minimum feature size. The default sound speed is 343 m/s.

```python
from cabinrir.geometry import load_cabin_spec

spec = load_cabin_spec("configs/examples/sedan_envelope.json")
print(spec.envelope.cabin_length)  # 2.45 m
print(spec.minimum_feature_size_m(c0=340))  # sound speed in m/s
```

See the [input fields and units](docs/specs/parametric_cabin_spec.md) or [run the contributor checks](CONTRIBUTING.md#local-checks).

For `python -m cabinrir`, supply each setting once. A repeated value such as `--seed 0 --seed 1` stops the command. Options that collect a list, such as `--frequencies` and `--device-mic`, explain how to repeat them in the command's `--help`.

### Try a complete layout

The [complete sedan](configs/vehicles/sedan.json) keeps the same envelope and adds five seats, two occupants, six speakers and four microphones. The [three-row MPV](configs/vehicles/mpv_3row.json) has eight seats. The [SUV](configs/vehicles/suv.json) adds per-seat adjustments and a device pose. These are synthetic examples for testing the input format.

```bash
python -m cabinrir validate configs/vehicles/sedan.json
python -m cabinrir validate configs/vehicles/mpv_3row.json
python -m cabinrir validate configs/vehicles/suv.json
```

For `.yaml` or `.yml` files, install `python -m pip install -e ".[yaml]"`. The same command and Python loader accept either format.

### Build a cabin mesh

Install the optional CAD tools in the same environment. The geometry CI job uses Python 3.12.

```bash
python -m pip install -e ".[geometry]"
python -m cabinrir build-shell configs/vehicles/sedan.json
python -m cabinrir build-shell configs/vehicles/hatchback.json
```

The command checks the mesh and reports the enclosed volume, triangle count, minimum edge and altitude, and area by surface tag. Add `--output sedan.obj` to inspect the grouped mesh locally. The export uses meters and inward normals and requires a new file.

By default, the builder creates an [empty shell](docs/specs/parametric_cabin_spec.md#empty-cabin-shells) with an open cargo bay in the hatchback, SUV and three-row MPV. Empty volumes can exceed the indicative ranges for trimmed vehicles. The sedan, for example, encloses about 3.54 m³.

Use `--interior` for the [dashboard and center console](docs/specs/parametric_cabin_spec.md#dashboard-and-center-console) or `--seats` to include [individual seats](docs/specs/parametric_cabin_spec.md#individual-seats) as well. All six vehicle presets support these options and `--occupants`.

```bash
python -m cabinrir build-shell configs/vehicles/hatchback.json --interior
python -m cabinrir build-shell configs/vehicles/hatchback.json --seats
python -m cabinrir build-shell configs/vehicles/hatchback.json --occupants
python -m cabinrir build-shell configs/vehicles/sedan.json --occupants
```

The synthetic hatchback encloses 3.315 m³ empty, 2.784 m³ with the dashboard and console, and 2.552 m³ with all five seats installed. With `--occupants`, the [configured driver](docs/specs/parametric_cabin_spec.md#seated-occupants) leaves 2.509 m³ of air. The presets omit footwells, pillars and limbs. Add [windshield](docs/specs/parametric_cabin_spec.md#optional-a-pillar-trim), [side-window](docs/specs/parametric_cabin_spec.md#optional-b-pillar-trim) and [rear glass](docs/specs/parametric_cabin_spec.md#optional-rear-pillar-trim) trim independently in the `interior` section. To place seats across the cabin independently of console width, set `interior.seat_center_y` in meters. The [crew cab example](docs/context/VEHICLE_CHECKS.md#crew-cab-seat-centers) shows how this affects the reflected paths.

For wave solver development, [export the mesh and point locations to PFFDTD JSON](docs/specs/pffdtd_scene.md) with the same geometry installation. The [CPU point adapter](docs/specs/pffdtd_scene.md#run-omnidirectional-point-batches) runs a 1 kHz burst or a [400–1800 Hz impulse experiment](docs/specs/pffdtd_scene.md#run-a-band-limited-impulse) in a separate PFFDTD environment. It uses the smaller set of omnidirectional endpoints and returns the paths in physical channel order.

### Simulate the configured array

Generate a [multichannel HDF5 file](docs/specs/rendering.md#render-a-configured-array) on CPU with Python 3.12. Choose any of the [six complete presets](configs/vehicles) and a new output path. This example uses the illustrative materials and the hatchback’s four door speakers, two overhead microphones and driver.

```bash
python -m pip install -e ".[geometry,rendering]"
python -m cabinrir simulate-early configs/vehicles/hatchback.json --materials configs/materials/illustrative_cabin.json --occupants --seed 19 --output array.h5
```

```text
Early only | (4, 2, 1280) at 16000 Hz | 400–6000 Hz | filter delay 240 samples
Direct paths 4/8 | No path 0/8 | array.h5
```

Four pairs have a direct path. All eight receive sound when one reflection is allowed. With a new filename, try `--max-order 0` for direct sound or [`--max-order 3`](docs/specs/early_reflections.md#include-third-order-reflections) to include three reflections. These 80 ms responses omit low-frequency modes, diffraction and the diffuse tail.

To test how speaker orientation affects the array, add [`--source-alpha 0.5`](docs/specs/early_reflections.md#rotate-ideal-early-patterns) for ideal cardioids. The default speakers and microphones are omnidirectional.

Before comparing materials, add [`--show-surfaces`](docs/specs/early_reflections.md#which-paths-use-a-material). In this hatchback no first-order reflection reaches a microphone via the carpet. With `--max-order 2`, five pairs have a carpet reflection. [Run the trim comparison](docs/specs/material_impedance_spec.md#run-the-trim-comparison) to check how changing the seats, headliner and carpet together affects the array over 1700–3800 Hz.

To [keep both overhead microphones and add a phone pair](docs/specs/rendering.md#add-device-microphones-to-the-installed-array), append `--device-mic 0 -0.06 0 0 --device-mic 0 0.06 0 0` to either simulation command and choose a new output path.

For other layouts, [render headrest speakers to front pillar microphones](docs/specs/rendering.md#headrest-speakers-to-pillar-microphones) with and without the driver or [move a two-microphone phone](docs/specs/rendering.md#compare-three-front-seat-phone-positions) between the dashboard, hand and lap.

For early sound, add `--design-band 500 4000` to use [700–3800 Hz](docs/specs/early_reflections.md#choose-a-smaller-design-interval). The [seat comparison](docs/context/MATERIAL_CHECKS.md#how-seat-cutouts-change-the-early-response) uses the same band for both profiles.

To add a wave solver below 1500 Hz, prepare the [separate CPU trial](docs/specs/pffdtd_scene.md#run-the-cpu-reference) first. Then run the [experimental hybrid command](docs/specs/crossover.md#run-from-the-command-line) with a trusted trial directory. The command reports the physical channel with the strongest crossover cancellation. Add [`--all-angles`](docs/specs/crossover.md#check-wave-boundaries-at-oblique-incidence) to check wave boundary fits at oblique incidence.

```sh
python -m cabinrir simulate-hybrid configs/vehicles/hatchback.json --materials configs/materials/illustrative_cabin.json --occupants --seed 19 --trial "$trial" --output hybrid.h5
```

To compare the same array with downward-facing cardioid microphones, add [`--receiver-alpha 0.5`](docs/specs/crossover.md#rotate-a-hybrid-source-or-microphone) and choose a new output file. For cardioid door speakers, add `--source-alpha 0.5 --ppw 12` so the extra probes clear the walls. You can [use both patterns together](docs/specs/crossover.md#rotate-both-ends-of-a-hybrid-path) in both frequency bands.

Hybrid runs include two reflections by default. Try [`--max-order 3`](docs/specs/crossover.md#choose-the-early-reflection-order) with a new output file to see which channels gain paths. For a [200–4000 Hz fit](docs/specs/crossover.md#use-a-limited-material-band), add `--design-band 200 4000`. Both options affect only the early branch. Wave boundaries still need data from 200 to 2000 Hz.

### Simulate two microphones on CPU

Use Python 3.12 and run the [hatchback example](scripts/simulate_hatchback.py) from the repository root. Each run creates a new file. The second run adds the driver between the source and the first microphone.

```bash
python -m pip install -e ".[geometry,solvers-cpu,calibration]"
python scripts/simulate_hatchback.py --output vacant.h5
python scripts/simulate_hatchback.py --driver --output driver.h5
```

The default ray gain is 1/r. Add [`--source-normalization green`](docs/specs/cpu_ray_tracing.md#compare-direct-gains-across-solvers) to match the 1/(4πr) direct gain used by the early and hybrid solvers.

For a [two-microphone device](docs/specs/rendering.md#place-microphones-on-a-device) at the configured pose, run `python scripts/simulate_hatchback.py --driver --device-mics --output device.h5`.

Each [HDF5 file](docs/specs/rir_tensor.md) contains one source, two receivers and 1,920 samples per channel (120 ms at 16 kHz), plus the mesh, simulation settings and [acoustic descriptors](docs/specs/rir_metrics.md).

```python
from cabinrir.solvers.rir_tensor import load_hdf5

for path in ("vacant.h5", "driver.h5"):
    tensor = load_hdf5(path)
    channels = tensor.metadata["descriptors"]["channels"]
    print(path, tensor.rirs.shape, [channel["c50_db"] for channel in channels])
```

The [CPU baseline](docs/specs/cpu_ray_tracing.md) uses uniform synthetic energy coefficients to isolate the geometry change. It omits wave diffraction and low-frequency modes. Real-vehicle validation remains open.

### Render microphone signals

Use the `driver.h5` file above with one second of synthetic input. To render existing [HDF5 responses](docs/specs/rir_tensor.md) in a fresh environment, install `python -m pip install -e ".[rendering]"`. Rendering needs no CAD software or simulation backend.

```python
import numpy as np

from cabinrir.rendering import render_microphones
from cabinrir.solvers.rir_tensor import load_hdf5

tensor = load_hdf5("driver.h5")
dry = np.random.default_rng(37).standard_normal((1, 16000))
mics = render_microphones(tensor, dry, sample_rate_hz=16000)
print(mics.shape)  # (2, 17919), including the complete response tail
```

Supply one synchronized track per source. The [renderer](docs/specs/rendering.md) sums all paths to each microphone and preserves relative gains and arrival times. For echo cancellation experiments, [apply playback distortion](docs/specs/playback.md) before convolution. To simulate driving conditions, [mix a synchronized noise recording](docs/specs/noise.md) at a specified SNR after rendering.

For [the configured array](#simulate-the-configured-array), use `array.h5` with four source tracks. You can also supply [a four-channel WAV](docs/specs/rendering.md#render-a-microphone-wav) at 16 kHz.

```bash
python -m cabinrir render-mics array.h5 sources.wav --output mics.wav
```

One second of input gives 17,279 frames of two-channel float32 audio. Check the reported peak before playback. Levels can exceed 1.

To see which surfaces still reflect sound to a microphone when the driver blocks the direct path, run the [early reflection example](docs/specs/early_reflections.md). It applies source and microphone gains separately on each path. For [SOFA transfer functions](docs/specs/rendering.md#use-sofa-directivity-on-a-visible-path), the Python API uses exact bearings by default and offers [bounded interpolation on elevation rings](docs/specs/rendering.md#interpolate-between-measured-bearings). The [directional HDF5 example](docs/specs/rendering.md#render-an-array-through-directional-hdf5) generates synthetic patterns for two sources and three microphones and checks the resulting early sound, including a microphone with a rear null.

### Evaluate a porous boundary

Install `python -m pip install -e ".[materials]"` to try a rigid-backed layer without CAD. This illustrative seat uses a flow resistivity of 16,000 Pa·s/m² and a thickness of 80 mm.

```python
from cabinrir.materials import MikiModel

seat = MikiModel(flow_resistivity=16_000, thickness=0.08)
print(seat.surface_impedance([1000])[0])  # ≈ 610.47 − 166.34j Pa·s/m
print(seat.absorption([1000])[0])  # ≈ 0.938
```

The [model notes](docs/specs/material_impedance_spec.md#31-reproduce-the-fabric-seat-example) explain the strict frequency bounds, phase convention and independent checks for Miki and JCA. For this example Miki accepts frequencies strictly between 160 and 16,000 Hz. These results describe a synthetic layer at normal incidence. With measured resistance and reactance, [check whether a different backing could explain the result](docs/specs/material_impedance_spec.md#can-changing-the-backing-explain-the-sweep) or [fit a passive surface and check withheld frequencies](docs/specs/material_impedance_spec.md#fit-a-complex-impedance-sweep).

## Background & Vision

Modern vehicles are rapidly becoming multi-zone voice environments. Hands-free calling, multi-zone voice assistants, Acoustic Echo Cancellation (AEC), multi-microphone beamforming, audio zoom, In-Car Communication (ICC), and Keyword Spotting (KWS) all operate inside a cramped, heavily damped, and geometrically irregular space—often involving **4–16 built-in loudspeakers**, **2–14 cabin microphones**, **arbitrary user devices** (such as dashboard-mounted or handheld smartphones), and **multiple seated talkers**.

Yet researchers and speech engineers face a persistent gap when building and evaluating these algorithms:

- **Real-car data collection does not scale.** Measuring dense, multi-channel RIRs across body styles, trim packages, seat positions, occupancy states, and smartphone placements costs weeks of acoustic chamber time per vehicle.
- **General-purpose room simulators do not transfer.** Popular open-source libraries (such as shoebox Image Source Method tools) were designed for 50–500 m³ architectural rooms, not 2–4 m³ car cabins dominated by low-frequency standing waves, seat diffraction, and complex porous upholstery.
- **High-fidelity CAE suites are closed and slow.** Commercial FEM/BEM packages are built for single-vehicle NVH analysis, not for generating thousands of randomized, license-clean multi-channel RIRs for speech ML training.

> [!NOTE]
> **Our Vision**: Build the open, MIT-licensed standard for parametric automotive cabin acoustics—bridging the gap between heavy commercial CAE tools and simplistic shoebox RIR generators. Anyone with a single workstation GPU should be able to synthesize diverse, reproducible, physically faithful in-cabin RIR datasets anchored to real-vehicle measurements.

<br />

## Why In-Cabin Acoustics Breaks Standard Simulators

Standard room RIR simulators fail to transfer cleanly to real vehicles for four coupled physical and engineering reasons:

1. **High Schroeder frequency (*f*<sub>s</sub> ≈ 220–550 Hz)**  
   The Schroeder frequency marks the threshold below which sound behaves as discrete standing waves rather than bouncing rays. In a compact 2–4 m³ cabin (*T*<sub>60</sub> ≈ 0.05–0.15 s), wavelengths at 300–600 Hz reach **0.57–1.14 m**—matching the size of seats, headrests, passenger torsos, and the cabin itself. Pure ray tracing omits modal resonances, edge diffraction, and coherent inter-microphone phase, degrading beamforming and linear AEC echo-path fidelity.

2. **Complex surface impedance vs. scalar absorption**  
   At 1 kHz the seats contribute about 66% of the estimated equivalent absorption area in our [unoccupied hatchback with illustrative fabric seats](docs/context/MATERIAL_CHECKS.md#how-seat-trim-changes-the-hatchback-estimate). That share drops to 14% with the illustrative sealed covering. A moving cover and its foam backing can introduce a resonance. Scalar absorption alone cannot encode the phase of the reflection.

3. **No open, watertight, multi-vehicle interior 3D assets**  
   Public 3D car datasets (e.g., `DrivAerNet++`, `ShapeNetCore`) are exterior-only, non-watertight, or non-commercial (`CC-BY-NC`); commercial 3D marketplaces prohibit AI/ML training; and raw crash FE models contain structural gaps that leak acoustic energy in wave solvers.

4. **The linear RIR vs. automotive AEC sim-to-real gap**  
   A physical RIR captures only the Linear Time-Invariant (LTI) acoustic path. Training robust automotive AEC also requires pairing accurate linear RIRs with loudspeaker nonlinear distortion, time-varying head or window perturbations, and multi-speed road, wind, and HVAC noise.

For derivations, literature benchmarks, and quantitative evidence, read [docs/PROBLEM_STATEMENT.md](docs/PROBLEM_STATEMENT.md).

<br />

## Architecture & Physical Insights

CabinRIR turns the small size of a car cabin from a modeling headache into a computational advantage:

- **Estimated grid size.** At *V* ≈ 3 m³, an explicit 3D Cartesian FDTD grid (6 points per wavelength, 24 bytes per node) would use **~1.0M nodes (~24 MB)** up to *f*<sub>max</sub> = 4 kHz and **~8.4M nodes (~200 MB)** up to *f*<sub>max</sub> = 8 kHz. Actual GPU memory and runtime depend on the solver and remain to be measured.
- **Acoustic reciprocity scales to arbitrary devices.** Because *h*<sub>s→r</sub> = *h*<sub>r→s</sub> for omnidirectional transducers and time-domain FDTD records pressure across the entire cabin volume in one pass, exciting the smaller transducer set (e.g., 4–8 overhead microphones) yields low/mid-frequency RIRs to *every* loudspeaker, passenger mouth, and arbitrary smartphone position simultaneously.

<br />

<p align="center">
  <img src="docs/assets/architecture.svg" alt="CabinRIR hybrid parametric architecture, frequency-domain partition, and modeled seat contribution in the unoccupied hatchback" width="100%" />
</p>
<p align="center">
  <em><strong>Figure 1.</strong> Planned CabinRIR hybrid pipeline (<strong>a</strong>), frequency-domain crossover partition between GPU FDTD wave acoustics and high-frequency ray tracing (<strong>b</strong>), and estimated seat share of equivalent absorption at 1 kHz for the illustrative and cutout-based models in the unoccupied hatchback (<strong>c</strong>).</em>
</p>

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the coordinate frame, data contracts (`CabinSpec`, `MaterialSpec`, `RIRTensor`), and a [two-microphone crossover example](docs/specs/crossover.md#reproduce-a-known-offset) with a known timing offset.

<br />

## Vehicle & Material Coverage

The [six example files](configs/vehicles) cover a sedan, hatchback, SUV, three-row MPV, pickup and coupe. Each includes an interior, occupants and transducers. Compare their [air volumes at each build step](docs/context/VEHICLE_CHECKS.md#synthetic-air-volumes).

The [seven-zone material example](configs/materials/illustrative_cabin.json) covers every mesh tag and both seat trims. With the `materials` extra installed, you can compare bare illustrative foam with a membrane on that foam. The [synthetic leather study](docs/context/MATERIAL_CHECKS.md#automotive-synthetic-leather) supplies the facing mass only. Run `python scripts/check_material_evidence.py` for a separate [comparison with automotive seat cutouts](docs/context/MATERIAL_CHECKS.md#automotive-seat-cutouts). With the `geometry` extra, add `--cabin` to compare the exposed absorption areas in the hatchback.

```python
from cabinrir.materials import load_material_profile

profile = load_material_profile("configs/materials/illustrative_cabin.json")
for tag in ("seat_fabric", "seat_leather"):
    surface = profile.surfaces[tag]
    print(tag, surface.model.absorption([250, 1000]))
```

To [check the sources and frequency limits](docs/specs/material_impedance_spec.md#check-a-profile-before-simulation) of your own profile, start with the example and replace the JSON path.

```bash
python -m pip install -e ".[materials]"
python -m cabinrir check-materials configs/materials/illustrative_cabin.json --frequencies 250 1000 4000
```

To [inspect a single surface](docs/specs/material_impedance_spec.md#inspect-one-surface-at-normal-incidence), add `--response seat_leather` to the check above. It reports complex impedance, pressure reflection and absorption together with the facing and backing sources.

With two or more measurements from the same mounting, [compare the sweeps before fitting](docs/specs/material_impedance_spec.md#compare-sweeps-before-fitting). The `compare-sweeps` command needs only the `materials` extra and can rule out a common error limit without choosing a model.

With the `calibration` extra, use `python -m cabinrir fit-impedance` to [fit a complete assembly and write a new profile](docs/specs/material_impedance_spec.md#save-a-fitted-profile-from-a-csv). Supply measurement air and a CSV of dimensional impedance, [normalized impedance](docs/specs/material_impedance_spec.md#read-an-air-normalized-sweep) (`--normalized`) or [complex pressure reflection](docs/specs/material_impedance_spec.md#read-a-complex-pressure-reflection-sweep) (`--reflection`). If the instrument reports values [in front of the sample](docs/specs/material_impedance_spec.md#move-a-known-upstream-reference-plane-to-the-face), specify that distance with `--front-air-m`.

Add `--repeat CSV` for each extra run at the same mounting. The [tube example](docs/context/TUBE_IMPEDANCE.md#can-one-acquisition-predict-two-repeats) shows why a third run can change the export decision. Use `--all-angles` to [check the fit at oblique incidence](docs/specs/material_impedance_spec.md#check-a-fit-at-oblique-incidence) assuming local reaction. The input sweeps remain at normal incidence.

The [profile notes](docs/specs/material_impedance_spec.md#36-material-profiles) identify the published layer inputs and the illustrative assumptions. Use `python -m cabinrir sample-materials` to [draw a profile from ordered candidates](docs/specs/material_impedance_spec.md#save-a-draw-for-an-array) and replay it with `simulate-early`. Check [individual limits](docs/specs/material_impedance_spec.md#check-limits-for-one-experiment) with `--limit` or [match a specimen's measured values together](docs/specs/material_impedance_spec.md#check-parameters-from-the-same-specimen) with `--allowed-combinations`. Add [`--link-zones seats headliner carpet`](docs/specs/material_impedance_spec.md#keep-matched-trim-together) to keep those materials from the same candidate. The examples have yet to be calibrated to a vehicle.

<br />

<p align="center">
  <img src="docs/assets/vehicles_and_materials.svg" alt="Six parametric vehicle body classes and causal boundary absorption spectra" width="100%" />
</p>
<p align="center">
  <em><strong>Figure 2.</strong> Six vehicle classes with illustrative volumes and Schroeder frequencies (<strong>a</strong>) and example absorption spectra for the planned material library (<strong>b</strong>). See the <a href="docs/specs/parametric_cabin_spec.md">geometry</a> and <a href="docs/specs/material_impedance_spec.md">material</a> specifications.</em>
</p>

<br />

## Open-Source Building Blocks

The shell builder uses CadQuery, NumPy, SciPy and Trimesh. Boundary models require only NumPy. JSON validation uses the Python standard library. The optional YAML reader uses PyYAML. The [CPU baseline](docs/specs/cpu_ray_tracing.md), [isolated PFFDTD experiments](docs/specs/pffdtd_scene.md) and [McVAMPIRE readers](docs/context/IN_CAR_MCVAMPIRE.md) are available now. Other tools in the table are candidates for future work.

| Layer | Open-Source Foundation | License | Role in CabinRIR |
| :--- | :--- | :--- | :--- |
| **Parametric Geometry** | [CadQuery](https://github.com/cadquery/cadquery) | `Apache‑2.0` | Watertight 3D cabin cavities across 6 body classes with semantic surface tags |
| **Low/Mid-Freq Wave** | [PFFDTD](https://github.com/bsxfun/pffdtd) / [k&#8209;wave&#8209;python](https://github.com/waltsims/k-wave-python) | `MIT` / `LGPL‑3.0` | Full-phase cabin modes, seat and occupant occlusion, and edge diffraction |
| **High-Freq Geometry** | [pyroomacoustics](https://github.com/LCAV/pyroomacoustics) / [AcoustiX](https://github.com/penn-waves-lab/AcoustiX) | `MIT` | Fast specular/diffuse reflections, SOFA directivity, and scattering compensation |
| **Validation Anchors** | [In&#8209;Car McVAMPIRE](https://zenodo.org/records/12806684) & [CCSA FE](https://www.ccsa.gmu.edu/models/) | `CC‑BY‑4.0` / check model terms | Measured 14-mic / 6-speaker cabin RIRs and [geometry reference candidates](docs/context/VEHICLE_CHECKS.md) |
| **Inverse Calibration** | [DiffRIR](https://github.com/maswang32/hearinganythinganywhere) / JCA Fitting | `MIT` | Fitting equivalent boundary impedances from sparse real-car measurements |

<br />

> [!IMPORTANT]
> **License Hygiene Policy**: CabinRIR is MIT-licensed and strictly avoids vendoring copyleft AGPL code (e.g., `gpuRIR`) or non-commercial (`CC-BY-NC`, e.g., `RLR-Audio-Propagation`, `ShapeNetCore`) assets into the core codebase. See [docs/context/ECOSYSTEM_SURVEY.md](docs/context/ECOSYSTEM_SURVEY.md) for the full landscape review.

<br />

## Real-vehicle measurements

[Inspect the In-Car McVAMPIRE archive](docs/context/IN_CAR_MCVAMPIRE.md) with `python scripts/download_mcvampire.py --dry-run`. This works offline. The recordings are distributed separately under CC BY 4.0. The guide explains how to download and verify them locally. With the calibration extra, run `python scripts/measure_mcvampire.py` to reproduce [measured results and fit coverage](docs/context/IN_CAR_MCVAMPIRE.md#measured-results) for all 1,316 paths at 24 kHz. Use `python scripts/check_measured_peaks.py` to check [which spectral peaks recur](docs/context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) across source positions and microphone sites. The [MPV comparison](docs/context/EARLY_WINDOWS.md) checks how closely the first two reflection orders reproduce the measured early energy on a common set of 90 paths.

For phase-sensitive comparisons, run [the microphone polarity check](docs/context/IN_CAR_MCVAMPIRE.md#does-m13-have-the-same-relative-polarity) first. M13 frequently has the opposite onset sign to the other channels. The reader preserves the released waveforms.

With the optional CPU wave engine, [drive the rigid MPV](docs/specs/wave_grid.md#drive-the-rigid-mpv) to check how two modes appear in a short record. Then [predict a microphone site](docs/context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site) at 140–160 Hz using the other seven sites and the simulated field.

The [headliner experiment](docs/context/HEADLINER_FIT.md) fits one effective layer on four measured seats and checks the other four. The fit reaches the search limit at all three assumed heights. Direct sound alone gives a lower error on each held-out seat.

The [beamforming comparison](docs/context/BEAMFORMING.md) uses all 14 measured microphones to check how well the nearest microphone, free-space steering, shoebox images and seated MPV simulations separate two passengers. It covers all 56 ordered seat pairs. With the optional CPU wave engine, [compare the same pairs at 500–1800 Hz](docs/context/BEAMFORMING.md#band-limited-wave-steering) on two Cartesian grids. You can also [mix measured driving noise](docs/specs/noise.md#replay-a-measured-driving-condition) with the matching microphone array or [compare steering at 14 speeds](docs/context/BEAMFORMING.md#driving-noise), from engine idle to 150 km/h.

[Run both benchmarks in one report](docs/context/SPEECH_BENCHMARK.md) to compare steering and echo reduction against the same shoebox baseline at a fixed placement. Start with the CPU early reflections or opt into the hybrid solver. The report records the inputs and all six speech splits.

[Train a spoken-digit classifier](docs/context/SPOKEN_DIGITS.md) on simulated responses and test it on eight measured seat paths. With each speaker held out in turn, the third-order MPV got four more decisions right than the shoebox across 2400 replays of 300 clips. Three speakers improved and three regressed.

The [echo cancellation experiment](docs/context/ECHO_REPLAY.md) uses 250 ms of speech to adapt a filter and a second utterance to test it on 28 measured loudspeaker paths. The shoebox model gave the highest median echo reduction in both initial splits. With the CPU wave engine, [compare two and three reflections](docs/context/ECHO_REPLAY.md#compare-hybrid-reflection-orders) and check which paths lose on every speech split.

To evaluate synchronized impulse responses from a single source, install `python -m pip install -e ".[calibration]"` and try the [100 ms synthetic decay](docs/specs/rir_metrics.md#reproduce-a-short-decay). The report includes octave-band decay times, clarity, direct-to-reverberant ratio and inter-microphone coherence.

## Roadmap

See the [current milestone and acceptance checks](docs/ROADMAP.md#current-milestone) for the next deliverable. The roadmap tracks progress from cabin geometry through materials, simulation and rendering.

<br />

## Repository Structure

```text
src/cabinrir/geometry/   Cabin inputs, shell generation and mesh checks
src/cabinrir/materials/  Boundary models and surface material profiles
src/cabinrir/solvers/    RIRTensor storage, wave and geometric acoustics
src/cabinrir/rendering/  Device poses, directional paths and microphone signals
src/cabinrir/augmentation/  Playback distortion and microphone noise
src/cabinrir/calibration/  RIR metrics and spatial fitting across seats
configs/vehicles/        Example JSON configurations
configs/materials/       Illustrative profiles with sources and conditions
tests/                   Python API and command-line checks
docs/specs/              Geometry and material contracts
docs/adr/                Architecture decisions
.github/                 CI and contribution templates
```

<br />

## Contributing

We welcome speech researchers, automotive acoustic engineers, DSP/ML practitioners, and open-source developers—whether you want to contribute a vehicle body preset, cited material parameters, a solver adapter, or sim-to-real benchmarks.

Try a [first contribution](CONTRIBUTING.md#first-contributions) without CAD or external datasets. See [AGENTS.md](AGENTS.md) for the engineering conventions and [open work](docs/ROADMAP.md#where-to-start) for the next checks.

## License

Released under the [MIT License](LICENSE).
