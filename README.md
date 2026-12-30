<p align="center">
  <img src="docs/assets/hero.jpeg" alt="CabinRIR — Parametric Automotive Cabin Acoustics" width="100%" />
</p>

<p align="center">
  <strong>Open-source, physically grounded parametric RIR simulation for automotive cabins.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563EB.svg?style=flat-square" alt="License: MIT" /></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/Stage-Phase%200%20%C2%B7%20RFC-D97706.svg?style=flat-square" alt="Stage: Phase 0 RFC" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Focus-Cabin%20Acoustics-162D4C.svg?style=flat-square" alt="Focus: Cabin Acoustics" />
</p>

<p align="center">
  <a href="#background--vision">Background &amp; Vision</a> &nbsp;&middot;&nbsp;
  <a href="#why-in-cabin-acoustics-breaks-standard-simulators">The Problem</a> &nbsp;&middot;&nbsp;
  <a href="#architecture--physical-insights">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#vehicle--material-coverage">Vehicles &amp; Materials</a> &nbsp;&middot;&nbsp;
  <a href="#roadmap">Roadmap</a> &nbsp;&middot;&nbsp;
  <a href="#contributing">Contributing</a>
</p>

<br />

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
   Seats account for roughly **47%** of total cabin absorption, followed by the headliner (~17%), floor carpet (~9%), and door panels (~9%). Fabric seats behave as porous absorbers, whereas leather/vinyl seats introduce mass-spring resonances with strong reflection phase shifts that real-valued absorption coefficients (α) discard.

3. **No open, watertight, multi-vehicle interior 3D assets**  
   Public 3D car datasets (e.g., `DrivAerNet++`, `ShapeNetCore`) are exterior-only, non-watertight, or non-commercial (`CC-BY-NC`); commercial 3D marketplaces prohibit AI/ML training; and raw crash FE models contain structural gaps that leak acoustic energy in wave solvers.

4. **The linear RIR vs. automotive AEC sim-to-real gap**  
   A physical RIR captures only the Linear Time-Invariant (LTI) acoustic path. Training robust automotive AEC also requires pairing accurate linear RIRs with loudspeaker nonlinear distortion, time-varying head or window perturbations, and multi-speed road, wind, and HVAC noise.

For derivations, literature benchmarks, and quantitative evidence, read [docs/PROBLEM_STATEMENT.md](docs/PROBLEM_STATEMENT.md).

<br />

## Architecture & Physical Insights

CabinRIR turns the small size of a car cabin from a modeling headache into a computational advantage:

- **Single-GPU 3D wave acoustics is practical.** At *V* ≈ 3 m³, an explicit 3D Cartesian FDTD grid (6 points per wavelength) needs only **~1.0M nodes (~24 MB)** up to *f*<sub>max</sub> = 4 kHz and **~8.4M nodes (~200 MB)** up to *f*<sub>max</sub> = 8 kHz. Full 3D wave physics across the critical speech band runs comfortably on one workstation GPU.
- **Acoustic reciprocity scales to arbitrary devices.** Because *h*<sub>s→r</sub> = *h*<sub>r→s</sub> for omnidirectional transducers and time-domain FDTD records pressure across the entire cabin volume in one pass, exciting the smaller transducer set (e.g., 4–8 overhead microphones) yields low/mid-frequency RIRs to *every* loudspeaker, passenger mouth, and arbitrary smartphone position simultaneously.

<br />

<p align="center">
  <img src="docs/assets/architecture.svg" alt="CabinRIR hybrid parametric architecture, frequency-domain partition, and cabin absorption budget" width="100%" />
</p>
<p align="center">
  <em><strong>Figure 1.</strong> CabinRIR end-to-end hybrid pipeline (<strong>a</strong>), frequency-domain crossover partition between GPU FDTD wave acoustics and high-frequency ray tracing (<strong>b</strong>), and interior sound-absorption budget by semantic cabin zone (<strong>c</strong>).</em>
</p>

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the coordinate frame, data contracts (`CabinSpec`, `MaterialSpec`, `RIRTensor`), and crossover alignment rules.

<br />

## Vehicle & Material Coverage

Rather than manually cleaning one non-watertight 3D car mesh at a time, CabinRIR parameterizes **six canonical passenger vehicle body classes** using ~30 physical dimensions (envelope, glass rake, cargo coupling, seat slide/recline, headrests, and occupant poses), paired with a **7-zone causal boundary impedance library** (Miki/JCA porous layers and resonant leather/vinyl models).

<br />

<p align="center">
  <img src="docs/assets/vehicles_and_materials.svg" alt="Six parametric vehicle body classes and causal boundary absorption spectra" width="100%" />
</p>
<p align="center">
  <em><strong>Figure 2.</strong> Six parametric vehicle body classes with representative cabin volumes and Schroeder frequencies (<strong>a</strong>), alongside normal-incidence absorption spectra across the 7-zone causal boundary library (<strong>b</strong>). Full schemas live in <a href="docs/specs/parametric_cabin_spec.md">parametric_cabin_spec.md</a> and <a href="docs/specs/material_impedance_spec.md">material_impedance_spec.md</a>.</em>
</p>

<br />

## Open-Source Building Blocks

CabinRIR integrates permissively licensed open-source solvers and datasets while contributing the missing parametric geometry, causal material calibration, and hybrid stitching layers:

| Layer | Open-Source Foundation | License | Role in CabinRIR |
| :--- | :--- | :--- | :--- |
| **Parametric Geometry** | [CadQuery](https://github.com/cadquery/cadquery) | `Apache‑2.0` | Watertight 3D cabin cavities across 6 body classes with semantic surface tags |
| **Low/Mid-Freq Wave** | [PFFDTD](https://github.com/bsxfun/pffdtd) / [k&#8209;wave&#8209;python](https://github.com/waltsims/k-wave-python) | `MIT` / `LGPL‑3.0` | Full-phase cabin modes, seat and occupant occlusion, and edge diffraction |
| **High-Freq Geometry** | [pyroomacoustics](https://github.com/LCAV/pyroomacoustics) / [AcoustiX](https://github.com/penn-waves-lab/AcoustiX) | `MIT` | Fast specular/diffuse reflections, SOFA directivity, and scattering compensation |
| **Validation Anchors** | [In&#8209;Car McVAMPIRE](https://zenodo.org/records/12806684) & [CCSA FE](https://www.ccsa.gmu.edu/models/) | `CC‑BY‑4.0` / Public | Measured 14-mic / 6-speaker cabin RIRs and real-vehicle geometry anchors |
| **Inverse Calibration** | [DiffRIR](https://github.com/maswang32/hearinganythinganywhere) / JCA Fitting | `MIT` | Fitting equivalent boundary impedances from sparse real-car measurements |

<br />

> [!IMPORTANT]
> **License Hygiene Policy**: CabinRIR is MIT-licensed and strictly avoids vendoring copyleft AGPL code (e.g., `gpuRIR`) or non-commercial (`CC-BY-NC`, e.g., `RLR-Audio-Propagation`, `ShapeNetCore`) assets into the core codebase. See [docs/context/ECOSYSTEM_SURVEY.md](docs/context/ECOSYSTEM_SURVEY.md) for the full landscape review.

<br />

## Roadmap

Detailed milestones and objective acceptance gates live in [docs/ROADMAP.md](docs/ROADMAP.md).

| Phase | Focus | Status |
| :--- | :--- | :--- |
| **Phase&nbsp;0** | Foundation, problem statement, architecture, specs, and contributor/agent workflows | **In&nbsp;Progress** |
| **Phase&nbsp;1** | Python (`CadQuery`) parametric cabin generator for 6 vehicle classes + watertight test gate | Planned |
| **Phase&nbsp;2** | 7-zone causal material library (Miki/JCA), domain randomizer, and McVAMPIRE calibration | Planned |
| **Phase&nbsp;3** | Automated GPU FDTD + high-frequency ray tracing, reciprocity batching, and crossover stitching | Planned |
| **Phase&nbsp;4** | Multi-device rendering, SOFA directivity, AEC nonlinearity/noise augmentation, and ML benchmarks | Planned |

<br />

## Repository Structure

```text
CabinRIR/
├── AGENTS.md                        # AI agent & developer engineering guide
├── README.md                        # Project overview, vision, and roadmap
├── CONTRIBUTING.md                  # Contribution workflow and standards
├── CODE_OF_CONDUCT.md               # Contributor Covenant v2.1
├── LICENSE                          # MIT License
├── .github/
│   ├── ISSUE_TEMPLATE/              # Bug, feature, and preset issue forms
│   └── PULL_REQUEST_TEMPLATE.md     # Structured PR review checklist
└── docs/
    ├── PROBLEM_STATEMENT.md         # Physical & engineering bottlenecks
    ├── ARCHITECTURE.md              # Pipeline, coordinate frame, schemas
    ├── ROADMAP.md                   # Phased milestones & acceptance gates
    ├── adr/
    │   └── 0001-hybrid-wave-ga-and-parametric-cabin.md  # Core ADR
    ├── assets/
    │   ├── hero.jpeg                # 21:9 studio cutaway hero poster
    │   ├── architecture.svg         # Figure 1: hybrid pipeline & regimes
    │   └── vehicles_and_materials.svg # Figure 2: 6 vehicles & spectra
    ├── context/
    │   └── ECOSYSTEM_SURVEY.md      # Solvers, datasets, and license audit
    └── specs/
        ├── parametric_cabin_spec.md # 30-parameter geometry & tagging spec
        └── material_impedance_spec.md # 7-zone causal material spec
```

<br />

## Contributing

We welcome speech researchers, automotive acoustic engineers, DSP/ML practitioners, and open-source developers—whether you want to contribute a vehicle body preset, cited material parameters, a solver adapter, or sim-to-real benchmarks.

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) before opening an issue or pull request.

## License

Released under the [MIT License](LICENSE).
