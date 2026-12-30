# CabinRIR

<p align="center">
  <img src="docs/assets/hero.jpg" alt="CabinRIR hybrid automotive cabin acoustic RIR simulation" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Status-Foundation%20%26%20RFC-orange.svg" alt="Status: Foundation and RFC" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Domain-Automotive%20Acoustics%20%7C%20AEC%20%7C%20Beamforming-162D4C.svg" alt="Domain: Automotive Acoustics" />
</p>

**CabinRIR** is an open-source, parametric automotive cabin Room Impulse Response (RIR) simulation framework designed for speech signal processing and audio machine learning. It targets **multi-speaker car audio**, **multi-microphone in-vehicle arrays**, **arbitrary in-cabin devices** (such as dashboard-mounted or handheld smartphones), and **human speech with realistic seat and occupant occlusion**.

---

## The Problem We Are Solving

Modern in-vehicle speech algorithms—Acoustic Echo Cancellation (AEC), multi-microphone beamforming, near-field pickup, audio zoom, In-Car Communication (ICC), and Keyword Spotting (KWS)—rely heavily on synthetic RIR augmentation. Yet existing open-source tools (such as shoebox Image Source Method libraries like `gpuRIR` or pure geometric acoustics) break down in a real car cabin for four physical reasons:

1. **High Schroeder frequency ($f_s \approx 220\text{--}550\text{ Hz}$)**: In a compact $2\text{--}4\text{ m}^3$ cabin with $T_{60} \approx 0.05\text{--}0.15\text{ s}$, low- and mid-frequency wavelengths ($0.57\text{--}1.14\text{ m}$) match the dimensions of seats, headrests, passenger torsos, and the cabin cavity itself. Pure ray tracing omits standing-wave modes, edge diffraction, and coherent inter-microphone phase, degrading phase-sensitive beamforming and linear AEC echo-path fidelity.
2. **Complex surface impedance vs. scalar absorption**: Seats account for roughly 47% of total cabin absorption, followed by the headliner (~17%), carpet (~9%), and door panels (~9%). Fabric seats behave as porous absorbers, while leather/vinyl seats introduce mass-spring resonances with strong reflection phase shifts that scalar absorption coefficients ($\alpha$) discard.
3. **Lack of open, watertight, multi-vehicle interior geometries**: Public 3D automotive datasets (e.g., DrivAerNet++, ShapeNetCore) are exterior-only or non-watertight; commercial 3D asset marketplaces often prohibit AI/ML training; and raw OEM crash FE models contain structural gaps that leak acoustic energy in wave solvers.
4. **The AEC sim-to-real gap**: Physical RIR simulation models a Linear Time-Invariant (LTI) acoustic path. Training robust automotive AEC also requires pairing accurate linear RIRs with loudspeaker nonlinear distortion, time-varying head/window perturbations, and multi-speed road/wind/HVAC noise.

See [docs/PROBLEM_STATEMENT.md](docs/PROBLEM_STATEMENT.md) for the complete technical analysis.

---

## Core Design Principles

CabinRIR exploits two physical advantages of small automotive cabins:

- **Small-volume GPU wave feasibility**: At $V \approx 3\text{ m}^3$, an explicit 3D Cartesian FDTD grid (6 points per wavelength) requires only ~1.0M nodes (~24 MB) at $f_{\max} = 4\text{ kHz}$ and ~8.4M nodes (~200 MB) at $f_{\max} = 8\text{ kHz}$. Full 3D wave acoustics across the critical speech band runs comfortably on a single workstation GPU.
- **Acoustic reciprocity for multi-device scaling**: Because $h_{s \to r} = h_{r \to s}$ for omnidirectional transducers and time-domain FDTD records pressure across the entire cabin volume in a single pass, simulating the smaller transducer set (e.g., 4–8 overhead microphones) yields low/mid-frequency RIRs to *every* candidate speaker, passenger mouth, and arbitrary smartphone position in the cabin simultaneously.

```mermaid
flowchart LR
    A["Parametric Cabin Generator<br/>(~30 params, 6 vehicle classes)"] --> B["Watertight Semantic Cavity<br/>(min feature >= lambda/4)"]
    C["Causal Material Library<br/>(Miki / JCA complex Z)"] --> B
    B --> D["Low/Mid-Freq Wave Solver<br/>(GPU FDTD: PFFDTD, 20 Hz - f_c)"]
    B --> E["High-Freq Ray Tracing<br/>(AcoustiX / pyroomacoustics, > f_c)"]
    D --> F["Phase-Aligned Crossover<br/>& Reciprocity Extraction"]
    E --> F
    F --> G["Multi-Device Rendering<br/>(Speakers, Mic Arrays, Phones, Directivity)"]
    G --> H["Calibration & AEC/BF Suite<br/>(In-Car McVAMPIRE + Nonlinearity + Noise)"]
```

---

## Existing Ecosystem & Building Blocks

Rather than reinventing core solvers from scratch, CabinRIR integrates permissively licensed open-source components and addresses the missing parametric geometry, material calibration, and hybrid stitching layers:

| Layer | Target Open-Source Foundation | License | Role in CabinRIR |
| :--- | :--- | :--- | :--- |
| **Parametric Geometry** | [CadQuery](https://github.com/cadquery/cadquery) (OpenCASCADE) | Apache-2.0 | Watertight 3D cabin cavities across 6 body types with automatic semantic surface tags |
| **Low/Mid-Freq Wave** | [PFFDTD](https://github.com/bsxfun/pffdtd) (CUDA) / [k-wave-python](https://github.com/waltsims/k-wave-python) | MIT / LGPL-3.0 | Full-phase cabin modes, seat/headrest/occupant occlusion, and edge diffraction |
| **High-Freq Geometry** | [pyroomacoustics v0.10+](https://github.com/LCAV/pyroomacoustics) / [AcoustiX](https://github.com/penn-waves-lab/AcoustiX) | MIT / MIT | Fast specular/diffuse reflections, SOFA directivity, and scattering compensation |
| **Validation Anchors** | [In-Car McVAMPIRE](https://zenodo.org/records/12806684) & [CCSA FE Models](https://www.ccsa.gmu.edu/models/) | CC-BY-4.0 / Public Domain | Real measured 14-mic / 6-speaker cabin RIRs and real-vehicle geometry anchors |
| **Inverse Calibration** | [DiffRIR](https://github.com/maswang32/hearinganythinganywhere) / JCA Optimization | MIT | Fitting equivalent boundary impedances from sparse real-car RIR measurements |

> **License Hygiene Policy**: CabinRIR is MIT-licensed and strictly avoids vendoring copyleft AGPL (e.g., `gpuRIR`) or non-commercial (`CC-BY-NC`, e.g., `RLR-Audio-Propagation`, `ShapeNetCore`) assets into the core codebase.

---

## Planned Roadmap

Detailed milestones and acceptance criteria live in [docs/ROADMAP.md](docs/ROADMAP.md).

- **Phase 0 — Foundation & Specifications (Current)**: Problem statement, architecture, coordinate conventions, parametric cabin schema, causal material impedance specs, and contributor/agent workflows.
- **Phase 1 — Parametric Cabin Generator**: Python (`CadQuery`) generator covering **Sedan, Hatchback, SUV, 3-Row MPV, Pickup, and Coupe** with ~30 tunable parameters, watertight validation, and semantic boundary tagging.
- **Phase 2 — Causal Material Library & Calibration**: Reference 7-zone automotive material JSONs (Miki/JCA parameters), physically bounded domain randomization, and in-situ inverse calibration against `In-Car McVAMPIRE`.
- **Phase 3 — Hybrid Wave + Ray-Tracing Pipeline**: Automated GPU FDTD + high-frequency ray tracing execution, acoustic reciprocity batching, crossover phase alignment, and HDF5/SOFA RIR export.
- **Phase 4 — Multi-Device Rendering & Speech ML Benchmarks**: Arbitrary device placement (headrest/overhead arrays, dashboard/handheld phones), directivity rendering, loudspeaker nonlinearity + road-noise augmentation, and reproducible AEC/BF/KWS validation baselines.

---

## Repository Structure

```text
CabinRIR/
├── AGENTS.md                           # AI agent & developer engineering guide and invariants
├── README.md                           # Project overview and roadmap
├── CONTRIBUTING.md                     # Community contribution workflow and standards
├── CODE_OF_CONDUCT.md                  # Contributor Covenant v2.1
├── LICENSE                             # MIT License
├── .github/
│   ├── ISSUE_TEMPLATE/                 # Bug, feature, and vehicle/material proposal templates
│   └── PULL_REQUEST_TEMPLATE.md        # Structured PR review checklist
└── docs/
    ├── PROBLEM_STATEMENT.md            # Physical & engineering analysis of in-cabin RIRs
    ├── ARCHITECTURE.md                 # System design, coordinate frame, and data contracts
    ├── ROADMAP.md                      # Phased milestones and verification gates
    ├── adr/
    │   └── 0001-hybrid-wave-ga-and-parametric-cabin.md
    ├── assets/                         # Visual assets (hero cutaway, architecture figures)
    ├── context/
    │   └── ECOSYSTEM_SURVEY.md         # Curated survey of solvers, datasets, and licenses
    └── specs/
        ├── parametric_cabin_spec.md    # 30-parameter vehicle geometry & tagging specification
        └── material_impedance_spec.md  # 7-zone acoustic material & calibration specification
```

---

## Contributing

We welcome researchers, automotive acoustic engineers, speech algorithm engineers, and open-source developers—whether you want to contribute a vehicle body preset, impedance measurements, a solver adapter, or validation benchmarks.

Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) before opening a pull request or issue.

---

## License

This repository is licensed under the [MIT License](LICENSE).
