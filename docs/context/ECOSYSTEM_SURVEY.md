# Ecosystem Survey & Technical Context (2026)

This document records the verified open-source, commercial, academic, and dataset landscape informing CabinRIR's architecture and license hygiene decisions.

## 1. Open-Source Acoustic Solvers

| Tool | Method | 3D Mesh & Occlusion | Low-Freq Wave Accuracy (< *f*<sub>s</sub>) | Speed / GPU / Python | License & CabinRIR Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[PFFDTD](https://github.com/bsxfun/pffdtd)** | Time-domain FDTD (Cartesian & FCC, 11-band passive BCs) | Voxelized arbitrary 3D mesh; full wave occlusion & diffraction | **High** (full phase & modes up to grid limit) | CUDA GPU + Python setup; reciprocity yields all mic points in 1 run | **MIT** — **Primary low/mid-freq wave backend** |
| **[k-wave-python](https://github.com/waltsims/k-wave-python)** | k-space PSTD | Voxelized 3D heterogeneous media; ~2 PPW low dispersion | **High** | CUDA / CuPy + Python | **LGPL-3.0** — Secondary wave option (lacks built-in room impedance fitting) |
| **[edg-acoustics](https://github.com/Building-acoustics-TU-Eindhoven/edg-acoustics)** | Time-domain DG-FEM (unstructured tets) | Body-conforming mesh (**zero staircasing**), Vector Fitting BCs | **High** | Python, currently CPU-focused | **GPL-3.0** — Reference benchmark for staircasing verification (not vendored) |
| **[pyroomacoustics](https://github.com/LCAV/pyroomacoustics)** (v0.10+) | ISM + Ray Tracing | Arbitrary 3D mesh & occlusion; **no edge diffraction** | **Low** (energy tail, no modes) | Fast CPU (`libroom`) + best Python API; v0.10+ adds RT directivity & SOFA | **MIT** — **Primary CPU high-freq GA backend** |
| **[AcoustiX](https://github.com/penn-waves-lab/AcoustiX)** (`7c0ec9a`) | Differentiable Ray Tracing (forked NVIDIA Sionna RF + Mitsuba 3) | Arbitrary 3D Blender mesh; collapses materials to mean scalar reflectivity mapped to RF conductivity at 17.9 GHz (`scattering_coefficient=0`) | **Low** (no modes; stock `ir_simulation` applies random ±1 polarity flips per non-LOS path + ad-hoc Gaussian noise, breaking phase coherence & reciprocity) | GPU Python (TensorFlow + Sionna) | **MIT** — **Evaluated & not vendored**: stock RF/random-sign pipeline fails Guardrails #2/#4/#5; CabinRIR uses its native causal complex-impedance multi-order specular renderer + Green-normalized octave-band diffuse tail instead |
| **[Steam Audio](https://github.com/valvesoftware/steam-audio)** (v4.7+) | Ray Tracing (Embree/Radeon) + Pathing | 3D mesh occlusion + probe-based pathing | **Low** (default 3-band; optional octave bands) | C/C++ (no official Python wrapper) | **Apache-2.0** — Optional real-time/C++ reference |
| **[SoundSpaces 2.0](https://github.com/facebookresearch/sound-spaces)** | Monte-Carlo Path Tracing | Arbitrary 3D mesh | **Low** (random-phase white noise tail) | Archived (`habitat-sim` binary) | **CC-BY-NC** engine — **Excluded (non-commercial)** |
| **[gpuRIR](https://github.com/DavidDiazGuerra/gpuRIR)** | Shoebox ISM | **Shoebox only** (no occlusion/mesh) | **None** | CUDA GPU | **AGPL-3.0** — **Excluded (copyleft & shoebox-only)** |

## 2. Commercial Benchmarks (Context Only)

- **[Treble SDK](https://www.treble.tech/software-development-kit-2)**: Industry gold standard for speech-ML RIR generation—combines GPU time-domain DG-FEM + phased GA with a cloud Python SDK, VW Passat cabin validation, and open **Treble10** research dataset (5 kHz crossover, Hugging Face). Confirms that a hybrid wave + GA architecture is the right technical design.
- **COMSOL Multiphysics / Hexagon Actran / Keysight VA One / Simcenter 3D**: High-fidelity CAE/NVH suites (FEM/BEM/DGM/FE-SEA), valuable for physical reference methodologies (e.g., COMSOL App ID 15013 mixed-BC sedan model), but not designed as lightweight open-source speech-ML RIR factories.
- **ODEON / CATT-Acoustic / EASE 5**: Pure architectural geometric acoustics (> *f*<sub>s</sub> only); unsuitable for low-frequency car cabin modes.

## 3. Public Measured Car-Cabin RIR Datasets & Neural RIR Research

- **[In-Car McVAMPIRE](https://zenodo.org/records/12806684)** (Cerence GmbH, Zenodo 2024, **CC-BY-4.0**): 8-seat minivan, **14 overhead microphones + 6 built-in loudspeakers**, 8 passenger seats × 11 mouth orientations + multi-speed driving noise. Primary real-world validation anchor for CabinRIR.
- **[IR64-CAR](https://zenodo.org/records/15168578)** (Forum Acusticum 2025, **CC-BY-4.0**): Peugeot 208, 64-ch Eigenmike SMA, 8 external source azimuths. Useful for spherical harmonic & external noise ingress checks.
- **Notable 2024–2026 Neural / Differentiable RIR Methods**:
  - **AVR** (NeurIPS 2024 Spotlight): Frequency-domain acoustic volume rendering with exact phase term *e*<sup>−*j*2π*f*τ</sup> (~30.3 ms inference at 16 kHz after per-scene training).
  - **DiffRIR** (CVPR 2024 / DAFx26): Differentiable ray-traced RIR optimization fitting speaker directivity and surface reflections from ~12 measured microphones.
  - **xRIR / AcousticRooms** (CVPR 2025) & **FLAC** (CVPR 2026): Cross-room and few-shot RIR synthesis (currently trained on 20–1000 m³ architectural rooms, not 3 m³ cabins).

## 4. Public 3D Vehicle Geometry Landscape

- **NHTSA / GMU CCSA Crash FE Models**. The [CCSA catalog](https://www.ccsa.gmu.edu/models/) includes detailed LS-DYNA vehicle models with interior components. Verify the selected version’s terms, units and closure before deriving an acoustic cavity. See the [2020 Rogue evidence and limitations](VEHICLE_CHECKS.md#rogue-geometry-candidate).
- **OpenVT Generic Vehicle Interior** ([openvt.eu](https://openvt.eu/fem/generic-vehicle-interior), Apache-2.0): Average front cabin buck + VIVA+ human body models; unsealed rear cavity.
- **DrivAerNet++ / ShapeNetCore / Objaverse / SVIRO**: Excluded due to missing interiors, non-watertight meshes, or `CC-BY-NC` / proprietary asset restrictions.
- **Commercial 3D Marketplaces (TurboSquid / CGTrader `No AI`)**: Explicitly excluded to preserve clean MIT / AI-training compliance.
