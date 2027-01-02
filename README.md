<p align="center">
  <img src="docs/assets/hero.jpeg" alt="CabinRIR — Parametric Automotive Cabin Acoustics" width="100%" />
</p>

<p align="center">
  <strong>Simulate multichannel room impulse responses (RIRs) inside a car.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563EB.svg?style=flat-square" alt="License: MIT" /></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/Stage-v2.0%20GPU%20hybrid-059669.svg?style=flat-square" alt="Stage: v2.0 GPU hybrid" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Focus-Cabin%20Acoustics-162D4C.svg?style=flat-square" alt="Focus: Cabin Acoustics" />
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#simulate-the-configured-array">First array</a> &nbsp;&middot;&nbsp;
  <a href="#vehicle--material-coverage">Vehicles &amp; materials</a> &nbsp;&middot;&nbsp;
  <a href="docs/TECHNICAL_REPORT.md">Technical report</a> &nbsp;&middot;&nbsp;
  <a href="scripts/README.md">Experiments</a> &nbsp;&middot;&nbsp;
  <a href="docs/ROADMAP.md#current-milestone">Current work</a> &nbsp;&middot;&nbsp;
  <a href="#contributing">Contributing</a>
</p>

CabinRIR builds a closed automotive cabin from a JSON preset and renders calibrated multichannel room impulse responses (`v0.1`–`v2.0` shipped; see the [Technical Report](docs/TECHNICAL_REPORT.md)). Use it to study how a driver blocks a speaker, how trim changes a reflection, where to place a phone array, how a turning talker affects pickup, or to synthesize multi-vehicle training corpora for speech ML.

- **Shipped `v2.0` capabilities**: literature-sourced 7-zone [`default_automotive_materials.json`](configs/materials/default_automotive_materials.json) and SI-bounded `automotive_material_bounds()` sampler, CCSA Camry structural [cavity volume & closure checks](docs/context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes), compiled [PFFDTD CUDA GPU solver (`solvers-gpu`) and 4-GPU parallel batch factory](docs/specs/pffdtd_scene.md#run-on-cuda-gpu-solvers-gpu) with [1.5–4.0 kHz full-band hybrid crossover, directivity-coupled $Q(f)$, and two-zone + ISO 9613-1 diffuse decay](docs/specs/crossover.md#directivity-coupled-drr-and-two-zone-high-frequency-diffuse-decay), [dynamic LTV cabin RIR rendering & ICC/multi-mic KWS benchmarks](docs/specs/dynamic_rir.md), and [double-talk-aware neural AEC & distortionless target-conditioned MVDR benchmarks](docs/context/SPEECH_BENCHMARK.md#double-talk-aware-neural-aec-and-target-conditioned-mvdr-v11) evaluated on In-Car McVAMPIRE, Microsoft AEC-Challenge, and AISHELL-5 `Dev` / `Eval1`.
- **Zero-external-data CPU Quickstart below**: reproduces early reflections and microphone signals offline using synthetic cabins and the wide-band illustrative control profile. See the [physical assumptions](docs/PROBLEM_STATEMENT.md) and [real-vehicle validation](#real-vehicle-measurements).

## Quickstart

Use Python 3.12 for the full walkthrough, or 3.10+ for validation alone. Run from the repository root. No external data is needed.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m cabinrir validate configs/examples/sedan_envelope.json
```

```text
Valid sedan envelope | 1420 Hz | minimum feature size 0.06039 m
```

Doubling `target_transition_hz` in the [sedan preset](configs/examples/sedan_envelope.json) halves the [minimum feature size](docs/specs/parametric_cabin_spec.md) at fixed sound speed.

### Simulate the configured array

Simulate four door speakers and two overhead microphones in an [occupied hatchback](configs/vehicles/hatchback.json). Use a new filename each time. The [verification step](docs/specs/rir_tensor.md#verify-a-saved-early-array) recomputes every sample from the saved inputs.

```bash
python -m pip install -e ".[geometry,rendering]"
python -m cabinrir simulate-early configs/vehicles/hatchback.json \
    --materials configs/materials/illustrative_cabin.json \
    --occupants --seed 19 --output array.h5
python -m cabinrir verify-early array.h5
```

```text
Early only | (4, 2, 1280) at 16000 Hz | 400–6000 Hz | filter delay 240 samples
Direct paths 4/8 | No path 0/8 | array.h5
Early replay matched | (4, 2, 1280) at 16000 Hz | array.h5
```

The [HDF5 array](docs/specs/rir_tensor.md) has shape `(speakers, microphones, samples)`. Four pairs have a direct path and all eight receive reflections. These 80 ms responses omit low-frequency modes, diffraction and the diffuse tail.

### Render microphone signals

Send four pulses a quarter second apart. Each row of `dry` drives one speaker.

```python
import numpy as np
from cabinrir.rendering import render_microphones
from cabinrir.solvers.rir_tensor import load_hdf5

tensor = load_hdf5("array.h5")
dry = np.zeros((4, 16000))
for speaker in range(4):
    dry[speaker, speaker * 4000] = 0.5

mics = render_microphones(tensor, dry, sample_rate_hz=16000)
print(mics.shape)  # (2, 17279)
```

Each microphone gets 16,000 + 1,280 − 1 samples. [Save the result as a WAV](docs/specs/rendering.md#render-a-microphone-wav) or rerun `simulate-early` with `--max-order 0` for direct sound, [`--show-surfaces`](docs/specs/early_reflections.md#which-paths-use-a-material) for reflections or [extra phone microphones](docs/specs/rendering.md#add-device-microphones-to-the-installed-array).

### Simulate two microphones on CPU

For a separate ray experiment, [compare one speaker with and without a driver](docs/specs/cpu_ray_tracing.md#compare-two-hatchback-configurations) or [trace all four speakers](docs/specs/cpu_ray_tracing.md#trace-the-configured-array).

## Vehicle & Material Coverage

Choose a [sedan, hatchback, SUV, MPV, pickup or coupe](configs/vehicles). The literature-sourced [default automotive profile](configs/materials/default_automotive_materials.json) covers all nine surface tags over a shared 500–2000 Hz band, alongside the wide-band [illustrative control](configs/materials/illustrative_cabin.json).

![Six vehicle classes and example boundary absorption spectra](docs/assets/vehicles_and_materials.svg)

### Build a cabin mesh

With `geometry` installed, compare [empty and occupied air volumes](docs/context/VEHICLE_CHECKS.md#synthetic-air-volumes). Append `--output sedan.obj` to export a mesh in meters.

```bash
python -m cabinrir build-shell configs/vehicles/sedan.json
python -m cabinrir build-shell configs/vehicles/sedan.json --occupants
```

### Evaluate a porous boundary

Compare [normal and diffuse absorption](docs/specs/material_impedance_spec.md#2-seven-zone-reference-material-table) at 1 kHz and inspect the sources without CAD.

```bash
python -m pip install -e ".[materials]"
python -m cabinrir check-materials configs/materials/illustrative_cabin.json --coefficients --frequencies 1000
```

Next, [evaluate a seat](docs/specs/material_impedance_spec.md#31-reproduce-the-fabric-seat-example), [compare measured sweeps](docs/specs/material_impedance_spec.md#compare-sweeps-before-fitting) or [check sampling inputs](docs/specs/material_impedance_spec.md#check-parameters-from-the-same-specimen).

## Real-vehicle measurements

Check the [In-Car McVAMPIRE](docs/context/IN_CAR_MCVAMPIRE.md) license, size and checksum offline with `python scripts/download_mcvampire.py --dry-run`. Keep downloads outside Git.

| What would you like to check? | Where to start |
| --- | --- |
| How closely does the geometry match a real car? | [Vehicle checks](docs/context/VEHICLE_CHECKS.md) and [seat, roof and floor measurements](docs/context/MATERIAL_CHECKS.md) |
| Which arrivals and modes can the solvers reproduce? | [Early paths](docs/context/EARLY_WINDOWS.md), [wave grids](docs/specs/wave_grid.md) and the [full-band GPU hybrid crossover](docs/specs/crossover.md#full-band-gpu-crossover-1540-khz-and-diffuse-tail) |
| How do simulated paths transfer to speech tasks? | [Technical report](docs/TECHNICAL_REPORT.md), [speech benchmarks](docs/context/SPEECH_BENCHMARK.md) and [dynamic LTV rendering & ICC/KWS](docs/specs/dynamic_rir.md) |

## Roadmap

**CabinRIR v2.0 is shipped** (core milestones `v0.1`–`v2.0` complete). Read the [v2.0 Technical Report](docs/TECHNICAL_REPORT.md), review [open post-v2.0 research](docs/ROADMAP.md#current-milestone), or [find a completed check](docs/COMPLETED_CHECKS.md).

## Contributing

[Reproduce the floor and roof comparison](CONTRIBUTING.md#first-contributions) without CAD or a dataset download. Find the [code behind each step](docs/ARCHITECTURE.md#1-end-to-end-pipeline), [local tests](CONTRIBUTING.md#local-checks) and [PR workflow](CONTRIBUTING.md#development-workflow).

## License

CabinRIR is [MIT licensed](LICENSE). External datasets and solvers have [their own terms](docs/context/ECOSYSTEM_SURVEY.md).
