<p align="center">
  <img src="docs/assets/hero.jpeg" alt="CabinRIR — Parametric Automotive Cabin Acoustics" width="100%" />
</p>

<p align="center">
  <strong>Simulate multichannel room impulse responses (RIRs) inside a car.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563EB.svg?style=flat-square" alt="License: MIT" /></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/Stage-CPU%20baseline-D97706.svg?style=flat-square" alt="Stage: CPU baseline" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Focus-Cabin%20Acoustics-162D4C.svg?style=flat-square" alt="Focus: Cabin Acoustics" />
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#simulate-the-configured-array">First array</a> &nbsp;&middot;&nbsp;
  <a href="#vehicle--material-coverage">Vehicles &amp; materials</a> &nbsp;&middot;&nbsp;
  <a href="scripts/README.md">Experiments</a> &nbsp;&middot;&nbsp;
  <a href="docs/ROADMAP.md">Roadmap</a> &nbsp;&middot;&nbsp;
  <a href="#contributing">Contributing</a>
</p>

CabinRIR builds a closed cabin from a JSON preset and computes the response from each source to each microphone. Use it to study how a driver blocks a door speaker, how seat trim changes a reflection or where to place a phone array.

The examples run on CPU with synthetic geometry and illustrative materials. [Validation against real vehicles](#real-vehicle-measurements) is in progress. See the [physical assumptions](docs/PROBLEM_STATEMENT.md) and [long-term goals](docs/VISION_AND_MASTER_PLAN.md).

## Quickstart

From the repository root, validate a sedan with Python 3.10+ and the base package. Use Python 3.12 to follow the simulation examples below. No external data is needed.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m cabinrir validate configs/examples/sedan_envelope.json
```

```text
Valid sedan envelope | 1420 Hz | minimum feature size 0.06039 m
```

Try doubling `target_transition_hz` in a copy of the [JSON file](configs/examples/sedan_envelope.json). At the same speed of sound the minimum feature size halves. See [input fields and units](docs/specs/parametric_cabin_spec.md).

### Simulate the configured array

This [hatchback](configs/vehicles/hatchback.json) has four door speakers, two overhead microphones and a driver. Run from the repository root and choose a new output filename each time.

```bash
python -m pip install -e ".[geometry,rendering]"
python -m cabinrir simulate-early configs/vehicles/hatchback.json \
    --materials configs/materials/illustrative_cabin.json \
    --occupants --seed 19 --output array.h5
```

```text
Early only | (4, 2, 1280) at 16000 Hz | 400–6000 Hz | filter delay 240 samples
Direct paths 4/8 | No path 0/8 | array.h5
```

The [HDF5 tensor](docs/specs/rir_tensor.md) is ordered by source, receiver and sample. Four of eight pairs have a direct path. All eight receive sound with one reflection. These 80 ms responses omit low-frequency modes, diffraction and the diffuse tail.

[Verify the saved array](docs/specs/rir_tensor.md#verify-a-saved-early-array) or [render a four-channel WAV](docs/specs/rendering.md#render-a-microphone-wav). Try `--max-order 0` for direct sound, [`--show-surfaces`](docs/specs/early_reflections.md#which-paths-use-a-material) for reflections or [add phone microphones](docs/specs/rendering.md#add-device-microphones-to-the-installed-array).

### Simulate two microphones on CPU

To isolate the driver's effect, run the [one-source example](docs/specs/cpu_ray_tracing.md#compare-two-hatchback-configurations) with uniform surface properties. The driver blocks the first direct path. For all speakers and a material profile, [trace the configured array](docs/specs/cpu_ray_tracing.md#trace-the-configured-array).

```bash
python -m pip install -e ".[geometry,solvers-cpu,calibration]"
python scripts/simulate_hatchback.py --output vacant.h5
python scripts/simulate_hatchback.py --driver --output driver.h5
```

### Render microphone signals

Feed one second of synthetic noise to the single source in `driver.h5`. To render existing files in a fresh environment, install `python -m pip install -e ".[rendering]"`.

```python
import numpy as np
from cabinrir.rendering import render_microphones
from cabinrir.solvers.rir_tensor import load_hdf5

tensor = load_hdf5("driver.h5")
dry = np.random.default_rng(37).standard_normal((1, 16000))
mics = render_microphones(tensor, dry, sample_rate_hz=16000)
print(mics.shape)  # (2, 17919), including the response tail
```

## Vehicle & Material Coverage

[Six presets](configs/vehicles) cover a sedan, hatchback, SUV, three-row MPV, pickup and coupe. The [seven-zone material example](configs/materials/illustrative_cabin.json) supplies all nine surface tags, including both seat trims. The figure shows illustrative volumes and absorption spectra.

![Six vehicle classes and example boundary absorption spectra](docs/assets/vehicles_and_materials.svg)

### Build a cabin mesh

With the `geometry` extra installed, compare [air volumes](docs/context/VEHICLE_CHECKS.md#synthetic-air-volumes) before and after adding the interior, seats and occupants. Append `--output sedan.obj` to export a mesh in meters.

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

Use the [material guide](docs/specs/material_impedance_spec.md#31-reproduce-the-fabric-seat-example) to evaluate a seat layer, [compare measured sweeps](docs/specs/material_impedance_spec.md#compare-sweeps-before-fitting) or [check parameter combinations before sampling](docs/specs/material_impedance_spec.md#check-parameters-from-the-same-specimen).

## Real-vehicle measurements

Start with [In-Car McVAMPIRE](docs/context/IN_CAR_MCVAMPIRE.md) to inspect measured paths. Run `python scripts/download_mcvampire.py --dry-run` to see the archive size, license and checksum offline. Keep downloaded data outside Git.

| What would you like to check? | Where to start |
| --- | --- |
| How closely does the geometry match a real car? | [Vehicle checks](docs/context/VEHICLE_CHECKS.md) and [seat, roof and floor measurements](docs/context/MATERIAL_CHECKS.md) |
| Which arrivals and modes can the solvers reproduce? | [Early paths](docs/context/EARLY_WINDOWS.md), [wave grids](docs/specs/wave_grid.md) and the [experimental hybrid array](docs/specs/crossover.md#render-an-experimental-hybrid-array) |
| How do simulated paths transfer to speech tasks? | [Echo cancellation](docs/context/ECHO_REPLAY.md), [beamforming](docs/context/BEAMFORMING.md) and [speech benchmarks](docs/context/SPEECH_BENCHMARK.md) |

## Roadmap

The [current milestone](docs/ROADMAP.md#current-milestone) is a traceable material library for installed cabin surfaces. See [open questions](docs/ROADMAP.md#where-to-start), [completed checks](docs/COMPLETED_CHECKS.md) and the [script index](scripts/README.md) for reproducible experiments.

## Contributing

Start with [one material source or one geometry test](CONTRIBUTING.md#first-contributions). The [contributor guide](CONTRIBUTING.md#local-checks) lists the tests for each optional dependency. See the [architecture](docs/ARCHITECTURE.md) for coordinates, data contracts and the hybrid solver design, and [AGENTS.md](AGENTS.md) for engineering conventions.

## License

CabinRIR is [MIT licensed](LICENSE). External datasets and solvers have [their own terms](docs/context/ECOSYSTEM_SURVEY.md).
