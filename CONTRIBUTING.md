# Contributing to CabinRIR

<a name="before-you-start"></a>
<a name="ways-to-contribute"></a>

## First contributions

Check the [current milestone](docs/ROADMAP.md#current-milestone) and [open issues](https://github.com/KasenDing/CabinRIR/issues) for related work. Small PRs are welcome without a prior issue. If an issue asks you to claim it, comment with your scope and verification plan. Maintainers continue work on the milestone.

**Try the installed materials check (baseline from [#4](https://github.com/KasenDing/CabinRIR/issues/4)).** From the repository root in an [activated virtual environment](#local-checks), reproduce the first table without CAD, a vehicle or a dataset download.

```bash
python -m pip install -e ".[dev,materials]"
python scripts/check_material_evidence.py --topic installed
python -m pytest tests/test_material_evidence.py::test_cabin_trim_octaves_use_normal_incidence_and_full_bands
```

At 1000 Hz look for center values 0.478 for `carpet` and 0.165 for `headliner`. The test compares the [published example table](docs/context/MATERIAL_CHECKS.md#check-the-octave-bands) against the calculation. Compare the sampled ranges with the in-car readings above that table. To contribute, trace one discrepancy to a source or a mounting assumption. Include the figure, units, applicable band and any uncertainty.

You can also start with one of these offline checks.

- **Geometry** (`dev`) — Check [existing tests](tests/test_cabin_spec.py), then use the [minimal sedan](configs/examples/sedan_envelope.json) to test an [envelope dimension](docs/specs/parametric_cabin_spec.md#21-cabin-envelope-9-parameters) at its upper bound and just above it.
- **Materials** (`dev,materials`) — Trace `seat_leather` in the [example profile](configs/materials/illustrative_cabin.json). The [PVC study](docs/context/MATERIAL_CHECKS.md#automotive-synthetic-leather) supports the facing mass. The cushion and scattering are assumptions. An `unknown` band means the source declares no limits. Run `python scripts/check_material_evidence.py --topic seats --topic textiles` or [contribute one zone](docs/specs/material_impedance_spec.md#replace-selected-zones).
- **Vehicle evidence** (baseline from [#15](https://github.com/KasenDing/CabinRIR/issues/15)) — Check the [Camry headrests](docs/context/VEHICLE_CHECKS.md#front-headrests-in-the-camry) or compare the [footwell and tunnel](docs/context/VEHICLE_CHECKS.md#does-the-front-floor-reach-the-windshield-base) at the same X. Share part IDs and dimensions.

### Material measurements

| What you have | Where to start | What to report |
| --- | --- | --- |
| Pressure and velocity | [Fit and replay two runs for one zone](docs/specs/material_impedance_spec.md#read-paired-pressure-and-velocity) with `calibration` | [Source and probe heights](docs/context/MATERIAL_CHECKS.md#how-do-source-and-probe-heights-affect-reflection), orientation and [free-field check](docs/specs/material_impedance_spec.md#check-a-free-field-reference) |
| In-car repeats | [Identify the primary run and log the files](docs/specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) | Vehicle, mounting, marked site, [setup changes](docs/context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car) and each result, including failures |
| Complex impedance | [Compare a surface with a CSV](docs/specs/material_impedance_spec.md#compare-a-profile-with-a-local-sweep) | Air, reference plane, file digest, errors and [repeat results](docs/context/TUBE_IMPEDANCE.md#can-one-acquisition-predict-two-repeats). For a [fit](docs/specs/material_impedance_spec.md#save-a-fitted-profile-from-a-csv), separate training and withheld errors |
| Two microphones in a tube | [Check the transfer convention](docs/specs/material_impedance_spec.md#read-a-two-microphone-tube-transfer) | Channel order, spacing, distance to specimen and calibration |
| Normal absorption only | [Test the carpet](docs/specs/material_impedance_spec.md#check-normal-absorption-intervals) or [one rear gap](docs/specs/material_impedance_spec.md#can-one-rear-gap-explain-the-whole-sweep) | Plot reading allowance and model discrepancies. Phase remains unknown |
| Paired random-incidence losses | [Check specular energy](docs/specs/material_impedance_spec.md#check-a-scattering-fraction-against-paired-losses) | Error limit, conflicting bands and support conditions |

Keep raw files outside Git. Cite the table or figure, specimen, mounting, method, SI conversion and applicable band. Separate [model inputs](docs/specs/material_impedance_spec.md#36-material-profiles) from results and state what remains unknown. Include an offline test or [reproducible comparison](docs/context/MATERIAL_CHECKS.md#compressed-carpets-with-and-without-a-rear-cavity) for numerical changes.

## Local checks

From the repository root, use Python 3.10+ in a virtual environment. On Windows PowerShell, activate it with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m cabinrir validate configs/examples/sedan_envelope.json
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

These checks run on a CPU without CAD software or external datasets. The [CI workflow](.github/workflows/checks.yml) also checks a non-editable installation and uses registered `pytest` markers (`geometry`, `solvers_cpu`, `solvers_gpu`, `external`) from [`pyproject.toml`](pyproject.toml) so new tests are discovered automatically:

- Core & pure-Python/materials/RIR/calibration checks: `python -m pytest -m "not external"`
- Pure-CAD geometry checks (`dev,geometry`): `python -m pytest -m "geometry and not solvers_cpu and not external"`
- Full CPU acoustics & hybrid checks (`dev,geometry,solvers-cpu,calibration`): `python -m pytest -m "(not geometry or solvers_cpu) and not external"`
- Opt-in CUDA GPU & external PFFDTD checks (`solvers-gpu` + compiled binary env vars): `python -m pytest -m "solvers_gpu"` or `python -m pytest -m "external"`

To work on validation alone, run `python -m pytest tests/test_cabin_spec.py`.

Expand the checks for the part you changed. Each group lists its Python extras.

<details>
<summary>Layouts and YAML</summary>

For layout or file-format changes, check all presets and the optional YAML reader.

```bash
python -m pip install -e ".[dev,yaml]"
python -m pytest tests/test_layouts.py tests/test_phone_poses.py tests/test_yaml.py tests/test_vehicle_evidence.py
for file in configs/vehicles/*.json; do python -m cabinrir validate "$file"; done
```

</details>

<details>
<summary>RIR metrics</summary>

For [RIR metrics](docs/specs/rir_metrics.md), run the synthetic tests offline.

```bash
python -m pip install -e ".[dev,calibration]"
python -m pytest tests/test_calibration_metrics.py tests/test_spatial_fit.py tests/test_mcvampire.py tests/test_download_mcvampire.py tests/test_measured_peaks.py
```

</details>

<details>
<summary>Material models and measurements</summary>

For boundary models, install NumPy and run the [numerical reference checks](docs/specs/material_impedance_spec.md#34-independent-numerical-checks). These work without CAD or measurements.

```bash
python -m pip install -e ".[dev,materials]"
python -m cabinrir check-materials configs/materials/illustrative_cabin.json --frequencies 250 1000 4000
python -m cabinrir check-materials configs/examples/layered_headliner.json --response headliner --frequencies 800
python -m pytest tests/test_surface_probe.py tests/test_surface_probe_cli.py tests/test_tube_transfer.py tests/test_scattering.py
python -m pytest tests/test_cli.py
python -m pytest tests/test_materials.py tests/test_material_profile.py tests/test_energy_bands.py tests/test_specular_gain.py
python -m pytest tests/test_material_evidence.py tests/test_pet_roof.py tests/test_apparel.py tests/test_material_randomizer.py tests/test_sample_materials.py tests/test_permeable_facing.py
python -m pytest tests/test_porous_stack.py tests/test_stack_profile.py tests/test_absorption_areas.py
python scripts/check_material_evidence.py
```

Add [`--topic`](docs/context/MATERIAL_CHECKS.md) to the last command to focus on one group. Keep new specimen comparisons with the related checks in [`scripts/_material_checks/`](scripts/_material_checks/).

When proposing new materials, include the [profile check](docs/specs/material_impedance_spec.md#check-a-profile-before-simulation) for your intended frequencies. Record the specimen, mounting, measurement method and source limits. Leave unknown limits unspecified.

</details>

<details>
<summary>RIR storage and crossover</summary>

For [RIRTensor storage](docs/specs/rir_tensor.md) and [crossover alignment](docs/specs/crossover.md), run the offline checks without a solver.

```bash
python -m pip install -e ".[dev,rir]"
python -m pytest tests/test_rir_tensor.py tests/test_crossover.py
```

</details>

<details>
<summary>Wave boundaries and grids</summary>

For [passive wave boundaries](docs/specs/pffdtd_boundary.md), check the discrete response and HDF5 export without installing PFFDTD. The [wave-grid check](docs/specs/wave_grid.md) uses the same environment.

```bash
python -m pip install -e ".[dev,calibration,rir,yaml]"
python -m pytest tests/test_impedance_fit.py tests/test_impedance_profile.py tests/test_fit_impedance_cli.py
python -m pytest tests/test_tube_impedance.py tests/test_tube_repeats.py tests/test_screen_backings.py
python -m pytest tests/test_pffdtd_boundary.py tests/test_pffdtd_profile.py tests/test_pffdtd_reference.py tests/test_compiled_wave.py tests/test_wave_signal.py
python -m pytest tests/test_wave_grid.py tests/test_reflection_links.py tests/test_grid_updates.py tests/test_free_field.py tests/test_room_modes.py tests/test_cabin_modes.py
python -m pytest tests/test_rigid_box.py tests/test_floor_modes.py tests/test_rigid_floor.py tests/test_resistive_floor.py tests/test_floor_crossover.py
python scripts/check_wave_grid.py
```

</details>

<details>
<summary>Microphone rendering</summary>

For [microphone rendering](docs/specs/rendering.md), run the synthetic multi-source checks.

```bash
python -m pip install -e ".[dev,rendering]"
python -m pytest tests/test_device_positions.py tests/test_direct_path.py tests/test_sofa.py tests/test_rendering.py tests/test_rir_tensor.py tests/test_noise.py tests/test_playback.py
python -m pytest tests/test_sofa_rings.py tests/test_receiver_bearings.py
python -m pytest tests/test_wave_patterns.py tests/test_floor_patterns.py
```

</details>

<details>
<summary>Cabin shells and interiors</summary>

For changes to the optional shell builder, run the geometry checks as well.

```bash
python -m pip install -e ".[dev,geometry]"
python -m pytest tests/test_shell.py tests/test_interior.py tests/test_seats.py tests/test_occupants.py tests/test_pffdtd_scene.py tests/test_specular.py
for file in configs/vehicles/*.json; do python -m cabinrir build-shell "$file"; done
python -m cabinrir build-shell configs/vehicles/hatchback.json --interior
python -m cabinrir build-shell configs/vehicles/hatchback.json --seats
python -m cabinrir build-shell configs/vehicles/hatchback.json --occupants
python -m cabinrir build-shell configs/vehicles/sedan.json --occupants
```

</details>

<details>
<summary>Early reflections, hybrid rendering and PFFDTD</summary>

The [roof fit](docs/context/HEADLINER_FIT.md) includes an offline recovery test for a known layer. The [early reflection checks](docs/specs/early_reflections.md) use the same cabin and placement checks as the wave solver. The [point adapter](docs/specs/pffdtd_scene.md#run-omnidirectional-point-batches) has offline tests for the handoff between environments. The [three-monitor comparison](docs/specs/early_reflections.md#compare-three-monitors-with-both-wave-grids) runs offline by default. Its optional `--wave` flag, the [grid update probe](docs/specs/wave_grid.md#verify-the-cpu-updates), the [rigid](docs/specs/wave_grid.md#isolate-one-rigid-reflection) and [resistive floor checks](docs/specs/wave_grid.md#check-a-resistive-floor), the [direct](docs/specs/crossover.md#cross-an-isolated-direct-path) and [reflected crossover checks](docs/specs/crossover.md#cross-a-direct-path-and-one-reflection), the [reference experiment](docs/specs/pffdtd_scene.md#run-the-cpu-reference), the [compiled CPU comparison](docs/specs/pffdtd_scene.md#compare-the-compiled-cpu-engine) and the [external tests](docs/specs/pffdtd_scene.md#reproduce-the-physical-checks) use PFFDTD.

```bash
python -m pip install -e ".[dev,geometry,calibration,rir]"
python -m pytest tests/test_pffdtd_adapter.py tests/test_early_response.py tests/test_carpet_mountings.py
python -m pytest tests/test_early_signal.py tests/test_early_band.py tests/test_hybrid_tensor.py tests/test_crossover_dip.py tests/test_array_cli.py tests/test_early_comparison.py tests/test_measured_early.py tests/test_headliner_fit.py tests/test_*_arrivals.py tests/test_sofa.py
python scripts/archive/compare_early_paths.py
```

</details>

<details>
<summary>CPU ray tracing, echo and beamforming</summary>

For the [CPU adapter](docs/specs/cpu_ray_tracing.md), test the synthetic rooms first. Add geometry and calibration to exercise the generated hatchback.

```bash
python -m pip install -e ".[dev,solvers-cpu]"
python -m pytest tests/test_pra_adapter.py
python -m pip install -e ".[dev,geometry,solvers-cpu,calibration]"
python -m pytest tests/test_echo_filter.py tests/test_echo_replay.py tests/test_measured_taps.py tests/test_speech_benchmark.py
python -m pytest tests/test_cpu_cabin.py tests/test_beamforming.py tests/test_shoebox.py tests/test_driving_noise.py tests/test_wave_steering.py tests/test_steering_overlap.py
```

The [echo comparison](docs/context/ECHO_REPLAY.md) uses local speech files and measured impulse responses. Its tests use synthetic data only.

</details>

## Development Workflow

1. Read the [engineering conventions](AGENTS.md) and locate the relevant [module and contract](docs/ARCHITECTURE.md#1-end-to-end-pipeline). For major architectural changes, discuss the scope in an issue or draft an [architecture decision](docs/adr/). For changes to the coordinate frame, tags, HDF5 schema or crossover strategy, [record the decision](docs/VISION_AND_MASTER_PLAN.md#maintaining-the-contracts) first.
2. Fork and branch from `main`. Name branches and modules after capabilities, e.g. `feat/sedan-preset` or `fix/watertight-check`. Keep phase numbers in the roadmap.
3. Use Python 3.10+, type hints on public functions and the [local checks](#local-checks). Prefer a small offline regression test. Run the relevant tests and Ruff before submitting.
4. Use [Conventional Commits](https://www.conventionalcommits.org/), e.g. `test(solvers): check acoustic reciprocity`. Complete the [PR template](.github/PULL_REQUEST_TEMPLATE.md). Use `Refs #NNN` for a partial contribution to an open issue. Reserve `Closes #NNN` for an issue whose acceptance checks all pass.

### Where to record a change

| Change | Update |
| --- | --- |
| Geometry, material, tag, coordinate or output contract | The relevant [specification](docs/specs/) and tests in the same PR. Keep the [architecture](docs/ARCHITECTURE.md) consistent. |
| Experiment | Its [topic guide](docs/context/) or specification. Include inputs, command, results and limits. Distinguish simulations from measurements. |
| Command | Check the [script index](scripts/README.md) first. Keep shared helpers and active commands in place. Archive standalone replays of fixed experiments in `scripts/archive/` with their examples, imports and tests updated together. |
| Milestone evidence | Link the result from [completed checks](docs/COMPLETED_CHECKS.md), update the [roadmap](docs/ROADMAP.md#current-milestone) and leave the next open question on the issue. |
| Routine verification | Report commands, outcomes and skips in the PR. Keep the [README](README.md) focused on first runs. |

## License & Data Compliance

All code and documentation contributed to CabinRIR are licensed under the **MIT License**. Check the [license survey](docs/context/ECOSYSTEM_SURVEY.md) before proposing a backend. Keep datasets and generated binaries outside Git.

- Do **not** submit code copied from AGPL/GPL-only projects or datasets/3D models restricted to non-commercial (`CC-BY-NC`) or `No AI` / `Editorial Only` terms.
- When citing published material parameters or acoustic benchmarks, always include the exact paper title, authors, year, and DOI/URL.
