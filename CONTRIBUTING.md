# Contributing to CabinRIR

Thank you for your interest in contributing to **CabinRIR**. Our goal is to build an open, physically grounded, and community-driven automotive cabin acoustic simulation framework that speech researchers, audio engineers, and automotive developers can rely on.

## First contributions

Small, focused pull requests are welcome without a prior issue. Check the [current milestone](docs/ROADMAP.md#current-milestone) and [open issues](https://github.com/KasenDing/CabinRIR/issues) for related work. Maintainers keep the milestone moving independently. If an issue asks you to claim it first, comment with your scope and verification plan before opening a draft PR.

- **Geometry** — Start with the [minimal sedan](configs/examples/sedan_envelope.json). Pick an [envelope dimension](docs/specs/parametric_cabin_spec.md#21-cabin-envelope-9-parameters) and test its upper bound and a value just above it. Check [existing coverage](tests/test_cabin_spec.py) first. You can run these tests with just the `dev` extra. For [#15](https://github.com/KasenDing/CabinRIR/issues/15), [check the Camry front headrests](docs/context/VEHICLE_CHECKS.md#front-headrests-in-the-camry) or compare a [footwell with the center tunnel](docs/context/VEHICLE_CHECKS.md#does-the-front-floor-reach-the-windshield-base) at the same X. Share part IDs and measurements. Keep the original files outside Git.
- **Materials** — Trace a surface in the [example profile](configs/materials/illustrative_cabin.json) or [contribute one zone](docs/specs/material_impedance_spec.md#replace-selected-zones). Try the [headliner peak](docs/context/MATERIAL_CHECKS.md#can-a-different-backing-recover-the-headliner-peak) without CAD or external datasets.

```bash
python -m pip install -e ".[dev,materials]"
python -m cabinrir check-materials configs/materials/illustrative_cabin.json --frequencies 250 1000 4000
python -m cabinrir check-materials configs/examples/layered_headliner.json --response headliner --frequencies 800
python scripts/check_material_evidence.py --topic seats --topic textiles
python -m pytest tests/test_material_evidence.py::test_facing_mass_sensitivity
python -m pytest tests/test_material_evidence.py::test_seat_cutout_order_provenance_and_limits
```

For example, the `seat_leather` row lists three sources. The [PVC study](docs/context/MATERIAL_CHECKS.md#automotive-synthetic-leather) gives the facing mass. The cushion is illustrative and the scattering value comes from a simulation assumption. An `unknown` band means the source record declares no limits. Passing the numerical check leaves those assumptions open.

To check a material in a simulated array, try the [two reflection orders](docs/specs/early_reflections.md#which-paths-use-a-material) with the optional geometry and rendering extras. Keep the seed and layout fixed. Report which pairs have a path via the surface before comparing waveforms. A reproducible discrepancy for one preset is enough for a useful report on [#4](https://github.com/KasenDing/CabinRIR/issues/4).

For a tube measurement, [compare a surface to a local CSV](docs/specs/material_impedance_spec.md#compare-a-profile-with-a-local-sweep). Include air conditions, reference plane, file hash and error summary in the PR. If you [fit a complete assembly](docs/specs/material_impedance_spec.md#save-a-fitted-profile-from-a-csv), separate training and withheld errors. For [repeats](docs/context/TUBE_IMPEDANCE.md#can-one-acquisition-predict-two-repeats), [identify the primary run and mounting](docs/specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) and report every result, including failures. Keep raw measurements outside Git.

For a pressure and velocity probe, [vary the source and probe heights](docs/context/MATERIAL_CHECKS.md#how-do-source-and-probe-heights-affect-reflection) on one example surface. Run `python -m pytest tests/test_surface_probe.py tests/test_surface_probe_cli.py` to check the calculation against an independent integral and the CSV reader.

For [two-microphone tube exports](docs/specs/material_impedance_spec.md#read-a-two-microphone-tube-transfer), record the channel order, spacing, distance to the specimen and calibration method. Run `python -m pytest tests/test_tube_transfer.py` with the `materials` and `dev` extras to check the pressure convention offline.

If only normal absorption is available, try the [four-point carpet check](docs/specs/material_impedance_spec.md#check-normal-absorption-intervals). Include the plot reading allowance. This can rule out a model without assuming a phase. If the rear cavity is uncertain, [check one depth across all four points](docs/specs/material_impedance_spec.md#can-one-rear-gap-explain-the-whole-sweep).

For [in-car repeats](docs/context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car), include the vehicle, mounting, marked position and probe pose for each sweep. State which of these changed between runs.

For scattering, [check the specular energy](docs/specs/material_impedance_spec.md#check-a-scattering-fraction-against-paired-losses) with paired random-incidence losses. Report the error limit, conflicting bands and support conditions. Run `python -m pytest tests/test_scattering.py` offline with the same extras as above.

A useful PR can check just one of these inputs. Cite the table or figure, specimen, mounting, measurement method, SI conversion and applicable band where available. State what remains unknown. For a numerical change, include a small offline test or a reproducible comparison like the [carpet example](docs/context/MATERIAL_CHECKS.md#compressed-carpets-with-and-without-a-rear-cavity). The [profile notes](docs/specs/material_impedance_spec.md#36-material-profiles) explain how to cite model inputs separately from measured results. Use capability names for files, branches and issues. Keep phase numbers in the roadmap.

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

These checks run on a CPU without CAD software or external datasets. The [CI workflow](.github/workflows/checks.yml) also checks a non-editable installation. To work on validation alone, run `python -m pytest tests/test_cabin_spec.py`.

For layout or file-format changes, check all presets and the optional YAML reader.

```bash
python -m pip install -e ".[dev,yaml]"
python -m pytest tests/test_layouts.py tests/test_phone_poses.py tests/test_yaml.py tests/test_vehicle_evidence.py
for file in configs/vehicles/*.json; do python -m cabinrir validate "$file"; done
```

For [RIR metrics](docs/specs/rir_metrics.md), run the synthetic tests offline.

```bash
python -m pip install -e ".[dev,calibration]"
python -m pytest tests/test_calibration_metrics.py tests/test_spatial_fit.py tests/test_mcvampire.py tests/test_download_mcvampire.py tests/test_measured_peaks.py
```

For boundary models, install NumPy and run the [numerical reference checks](docs/specs/material_impedance_spec.md#34-independent-numerical-checks). These work without CAD or measurements.

```bash
python -m pip install -e ".[dev,materials]"
python -m cabinrir check-materials configs/materials/illustrative_cabin.json --frequencies 250 1000 4000
python -m pytest tests/test_cli.py
python -m pytest tests/test_materials.py tests/test_material_profile.py tests/test_energy_bands.py tests/test_specular_gain.py
python -m pytest tests/test_material_evidence.py tests/test_pet_roof.py tests/test_apparel.py tests/test_material_randomizer.py tests/test_sample_materials.py tests/test_permeable_facing.py
python -m pytest tests/test_porous_stack.py tests/test_stack_profile.py tests/test_absorption_areas.py
python scripts/check_material_evidence.py
```

Add [`--topic`](docs/context/MATERIAL_CHECKS.md) to the last command to focus on one group. Keep new specimen comparisons with the related checks in [`scripts/_material_checks/`](scripts/_material_checks/).

When proposing new materials, include the [profile check](docs/specs/material_impedance_spec.md#check-a-profile-before-simulation) for your intended frequencies. Record the specimen, mounting, measurement method and source limits. Leave unknown limits unspecified.

For [RIRTensor storage](docs/specs/rir_tensor.md) and [crossover alignment](docs/specs/crossover.md), run the offline checks without a solver.

```bash
python -m pip install -e ".[dev,rir]"
python -m pytest tests/test_rir_tensor.py tests/test_crossover.py
```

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

For [microphone rendering](docs/specs/rendering.md), run the synthetic multi-source checks.

```bash
python -m pip install -e ".[dev,rendering]"
python -m pytest tests/test_device_positions.py tests/test_direct_path.py tests/test_sofa.py tests/test_rendering.py tests/test_rir_tensor.py tests/test_noise.py tests/test_playback.py
python -m pytest tests/test_sofa_rings.py tests/test_receiver_bearings.py
python -m pytest tests/test_wave_patterns.py tests/test_floor_patterns.py
```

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

The [roof fit](docs/context/HEADLINER_FIT.md) includes an offline recovery test for a known layer. The [early reflection checks](docs/specs/early_reflections.md) use the same cabin and placement checks as the wave solver. The [point adapter](docs/specs/pffdtd_scene.md#run-omnidirectional-point-batches) has offline tests for the handoff between environments. The [three-monitor comparison](docs/specs/early_reflections.md#compare-three-monitors-with-both-wave-grids) runs offline by default. Its optional `--wave` flag, the [grid update probe](docs/specs/wave_grid.md#verify-the-cpu-updates), the [rigid](docs/specs/wave_grid.md#isolate-one-rigid-reflection) and [resistive floor checks](docs/specs/wave_grid.md#check-a-resistive-floor), the [direct](docs/specs/crossover.md#cross-an-isolated-direct-path) and [reflected crossover checks](docs/specs/crossover.md#cross-a-direct-path-and-one-reflection), the [reference experiment](docs/specs/pffdtd_scene.md#run-the-cpu-reference), the [compiled CPU comparison](docs/specs/pffdtd_scene.md#compare-the-compiled-cpu-engine) and the [external tests](docs/specs/pffdtd_scene.md#reproduce-the-physical-checks) use PFFDTD.

```bash
python -m pip install -e ".[dev,geometry,calibration,rir]"
python -m pytest tests/test_pffdtd_adapter.py tests/test_early_response.py tests/test_carpet_mountings.py
python -m pytest tests/test_early_signal.py tests/test_early_band.py tests/test_hybrid_tensor.py tests/test_crossover_dip.py tests/test_array_cli.py tests/test_early_comparison.py tests/test_measured_early.py tests/test_headliner_fit.py tests/test_*_arrivals.py tests/test_sofa.py
python scripts/compare_early_paths.py
```

For the [CPU adapter](docs/specs/cpu_ray_tracing.md), test the synthetic rooms first. Add geometry and calibration to exercise the generated hatchback.

```bash
python -m pip install -e ".[dev,solvers-cpu]"
python -m pytest tests/test_pra_adapter.py
python -m pip install -e ".[dev,geometry,solvers-cpu,calibration]"
python -m pytest tests/test_echo_filter.py tests/test_echo_replay.py tests/test_measured_taps.py tests/test_speech_benchmark.py
python -m pytest tests/test_cpu_cabin.py tests/test_beamforming.py tests/test_shoebox.py tests/test_driving_noise.py tests/test_wave_steering.py tests/test_steering_overlap.py
```

The [echo comparison](docs/context/ECHO_REPLAY.md) uses local speech files and measured impulse responses. Its tests use synthetic data only.

## Ways to Contribute

You do not need to write a wave solver to make a high-impact contribution. Welcome contribution areas include:

- **Vehicle Presets & Parametric Geometry**: Adding or refining dimension presets for specific body classes (e.g., compact EV hatchback, 3-row minivan, pickup crew cab) or improving seat and occupant parametric geometry.
- **Acoustic Material Data**: Contributing open-licensed, properly cited absorption or porous-layer parameters (Miki/JCA) for automotive glass, carpets, headliners, fabric/leather seats, and trims.
- **Solver Backends & Adapters**: Proposing integrations with compatible solvers such as `PFFDTD` or `pyroomacoustics` after checking the [license survey](docs/context/ECOSYSTEM_SURVEY.md).
- **Validation & Calibration**: Writing objective comparison scripts against public measured datasets (such as `In-Car McVAMPIRE` or `IR64-CAR`) and downstream AEC, beamforming, or KWS benchmarks.
- **Documentation & Tutorials**: Improving specs, adding reproducible notebooks, or clarifying physical derivations.

## Before You Start

1. Read [AGENTS.md](AGENTS.md) to review the project's **coordinate system**, **SI unit conventions**, **watertight mesh invariants**, and **license hygiene rules**.
2. Browse [docs/ROADMAP.md](docs/ROADMAP.md) and existing [GitHub Issues](https://github.com/KasenDing/CabinRIR/issues) to avoid duplicate effort.
3. For major architectural changes, open an issue or draft an Architecture Decision Record (`docs/adr/NNNN-title.md`) first so maintainers can align on interfaces early.

## Development Workflow

1. **Fork and branch** from `main`:
   - Use descriptive branch names: `feat/sedan-preset`, `fix/watertight-check`, `docs/material-bounds`.
   - Name work after the capability it changes. Keep phase numbers in the roadmap so modules and links stay useful as the project evolves.
2. **Follow code & documentation standards**:
   - Python 3.10+, type hints on public functions, `ruff` for formatting/linting, and `pytest` for tests.
   - Update `docs/specs/` whenever you modify geometry parameters, semantic surface tags, or material schemas.
   - Keep the README focused on first runs and the [roadmap](docs/ROADMAP.md) on pending checks. Document an experiment's inputs, command, results and limits in its topic guide. When a milestone check passes, link the evidence from [completed checks](docs/COMPLETED_CHECKS.md). Report routine test runs in the PR.
   - Check the [script index](scripts/README.md) before adding an entry point. Prefer a small offline test for a regression. Archive standalone replays of fixed experiments in `scripts/archive/` and update their examples, imports and tests together. Keep shared helpers and active commands in place.
   - Never commit large binary datasets (`.wav`, `.h5`, `.stl`, `.obj`, `.sofa`) to the repository.
3. **Commit message convention**:
   - Use [Conventional Commits](https://www.conventionalcommits.org/):
     - `feat(geometry): add 3-row MPV seat layout preset`
     - `fix(materials): enforce Miki validity range check`
     - `docs(specs): document headrest diffraction rules`
     - `test(solvers): add acoustic reciprocity unit test`
4. **Open a Pull Request**:
   - Fill out `.github/PULL_REQUEST_TEMPLATE.md` completely.
   - Reference related issues when applicable (e.g., `Closes #12`).

## License & Data Compliance

All code and documentation contributed to CabinRIR are licensed under the **MIT License**.

- Do **not** submit code copied from AGPL/GPL-only projects or datasets/3D models restricted to non-commercial (`CC-BY-NC`) or `No AI` / `Editorial Only` terms.
- When citing published material parameters or acoustic benchmarks, always include the exact paper title, authors, year, and DOI/URL.
