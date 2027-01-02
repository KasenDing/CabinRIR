# Scripts

Run commands from the repository root. Each guide lists the required Python extras and explains the results.

| Task | Command |
| --- | --- |
| [Compare vehicle dimensions](../docs/context/VEHICLE_CHECKS.md) | `python scripts/check_vehicle_evidence.py` |
| [Check floor and roof measurements or choose another topic](../docs/context/MATERIAL_CHECKS.md) | `python scripts/check_material_evidence.py --topic installed` |
| [Export carpet profiles](../docs/specs/material_impedance_spec.md#save-a-draw-for-an-array) | `python scripts/check_material_evidence.py --export-carpets DIR` |
| [Check wave-grid dispersion](../docs/specs/wave_grid.md#run-the-analytical-check) | `python scripts/check_wave_grid.py` |
| [Compare two microphones with and without a driver](../docs/specs/cpu_ray_tracing.md#compare-two-hatchback-configurations) | `python scripts/simulate_hatchback.py --output vacant.h5` |
| [Inspect the measurement download offline](../docs/context/IN_CAR_MCVAMPIRE.md#download-and-inspect) | `python scripts/download_mcvampire.py --dry-run` |
| [Compare measured early energy](../docs/context/EARLY_WINDOWS.md#reproduce-the-comparison) with the local ZIP | `python scripts/compare_measured_early.py` |

Omit `--topic` for the full [material report](_material_checks/). The [arrival checks](_arrivals/) share the [minivan setup and energy windows](_arrivals/early.py). The [steering checks](_steering/) share [frequency bins and beam weights](_steering/weights.py). Files and directories starting with `_` support the commands above and other scripts. Keep reusable library code in [`src/cabinrir/`](../src/cabinrir/).

## Reproduce a published experiment

For older commands below, replace `scripts/` with `scripts/archive/`. Arguments are unchanged. The four dataset replays verify local files against a pinned version. Keep external data outside Git. Of the two synthetic hatchback replays, only the crossover uses the separate PFFDTD environment. Both accept `--help` before installing dependencies.

| Experiment and setup | Script |
| --- | --- |
| [Porous layer order and backing](../docs/context/TUBE_IMPEDANCE.md#reproduce-locally) | [`check_tube_impedance.py`](archive/check_tube_impedance.py) |
| [Repeated tube measurements](../docs/context/TUBE_IMPEDANCE.md#reproduce-the-repeat-check) | [`check_tube_repeats.py`](archive/check_tube_repeats.py) |
| [Screens over measured backings](../docs/context/TUBE_IMPEDANCE.md#reproduce-the-screen-comparison) | [`check_screen_backings.py`](archive/check_screen_backings.py) |
| [Held-out KEMAR bearings](../docs/specs/rendering.md#hold-out-measured-receiver-bearings) | [`check_receiver_bearings.py`](archive/check_receiver_bearings.py) |
| [Occupied hatchback crossover](../docs/specs/crossover.md#resolve-the-s4m1-dip-by-reflection-order) | [`check_crossover_dip.py`](archive/check_crossover_dip.py) |
| [Six carpet mountings](../docs/specs/material_impedance_spec.md#separate-the-backing-from-the-carpet) | [`compare_carpet_mountings.py`](archive/compare_carpet_mountings.py) |
