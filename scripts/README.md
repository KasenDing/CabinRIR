# Scripts

Run from the repository root. Start with a [local check](#local-checks), [find another command](#more-commands-by-topic) or [replay a fixed experiment](#reproduce-a-published-experiment). See the [CPU quickstart](../README.md#quickstart) for `python -m cabinrir`.

## Local checks

Follow the task link for setup and expected results. The download preview stays offline. The measured comparison needs a verified local archive.

| Task | Command |
| --- | --- |
| [Compare vehicle dimensions](../docs/context/VEHICLE_CHECKS.md) | `python scripts/check_vehicle_evidence.py` |
| [Check projected glass spans](../docs/context/VEHICLE_CHECKS.md#gm-ux-van-glass-projections) with `geometry` | `python scripts/check_vehicle_evidence.py --glazing` |
| [Check floor and roof measurements or choose another topic](../docs/context/MATERIAL_CHECKS.md) | `python scripts/check_material_evidence.py --topic installed` |
| [Export carpet profiles](../docs/specs/material_impedance_spec.md#save-a-draw-for-an-array) | `python scripts/check_material_evidence.py --export-carpets DIR` |
| [Check wave-grid dispersion](../docs/specs/wave_grid.md#run-the-analytical-check) | `python scripts/check_wave_grid.py` |
| [Simulate two microphones before adding a driver](../docs/specs/cpu_ray_tracing.md#compare-two-hatchback-configurations) | `python scripts/simulate_hatchback.py --output vacant.h5` |
| [Inspect the measurement download offline](../docs/context/IN_CAR_MCVAMPIRE.md#download-and-inspect) | `python scripts/download_mcvampire.py --dry-run` |
| [Compare measured early energy](../docs/context/EARLY_WINDOWS.md#reproduce-the-comparison) or [omit reflected paths](../docs/context/EARLY_WINDOWS.md#which-reflections-change-the-loss) | `python scripts/compare_measured_early.py` |

Omit `--topic` for the full [material report](_material_checks/). The [arrival checks](_arrivals/) share the [minivan setup and energy windows](_arrivals/early.py). The [steering checks](_steering/) share [frequency bins and beam weights](_steering/weights.py). Files and directories starting with `_` support the commands above and other scripts. Keep reusable library code in [`src/cabinrir/`](../src/cabinrir/).

## More commands by topic

Each script name links to its reproduction instructions. Check the guide before running a script with external data, SOFA support or a separate PFFDTD environment.

| Task | Scripts |
| --- | --- |
| Boundary and seat comparisons | [`check_surface_probe.py`](../docs/context/MATERIAL_CHECKS.md#how-do-source-and-probe-heights-affect-reflection) · [`compare_occupancy.py`](../docs/context/MATERIAL_CHECKS.md#repeat-the-seating-comparison) |
| Patterns and early paths | [`make_example_patterns.py`](../docs/specs/rendering.md#render-an-array-through-directional-hdf5) · [`compare_early_paths.py`](../docs/specs/early_reflections.md#compare-three-monitors-with-both-wave-grids) |
| Wave engine and gradients | [`check_pffdtd.py`](../docs/specs/pffdtd_scene.md#run-the-cpu-reference) · [`check_pffdtd_gpu.py`](../docs/specs/pffdtd_scene.md#run-on-cuda-gpu-solvers-gpu) · [`check_hybrid_crossover.py`](../docs/specs/crossover.md#full-band-gpu-crossover-1540-khz-and-diffuse-tail) · [`check_grid_updates.py`](../docs/specs/wave_grid.md#verify-the-cpu-updates) · [`check_wave_gradients.py`](../docs/specs/pffdtd_scene.md#record-a-pressure-gradient) |
| Modes | [`check_room_modes.py`](../docs/specs/wave_grid.md#check-rigid-cavity-modes) · [`check_cabin_modes.py`](../docs/specs/wave_grid.md#check-the-rigid-mpv-spectrum) |
| Direct sound and reflections | [`check_free_field.py`](../docs/specs/wave_grid.md#check-spherical-spreading) · [`check_rigid_floor.py`](../docs/specs/wave_grid.md#isolate-one-rigid-reflection) · [`check_reflection_links.py`](../docs/specs/wave_grid.md#locate-grid-links-at-two-cabin-reflections) · [`check_plane_returns.py`](../docs/specs/wave_grid.md#isolate-the-two-inclined-rigid-returns) |
| Recorded channels | [`measure_mcvampire.py`](../docs/context/IN_CAR_MCVAMPIRE.md#evaluate-the-measurements) · [`check_microphone_polarity.py`](../docs/context/IN_CAR_MCVAMPIRE.md#check-the-recordings-without-a-solver) · [`check_measured_peaks.py`](../docs/context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) |
| Prediction against recordings | [`compare_low_frequency.py`](../docs/context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site) · [`compare_wave_arrivals.py`](../docs/context/EARLY_WINDOWS.md#compare-the-wave-and-geometric-predictions-on-a-shared-band) · [`fit_headliner.py`](../docs/context/HEADLINER_FIT.md#reproduce-the-fit) |
| Echo cancellation | [`check_measured_taps.py`](../docs/context/ECHO_REPLAY.md#verify-digital-transfer-gain) · [`compare_echo.py`](../docs/context/ECHO_REPLAY.md#run-the-comparison) · [`compare_beam_echo.py`](../docs/context/ECHO_REPLAY.md#does-cancellation-improve-after-steering) |
| Beamforming | [`compare_beamforming.py`](../docs/context/BEAMFORMING.md#reproduce-the-comparison) · [`compare_driving_noise.py`](../docs/context/BEAMFORMING.md#driving-noise) · [`compare_wave_steering.py`](../docs/context/BEAMFORMING.md#band-limited-wave-steering) · [`check_steering_surfaces.py`](../docs/context/BEAMFORMING.md#which-first-reflections-affect-steering) |
| Speech benchmarks | [`benchmark_speech_ml.py`](../docs/context/SPEECH_BENCHMARK.md#run-from-a-checkout) · [`benchmark_digits.py`](../docs/context/SPOKEN_DIGITS.md#run-from-a-checkout) · [`generate_sim2real_corpus.py`](../docs/context/SPEECH_BENCHMARK.md#multi-vehicle-sim-to-real-harness) · [`run_sim2real_benchmark.py`](../docs/context/SPEECH_BENCHMARK.md#multi-vehicle-sim-to-real-harness) · [`train_eval_sim2real_gpu.py`](../docs/context/SPEECH_BENCHMARK.md#multi-vehicle-sim-to-real-harness) |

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
