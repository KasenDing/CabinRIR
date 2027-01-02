# Scripts

Run from the repository root. Start with a [local check](#local-checks), [find another active command](#more-active-commands-by-topic), or [replay a completed historical experiment](#reproduce-a-published-experiment). See the [CPU quickstart](../README.md#quickstart) for `python -m cabinrir`.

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

Omit `--topic` for the full [material report](_material_checks/). The [arrival checks](_arrivals/) share the [minivan setup and energy windows](_arrivals/early.py). The [steering checks](_steering/) share [frequency bins and beam weights](_steering/weights.py). Files and directories starting with `_` support the commands above and archived replays. Keep reusable library code in [`src/cabinrir/`](../src/cabinrir/).

<a name="more-commands-by-topic"></a>

## More active commands by topic

Each script name links to its reproduction instructions. Check the guide before running a script with external data, SOFA support, or a separate PFFDTD environment.

| Task | Scripts |
| --- | --- |
| Patterns | [`make_example_patterns.py`](../docs/specs/rendering.md#render-an-array-through-directional-hdf5) |
| Wave engine, GPU factory, and hybrid crossover | [`check_pffdtd.py`](../docs/specs/pffdtd_scene.md#run-the-cpu-reference) · [`check_pffdtd_gpu.py`](../docs/specs/pffdtd_scene.md#run-on-cuda-gpu-solvers-gpu) · [`check_hybrid_crossover.py`](../docs/specs/crossover.md#full-band-gpu-crossover-1540-khz-and-diffuse-tail) · [`build_multivehicle_bench.py`](../docs/specs/pffdtd_scene.md#multi-gpu-parallel-rir-factory) |
| Recorded vehicle measurements | [`measure_mcvampire.py`](../docs/context/IN_CAR_MCVAMPIRE.md#evaluate-the-measurements) |
| Speech, ICC, and KWS benchmarks | [`benchmark_speech_ml.py`](../docs/context/SPEECH_BENCHMARK.md#run-from-a-checkout) · [`generate_sim2real_corpus.py`](../docs/context/SPEECH_BENCHMARK.md#multi-vehicle-sim-to-real-harness) · [`run_sim2real_benchmark.py`](../docs/context/SPEECH_BENCHMARK.md#multi-vehicle-sim-to-real-harness) · [`train_eval_sim2real_gpu.py`](../docs/context/SPEECH_BENCHMARK.md#multi-vehicle-sim-to-real-harness) · [`benchmark_icc_kws.py`](../docs/specs/dynamic_rir.md#3-in-car-communication-icc-benchmark-mpv_3row--sedan) |

## Reproduce a published experiment

Completed single-experiment replays live under `scripts/archive/` (invoke as `python scripts/archive/<script>.py`; arguments are unchanged). Dataset replays verify local files against pinned checksums; keep external data outside Git.

| Experiment and setup | Script |
| --- | --- |
| [Porous layer order and backing](../docs/context/TUBE_IMPEDANCE.md#reproduce-locally) | [`check_tube_impedance.py`](archive/check_tube_impedance.py) |
| [Repeated tube measurements](../docs/context/TUBE_IMPEDANCE.md#reproduce-the-repeat-check) | [`check_tube_repeats.py`](archive/check_tube_repeats.py) |
| [Screens over measured backings](../docs/context/TUBE_IMPEDANCE.md#reproduce-the-screen-comparison) | [`check_screen_backings.py`](archive/check_screen_backings.py) |
| [Held-out KEMAR bearings](../docs/specs/rendering.md#hold-out-measured-receiver-bearings) | [`check_receiver_bearings.py`](archive/check_receiver_bearings.py) |
| [Occupied hatchback crossover](../docs/specs/crossover.md#resolve-the-s4m1-dip-by-reflection-order) | [`check_crossover_dip.py`](archive/check_crossover_dip.py) |
| [Six carpet mountings](../docs/specs/material_impedance_spec.md#separate-the-backing-from-the-carpet) | [`compare_carpet_mountings.py`](archive/compare_carpet_mountings.py) |
| [Surface probe height and reflection](../docs/context/MATERIAL_CHECKS.md#how-do-source-and-probe-heights-affect-reflection) | [`check_surface_probe.py`](archive/check_surface_probe.py) |
| [Passenger seating occupancy comparison](../docs/context/MATERIAL_CHECKS.md#repeat-the-seating-comparison) | [`compare_occupancy.py`](archive/compare_occupancy.py) |
| [Three-monitor early-path comparison](../docs/specs/early_reflections.md#compare-three-monitors-with-both-wave-grids) | [`compare_early_paths.py`](archive/compare_early_paths.py) |
| [Measured early energy windows](../docs/context/EARLY_WINDOWS.md#reproduce-the-comparison) | [`compare_measured_early.py`](archive/compare_measured_early.py) |
| [Wave vs. geometric arrivals on a shared band](../docs/context/EARLY_WINDOWS.md#compare-the-wave-and-geometric-predictions-on-a-shared-band) | [`compare_wave_arrivals.py`](archive/compare_wave_arrivals.py) |
| [Headliner inverse thickness fit](../docs/context/HEADLINER_FIT.md#reproduce-the-fit) | [`fit_headliner.py`](archive/fit_headliner.py) |
| [CPU grid update probe](../docs/specs/wave_grid.md#verify-the-cpu-updates) | [`check_grid_updates.py`](archive/check_grid_updates.py) |
| [Rigid cavity modes](../docs/specs/wave_grid.md#check-rigid-cavity-modes) | [`check_room_modes.py`](archive/check_room_modes.py) |
| [Rigid MPV spectrum and modal shapes](../docs/specs/wave_grid.md#check-the-rigid-mpv-spectrum) | [`check_cabin_modes.py`](archive/check_cabin_modes.py) |
| [Grid links at two cabin reflections](../docs/specs/wave_grid.md#locate-grid-links-at-two-cabin-reflections) | [`check_reflection_links.py`](archive/check_reflection_links.py) |
| [Isolated inclined rigid plane returns](../docs/specs/wave_grid.md#isolate-the-two-inclined-rigid-returns) | [`check_plane_returns.py`](archive/check_plane_returns.py) |
| [Digital transfer gain of measured taps](../docs/context/ECHO_REPLAY.md#verify-digital-transfer-gain) | [`check_measured_taps.py`](archive/check_measured_taps.py) |
| [Adaptive single-talk echo replay](../docs/context/ECHO_REPLAY.md#run-the-comparison) | [`compare_echo.py`](archive/compare_echo.py) |
| [Post-steering echo cancellation](../docs/context/ECHO_REPLAY.md#does-cancellation-improve-after-steering) | [`compare_beam_echo.py`](archive/compare_beam_echo.py) |
| [Early beamforming across seat pairs](../docs/context/BEAMFORMING.md#reproduce-the-comparison) | [`compare_beamforming.py`](archive/compare_beamforming.py) |
| [Beamforming under measured driving noise](../docs/context/BEAMFORMING.md#driving-noise) | [`compare_driving_noise.py`](archive/compare_driving_noise.py) |
| [Band-limited and hybrid wave steering](../docs/context/BEAMFORMING.md#band-limited-wave-steering) | [`compare_wave_steering.py`](archive/compare_wave_steering.py) |
| [First-reflection surface ablation for steering](../docs/context/BEAMFORMING.md#which-first-reflections-affect-steering) | [`check_steering_surfaces.py`](archive/check_steering_surfaces.py) |
| [Spoken-digit transfer benchmark](../docs/context/SPOKEN_DIGITS.md#run-from-a-checkout) | [`benchmark_digits.py`](archive/benchmark_digits.py) |
| [Free-field spherical spreading and crossover check](../docs/specs/wave_grid.md#check-spherical-spreading) | [`check_free_field.py`](archive/check_free_field.py) |
| [Isolated rigid and resistive floor reflection check](../docs/specs/wave_grid.md#isolate-one-rigid-reflection) | [`check_rigid_floor.py`](archive/check_rigid_floor.py) |
| [Cartesian pressure-gradient near-field check](../docs/specs/pffdtd_scene.md#record-a-pressure-gradient) | [`check_wave_gradients.py`](archive/check_wave_gradients.py) |
| [Measured McVAMPIRE recurrent spectral peaks](../docs/context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) | [`check_measured_peaks.py`](archive/check_measured_peaks.py) |
| [Measured microphone relative polarity check](../docs/context/IN_CAR_MCVAMPIRE.md#check-the-recordings-without-a-solver) | [`check_microphone_polarity.py`](archive/check_microphone_polarity.py) |
| [Low-frequency wave vs. omitted measured site prediction](../docs/context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site) | [`compare_low_frequency.py`](archive/compare_low_frequency.py) |
