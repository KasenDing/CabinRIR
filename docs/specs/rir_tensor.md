# RIRTensor HDF5 v1

Install with `python -m pip install ".[rir]"`. The [reader and writer](../../src/cabinrir/solvers/rir_tensor.py)
use NumPy and h5py. Each file contains one set of linear impulse responses with
a common sample rate and length.

## File layout

| Location | Type | Meaning |
| --- | --- | --- |
| Root attribute `schema` | UTF-8 string | `cabinrir.rir.v1` |
| Root attribute `sample_rate_hz` | Integer | 16000 or 48000 |
| Dataset `/rirs` | Float32, shape `[S, R, T]` | Finite samples, with all three dimensions positive |
| Dataset `/metadata` | Scalar UTF-8 string | JSON object described below |

`rirs[s, r, t]` is the response from physical source `s` to physical receiver
`r` at sample `t`, starting at zero. The sample interval is `1 / sample_rate_hz`
seconds. A reciprocal solver excites receivers and records at sources. Its
adapter must restore the physical axis order and handle any directional
responses before saving. See [ADR-0003](../adr/0003-rir-tensor-hdf5.md).

## Metadata

Use a Python dictionary containing JSON values. All object keys must be unique
strings, arrays must be lists and numbers must be finite. The following fields
are required.

| Field | Contract |
| --- | --- |
| `cabin_spec` | Nonempty object with the complete geometry input, e.g. `CabinSpec.to_dict()` |
| `material_spec` | Nonempty object with the material inputs, e.g. `MaterialProfile.to_dict()` |
| `source_positions` | `S` ordered `[x, y, z]` positions in meters |
| `receiver_positions` | `R` ordered `[x, y, z]` positions in meters |
| `direction` | `"forward"` or `"reciprocal"` |
| `solver_version` | Nonempty string identifying the solver and version |
| `seed` | Integer used by the solver |
| `c0` | Positive speed of sound in m/s |
| `crossover_hz` | Frequency strictly between zero and half the sample rate, or `null` for a single-band solver |

Positions follow [ADR-0002](../adr/0002-cabin-coordinate-frame.md). The file
reader checks channel counts, coordinates and JSON structure. Input loaders
and solver adapters validate the contents of the two configuration snapshots
and check placement against the geometry.

An optional `descriptors` object can hold computed values such as T60 and EDT
in seconds or DRR and C50 in dB. Additional JSON fields are preserved. Include
the settings and conventions needed to reproduce the specific solver pass.

## Source normalization

New CPU ray, early and hybrid tensors store `source_normalization`. The value
`pra` denotes the native ray direct pressure reference 1/r and `green` denotes
1/(4πr) for distance r in meters. Early and hybrid use `green`. The ray
adapter [offers both conventions](cpu_ray_tracing.md#compare-direct-gains-across-solvers).
These are nominal free-space gains before directivity and filtering. Check
latency separately when comparing complex responses.

This field is optional in v1. Replay uses the stored samples as supplied.
For a missing or unfamiliar value, `render-mics` reports `unspecified`.
Check the original simulation settings before comparing levels.

## CPU ray scattering

The [configured ray array](cpu_ray_tracing.md#trace-the-configured-array) stores the vehicle under `cabin_spec.configuration` alongside mesh vertices, faces, tags and build flags. `material_spec` includes the profile, air, octave centers and evaluated energy coefficients. Poses remain in channel order for replay. The forward solve uses `source_normalization="green"` and omnidirectional receivers.

With [directional sources](cpu_ray_tracing.md#rotate-a-ray-source), `directivity="first_order_local_+X"` and `source_alpha` stores the applied weights in source order, including 1 for any omnidirectional source. Replay with both `source_orientations_deg` and `source_alpha`. The samples already include the pattern. An all-omnidirectional array omits the weights. The CLI labels it `directivity="omnidirectional"`. The Python adapter omits the label when no poses were supplied.

For a [SOFA source array](cpu_ray_tracing.md#trace-a-sofa-source), `directivity="sofa_local_+X"`. The default `ray_tracing.source_energy="squared_pressure_ratio_at_octave_centers"` uses `sofa_ray_interpolation="pressure"`. For `"squared_interpolated_magnitude_at_octave_centers"` replay with [`sofa_ray_interpolation="magnitude"`](cpu_ray_tracing.md#choose-how-to-interpolate-ray-energy). The complex bearing policy still applies to direct sound. Reuse the [early metadata](#filtered-early-responses) for `source_sofa_sha256`, optional `sofa_interpolation` and any `source_alpha` entries. Replay the direct record with `path_duration_s` (default 0.08) and the full capture with `duration_s=metadata["ray_tracing"]["time_thres"]`. The original files stay external. Every channel uses `time_origin="digital_drive_start"`, `design_band_hz=[200, 7000]`, `passband_hz=[400, 6000]` and 15 ms of retained `latency_samples`. The 40 backend samples in `removed_delay_samples` have already been removed.

For a [grouped octave simulation](cpu_ray_tracing.md#octave-dependent-scattering), `ray_tracing.scattering_groups_hz` lists the octave centers in each ray pass, in order of first occurrence. The original octave vectors stay in `material_spec.surfaces`. The stored `n_rays` is per source per pass. Single-pass files omit the grouping key. Older files with varying scattering and no groups used a shared direction for all octaves. Rerunning those tables can change the reflected field. Previously stored samples remain readable.

## Device microphone channels

When [adding microphones to an installed array](rendering.md#add-device-microphones-to-the-installed-array), the early, hybrid and ray commands include a `device_mics` list in argument order. Each entry maps a zero-based `receiver_index` on the physical receiver axis to a zero-based `device_index` in the vehicle's `transducers.arbitrary_devices` and a local XYZ `offset_m` in meters. The vehicle is in `cabin_spec` for early and hybrid files and `cabin_spec.configuration` for rays. The configured array occupies the preceding channels.

Use `receiver_positions` for the resolved cabin coordinates and `receiver_orientations_deg` for each pose. These arrays already include the appended channels in both solver directions. The CLI omits `device_mics` when no capsules were added.

## Filtered early responses

[Directional early rendering](rendering.md#render-an-array-through-directional-hdf5) uses the existing v1 layout. For `solver_version="cabinrir.early.v1"`, sample zero is `digital_drive_start`. The stored weights include the causal filter and a common `latency_samples` of 240 at 16 kHz or 720 at 48 kHz. Retain every sample during convolution. Account for this delay when comparing physical arrivals. A single-band early response lacks the low modes and late diffuse field needed for a calibrated hybrid response.

- Optional [`path_duration_s`](early_reflections.md#extend-a-filtered-path) gives the requested pressure record length in seconds from drive start, including latency. Absence means 0.08. The early sample count is `round(path_duration_s * sample_rate_hz)`.
- `build` records effective seat and occupant flags. The dashboard and console are present. `air` and `material_spec` hold the air parameters and complete material profile.
- New arrays record the runtime versions in `software_versions` under `python`, `numpy`, `scipy`, `cadquery`, `trimesh` and `h5py`. Older arrays can omit this object. Keep the CabinRIR commit and environment lock file separately.
- `source_orientations_deg` and `receiver_orientations_deg` follow the physical channel axes. The corresponding `source_sofa_sha256` and `receiver_sofa_sha256` lists contain file checksums or `null` when no file was used. Keep the original files externally to reproduce a run. A newly written file can have a different header and checksum for the same numerical pattern.
- Optional `sofa_interpolation` records the [bearing policy](rendering.md#interpolate-between-measured-bearings) shared by all SOFA channels. The method is `"complex_linear_azimuth_elevation"` and `max_angle_deg` is the allowed distance from a path bearing to each contributing sample. Absence means exact lookup. Frequency bins always match exactly.
  - For a role with any [front-pole rings](rendering.md#front-pole-loudspeaker-measurements), `source_ring_axes` or `receiver_ring_axes` lists the local pole per channel in physical order. Use `"x"` for front, `"z"` for up and `null` without a file. An absent list means all files use `"z"`.
  - With any [phase center](rendering.md#align-a-known-phase-center), the method becomes `"phase_aligned_complex_linear_azimuth_elevation"`. The same object stores `source_phase_centers` or `receiver_phase_centers` for each affected role. Each entry in physical order is `null` or an object with local XYZ `offset_m` and measurement `c0` in m/s. Missing lists and null entries apply no alignment. The top-level sound speed still governs cabin propagation.
- Check `source_alpha` and `receiver_alpha` as well. Each optional list records [ideal pressure weights](early_reflections.md#rotate-ideal-early-patterns) in physical order, with `null` for channels without an ideal pattern. A missing list means all entries are unset. A channel can have at most one of a file and a weight. With neither, the gain is omnidirectional. An explicit `1.0` gives the same signal and retains the choice in the file.
- Optional `extended_reaction_tags` lists the sorted material tags selected for [extended reaction](early_reflections.md#compare-local-and-extended-reaction). Unlisted tags default to local reaction.
- Optional [`surface_path_counts`](early_reflections.md#which-paths-use-a-material) maps each material tag in the profile to counts indexed by physical source, receiver and order, like `path_counts`. Count a visible path once for each distinct material applied, even at zero gain. Direct paths contribute zero. A path using `glass_side_rear` at both windows counts once under that tag. A path via glass and carpet contributes to both, so adding the counts across materials can overcount paths. Older files without this key have unknown coverage.
- With a [local treatment](early_reflections.md#treat-part-of-a-surface), `material_patch` stores `surface_tag`, `material_tag` and two XYZ triples in meters, `lower_m` and `upper_m`. If supplied, `material_patch.profile` stores a full second profile. A [zone file](material_impedance_spec.md#replace-selected-zones) expands to a profile with `p0.` base and `p1.` donor sources. A complete second profile keeps its own IDs. Replay with `MaterialProfile.from_dict(metadata["material_spec"])` and `MaterialPatch.from_dict(metadata["material_patch"])`. Untreated arrays omit all patch keys.
  - Optional [`material_patch.reaction`](../adr/0041-patch-reaction.md) sets `local` or `extended` only at covered hits. Omit it to inherit the applied tag's setting. A JSON null is invalid.
  - `patch_path_counts` has the shape of `path_counts` and counts each visible path through the patch once, even with matching tags, multiple treated hits or zero gain.
  - `patch_area_m2` measures the exposed part of `surface_tag` inside the box. `patch_surface_area_m2` gives the total exposed area of that tag, including the patch. Both are zero for an absent surface. Older files can omit both areas. Missing areas are unknown and do not affect replay.
- `directivity` records local +X normalization and application per path. Do not apply the patterns again. `path_counts` holds visible counts by source, receiver and order from zero through `max_order`, including directional nulls. An order-three file has four counts per pair. The samples store the coherent sum over orders.
- `passband_hz` and `design_band_hz` distinguish the usable band from the wider grid required to synthesize the transitions. Read both pairs from each file. For example, a [500–4000 Hz design](early_reflections.md#choose-a-smaller-design-interval) gives a 700–3800 Hz passband. The stored samples are digital pressure weights in 1/m.

### Verify a saved early array

With the `geometry` and `rendering` extras, check the [quickstart array](../../README.md#simulate-the-configured-array) from any directory. Supply the HDF5 path. The original JSON files are unnecessary.

```bash
python -m cabinrir verify-early array.h5
```

For [directional arrays](rendering.md#render-an-array-through-directional-hdf5), add `--sofa FILE` once per distinct SOFA file, in any order. The verifier matches checksums to channels, including shared patterns. It rejects missing or unused files. In Python call `verify_early_rir_tensor(tensor, sofa_files=paths)` from `cabinrir.rendering`. Omit `sofa_files` for arrays without measured patterns.

The [verifier](../../src/cabinrir/rendering/replay.py) rebuilds a forward `cabinrir.early.v1` response from the saved cabin, materials, air and resolved poses. It checks the renderer metadata, path counts and every float32 sample without writing files. Older arrays can omit the normalization, per-material counts or both patch areas. The resolved channels already include device microphones. Separate annotations such as `device_mics` and `descriptors` are outside the check.

A mismatch identifies the field or shape that changed. For sample differences, the verifier reports how many values differ, the peak absolute error and its zero-based source, receiver and sample indices.

On a failed comparison, check any version differences listed in saved-to-replay order. Try the original environment before investigating the acoustic settings. Version differences alone never fail verification or relax the exact sample check. A match establishes numerical reproducibility only.

## Experimental hybrid responses

The [CPU hybrid example](crossover.md#render-an-experimental-hybrid-array) writes `solver_version="cabinrir.hybrid.experimental.v1"` using the v1 layout. It stores 96 ms of digital pressure weights from `time_origin="digital_drive_start"`. The common `latency_samples` includes the shared 15 ms drive delay once and the 8 ms `crossover_latency_samples`. Preserve all samples on replay.

- `direction` describes the actual excitation order of both branches. Positions, orientations, `path_counts[source][receiver][order]` and `overlap[source][receiver]` always use physical order. For the default `directivity="omnidirectional"`, orientations are descriptive.
- [Directional hybrids](crossover.md#rotate-a-hybrid-source-or-microphone) store `directivity="first_order_local_+X"` and a list in physical order for each side with directivity. A missing list means the entire side is omnidirectional. Within a list an omnidirectional channel stores 1.0. Read `wave.gradient_endpoint` as `"source"` for `source_alpha`, `"receiver"` for `receiver_alpha` or [`"both"`](crossover.md#rotate-both-ends-of-a-hybrid-path) for both lists. The wave settings also include `gradient_step_m` and `integration="adams_moulton_6"`. The mixed term uses the same integration rule twice.
- `max_order` limits the [early reflections](crossover.md#choose-the-early-reflection-order) to 0–3 (default 2). Read `max_order + 1` counts per pair starting with the direct path. The wave solver has no reflection order limit.
- Optional [`surface_path_counts`](early_reflections.md#which-paths-use-a-material) maps each profile tag to visible **early** path counts in the same physical order as `path_counts` at either sample rate. Count a path once for each distinct tag, even at a directional null. Direct paths contribute zero. A missing field in older files means the counts are unknown. Use `wave.boundary_fits` to check which surfaces participate in the wave solve.
- `wave` and `early` each specify `design_band_hz`, `passband_hz` and `latency_samples` at the output rate. The wave settings include `engine` (`"PFFDTD CPU"` for Python CPU, or e.g. `"PFFDTD CUDA (double)"` / `"PFFDTD CUDA (single)"` for compiled binaries), grid type, points per wavelength at 2 kHz, and native time step in seconds. Python CPU runs record global grid `energy_fraction` **in excitation order** (sources for forward, receivers for reciprocal, seven probes per device on a differentiated side). Compiled CUDA/C runs omit global `energy_fraction` (not exported by the upstream binary) and instead record `compiled_executable_sha256`, `precision`, and per-excitation `monitor_energy_fraction` (tail-quarter to early-quarter post-drive monitor energy ratio).
- `wave.boundary_fits` maps each exposed tag to the [actual discrete boundary](pffdtd_boundary.md#recover-the-actual-fits-from-a-hybrid-response). Each entry records `coefficients` as normalized [D, E, F] rows, the maximum sampled absolute complex reflection error `max_error` and the acceptance budget `max_reflection_error`. With [`--all-angles`](crossover.md#check-wave-boundaries-at-oblique-incidence) each entry also stores `all_angles: true`. Its error covers all incidence angles under local reaction at the sampled frequencies. A missing flag means normal incidence. Use the stored `air`, `material_spec`, `wave.native_time_step_s` and `wave.design_band_hz`. Older v1 files may omit the entire fit map.
- `wave.python_source_sha256` identifies the external Python sources. Hash the concatenation of each relative UTF-8 path below the checkout's `python/` directory, a zero byte and its raw SHA-256 digest. Include all `.py` files sorted by path components using forward slashes. Keep the [environment versions](pffdtd_scene.md#run-the-cpu-reference) separately.
- `overlap_hz` bounds the [cancellation check](crossover.md#inspect-cancellation-before-replay) (`[round(0.8 * fc), round(1.2 * fc)]` for `crossover_hz` in 1500–4000 Hz). Each channel records `minimum_ratio` and `frequency_hz` or `null` if no frequency has contributions from both branches. All-zero counts mean no direct or specular high-frequency path through the selected order. The wave branch may still carry energy.
- Optional `duration_s` (present when `duration_s != 0.08`) records the requested pre-crossover pressure record duration in seconds (`0.08` to `< 0.5`, e.g., `0.25` s for full cabin decay); absence means `0.08`.
- Optional `diffuse_tail` (present when `diffuse_tail=True` / `--diffuse-tail`) records the deterministic octave-band Eyring diffuse-tail parameters (`center_frequencies_hz`, `volume_m3`, `total_area_m2`, `mean_free_path_m`, `mean_absorption`, `mean_scattering`, `decay_rate_s_inv`, `eyring_t60_s`, `diffuse_energy_m2`, `seed`, `mixing_time_s`, `specular_transition_s`, `normalization="green_eyring_octave"`, and `clamped_evaluations_hz` whenever a surface's declared evidence band is narrower than an octave center). Each channel's RNG seed is derived from `(seed, sorted_quantized_endpoints)` so forward and reciprocal runs remain bit-identical.
- Optional `crossover_continuity` (recorded when `crossover_hz != 1500`, `wave_delay_samples != 0`, or `diffuse_tail=True`) summarizes per-channel and array-level phase/energy continuity across `[0.8*fc, 1.2*fc]` (`worst_phase_ratio`, `worst_energy_continuity_db`, `max_abs_branch_level_diff_db`, and per-channel `adjacent_band_step_db`).

## Python example

This storage example runs from the project root and places synthetic impulses
in two channels. It makes no acoustic predictions.

```python
import numpy as np

from cabinrir.geometry import load_cabin_spec
from cabinrir.materials import load_material_profile
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5, save_hdf5

metadata = {
    "cabin_spec": load_cabin_spec("configs/examples/sedan_envelope.json").to_dict(),
    "material_spec": load_material_profile("configs/materials/illustrative_cabin.json").to_dict(),
    "source_positions": [[0.7, -0.4, 0.5]],
    "receiver_positions": [[1.2, -0.2, 1.0], [1.2, 0.2, 1.0]],
    "direction": "forward",
    "solver_version": "storage-example 1",
    "seed": 42,
    "c0": 343.0,
    "crossover_hz": None,
}
samples = np.zeros((1, 2, 128), dtype=np.float32)
samples[0, 0, 32] = 1.0
samples[0, 1, 40] = 0.5
save_hdf5("example.h5", RIRTensor(samples, 16000, metadata))
restored = load_hdf5("example.h5")
assert restored.rirs.tobytes() == samples.tobytes()
assert restored.metadata == metadata
```

`save_hdf5` checks the current arrays and metadata before creating a file.
It raises `FileExistsError` if the path already exists. `load_hdf5` reads
the full tensor into memory and rejects unknown schema versions.
