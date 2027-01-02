# Direct sound and early cabin reflections

Use [`early_response`](../../src/cabinrir/rendering/early.py) to inspect the paths between two point devices before summing them. It predicts complex pressure transfer at specified frequencies in Hz on a verified cabin. Each visible path has a distance, travel time, two local directions and a complex transfer. Each reflection has a position, surface tag and incidence cosine. Choose `max_order=0` for direct sound only, `1` (default) for up to one reflection, `2` for up to two or `3` for up to three. The calculation is deterministic and draws no random rays.

## Compare an empty seat with a seated driver

From the repository root, install `python -m pip install -e ".[geometry,rendering]"`. This example uses the cross-cabin pair from the [CPU example](cpu_ray_tracing.md#compare-two-hatchback-configurations) and the [illustrative profile](material_impedance_spec.md#what-the-example-establishes). The microphone faces toward vehicle left. Set `receiver_gain=None` for an omnidirectional microphone.

```python
from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import load_material_profile
from cabinrir.rendering import early_response

spec = load_cabin_spec("configs/vehicles/hatchback.json")
profile = load_material_profile("configs/materials/illustrative_cabin.json")
speaker = DeviceSpec(position_m=(0.785, -0.55, 0.90), orientation_deg=(0, 0, 90))
mic = DeviceSpec(position_m=(0.785, 0, 0.90), orientation_deg=(0, 0, -90))


def cardioid(bearing, frequencies_hz):
    return (1 + bearing[0]) / 2


for driver in (False, True):
    cabin = build_cabin(spec, seats=True, occupants=driver)
    result = early_response(
        cabin,
        spec=spec,
        profile=profile,
        source=speaker,
        receiver=mic,
        frequencies_hz=[1000, 2000, 4000],
        receiver_gain=cardioid,
    )
    print(driver, len(result.paths), result.total)
    for path in sorted(result.paths, key=lambda p: p.delay_s):
        tag = path.reflection.tag if path.reflection else "direct"
        print(tag, round(path.distance_m, 5), path.arrival_xyz)
```

The empty seat leaves a 0.55 m direct path and six first-order reflections. With the driver present only three reflections remain.

| Reflecting surface | Path length (m) |
| --- | ---: |
| Windshield | 0.76683 |
| Headliner | 0.77909 |
| Seat fabric | 2.16515 |

These are geometric lengths on a synthetic hatchback. The driver changes line of sight. A blocked direct sound can still reach a receiver through diffraction or higher-order paths outside this reference.

## Check the far-side microphone

Keep the occupied cabin from the previous loop. Move the microphone across the driver to (0.785, 0.55, 0.90) m. This uses the far-side pair from the [wave comparison](https://github.com/KasenDing/CabinRIR/issues/12#issuecomment-8226983580). Both devices are omnidirectional here.

```python
from dataclasses import replace

far = replace(mic, position_m=(0.785, 0.55, 0.90))
for order in (1, 2, 3):
    response = early_response(
        cabin,
        spec=spec,
        profile=profile,
        source=speaker,
        receiver=far,
        frequencies_hz=[1200, 1500, 1800],
        max_order=order,
    )
    print(order, len(response.paths))
    for path in response.paths:
        print([hit.tag for hit in path.reflections], round(path.distance_m, 6))
```

The driver blocks every direct and single-reflection path to this pair. Two paths remain at second order, one via side glass and windshield (1.408683 m), the other via side glass and headliner (1.411994 m). They have different surface gains and travel times. Keep both when summing complex pressure. Different reflection points can even share a length and material sequence.

### Include third-order reflections

At order three the same pair has **13 paths**. The additional 11 include a 1.571771 m route via the driver, side glass and windshield. The [directional test](../../tests/test_early_response.py) checks the three angles, the two endpoint bearings and the resulting complex pressure. The incident and reflected unit vectors at each bounce differ by twice the normal component.

For the [configured hatchback array](../../README.md#simulate-the-configured-array), add `--max-order 3` and use a new output path. At both 16 and 48 kHz the four door speakers and two microphones give 4 direct paths, 29 single, 69 double and 126 triple reflections with the driver present and seed 19. The [saved counts](rir_tensor.md#filtered-early-responses) include each order separately. The [hybrid command](crossover.md#choose-the-early-reflection-order) accepts the same option and defaults to order two.

### Which paths use a material?

Run the [array example](../../README.md#simulate-the-configured-array) with `--show-surfaces` to count source–microphone pairs with at least one visible path via each material. For example, keep the driver and increase just the reflection order.

```bash
out=$(mktemp -d)
for order in 1 2; do
    python -m cabinrir simulate-early configs/vehicles/hatchback.json \
        --materials configs/materials/illustrative_cabin.json --occupants --seed 19 \
        --show-surfaces --max-order "$order" --output "$out/order-$order.h5"
done
```

| Maximum order | Pairs with any path | Via carpet | Via headliner |
| --- | ---: | ---: | ---: |
| 1 | 8/8 | 0/8 | 2/8 |
| 2 | 8/8 | 5/8 | 8/8 |

In the first run, changing carpet properties cannot affect any sample. In the second, five pairs could respond to a change. Visibility alone guarantees no minimum signal. A material can absorb the incident sound, a microphone can have a null or paths can interfere. A zero count also occurs when the material is absent from the mesh.

Use `surface_path_counts` on the returned `EarlyBandResponse` or in the [saved metadata](rir_tensor.md#filtered-early-responses). To list the relevant pairs with one-based numbering, run in the same shell.

```sh
python - "$out/order-2.h5" <<'PY'
import sys
import numpy as np
from cabinrir.solvers.rir_tensor import load_hdf5

counts = load_hdf5(sys.argv[1]).metadata["surface_path_counts"]["carpet"]
print(np.argwhere(np.any(counts, axis=-1)) + 1)
# S1 M2, S2 M1, S2 M2, S3 M2, S4 M1
PY
```

With `--extended-reaction TAG`, the CLI reports the selected surfaces even without `--show-surfaces`. A zero count is a valid result.

For signed pressure, pass `surface_pressure_tags=("headliner",)` to `early_impulses` or `directional_impulses`. Subtract `result.surface_by_order["headliner"]` from `result.by_order` to [omit those paths](../context/EARLY_WINDOWS.md#which-reflections-change-the-loss) while keeping direct sound. Each requested tag costs one extra array of that shape in memory only. HDF5 retains the counts. A path contributes once per distinct material after any patch, with all reflection gains included. Groups overlap, so subtract only one at a time.

### Treat part of a surface

[Kaplanis et al. (2017), Fig. 1 and Table I](https://users.aalto.fi/~ktlokki/Publs/JASMAN_vol_141_iss_3_1459_1.pdf#page=3) added a 1.0 × 0.6 × 0.05 m glass tile above the front seats of an Audi A8. Which paths would a treatment of that footprint reach in our [synthetic sedan](../../configs/vehicles/sedan.json)?

Assume 1.0 m across Y and 0.6 m along X, centered on the first row at (0.84, 0) m. Use the illustrative side glass entry where this projection intersects the headliner. Compare with covering the whole lining.

```bash
out=$(mktemp -d)
for area in front whole; do
    box=(0.54 -0.50 1.0 1.14 0.50 1.4)
    if [ "$area" = whole ]; then box=(0 -1 0.9 3 1 1.4); fi
    python -m cabinrir simulate-early configs/vehicles/sedan.json \
        --materials configs/materials/illustrative_cabin.json --occupants --seed 19 \
        --max-order 2 --show-surfaces --output "$out/$area.h5" \
        --material-patch headliner glass_side_rear "${box[@]}"
done
```

| Coverage | Headliner in patch (m²) | First-order paths in patch | Second-order paths in patch | Pairs reached |
| --- | ---: | ---: | ---: | ---: |
| Above front row | 0.409510 | 12 | 29 | 14/24 |
| Whole lining | 1.086976 | 16 | 50 | 20/24 |

Three pairs have paths both inside and outside the front patch. Use [`patch_path_counts`](rir_tensor.md#filtered-early-responses) to count the affected paths by pair and order. Counts for `glass_side_rear` also include the original windows.

Give the surface tag, the material tag and two XYZ corners in meters, lower before upper on every axis. To keep the same tag, supply `--patch-materials` or [set the patch reaction](#change-reaction-only-on-the-lining).

`--materials` requires a full base profile. For `--patch-materials`, use a second profile or just the [complete zone](material_impedance_spec.md#replace-selected-zones) of the **applied material**. A zone file replaces that zone in a copy of the base for [replay](rir_tensor.md#filtered-early-responses). Only hits in the box use the replacement. Each hit checks the frequency limits of the material it uses.

To try the [four-layer lining](../context/MATERIAL_CHECKS.md#can-a-different-backing-recover-the-headliner-peak), change `glass_side_rear` to `headliner` above and add `--patch-materials configs/examples/layered_headliner.json --design-band 500 2000`. Compared with omitting the patch at the same design band, 14 channels change for the front box and 20 for the whole lining. The two treatments differ on nine channels. This is a sensitivity check on the synthetic sedan.

The front box extends past the headliner toward the windshield. `patch.area_m2(shell, spec=spec, c0=343.0)` clips the exposed triangles of the original surface to the closed [box](../adr/0033-early-material-patch.md) and measures them in 3D. Use the shell's sound speed. A face lying on a boundary counts, while an edge or point alone adds no area. Only reflection hits use the 10⁻⁹ m tolerance.

This early reflection comparison keeps the original planes and travel times. It omits panel thickness and edge diffraction. The array, placement and glass impedance are assumptions for this example. The results do not predict the measured A8 response.

### Change the carpet in one footwell

Use a [second profile](../adr/0037-local-material-profile.md) for a different construction on the same surface. In this synthetic hatchback, apply [C4 carpet](../context/MATERIAL_CHECKS.md#compressed-carpets-with-and-without-a-rear-cavity) where the front right floor meets a box with a 0.50 × 0.52 m footprint. Only the second profile's `carpet` entry and its sources apply there. Keep the design band within C4's declared range.

```bash
out=$(mktemp -d)
python -m cabinrir simulate-early configs/vehicles/hatchback.json \
    --materials configs/materials/illustrative_cabin.json \
    --material-patch carpet carpet 0.25 0.10 -0.01 0.75 0.62 0.01 \
    --patch-materials configs/materials/trim_comparison.json \
    --occupants --seed 19 --max-order 2 --design-band 1500 4000 --show-surfaces \
    --output "$out/mat.h5"
```

The dashboard ends at X = 0.51 m. Subtract the seat mount to get (0.75 − 0.51) × 0.52 − 0.05 × 0.20 = **0.1148 m²**, or 4.39% of the 2.61702 m² of exposed carpet. At 2 kHz the [diffuse equivalent absorption area](material_impedance_spec.md#does-mean-thickness-preserve-absorption) of the carpet is 1.8581 m² untreated, 1.8276 m² with this patch and 1.1627 m² with C4 throughout.

Two second-order paths reach the patch, one from the front right speaker to each microphone. The other six pairs match the run without either patch option sample for sample. Expand the box to `-1 -2 -1 5 2 2` and five pairs use C4. The [installed floor study](../context/MATERIAL_CHECKS.md#check-the-mounting-before-transferring-impedance) motivates separating the two areas. The placement and materials here are illustrative.

In Python, pass `material_patch=MaterialPatch(surface_tag, material_tag, lower_m, upper_m, profile=second)` from `cabinrir.rendering` at orders 1–3. Omit `profile` for a single profile. Each hit retains its geometric tag in `path.reflections`. Read the applied tags from `path.material_tags` and the zero-based indices of treated hits from `path.patch_hits`. Each selected entry supplies its own frequency limits, reflection and scattering.

### Change reaction only on the lining

Use `--patch-reaction extended` or `--patch-reaction local` (`reaction=` on [`MaterialPatch`](../adr/0041-patch-reaction.md)) to override the applied tag's setting inside the box. Omit it to inherit that setting across profiles. Every explicit `--extended-reaction TAG` must still be valid in the base profile.

In this synthetic hatchback, keep local reaction on the hard trim and compare two assumptions for a [lined patch](../context/MATERIAL_CHECKS.md#dashboard-transmission-and-reflection). Run with `geometry` and `rendering` installed.

```bash
out=$(mktemp -d)
for mode in local extended; do
    python -m cabinrir simulate-early configs/vehicles/hatchback.json \
        --materials configs/materials/illustrative_cabin.json --occupants --seed 19 \
        --max-order 2 --design-band 500 6000 --show-surfaces \
        --material-patch dashboard_trim dashboard_trim 0.50 0.20 0.40 0.52 0.65 0.65 \
        --patch-materials configs/examples/dash_insulator.json --patch-reaction "$mode" \
        --output "$out/$mode.h5"
    python -m cabinrir verify-early "$out/$mode.h5"
done
```

The box selects 0.45 × 0.25 = **0.1125 m²** on the dashboard face at X = 0.51 m. The 2.26233 m² tagged `dashboard_trim` includes the [center console](parametric_cabin_spec.md#dashboard-and-center-console). Only S2/M1 and S2/M2 reach the patch through order two. The other six channels match sample for sample. The [chamber comparison](../context/MATERIAL_CHECKS.md#how-much-lining-can-the-chamber-readings-allow) gives no patch location or coverage for this car.

### Compare local and extended reaction

By default each surface uses its normal-incidence impedance at every angle. A continuous porous layer or air cavity can also support propagation parallel to the panel. Use [extended reaction](material_impedance_spec.md#plane-waves-in-continuous-porous-layers) on selected surfaces to test this assumption. The path geometry, direct sound, spreading, endpoint gains and scattering fractions stay fixed.

Pass `extended_reaction_tags=("carpet", "headliner")` to `early_response`, `early_impulses`, `directional_impulses` or `early_rir_tensor`. Use unique tags and a nonzero reflection order. A [mass-law panel](material_impedance_spec.md#mass-law-panel), [double panel](material_impedance_spec.md#double-panel) and [thin plate](material_impedance_spec.md#thin-plate) radiate into exterior air at the incident angle. Plate bending can produce a [sharp transmission peak](../context/MATERIAL_CHECKS.md#where-does-a-single-pane-lose-insulation). A Miki, JCA, JCAL or porous stack body can include one thin facing, as in the [seat comparison](../context/MATERIAL_CHECKS.md#does-propagation-inside-the-seat-change-the-array). Fitted terminal loads are unsupported. The selection applies only where a hit uses that material. Each hit uses its own incidence cosine. Other tags keep local reaction. The [decision](../adr/0011-extended-reaction.md) leaves wave and hybrid calculations unchanged.

Use the [C4 profile](material_impedance_spec.md#save-a-draw-for-an-array) with a 30 mm rear gap. The CLI accepts one `--extended-reaction TAG` per surface.

```bash
d=$(mktemp -d)
python scripts/check_material_evidence.py --export-carpets "$d/carpets"
for mode in local extended; do
    flags=()
    if [ "$mode" = extended ]; then flags=(--extended-reaction carpet); fi
    python -m cabinrir simulate-early configs/vehicles/hatchback.json \
        --materials "$d/carpets/gap-30mm/C4.json" --seed 19 --occupants --max-order 3 \
        --design-band 1500 4000 --output "$d/$mode.h5" "${flags[@]}"
done
python - "$d" <<'PY'
import sys
from pathlib import Path
import numpy as np
from cabinrir.solvers.rir_tensor import load_hdf5

def spectrum(name):
    rir = load_hdf5(Path(sys.argv[1]) / name)
    f = np.fft.rfftfreq(rir.rirs.shape[-1], 1 / rir.sample_rate_hz)
    return np.fft.rfft(rir.rirs.astype(float))[..., (1700 <= f) & (f <= 3800)]

x, y = spectrum("local.h5"), spectrum("extended.h5")
print(np.linalg.norm(y - x) / np.linalg.norm(x))
PY
```

Over the full 80 ms records the relative difference is **2.327%** across the eight channels. The largest channel difference is 5.670% at S1→M2. Repeat in a new directory with `"$d/carpets/flush/C4.json"` and the differences drop to 0.749% and 1.537%. Both rates give these values to the precision shown. Path counts remain 4 direct, 29 first, 69 second and 126 third order. The 30 mm gap is behind the fixed face. The comparison does not establish whether an installed cavity is continuous or partitioned.

## Render finite early impulses

For omnidirectional point batches use [`early_impulses`](../../src/cabinrir/rendering/early_band.py). This example uses the occupied hatchback, speaker, microphone and far-side point above. The calculation goes forward from each source to all receivers. It takes positions in meters and ignores device orientations.

```python
from cabinrir.rendering import early_impulses

early = early_impulses(
    cabin,
    spec=spec,
    profile=profile,
    source_positions=[speaker.position_m],
    receiver_positions=[mic.position_m, far.position_m],
    sample_rate_hz=16000,
    max_order=2,
)
assert early.samples.shape == (1, 2, 1280)
assert early.path_counts.tolist() == [[[0, 3, 5], [0, 0, 2]]]
assert not early.by_order[0, 1, :2].any()
```

`by_order[source, receiver, order, sample]` separates direct sound (0) and each reflection order. `samples` sums those digital impulse weights over order, in 1/m. Use ordinary discrete convolution without a time-step factor. `path_counts` counts visible paths, including any with zero gain. A missing path contributes zeros. Choose the same `max_order` values as for `early_response`.

By default both 16 and 48 kHz outputs last 80 ms, including a shared **15 ms** emission latency. Keep `latency_s` when comparing arrival times. The default 400–6000 Hz `passband_hz` covers the [wave overlap](pffdtd_scene.md#run-a-band-limited-impulse). Match the build sound speed and air between runs. For this example each reflecting material must cover **200–7000 Hz** including both transitions.

The [synthesis](../../src/cabinrir/rendering/_early_signal.py) uses a 30 ms Kaiser-windowed bandpass (β = 8.6, cutoffs 300 and 6500 Hz). Multiply the filter spectrum by each complex path transfer on a 2 Hz grid. Advance by the first integer sample on or after flight time before the inverse transform, then place the result starting at that sample. This keeps the fractional delay and material phase and gives no signal before geometric arrival.

Reject paths that cannot accommodate the full filter or fail the spectral check. For length *r*, require absolute complex error below 10⁻⁴ / (4π*r*) in the passband relative to the delayed analytical transfer, and magnitude below that same bound from DC through the lower design edge and from the upper design edge to Nyquist. The 1 Hz check grid includes bins withheld from synthesis. This is a sampled check. Narrow resonances between bins can escape detection. The result omits the reverberant tail and low modes. Use it for early-path comparisons only.

### Extend a filtered path

If a filter extends past the end of the record, try `--path-duration-s 0.2` in `simulate-early` or pass `path_duration_s=0.2` to `early_impulses`, `directional_impulses` or `early_rir_tensor`. Use one duration for the whole array, measured from drive start. It must be at least 0.08 s and stay below 0.5 s after rounding to samples. The 2 Hz synthesis grid repeats every 0.5 s. The 15 ms latency, reflection orders and error limits stay fixed. See [ADR-0035](../adr/0035-path-duration.md) and the [separate ray capture](cpu_ray_tracing.md#trace-a-sofa-source).

For the [BRAS 8020c](rendering.md#front-pole-loudspeaker-measurements), preserve all 4096 samples in release order, append zeros to 44100 samples and divide each spectrum by the front spectrum. At 1 m, 0 of 648 withheld bearings passed at 80 ms, 245 at 120 ms and all 648 at 200 ms at both rates. These checks use the released direction itself, without angular interpolation. [#504](https://github.com/KasenDing/CabinRIR/issues/504) includes the native DFT comparison and conversion assumptions. Check other distances and files separately.

### Locate a failed finite path

A valid material interval can still give a response too long for the selected record. The first failure identifies the one-based physical source and microphone, surface tags in travel order (or `direct`) and total path length. Repeated tags indicate separate hits. The spectral check reports **both** peaks after multiplying by 4π*r*. Each must be below 0.0001. A small passband error can accompany a large stopband leak.

For example, substitute the [woven screen over glass wool](pffdtd_boundary.md#when-the-search-misses-a-resonance) for the fabric seats in the occupied hatchback. This is a laboratory control with illustrative scattering. Use the linked tube example with the geometry and rendering extras. After `tube, r = read_sweep(...)` add the following lines outside the `with` block, using a fresh directory for each run.

```python
out = Path("outputs/woven")
out.mkdir(parents=True)
np.savetxt(out / "woven.csv", np.column_stack((F, r.real, r.imag)), delimiter=",")
(out / "air.txt").write_text(f"{tube.rho0} {tube.c0}\n")
```

Fit once and run the [hybrid command](crossover.md#run-from-the-command-line) with the trusted CPU trial. The first command after fitting should fail before starting the wave engine or writing an HDF5 file.

```bash
out=outputs/woven
read -r rho c < "$out/air.txt"
python -m cabinrir fit-impedance configs/materials/illustrative_cabin.json seat_fabric \
    "$out/woven.csv" --reflection --source-id woven12 --kind measurement \
    --reference "Gaborit et al. 2019, doi:10.5281/zenodo.3967083 (CC BY 4.0), woven_on_glasswool/12" \
    --conditions "Woven screen on glass wool in a tube. Assume face reference and dry air, 200–4000 Hz. Synthetic fabric seat substitution with illustrative scattering." \
    --air "$rho" "$c" --max-reflection-error 0.15 --all-angles --output "$out/profile.json"
python -m cabinrir simulate-hybrid configs/vehicles/hatchback.json \
    --materials "$out/profile.json" --occupants --seed 19 --trial "$trial" \
    --design-band 200 4000 --output "$out/wide.h5"
```

```text
S1/M1 | seat_fabric | 2.22701 m | finite path response failed | passband error 0.00681208 at 580 Hz | stopband magnitude 0.00011903 at 200 Hz | both must be < 0.0001 relative to free-space gain
```

At 16 kHz both drive directions identified this path. A fitted branch has a resonance near 580 Hz. Inspect the [individual complex transfer](#compare-an-empty-seat-with-a-seated-driver) and the measurement support around the peak before interpreting a failure. A surface tag alone cannot identify the cause.

Here the wave branch already covers 580 Hz. Repeating the last command with `--design-band 1000 4000` leaves the full crossover overlap and all 102 paths pass. The early passband now starts at 1200 Hz. The wave design remains 200–2000 Hz. Apply the same choice to the comparison runs. If the omitted early frequencies matter, the shorter band cannot answer that question.

### Choose a smaller design interval

Use `--design-band 500 4000` with [`simulate-early`](rendering.md#render-a-configured-array) or pass `design_band_hz=(500, 4000)` to `early_impulses`, `directional_impulses` or `early_rir_tensor`. This gives a **700–3800 Hz** passband and filter cutoffs of 600 and 3900 Hz. The [seat cutouts](../context/MATERIAL_CHECKS.md#how-seat-cutouts-change-the-early-response) use this interval. Changing the band preserves the chosen duration and 15 ms latency.

Choose one pair of increasing integer limits (*L*, *H*) within 200–7000 Hz for the entire batch. The passband runs from *L* + 200 to min(*H* − 200, 6000) Hz and must have positive width. Each cutoff lies halfway through its transition. The synthesis uses even frequencies in Hz even when an endpoint is odd. The complex and stopband checks above still apply.

Each reflecting material and each directional gain used on a path must support **every integer Hz** from *L* through *H*. The renderer never fills missing data or selects different intervals per path. Keep the [same interval](../adr/0007-early-response-interval.md) across comparisons. A narrower passband can broaden arrivals and may exclude the wave overlap.

## Compare early energy with measured paths

The [MPV experiment](../context/EARLY_WINDOWS.md) uses the same filter latency and passband for the model and the eight forward-facing McVAMPIRE mouth recordings. It compares the energy in two early windows for a fixed subset of 90 pairs, including sensitivity to the assumed installation height and the split time. The comparison cannot identify individual reflection orders in the measurements.

For a timing check, run `python scripts/archive/compare_measured_early.py --yaw-occlusion` with the [external archive](../context/EARLY_WINDOWS.md#reproduce-the-comparison). The [paired onset comparison](../context/EARLY_WINDOWS.md#does-turning-the-source-delay-a-blocked-arrival) uses all 88 native-rate mouth sweeps and compares adjacent angles on the same microphone. [Stable visibility](#can-placement-uncertainty-change-a-direct-path) constrains only the direct segment. It gives no bound on the reflected travel time or the measured onset.

Before tuning a scattering fraction to the ratio, [bound the change from scattering alone](../context/EARLY_WINDOWS.md#can-changing-scattering-close-the-energy-gap). This check keeps the direct pressure fixed and lets each reflected path attenuate independently. A ratio outside this wider range cannot be matched by the allowed scalar fractions on these paths.

## Rotate ideal early patterns

Give each speaker a cardioid and each microphone a dipole, using the orientations in the preset. The microphone option also applies to any [added device microphones](rendering.md#add-device-microphones-to-the-installed-array).

```bash
python -m cabinrir simulate-early configs/vehicles/hatchback.json \
    --materials configs/materials/illustrative_cabin.json --occupants --seed 19 \
    --max-order 2 --source-alpha 0.5 --receiver-alpha 0 --output directed.h5
```

Repeat with a fresh output path and omit both weights for the omnidirectional baseline. At both 16 kHz and 48 kHz (`--sample-rate 48000`), summing `metadata["path_counts"]` over both device axes gives 4 direct, 29 first-order and 69 second-order paths in either case. A directional null silences a path without changing its visibility.

The signed pressure gain is `alpha + (1 - alpha) * cos(theta)`. The angle runs from local +X toward the first reflection point at the source and toward the last reflection point at the microphone. On a direct path each device looks toward the other. Multiply the two gains before summing paths. A dipole (0) reverses polarity behind it, a cardioid (0.5) has a rear null and an omnidirectional point (1) has unit gain. This frequency-independent plane-wave approximation omits the [near-field terms of the wave model](rendering.md#rotate-a-first-order-wave-pattern). [CPU rays](cpu_ray_tracing.md#rotate-a-ray-source) use the same source gain for direct pressure and its square for launch energy.

For individual channels, import `FirstOrderDirectivity` from `cabinrir.rendering`. Pass `source_gain=FirstOrderDirectivity(0.5).gain` to `early_response`, or mix ideal patterns, role-matched SOFA patterns and `None` in the `directional_impulses` lists below. For example, `receiver_patterns=[FirstOrderDirectivity(0), None]` gives a dipole followed by an omnidirectional microphone.

For [HDF5 output](rir_tensor.md), supply one weight or `None` per channel to `early_rir_tensor`. For two sources, `source_alpha=[0.5, None]` and `source_sofa=[None, "source.sofa"]` apply a cardioid to the first and file data to the second. Use `receiver_alpha` and `receiver_sofa` for microphones. Each channel accepts one pattern. By default, missing SOFA bearings or bins fail the run. To allow [bounded interpolation on elevation rings](rendering.md#interpolate-between-measured-bearings), set `sofa_max_angle_deg`. The frequency grid must still cover every bin.

## Apply SOFA patterns to an early batch

Use `directional_impulses` with ordered [device poses](rendering.md) and [SOFA patterns](rendering.md#use-sofa-directivity-on-a-visible-path). Each list matches the corresponding channel order. Omit a pattern list for an omnidirectional group or use `None` for an individual channel.

This example uses the occupied hatchback and illustrative profile above. Both devices need local +X as the reference. A source rotated −90° sees the rearward ray along local +Y. The second microphone rotated +90° also sees the source along local +Y. Use files with those bearings and every integer frequency from 200 through 7000 Hz, including the transition bands.

```python
from cabinrir.rendering import directional_impulses, load_sofa_directivity

batch = directional_impulses(
    cabin,
    spec=spec,
    profile=profile,
    sources=[DeviceSpec(position_m=(0.785, -0.55, 0.9), orientation_deg=(0, 0, -90))],
    receivers=[
        DeviceSpec(position_m=(1.16, -0.55, 0.9), orientation_deg=(0, 0, 0)),
        DeviceSpec(position_m=(1.28, -0.55, 0.9), orientation_deg=(0, 0, 90)),
    ],
    source_patterns=[load_sofa_directivity("source.sofa", role="source")],
    receiver_patterns=[None, load_sofa_directivity("mic.sofa", role="receiver")],
    sample_rate_hz=16000,
    max_order=0,
)
assert batch.samples.shape == (1, 2, 1280)
assert batch.path_counts.tolist() == [[[1], [1]]]
```

The calculation always runs forward. Each path uses its own local departure and arrival directions before synthesis and summation. Any nonzero `max_order` requires coverage of **every visible reflection**. Missing bearings or frequencies stop the batch. A directional null leaves a visible path in the count with zero pressure. The [synthetic tests](../../tests/test_sofa.py) check a two-source, three-microphone array at both sample rates and separate two second-order paths around the driver by arrival direction. No measured pattern interpolation is assumed.

## Compare three monitors with both wave grids

Run the [comparison](../../scripts/archive/compare_early_paths.py) from the repository root with `geometry` and `rendering` installed. The first command runs locally using only the geometric paths. The second also runs four CPU excitations. First follow the [isolated PFFDTD setup](pffdtd_scene.md#run-omnidirectional-point-batches) and set `CABINRIR_PFFDTD_TRIAL` to that trusted directory. The script only launches the external checkout with `--wave`. Use `--rate 48000` to repeat at 48 kHz.

```bash
python scripts/archive/compare_early_paths.py
python scripts/archive/compare_early_paths.py --wave
```

Keep the seats, then add the driver. Use the illustrative profile and *c*₀ = 343.2 m/s throughout. One forward point at (0.785, −0.55, 0.90) m drives three omnidirectional monitors in the same order in both solvers.

| Monitor | Position in m |
| --- | --- |
| center | (0.785, 0, 0.90) |
| rear | (1.32, −0.55, 0.90) |
| far | (0.785, 0.55, 0.90) |

Sum complex pressure over all included paths before comparing spectra. Use the full 80 ms record including the same 15 ms latency, without window tapering, time shifts or channel normalization. Take the 49 DFT bins from 1200 through 1800 Hz inclusive, spaced 12.5 Hz apart. For spectrum *H*, the driver-induced change is 20 log₁₀(‖*H*driver‖₂ / ‖*H*empty‖₂) in dB. Report a silent channel explicitly when the ratio is undefined.

These 16 kHz results also matched the 48 kHz run to the displayed precision. Counts give direct / single / double reflections. “Up to 1” includes direct and single reflections. “Up to 2” adds the double reflections. The [wave grids](pffdtd_scene.md#run-a-band-limited-impulse) use 8 points per wavelength.

| Monitor | Empty | Driver | up to 1 | up to 2 | Cartesian | FCC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| center | 1/6/13 | 0/3/5 | -8.46 | -9.63 | -7.34 | -10.31 |
| rear | 1/5/7 | 1/4/6 | -0.11 | -0.39 | -1.98 | -2.43 |
| far | 1/5/7 | 0/0/2 | silent | -8.54 | -7.41 | -6.36 |

A similar change in level can hide a large error in phase or absolute level. For each seat state, compare each early spectrum *E* with the corresponding wave spectrum *W* using ‖*E* − *W*‖₂ / ‖*W*‖₂. Zero means agreement. A silent early response gives 1 against a nonzero wave response.

| Grid | Seat | Monitor | up to 1 | up to 2 |
| --- | --- | --- | ---: | ---: |
| Cartesian | empty | center | 0.5481 | 0.5270 |
| Cartesian | empty | rear | 0.5281 | 0.5752 |
| Cartesian | empty | far | 0.6918 | 0.7685 |
| Cartesian | driver | center | 1.7753 | 1.7277 |
| Cartesian | driver | rear | 0.6031 | 0.6226 |
| Cartesian | driver | far | 1.0000 | 0.9461 |
| FCC | empty | center | 0.3951 | 0.2997 |
| FCC | empty | rear | 1.0524 | 1.1929 |
| FCC | empty | far | 0.7418 | 0.8399 |
| FCC | driver | center | 2.0443 | 1.9288 |
| FCC | driver | rear | 1.1884 | 1.2442 |
| FCC | driver | far | 1.0000 | 1.0031 |

Adding the second reflection order lowers this residual in **5 of 12** comparisons. The far-side driver pair recovers two paths, but the residual there remains near 1 on both grids. The rear monitor retains its direct path and worsens on both grids. No channel-specific alignment was fitted.

Both wave grids are numerical references. Grid dispersion, interpolation and boundary fitting affect their phase and level. This comparison removes scattered energy from each specular hit and stops at two reflections. The wave fits use impedance alone. Waves can reach a shadow through diffraction and include later returns within the window. These comparisons cannot identify the contribution of each mechanism or validate a [hybrid crossover](crossover.md). They describe one synthetic cabin, with no measured vehicle reference.

## Visibility and channel order

The [point checks](../../src/cabinrir/solvers/_cavity.py) shared with the [wave scene exporter](pffdtd_scene.md) recheck the mesh report and exclude devices on a surface or inside a solid. Pass the original `spec` and `air=Air(c0=...)` with the build sound speed in m/s. Both endpoints use the [cabin frame](../adr/0002-cabin-coordinate-frame.md).

For each inward triangle, the [image calculation](../../src/cabinrir/solvers/_specular.py) mirrors the source across its plane. Both endpoints must be in the front half-space. The line from the image to the receiver must intersect the triangle, and both real legs must be clear. Segment tests include tangencies. The plane and edge tolerance is 10⁻⁹ m. Omit reflections with incidence cosine ≤ 10⁻⁸. Count a shared triangulation seam once when the touching faces have the same material and their unit normals agree within 10⁻⁹. Omit ambiguous creases and material transitions.

For a pair of faces, mirror the source in the first plane and the receiver in the second. The segment between these images must cross the two triangles in that order with distinct intersections. Check the real source leg, the middle segment and the real receiver leg for obstruction. Apply the same grazing, seam and edge rules at both hits. The search considers ordered face pairs one first face at a time, keeping temporary arrays linear in face count.

For three hits, mirror the source in the first plane and the receiver in the last plane. Each image must lie in front of the middle plane. For an image at distance *h* behind an outer plane and middle point *q* at depth *d* in front, the outer hit is (*h q* + *d* image) / (*h* + *d*). Each edge test has an affine numerator. If every vertex of the middle triangle fails the same test, skip that face combination. Solve one reflection between the images, check all three hits against the actual triangles and test all four physical legs for obstruction. The first and last faces may coincide.

Third order is opt-in. The search keeps face-pair masks and processes one middle triangle at a time. Working storage grows quadratically with face count and the worst-case candidate count grows cubically. The [geometry tests](../../tests/test_specular.py) independently unfold 38 third-order images in a rectangular box and check sloping walls, shared seams, tangencies and blocked legs.

The direct path comes first when visible, followed by single reflections and then pairs in mesh face order. Triples follow in middle, first and last face index order. Use `path.reflections` for the tuple in source-to-receiver order. The original `path.reflection` gives the first hit or `None` for direct sound. Paths remain inspectable even if their gain is zero. No visible paths gives an empty tuple and zero total. Reversing a geometric path exchanges its endpoints and reverses its reflection tuple. Match the points in reverse order when comparing paths across runs. To reproduce a directional transfer, swap the gain functions along with the device poses.

### Can placement uncertainty change a direct path?

Use [`direct_visibility`](../../src/cabinrir/solvers/visibility.py) with the original `shell`, `spec` and build sound speed `c0`. Give one displacement radius in meters per source and per receiver. Both read-only Boolean arrays follow `[source, receiver]` order. Swapping the two sets of points and radii transposes both arrays.

- `visible` uses the direct ray test at the supplied coordinates.
- `stable` means that the pair stays distinct, both endpoints stay in air and visibility stays the same throughout both closed displacement balls. Zero radii fix the pair. Possible contact between the balls or with the mesh leaves a moving pair unresolved.

For a **clear** path, add each endpoint radius to its signed margins against the five unit half-space normals of every triangle. Add a further 10⁻⁹ m to guard against rounding near the nominal contact threshold. These upper bounds interpolate linearly along the segment. If clipping with the enlarged margins still misses every triangle, so does every allowed segment.

For a **blocked** path, first rule out contact between either endpoint ball and any triangle by the same margin check. Then look for one triangle whose plane strictly separates the balls. Let the nominal distances to its plane be $u,v$ and the radii $a,b$ in source and receiver order. The crossing fraction from the source lies in

$$
\left[\frac{u-a}{u-a+v+b},\ \frac{u+a}{u+a+v-b}\right].
$$

Subtract each radius from the corresponding endpoint's three inward edge margins. At **both** ends of the fraction interval, all three interpolated lower bounds must exceed the plane and edge tolerance. Since each is affine in the fraction, all allowed segments then cross this triangle.

The test can leave a path unresolved even if it never changes. A crossing can move between adjacent faces, and a rigid array couples motions that the balls allow independently. The [survey example](../context/VEHICLE_CHECKS.md#which-direct-paths-need-another-position-check) holds the cabin fixed. The masks say nothing about diffraction, reflected paths, path length or received level.

## Pressure and limitations

Each gain function receives the local unit vector toward the other endpoint or the reflection point and the requested frequency vector. Return one complex pressure ratio or a vector in that order. Both ends default to unity. For [SOFA patterns](rendering.md#use-sofa-directivity-on-a-visible-path), pass `source_gain=mouth.gain` and `receiver_gain=capsule.gain` only when the files cover every required bearing and bin. The function fails on missing entries.

Use the [point transfer](rendering.md#check-a-direct-path) over the **total** broken-ray length, with the two directional pressure gains. Multiply once per hit by its [specular coefficient](material_impedance_spec.md#specular-pressure-gain-at-oblique-incidence), using the local incidence cosine at that hit. Apply spreading once over the whole path. Each encountered model must cover the requested frequencies. `result.total` sums the complex values in 1/m, preserving interference.

The plane-wave coefficient approximates a finite panel and can be inaccurate near a surface or edge. There is no diffuse tail, diffraction, reflection above third order, low-frequency mode model or absolute transducer calibration. Adding an early response to a stored RIR that already includes early arrivals could count the same paths twice.

Run `python -m pytest tests/test_specular.py tests/test_specular_gain.py tests/test_early_response.py tests/test_early_signal.py tests/test_early_band.py` with the `dev` extra. The tests check [box images and nonconvex obstruction](../../tests/test_specular.py), [reflection energy](../../tests/test_specular_gain.py) and [a directional floor reflection and driver occlusion](../../tests/test_early_response.py), [fractional arrivals and alias rejection](../../tests/test_early_signal.py) and [per-order spectra and reciprocity](../../tests/test_early_band.py).
