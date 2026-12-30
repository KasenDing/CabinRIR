# Direct sound and early cabin reflections

Use [`early_response`](../../src/cabinrir/rendering/early.py) to inspect the paths between two point devices before summing them. It predicts complex pressure transfer at specified frequencies in Hz on a verified cabin. Each visible path has a distance, travel time, two local directions and a complex transfer. Each reflection has a position, material tag and incidence cosine. Choose `max_order=0` for direct sound only, `1` (default) for up to one reflection or `2` for up to two. The calculation is deterministic and draws no random rays.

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
for order in (1, 2):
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

Both 16 and 48 kHz outputs last 80 ms, including a shared **15 ms** emission latency. Keep `latency_s` when comparing arrival times. The 400–6000 Hz `passband_hz` covers the [wave overlap](pffdtd_scene.md#run-a-band-limited-impulse). Match the build sound speed and air between runs. Each encountered material must cover **200–7000 Hz** including both transitions.

The [synthesis](../../src/cabinrir/rendering/_early_signal.py) uses a 30 ms Kaiser-windowed bandpass (β = 8.6, cutoffs 300 and 6500 Hz). Multiply the filter spectrum by each complex path transfer on a 2 Hz grid. Advance by the first integer sample on or after flight time before the inverse transform, then place the result starting at that sample. This keeps the fractional delay and material phase and gives no signal before geometric arrival.

Reject paths that cannot accommodate the full filter or fail the spectral check. For length *r*, require absolute complex error below 10⁻⁴ / (4π*r*) in the passband relative to the delayed analytical transfer, and magnitude below that same bound through 200 Hz and from 7000 Hz to Nyquist. The 1 Hz check grid includes bins withheld from synthesis. This is a sampled check. Narrow resonances between bins can escape detection. The result omits the reverberant tail and low modes. Use it for early-path comparisons only.

## Visibility and channel order

The [point checks](../../src/cabinrir/solvers/_cavity.py) shared with the [wave scene exporter](pffdtd_scene.md) recheck the mesh report and exclude devices on a surface or inside a solid. Pass the original `spec` and `air=Air(c0=...)` with the build sound speed in m/s. Both endpoints use the [cabin frame](../adr/0002-cabin-coordinate-frame.md).

For each inward triangle, the [image calculation](../../src/cabinrir/solvers/_specular.py) mirrors the source across its plane. Both endpoints must be in the front half-space. The line from the image to the receiver must intersect the triangle, and both real legs must be clear. Segment tests include tangencies. The plane and edge tolerance is 10⁻⁹ m. Omit reflections with incidence cosine ≤ 10⁻⁸. Count a shared triangulation seam once when the touching faces have the same material and their unit normals agree within 10⁻⁹. Omit ambiguous creases and material transitions.

For a pair of faces, mirror the source in the first plane and the receiver in the second. The segment between these images must cross the two triangles in that order with distinct intersections. Check the real source leg, the middle segment and the real receiver leg for obstruction. Apply the same grazing, seam and edge rules at both hits. The search considers ordered face pairs one first face at a time, keeping temporary arrays linear in face count.

The direct path comes first when visible, followed by single reflections and then pairs in mesh face order. Use `path.reflections` for the tuple in source-to-receiver order. The original `path.reflection` gives the first hit or `None` for direct sound. Paths remain inspectable even if their gain is zero. No visible paths gives an empty tuple and zero total. Reversing a geometric path exchanges its endpoints and reverses its reflection tuple. Match the points in reverse order when comparing paths across runs. To reproduce a directional transfer, swap the gain functions along with the device poses.

## Pressure and limitations

Each gain function receives the local unit vector toward the other endpoint or the reflection point and the requested frequency vector. Return one complex pressure ratio or a vector in that order. Both ends default to unity. For [SOFA patterns](rendering.md#use-sofa-directivity-on-a-visible-path), pass `source_gain=mouth.gain` and `receiver_gain=capsule.gain` only when the files cover every required bearing and bin. The function fails on missing entries.

Use the [point transfer](rendering.md#check-a-direct-path) over the **total** broken-ray length, with the two directional pressure gains. Multiply once per hit by its [locally reacting specular coefficient](material_impedance_spec.md#specular-pressure-gain-at-oblique-incidence), using the local incidence cosine at that hit. Apply spreading once over the whole path. Each encountered model must cover the requested frequencies. `result.total` sums the complex values in 1/m, preserving interference.

The plane-wave coefficient approximates a finite panel and can be inaccurate near a surface or edge. There is no diffuse tail, diffraction, reflection above second order, low-frequency mode model or absolute transducer calibration. Adding an early response to a stored RIR that already includes early arrivals could count the same paths twice.

Run `python -m pytest tests/test_specular.py tests/test_specular_gain.py tests/test_early_response.py tests/test_early_signal.py tests/test_early_band.py` with the `dev` extra. The tests check [box images and nonconvex obstruction](../../tests/test_specular.py), [reflection energy](../../tests/test_specular_gain.py) and [a directional floor reflection and driver occlusion](../../tests/test_early_response.py), [fractional arrivals and alias rejection](../../tests/test_early_signal.py) and [per-order spectra and reciprocity](../../tests/test_early_band.py).
