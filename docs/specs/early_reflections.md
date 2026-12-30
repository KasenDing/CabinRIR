# Direct sound and first-order cabin reflections

Use [`early_response`](../../src/cabinrir/rendering/early.py) to inspect the paths between two point devices before summing them. It predicts complex pressure transfer at specified frequencies in Hz on a verified cabin. Each visible path has a distance, travel time, two local directions and a complex transfer. A reflected path also has a reflection point, material tag and incidence cosine. The calculation is deterministic and draws no random rays.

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

## Visibility and channel order

The [point checks](../../src/cabinrir/solvers/_cavity.py) shared with the [wave scene exporter](pffdtd_scene.md) recheck the mesh report and exclude devices on a surface or inside a solid. Pass the original `spec` and `air=Air(c0=...)` with the build sound speed in m/s. Both endpoints use the [cabin frame](../adr/0002-cabin-coordinate-frame.md).

For each inward triangle, the [image calculation](../../src/cabinrir/solvers/_specular.py) mirrors the source across its plane. Both endpoints must be in the front half-space. The line from the image to the receiver must intersect the triangle, and both real legs must be clear. Segment tests include tangencies. The plane and edge tolerance is 10⁻⁹ m. Omit reflections with incidence cosine ≤ 10⁻⁸. Count a shared triangulation seam once when the touching faces have the same material and their unit normals agree within 10⁻⁹. Omit ambiguous creases and material transitions.

The direct path comes first when visible. Reflections follow mesh face order. Paths remain inspectable even if their gain is zero. No visible paths gives an empty tuple and zero total. Reversing a geometric path exchanges its endpoints. To reproduce a directional transfer, swap the gain functions along with the device poses.

## Pressure and limitations

Each gain function receives the local unit vector toward the other endpoint or the reflection point and the requested frequency vector. Return one complex pressure ratio or a vector in that order. Both ends default to unity. For [SOFA patterns](rendering.md#use-sofa-directivity-on-a-visible-path), pass `source_gain=mouth.gain` and `receiver_gain=capsule.gain` only when the files cover every required bearing and bin. The function fails on missing entries.

Use the [point transfer](rendering.md#check-a-direct-path) over the **total** broken-ray length, with the two directional pressure gains. Multiply each reflected path once by the [locally reacting specular coefficient](material_impedance_spec.md#specular-pressure-gain-at-oblique-incidence). Each encountered model must cover the requested frequencies. `result.total` sums the complex values in 1/m, preserving interference.

The plane-wave coefficient approximates a finite panel and can be inaccurate near a surface or edge. There is no diffuse tail, diffraction, multiple reflection, low-frequency mode model or absolute transducer calibration. The result is a frequency-domain reference. Adding it to a stored RIR that already includes early arrivals could count the same paths twice.

Run `python -m pytest tests/test_specular.py tests/test_specular_gain.py tests/test_early_response.py` with the `dev` extra. The tests check [box images and nonconvex obstruction](../../tests/test_specular.py), [reflection energy](../../tests/test_specular_gain.py) and [a directional floor reflection, reciprocity and driver occlusion](../../tests/test_early_response.py).
