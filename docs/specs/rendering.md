# Linear microphone rendering

Use [`render_microphones`](../../src/cabinrir/rendering/linear.py) to generate one signal per receiver from synchronized source tracks and a [stored impulse response](rir_tensor.md). Install `python -m pip install -e ".[rendering]"` for NumPy, SciPy and h5py. The [Python quickstart](../../README.md#render-microphone-signals) uses the same four pulses as the WAV example below. Python arrays put channels first and WAV files put frames first.

## Render a microphone WAV

Start with [the 16 kHz hatchback array](../../README.md#simulate-the-configured-array). Put one pulse on each speaker a quarter second apart. Each pair of microphone responses should appear in the same order, including the leading filter delay. Use new filenames for the example.

```python
import numpy as np
from scipy.io import wavfile

rate = 16000
sources = np.zeros((rate, 4), dtype=np.float32)
for i in range(4):
    sources[i * rate // 4, i] = 0.5
wavfile.write("sources.wav", rate, sources)
```

```bash
python -m cabinrir render-mics array.h5 sources.wav --output mics.wav
```

The input WAV has one channel per physical source, in tensor order. Use mono for a single source. Supply synchronized tracks at the stored sample rate. The command rejects a mismatched rate or channel count. For integer PCM it centers unsigned 8-bit samples at 128 and divides centered or signed samples by $2^{b-1}$ for $b$ bits, including 24-bit PCM. Floating-point inputs keep their levels.

WAV arrays use `[frame, channel]` order. The output stores one float32 channel per physical microphone, even for a reciprocal solve. All $N + L - 1$ frames are retained for $N$ input frames and $L$ response taps. Here this gives 17,279 frames. For [the experimental 48 kHz hybrid array](crossover.md#render-an-experimental-hybrid-array), regenerate the pulses with `rate = 48000` and use the hybrid HDF5 and a new output path. The result has 52,607 frames.

The command refuses to overwrite files. It reports the stored [source normalization](rir_tensor.md#source-normalization) and applies no resampling, gain adjustment or clipping. Check the reported absolute peak before listening, especially if it exceeds 1.

## Place microphones on a device

[`device_positions`](../../src/cabinrir/rendering/devices.py) transforms one row per acoustic point from a device's local frame to the [cabin frame](../adr/0002-cabin-coordinate-frame.md). Both arrays have shape `[channels, 3]` in meters. Supply offsets in physical channel order. A row of zeros selects the device origin. The same transform works for loudspeaker locations.

```python
import numpy as np

from cabinrir.geometry import DeviceSpec
from cabinrir.rendering import device_positions

pose = DeviceSpec(position_m=(0.52, -0.22, 0.85), orientation_deg=(0, 0, 90))
offsets = [[-0.06, 0, 0], [0.06, 0, 0]]
points = device_positions(pose, offsets)
np.testing.assert_allclose(points, [[0.52, -0.28, 0.85], [0.52, -0.16, 0.85]])
```

The device axes coincide with the cabin axes at zero rotation. Apply [roll, pitch and yaw](parametric_cabin_spec.md#device-poses) in degrees about fixed X, Y and Z, then add the device position. Here a 90° yaw turns local +X toward vehicle right. The two microphones stay 0.12 m apart.

Pass these points as `receiver_positions` **before** running a [ray](cpu_ray_tracing.md) or [wave](pffdtd_scene.md#run-omnidirectional-point-batches) simulation. Concatenate rows from multiple devices in the desired channel order. The transform needs no mesh. The solver checks each point against cabin air and its own clearance requirements. A valid device origin can still place a microphone inside an occupant. Changing pose requires new paths. Rotating the array only moves the acoustic points and supplies no directional gain.

### Add device microphones to the installed array

To record the overhead pair and a phone at the same time, run this example from the repository root with `.[geometry,rendering]` installed. Each `--device-mic INDEX DX DY DZ` selects a zero-based entry from `transducers.arbitrary_devices` and offsets one microphone in the device's local frame in meters. Repeat the option in channel order. A device contributes no microphones until selected.

```sh
python -m cabinrir simulate-early configs/vehicles/hatchback.json \
    --materials configs/materials/illustrative_cabin.json --occupants --seed 19 \
    --device-mic 0 -0.06 0 0 --device-mic 0 0.06 0 0 --output combined.h5
```

The file now has four speaker channels and four receiver channels. M1 and M2 keep their overhead positions. M3 and M4 lie at (0.46, −0.22, 0.85) and (0.58, −0.22, 0.85) m. The [HDF5 mapping](rir_tensor.md#device-microphone-channels) uses receiver indices 2 and 3 for the two phone channels. Each inherits the device orientation and is omnidirectional by default. The solver checks the transformed points against the cabin and occupants.

At 16 kHz the file contains `(4, 4, 1280)` samples with a 240-sample filter delay. Eight of the 16 pairs have a direct path. S3 has no direct or first-order path to either phone microphone.

To include the wave branch, use the [isolated CPU trial](crossover.md#run-from-the-command-line) and keep the same offsets. The extra microphones change the default excitation order. With two receivers the solver excites the microphones. With four receivers it breaks the tie by exciting the four speakers.

```sh
python -m cabinrir simulate-hybrid configs/vehicles/hatchback.json \
    --materials configs/materials/illustrative_cabin.json --occupants --seed 19 \
    --device-mic 0 -0.06 0 0 --device-mic 0 0.06 0 0 \
    --trial "$trial" --output combined-hybrid.h5
```

Repeat with `--direction reciprocal` and a new filename to check the same 16 physical paths. Both hybrid files have shape `(4, 4, 1536)` with a 368-sample delay. [Replay the four speaker tracks](#render-a-microphone-wav) in the same order for either file. The last two WAV channels carry the phone signals.

### Compare three front-seat phone positions

Use the [front-seat poses](parametric_cabin_spec.md#front-seat-phone-poses) for separate simulations with the same installed speakers. This example places two omnidirectional microphones on one virtual phone in the [pickup](../../configs/vehicles/pickup.json). Install `.[geometry,rendering]` and run from the repository root.

```sh
d=$(mktemp -d)
python - "$d" <<'PY'
import json
import sys
from dataclasses import replace
from pathlib import Path

from cabinrir.geometry import front_phone_pose, load_cabin_spec
from cabinrir.rendering import device_positions

spec = load_cabin_spec("configs/vehicles/pickup.json")
for placement in ("dashboard", "handheld", "lap"):
    phone = front_phone_pose(spec, seat_index=0, placement=placement)
    points = device_positions(phone, [[-0.06, 0, 0], [0.06, 0, 0]])
    mics = tuple(replace(phone, position_m=tuple(row)) for row in points.tolist())
    devices = replace(spec.transducers, mic_array_layout=mics)
    case = replace(spec, transducers=devices)
    path = Path(sys.argv[1]) / f"{placement}.json"
    path.write_text(json.dumps(case.to_dict(), indent=2), encoding="utf-8")
PY
for pose in dashboard handheld lap; do
    python -m cabinrir simulate-early "$d/$pose.json" --seed 19 --occupants \
        --materials configs/materials/illustrative_cabin.json --output "$d/$pose.h5"
done
```

The explicit `mic_array_layout` replaces the built-in receivers. Any `arbitrary_devices` entries remain separate. Each response has shape `(6, 2, 1280)` at 16 kHz. Count the six speakers at each microphone, in local −X then +X order. [The regression test](../../tests/test_array_cli.py) checks the saved positions, orientations, path counts and zero channels.

| Pose | Speakers with a direct path | Speakers with no path through order one |
| --- | --- | --- |
| Dashboard | 3, 2 | 1, 1 |
| Handheld | 2, 2 | 1, 2 |
| Lap | 1, 0 | 4, 3 |

The second lap microphone has no line of sight to a speaker. Three speakers still reach it by a first reflection. Missing paths at this order do not establish silence in a real cabin.

## Check a direct path

Use [`DirectPath`](../../src/cabinrir/rendering/direct.py) for two point devices with a known clear line of sight. It uses the origins of their poses and a configurable sound speed `c0` in m/s. It does not test visibility or trace reflections. For a capsule offset, first resolve its position as above and make a pose at that point with the capsule’s orientation.

- `departure_xyz` points from the source **toward the receiver** in source-local axes.
- `arrival_xyz` points from the receiver **toward the source** in receiver-local axes. This bearing is opposite to the direction of wave propagation.
- `transfer(frequencies_hz)` evaluates the scalar free-field Green function in 1/m. For distance *r* in meters and frequency *f* in Hz, the transfer is *G*ₛ(*f*) *G*ᵣ(*f*) exp(−2πi*f r* / *c*₀) / (4π*r*). Both optional gains are dimensionless pressure ratios at the corresponding local bearings. Pass a scalar or a vector of complex gains in frequency order, with no free-field propagation included. Neither gain is conjugated.

In this synthetic example the devices are 0.686 m apart, giving 2 ms of propagation at 343 m/s. The receiver looks along its local +X axis. Turning the microphone around changes the pressure gain without changing the propagation delay.

```python
from dataclasses import replace

import numpy as np

from cabinrir.geometry import DeviceSpec
from cabinrir.rendering import DirectPath

speaker = DeviceSpec(position_m=(0.6, 0, 0.8), orientation_deg=(0, 0, 0))
mic = DeviceSpec(position_m=(1.286, 0, 0.8), orientation_deg=(0, 0, 180))
front = DirectPath(speaker, mic)
back = DirectPath(speaker, replace(mic, orientation_deg=(0, 0, 0)))


def cardioid(path):
    gain = (1 + path.arrival_xyz[0]) / 2
    return path.transfer([250, 500], receiver_gain=gain)


np.testing.assert_allclose(cardioid(front), np.array([-1, 1]) / (4 * np.pi * 0.686), atol=1e-14)
np.testing.assert_allclose(cardioid(back), 0, atol=1e-14)
```

This analytical reference contains one path. Applying a single bearing to an entire stored RIR would also weight reflections from other directions. Run `python -m pytest tests/test_direct_path.py` to check the [direct-path cases](../../tests/test_direct_path.py) offline.

## Rotate a first-order wave pattern

Use the three-source, one-microphone `field` from [Record a pressure gradient](pffdtd_scene.md#record-a-pressure-gradient). Keep the acoustic center fixed. Compare a cardioid pointing toward the front of the car (−X) with one pointing toward the rear (+X).

```python
import numpy as np

from cabinrir.geometry import DeviceSpec
from cabinrir.rendering import device_axis, first_order_wave

mic = DeviceSpec(position_m=(1.24, 0.045, 0.86), orientation_deg=(0, 0, 0))
axis = device_axis(mic)[None, :]  # local +X in the cabin frame, one row per microphone
front = first_order_wave(field, -axis)
rear = first_order_wave(field, axis)
omni = first_order_wave(field, axis, alpha=1.0)
np.testing.assert_allclose(front.transfer + rear.transfer, omni.transfer, atol=1e-14)
level = np.linalg.norm(front.transfer, axis=-1) / np.linalg.norm(rear.transfer, axis=-1)
print(20 * np.log10(level[:, 0]))
```

At 8 PPW the three differences were 11.19, 12.03 and 11.44 dB, to two decimals at both 16 and 48 kHz. The sources lie in front of the microphone. These are unweighted norms over frequency in one illustrative cabin. Opposite cardioids sum to the original pressure because their dipole terms cancel.

- [`first_order_wave`](../../src/cabinrir/rendering/wave_patterns.py) accepts one unit axis per differentiated microphone. With `endpoint="source"` in the wave experiment, supply one axis per **source** instead. A device's local +X is its forward axis. Rotation changes the pattern only. Moving a point, including an off-center microphone on a rotating device, requires a new field.
- Set `sample_rate_hz=16000` (default) or `48000`. The complex `transfer` has shape `[source, receiver, 113]`. It retains the 15 ms latency of the 80 ms record. `frequencies_hz` runs from 400 through 1800 Hz in 12.5 Hz steps. Treat these bins as a finite-record diagnostic. Tail truncation can bias phase and amplitude. There is no DC value or extrapolated full-band impulse.
- Set the pressure weight `alpha` between zero (dipole) and one (omnidirectional), with 0.5 for a cardioid. For [two directional endpoints](#rotate-the-source-and-microphone-together), capture mixed spatial derivatives as well. Both models use ideal patterns without measured device calibration.

### Check the near field and a rigid reflection

With harmonic convention exp(+iω*t*), *k* = 2π*f* / 343.2 and unit axis **q**, use `H = α P + (1 − α) (q · ∇P) / (i k)`. Differentiate at the physical endpoint. For an outgoing point wave *G* = exp(−i*k r*) / (4π*r*), the ratio *H* / *G* is

```text
α + (1 − α) (q · bearing) (1 + 1 / (i k r)).
```

The bearing points from that endpoint toward the other point or its image. The last term comes from differentiating inverse distance. At the back of a cardioid the plane-wave term cancels, leaving magnitude 1 / (2*k r*). At 400 Hz and 90 mm this is 0.759 times the omnidirectional magnitude.

Use the [isolated CPU trial](pffdtd_scene.md#run-the-cpu-reference) from the repository root.

```bash
PYTHONPATH="$PWD/src:$trial/pffdtd/python" "$trial/env/bin/python" -B scripts/archive/check_rigid_floor.py --patterns --ppw 8 10 12
```

Reuse the [rigid floor](wave_grid.md#isolate-one-rigid-reflection) with a source at (0, 0, 0.12) m and receivers at (0, 0, 0.21) and (0.16, 0, 0.13) m. Excite the source to differentiate at both receivers. Excite each receiver to differentiate at the source. Repeat each drive in air and in the box. Subtract the air records before analyzing the floor return. On the vertical path, +Z dipoles at opposite endpoints have opposite signs for direct sound. Both see the floor image below them, so the reflected signs agree.

For each isolated path, divide the complex error by the magnitude of the corresponding analytical omnidirectional response with the same drive. This keeps a directional null from dominating the statistic. The table gives separate maxima over both receivers, ±Z axes, both endpoint choices and all 113 frequencies on the native clock.

| PPW | Path | Dipole | Cardioid | Omni |
| ---: | --- | ---: | ---: | ---: |
| 8 | Direct | 0.1002 | 0.0775 | 0.0938 |
| 8 | Floor | 0.1802 | 0.1649 | 0.1583 |
| 10 | Direct | 0.0830 | 0.0683 | 0.0698 |
| 10 | Floor | 0.1369 | 0.1245 | 0.1166 |
| 12 | Direct | 0.0420 | 0.0312 | 0.0533 |
| 12 | Floor | 0.0819 | 0.0753 | 0.0727 |

Removing the last 0.35 ms of each 3.5 ms record changed the normalized components by less than 2.32 × 10⁻⁷. At 12 PPW the 400 Hz rear magnitudes on the vertical pair were 0.769 direct and 0.206 reflected, against 0.759 and 0.207 analytically. The check isolates a single rigid reflection. It does not establish the accuracy of a directional cabin tail.

## Rotate the source and microphone together

Use the three-source `pair` from [Record gradients at both endpoints](pffdtd_scene.md#record-gradients-at-both-endpoints). Point the sources rearward (+X) and the microphone toward the front (−X), then turn the microphone around without another solve.

```python
import numpy as np

from cabinrir.rendering import first_order_wave_pair

sources = np.tile([1, 0, 0], (3, 1))
mic = np.array([[-1, 0, 0]])
toward = first_order_wave_pair(pair, sources, mic)
away = first_order_wave_pair(pair, sources, -mic)
reference = first_order_wave_pair(pair, sources, mic, receiver_alpha=1.0)
np.testing.assert_allclose(toward.transfer + away.transfer, reference.transfer, atol=1e-14)
level = np.linalg.norm(toward.transfer, axis=-1) / np.linalg.norm(away.transfer, axis=-1)
print(20 * np.log10(level[:, 0]))
```

Each side takes one unit vector per device and a shared pressure weight (`source_alpha` or `receiver_alpha`, default 0.5). The [single-device clock and band](#rotate-a-first-order-wave-pattern) still apply. Setting the microphone weight to 1 keeps the source directional. For a new capture with one omnidirectional side use the less expensive single-endpoint solver. For time samples with individual device weights and early reflections, use the [hybrid renderer](crossover.md#rotate-both-ends-of-a-hybrid-path).

Turning the microphone changes the band norm by 12.46, 13.89 and 13.15 dB in source order, to two decimals at both 16 and 48 kHz. Compare the same three paths with the mixed term removed.

```python
dipoles = first_order_wave_pair(pair, sources, mic, source_alpha=0, receiver_alpha=0)
omitted = dipoles.transfer / 4  # Both cardioids give their dipole component weight 1/2.
print(np.linalg.norm(omitted, axis=-1) / np.linalg.norm(toward.transfer, axis=-1))
```

Omitting that term changes the complex response by 23.28%, 23.43% and 22.75% relative to the paired result. This tests the effect of an approximation in one simulated cabin. It gives no device calibration.

### Why two gradients are insufficient

Let **u** and **v** be the source and microphone axes. Apply the [first-order operator](#check-the-near-field-and-a-rigid-reflection) twice. With pressure weights *a*, *b*, derivatives Dₛ and Dᵣ along the two axes and pressure *P*, the transfer is

```text
a b P + (1 − a) b DₛP / (i k) + a (1 − b) DᵣP / (i k)
      + (1 − a) (1 − b) DₛDᵣP / (i k)².
```

For a point wave over distance *r*, write **n** for the unit source-to-receiver vector and *x* = 1 / (i*k r*). The last derivative, normalized by (i*k*)² *P*, is

```text
(u · v) x (1 + x) − (u · n) (v · n) (1 + 3x + 3x²).
```

For two parallel dipoles perpendicular to the direct path, the two individual projections vanish while the pair retains *x*(1 + *x*). For a rigid floor, mirror both the source position and the source axis before computing the image term.

### Check the paired near field

Repeat the [rigid-floor experiment](#check-the-near-field-and-a-rigid-reflection) with seven source drives and seven probes per microphone in each scene. The offline control generates spherical pulses from the exact distance between each pair of probes, reflecting the microphone for the floor path.

```bash
python -m pytest -q tests/test_floor_patterns.py
PYTHONPATH="$PWD/src:$trial/pffdtd/python" "$trial/env/bin/python" -B scripts/archive/check_rigid_floor.py --paired-patterns --ppw 8 10 12
```

Divide each absolute complex error by the corresponding exact **omnidirectional** magnitude. Take the maximum over both receivers, all 113 frequencies and all 36 combinations of ±X, ±Y and ±Z at the two ends. The [pulse control](../../tests/test_floor_patterns.py) uses the same grid step as the solver and isolates the effect of centered differences. The [CPU experiment](../../scripts/_floor_patterns.py) includes grid propagation and interpolation.

| PPW | Path | Dipoles, pulse | Dipoles, CPU | Cardioids, pulse | Cardioids, CPU |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Direct | 1.353157 | 0.862999 | 0.341520 | 0.219308 |
| 8 | Floor | 0.151288 | 0.214298 | 0.077910 | 0.176361 |
| 10 | Direct | 0.783095 | 0.887163 | 0.197956 | 0.224553 |
| 10 | Floor | 0.098975 | 0.161681 | 0.050613 | 0.134437 |
| 12 | Direct | 0.516926 | 0.414407 | 0.130787 | 0.105277 |
| 12 | Floor | 0.069558 | 0.097710 | 0.035436 | 0.080204 |

At 90 mm and 400 Hz the two axial dipoles have an exact magnitude of 4.71 times the omnidirectional magnitude. At 8 PPW the shortest probe distance is only 47.1 mm. Even exact pressures give a large difference error here. Reducing the step to 0.1 mm in the pulse control brings both pattern errors below 0.00004. The CPU direct error rises from 8 to 10 PPW before falling at 12 PPW. The two columns can peak at different paths or frequencies, so subtracting them cannot isolate propagation error. Removing the last 0.35 ms of each CPU record changes the normalized response by less than 5.1 × 10⁻⁷.

## Use SOFA directivity on a visible path

[`load_sofa_directivity`](../../src/cabinrir/rendering/sofa.py) reads a subset of [SOFA 2.1](https://www.sofaconventions.org/mediawiki/index.php/SOFA_conventions) with the existing `rendering` dependencies. Use a free-field transfer function at one positive measurement radius. Check the recording notes for a consistent excitation, time origin, microphone sensitivity and gain across all directions. A varying reference would be indistinguishable from directivity.

| Role | Convention | Varying position | Complex transfer at direction *i* |
| --- | --- | --- | --- |
| `source` | [FreeFieldDirectivityTF 1.1](https://www.sofaconventions.org/mediawiki/index.php/FreeFieldDirectivityTF#Version_1.1) | `ReceiverPosition[R,C]` | `[0, i, :]` |
| `receiver` | [GeneralTF 2.0](https://www.sofaconventions.org/mediawiki/index.php/GeneralTF#Version_2.0) | `SourcePosition[M,C]` | `[i, 0, :]` |

The listener, emitter and fixed device positions must be at the origin in Cartesian meters. Use a canonical local frame with +X forward and +Z up. For a source, both source and listener view and up vectors must declare those axes. GeneralTF alone cannot identify a microphone or its orientation. Pass `role="receiver"` only after checking that the file describes one fixed microphone in this frame, with sources at known incident bearings.

- The moving position uses spherical azimuth, elevation and radius in degrees, degrees and meters. Azimuth increases from +X toward +Y. Positive elevation points up. By default a bearing must match one sampled direction within a unit-sphere chord distance of 10⁻⁸. Check the [device pose](#place-microphones-on-a-device) before looking up a bearing or [enabling interpolation](#interpolate-between-measured-bearings).
- Use unpacked floating-point `Data.Real` and `Data.Imag` with netCDF dimension scales in `[M,R,N]` order and increasing positive `N` in hertz. Requests can repeat or reorder exact bins. The reader rejects missing frequencies and separate delay variables.
- Each complex response is divided by the response on local +X at the same frequency. An on-axis null is invalid. Check that the reference is above the measurement noise floor. This ratio removes common propagation and on-axis coloration, so the [direct path](#check-a-direct-path) applies distance and phase once. Absolute transducer sensitivity needs separate calibration.

For the facing pair `front` above, supply two compatible files that both include the requested frequencies. A different pose requires the corresponding bearings in both files.

```python
from cabinrir.rendering import load_sofa_directivity

mouth = load_sofa_directivity("source.sofa", role="source")
capsule = load_sofa_directivity("mic.sofa", role="receiver")
bins = [500, 1000, 2000]
response = front.transfer(
    bins,
    source_gain=mouth.gain(front.departure_xyz, bins),
    receiver_gain=capsule.gain(front.arrival_xyz, bins),
)
np.testing.assert_allclose(response, front.transfer(bins))
```

For several devices, [apply patterns to early paths](early_reflections.md#apply-sofa-patterns-to-an-early-batch) before summation. Each reflection has its own bearings. A stored scalar channel does not retain them.

Run `python -m pytest tests/test_sofa.py` for [synthetic file and propagation checks](../../tests/test_sofa.py). For the optional writer round trips install `sofar==1.3.1` on Python 3.12 with the `dev` and `rendering` extras. The tests generate and validate both conventions in temporary files. They establish format compatibility only. No measured speech pattern or microphone recording is included.

### Interpolate between measured bearings

**Exact lookup is the default.** When the file samples rings around a common axis, you can opt into linear interpolation of complex pressure ratios. Choose a maximum angular distance in degrees after testing withheld bearings from the device. This limits the distance to **every** sample used. It cannot bound the error in phase or level.

Run the [synthetic array example](#render-an-array-through-directional-hdf5) below and keep the same shell. The first two microphone samples are 90° apart, so this midpoint check needs a 45° limit. Use the wide gap only for the arithmetic check.

```bash
python - "$d/patterns/mic.sofa" <<'PY'
import sys
import numpy as np
from cabinrir.rendering import load_sofa_directivity

capsule = load_sofa_directivity(sys.argv[1], role="receiver", max_angle_deg=45)
f = np.array([500, 1000, 2000])
gain = capsule.gain([np.sqrt(0.5), np.sqrt(0.5), 0], f)
side = 0.5 * np.exp(-2j * np.pi * f * 0.00005)
np.testing.assert_allclose(gain, (1 + side) / 2)
PY
```

For example, a horizontal ring with samples at 0° and 10° gives the mean of their complex ratios at 5°. The result can be zero for equal and opposite gains. Interpolating at 1° still requires both neighbors to pass the distance check. A limit of 8° rejects the 10° sample in that case.

- Supply a finite scalar strictly between 0° and 90°. Exact directions take precedence. The +X normalization measurement remains mandatory.
- Within each of the two bracketing elevations, use the azimuths immediately to either side, wrapping across 0°. Interpolate linearly in azimuth, then in elevation. An exact coordinate needs only one sample on that axis. A measured pole serves every azimuth.
- Each nonzero weight must pass the great-circle distance check. Missing elevation coverage, a missing side of an azimuth interval or an azimuth gap of 180° or more stops the calculation. A ring alone covers only its own elevation. Use the original samples for irregular clouds that do not form rings.
- For [early HDF5](#render-an-array-through-directional-hdf5), pass `sofa_max_angle_deg=12` to `early_rir_tensor` with at least one SOFA file. The same limit applies to both roles on each direct and reflected path. The [metadata](rir_tensor.md#filtered-early-responses) records this choice. The hybrid renderer supports [first-order patterns](crossover.md#rotate-a-hybrid-source-or-microphone) only.

[ADR-0028](../adr/0028-sofa-rings.md) describes the choice. Run [the offline checks](../../tests/test_sofa_rings.py) with `python -m pytest tests/test_sofa_rings.py tests/test_sofa.py`. For a known displacement from the measurement origin, [check phase alignment](#align-a-known-phase-center) before using it.

### Front-pole loudspeaker measurements

Check which axis defines the rings in the file. BRAS measured on a top-pole grid and published front-pole rings. For horizontal rings keep `ring_axis="z"`. For rings about local +X pass `ring_axis="x"` and a `max_angle_deg` to `load_sofa_directivity`. The lookup uses azimuth `atan2(y, z)` and elevation `asin(x)` for a local unit vector. Keep ordinary SOFA coordinates, device pose, on-axis reference and phase-center offsets unchanged.

For a file on speaker 0 use `--source-ring-axis 0 x` with `--sofa-max-angle-deg` in `simulate-early` or `simulate-rays`. In Python use `source_ring_axes=["x", None]` for a two-speaker array with the second channel on its default. Early rendering also accepts `--receiver-ring-axis` and `receiver_ring_axes`.

**Grid density matters.** On the [BRAS Genelec 8020c](https://doi.org/10.14279/depositonce-6726.3) release (Aspöck et al., CC BY-SA 4.0), compare the same 648 withheld cell centers after dividing each spectrum by its on-axis response. At 8 kHz the relative L2 error of squared pressure ratios was 44.87% on 10° rings and 4.55% on 2° rings. At 16 kHz even the finer grid gave 19.92%. The publisher interpolated the release and substituted low-frequency magnitudes. Compare [magnitude interpolation for reflected rays](cpu_ray_tracing.md#choose-how-to-interpolate-ray-energy). See [#502 for the split, code and limits](https://github.com/KasenDing/CabinRIR/issues/502). The 90° direct path needed a [longer pressure record](early_reflections.md#extend-a-filtered-path) even at a sampled bearing. Verify that check separately from launch energy.

### Hold out measured receiver bearings

Can nearby samples predict the missing complex gain? The [offline comparison](../../scripts/archive/check_receiver_bearings.py) uses the MIT KEMAR dummy head as a receiver with two different pinnae. It checks the file conversion first and scores only the independently measured ears. The experiment is separate from the exact-bearing renderer above.

**Data and credit.** Bill Gardner and Keith Martin, MIT Media Lab, [Technical Report 280 (1994)](https://sound.media.mit.edu/resources/KEMAR/hrtfdoc.txt), Table 1 and “The data”, and *HRTF measurements of a KEMAR*, JASA 97, 3907–3908 (1995). The [MIT terms](https://sound.media.mit.edu/resources/KEMAR/README) require credit for research or commercial use. The normal-pinna SOFA conversion is by Piotr Majdak and Michael Mihocic at the Acoustics Research Institute. Its license field requests the 1995 citation.

Optionally save these two files to a fresh directory outside the repository. Use the `rendering` extra. The script checks both SHA-256 hashes before decoding. The [synthetic tests](../../tests/test_receiver_bearings.py) run without either file.

```sh
d=$(mktemp -d)
curl -fL https://sound.media.mit.edu/resources/KEMAR/full.zip -o "$d/full.zip"
curl -fL https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa -o "$d/normal.sofa"
python scripts/archive/check_receiver_bearings.py "$d/full.zip" "$d/normal.sofa"
```

**Check the ears before scoring.** MIT used a source at 1.4 m and ER-11 microphones in a normal left pinna and a large right pinna. Azimuth starts in front and increases toward the listener's right in MIT filenames. SOFA increases toward the left. For all 710 positions, at SOFA azimuth φ, the two `SimpleFreeFieldHRIR` channels equal MIT **left** at −φ and MIT **left** at +φ respectively, modulo 360°. All 512 samples agree after PCM16 scaling by 1/32768. The second channel is a mirror for a symmetric normal-pinna head. Counting it as the original right ear would discard the measured asymmetry.

MIT discarded the first 200 samples of every response. Keep the remaining 512 at 44.1 kHz with no individual time shift. At zero elevation take each ear's complex Fourier transform relative to its own 0° response. Zero-pad to 44,100 points and evaluate 400–6000 Hz at 1 Hz intervals. These bins sample the same short recording. Reject an on-axis magnitude at or below 0.001 of its in-band peak.

Keep 0°, 10°, …, 350° as the only inputs. Predict 5°, 15°, …, 355° with the arithmetic mean of the two neighboring **complex** gains. Both neighbors are equally near, so also score each alone (−5° and +5° in MIT order). At 355° the upper neighbor wraps to 0°.

| Ear | Estimate | Median rel. L₂ | Max rel. L₂ | Worst MIT angle | Abs dB P50/P95 | Abs ° P50/P95 | Phase omitted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L | Mean | 0.125866 | 0.184595 | 35° | 0.5214/3.3504 | 1.1509/8.3771 | 1/201636 |
| L | −5° | 0.395873 | 0.556402 | 5° | 0.5061/2.9106 | 18.8785/52.5132 | 0/201636 |
| L | +5° | 0.405687 | 0.501131 | 25° | 0.4956/3.0724 | 18.5476/52.5009 | 0/201636 |
| R | Mean | 0.105091 | 0.172995 | 325° | 0.5020/3.2412 | 1.1264/8.1751 | 1/201636 |
| R | −5° | 0.371923 | 0.489626 | 335° | 0.5143/3.2194 | 17.8413/51.9850 | 0/201636 |
| R | +5° | 0.363042 | 0.532868 | 335° | 0.5122/3.2435 | 17.9803/51.9489 | 0/201636 |

Relative L₂ divides the complex error norm by the measured gain norm across all bins of one direction. The median and maximum cover 36 withheld bearings per ear. The level and phase columns pool all direction-frequency pairs and give median and 95th percentile absolute differences. Floor both magnitudes at 0.001 for dB. Omit a phase comparison if either magnitude is at or below that threshold, and wrap phase differences to ±180°. The threshold is a numerical guard. All bins enter L₂.

The mean reduced the 95th percentile phase error from about 52° to 8° on both ears. It raised the left ear's 95th percentile level error above both nearest choices. This single horizontal ring gives no general guarantee for other elevations, mouths or bare vehicle microphones. These measurements already include head and pinna effects. Applying them to a receiver behind a modeled head could count the obstruction twice.

### Hold out entire elevation rings

**Phase cancellation matters.** On the original MIT ears, linear interpolation reduces the median relative complex error but more than doubles the 95th percentile level error compared with the nearest measured bearing. Use the [same verified files and credits](#hold-out-measured-receiver-bearings) and run

```sh
python scripts/archive/check_receiver_bearings.py "$d/full.zip" "$d/normal.sofa" --elevations
```

Keep the original 512 taps at 44.1 kHz. Zero-pad to 4410 points and take 400–6000 Hz in 10 Hz steps, normalizing each ear to its own front measurement at zero elevation. The experiment builds direction and ratio arrays for `SofaDirectivity` from the two measured ears. The mirrored SOFA conversion checks coordinates only.

Train on 377 directions at −40°, −20°, 0°, 20°, 40°, 60°, 80° and 90°. Predict the other 333 directions at −30°, −10°, 10°, 30°, 50° and 70° without time alignment. Linear uses a 16° limit with all targets covered. Nearest maximizes the unit-vector dot product over the training set. For ties within 10⁻¹², take the lowest elevation and then the smallest MIT azimuth. Apply the same error definitions and phase mask as above.

| Ear | Estimate | Median rel. L₂ | Max rel. L₂ | Worst MIT elevation, azimuth | Abs dB P50/P95 | Abs ° P50/P95 | Phase omitted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L | Linear | 0.555607 | 1.571512 | 70°, 90° | 1.3023/11.3377 | 23.3367/147.2524 | 0/186813 |
| L | Nearest | 0.580267 | 1.827535 | 50°, 336° | 1.1906/4.7888 | 29.2255/153.0169 | 0/186813 |
| R | Linear | 0.516273 | 1.536158 | 70°, 270° | 1.3689/11.7414 | 24.2859/146.6930 | 2/186813 |
| R | Nearest | 0.589918 | 1.790834 | 50°, 24° | 1.2186/5.2094 | 30.7354/150.7165 | 0/186813 |

The horizontal trial uses neighbors at the same elevation. Across rings, neighboring complex gains can have very different phases. Check the time reference and the error distribution before using interpolation for a new pattern. These results describe one dummy head and this split. They cannot establish transducer accuracy in a car.

### Align a known phase center

If the measurement includes the delay from a known local displacement, supply it in metres with the **measurement** sound speed in m/s (default 343). For example, consider a capsule 30 mm along local +Y from the pattern origin.

```python
from cabinrir.rendering import SofaPhaseCenter, load_sofa_directivity

center = SofaPhaseCenter((0, 0.03, 0), c0=343.0)
mic = load_sofa_directivity("mic.sofa", role="receiver", max_angle_deg=12, phase_center=center)
```

The [plane-wave approximation](../adr/0029-sofa-phase-center.md) removes the projected phase advance at each supporting direction and restores it at the query. Exact samples, angular limits and frequency checks stay unchanged. Keep the cabin pose at the pattern origin. Omit the option if the data already compensate for the offset.

For [early HDF5](#render-an-array-through-directional-hdf5), use `sofa_max_angle_deg=12`, `receiver_sofa=["mic.sofa", None]` and `receiver_phase_centers=[center, None]` for two microphones. Likewise `source_phase_centers` follows source order. Each center requires a file on that channel. A `None` center keeps ordinary interpolation for a file.

**Measured check.** With the [original MIT ears and ARI reference](#hold-out-measured-receiver-bearings), repeat both splits. Use the conversion's nominal local Y offsets of +90 mm for left and −90 mm for right, then reverse both signs as a control. Assume 343 m/s and a 16° angular limit. These offsets approximate the ear locations. The right pinna differs from the mirrored one in the conversion.

```sh
python scripts/archive/check_receiver_bearings.py "$d/full.zip" "$d/normal.sofa" --phase-center
python scripts/archive/check_receiver_bearings.py "$d/full.zip" "$d/normal.sofa" --phase-center --elevations
```

| Withheld per ear | Ear | Median relative L₂, ordinary → aligned → reversed | P95 absolute dB, ordinary → aligned | P95 absolute degrees, ordinary → aligned |
| --- | --- | --- | --- | --- |
| 36 azimuths | L | 0.1259 → 0.0253 → 0.3318 | 3.35 → 1.99 | 8.38 → 5.75 |
| 36 azimuths | R | 0.1051 → 0.0228 → 0.2935 | 3.24 → 2.15 | 8.18 → 6.64 |
| 333 on six rings | L | 0.5556 → 0.5325 → 0.5845 | 11.34 → 10.69 | 147.25 → 148.65 |
| 333 on six rings | R | 0.5163 → 0.5057 → 0.5783 | 11.74 → 10.70 | 146.69 → 145.03 |

Both horizontal medians fell by over 78%. Across elevations the median improved by less than 5% and the left phase tail worsened. Check the sign, clock and elevation coverage on the intended device. A dummy head cannot establish a default offset for a cabin microphone or mouth.

## Render a configured array

Run the [command-line example](../../README.md#simulate-the-configured-array) with `.[geometry,rendering]` installed. The command resolves the [speaker and microphone layouts](parametric_cabin_spec.md#resolve-channel-counts) in physical order, including explicit poses. It runs forward with omnidirectional points by default. Add [device microphones](#add-device-microphones-to-the-installed-array) with `--device-mic`. Set [ideal patterns](early_reflections.md#rotate-ideal-early-patterns) by group or use the [Python API](#render-an-array-through-directional-hdf5) for SOFA files and per-channel weights.

- Supply a complete interior, `--materials` profile, integer `--seed` and new `--output` file. The dashboard, console and seats are always present. Add `--occupants` to apply the configured mask.
- Set `--max-order` to 0 for direct paths, 1 (default) for up to one reflection, 2 for up to two or [3 for up to three](early_reflections.md#include-third-order-reflections). By default each reflecting material must support 200–7000 Hz for a usable band of 400–6000 Hz.
- Set [`--design-band LOW HIGH`](early_reflections.md#choose-a-smaller-design-interval) in integer Hz to restrict the filter to the available data. Both transitions must fit inside those limits.
- [Match the material check](material_impedance_spec.md#replay-the-air-conditions) with `--air RHO0 C0` and optional `--air-transport VISCOSITY PRANDTL GAMMA`. The sound speed also sets the minimum feature size and path delays. Replay the values from the early tensor's `air` metadata.
- Set `--sample-rate` to 16000 (default) or 48000. The [default 80 ms response](early_reflections.md#extend-a-filtered-path) includes a [15 ms filter delay](rir_tensor.md#filtered-early-responses). Keep that delay when rendering.
- `Direct paths` counts pairs with line of sight. `No path` counts pairs with neither a direct nor any reflected path through the selected order. These pairs retain their channel indices and contain zeros. A real cabin may still carry sound along other paths.

This Python example reproduces the occupied hatchback with `--max-order 0`. Use a fresh file for each example.

```python
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.materials import load_material_profile
from cabinrir.rendering import early_rir_tensor
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

spec = load_cabin_spec("configs/vehicles/hatchback.json")
devices = resolve_transducers(spec)
tensor = early_rir_tensor(
    spec,
    profile=load_material_profile("configs/materials/illustrative_cabin.json"),
    sources=devices.speaker_layout,
    receivers=devices.mic_array_layout,
    occupants=True,
    sample_rate_hz=16000,
    seed=19,
    max_order=0,
)
save_hdf5("direct.h5", tensor)
stored = load_hdf5("direct.h5")
assert stored.rirs.shape == (4, 2, 1280)
assert sum(pair[0] for row in stored.metadata["path_counts"] for pair in row) == 4
```

The [occupied preset checks](../../tests/test_early_band.py) cover the direct counts below. To reproduce the last column, use the [CLI example](../../README.md#simulate-the-configured-array) with each preset, keeping `--occupants`, seed 19, the illustrative materials and the default order and rate. The [CLI tests](../../tests/test_array_cli.py) check both rates on the hatchback. The coupe keeps its two explicit microphone poses. Even if no first-order reflection reaches a microphone, a [second-order path](early_reflections.md#check-the-far-side-microphone) may reach it.

| Preset | Speakers × microphones | Direct paths | Pairs with no path through order 1 |
| --- | ---: | ---: | ---: |
| Hatchback | 4 × 2 | 4 / 8 | 0 / 8 |
| Coupe | 4 × 2 | 2 / 8 | 0 / 8 |
| Pickup | 6 × 4 | 16 / 24 | 0 / 24 |
| Sedan | 6 × 4 | 17 / 24 | 1 / 24 |
| SUV | 8 × 6 | 26 / 48 | 7 / 48 |
| Three-row MPV | 12 × 8 | 48 / 96 | 10 / 96 |

### Headrest speakers to pillar microphones

With the same dependencies as above, save the [two synthetic pairs](parametric_cabin_spec.md#headrest-and-front-pillar-pairs) as explicit layouts. The original vehicle file stays unchanged. Run this example from the repository root.

```sh
d=$(mktemp -d)
python - "$d/array.json" <<'PY'
import json
import sys
from dataclasses import replace
from pathlib import Path
from cabinrir.geometry import headrest_speakers, load_cabin_spec, pillar_microphones

spec = load_cabin_spec("configs/vehicles/hatchback.json")
devices = replace(
    spec.transducers,
    speaker_layout=headrest_speakers(spec, seat_index=0),
    mic_array_layout=pillar_microphones(spec),
)
model = replace(spec, transducers=devices)
Path(sys.argv[1]).write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
PY
python -m cabinrir simulate-early "$d/array.json" --occupants --seed 19 \
    --materials configs/materials/illustrative_cabin.json --output "$d/driver.h5"
python -m cabinrir simulate-early "$d/array.json" --seed 19 \
    --materials configs/materials/illustrative_cabin.json --output "$d/seats.h5"
```

Each HDF5 tensor has shape `(2, 2, 1280)` at 16 kHz. The speaker and microphone axes each run left to right. With seats alone, all four direct paths and 18 first-order reflections survive. With the driver, only left-to-left and right-to-right have line of sight. Ten first-order reflections remain across the array. Every channel contains a path at this order. The [CLI test](../../tests/test_array_cli.py) reads back the poses and path counts. The points are omnidirectional here, so the stored orientations do not cause this change.

## Render an array through directional HDF5

Use `simulate-early` to evaluate [each path with its own SOFA bearings](early_reflections.md#apply-sofa-patterns-to-an-early-batch) and save [RIRTensor v1](rir_tensor.md#filtered-early-responses). The response is **early sound only**, with a default 400–6000 Hz passband, 80 ms record and 15 ms filter delay from the start of the digital drive.

- Assign [compatible files](#use-sofa-directivity-on-a-visible-path) by zero-based speaker or microphone index. Each `--device-mic` adds a receiver after the built-in microphones, in command order. Its receiver index can differ from its device index.
- Unassigned channels are omnidirectional. Each [ideal pattern](early_reflections.md#rotate-ideal-early-patterns) flag applies to an entire side. For example, use `--source-alpha 0.5` with `--receiver-sofa`. To mix ideal and SOFA patterns on the same side, use [`early_rir_tensor`](../../src/cabinrir/rendering/early_tensor.py) with one entry per channel in `source_sofa` or `receiver_sofa` and `None` for each channel without a file.
- Exact bearings are required by default. To [interpolate on rings](#interpolate-between-measured-bearings), set `--sofa-max-angle-deg` for both sides. Only with interpolation and a [known phase center](#align-a-known-phase-center), add `--source-phase-center INDEX DX DY DZ C0` or `--receiver-phase-center INDEX DX DY DZ C0` for a channel with a file. Use local offsets in meters and the measurement sound speed in m/s. Every integer Hz in the design band must still be present.

Run from the repository root on Python 3.12. The [optional writer](../../scripts/make_example_patterns.py) creates two synthetic patterns. Skip it and its `sofar` dependency when using your own files.

```bash
python -m pip install -e ".[geometry,rendering]" sofar==1.3.1
d=$(mktemp -d)
python scripts/make_example_patterns.py "$d/patterns"
python - "$d/array.json" <<'PY'
import json
import sys
from dataclasses import replace
from pathlib import Path
from cabinrir.geometry import DeviceSpec, load_cabin_spec

def pose(x, yaw):
    return DeviceSpec(position_m=(x, -0.55, 0.90), orientation_deg=(0, 0, yaw))

spec = load_cabin_spec("configs/vehicles/hatchback.json")
devices = replace(
    spec.transducers,
    speaker_layout=(pose(0.785, -90), pose(0.815, 0)),
    mic_array_layout=(pose(1.16, 0), pose(1.28, 90), pose(1.32, 0)),
)
Path(sys.argv[1]).write_text(json.dumps(replace(spec, transducers=devices).to_dict()), encoding="utf-8")
PY
python -m cabinrir simulate-early "$d/array.json" --occupants --seed 19 --max-order 0 \
    --materials configs/materials/illustrative_cabin.json --output "$d/early.h5" \
    --source-sofa 0 "$d/patterns/source.sofa" \
    --receiver-sofa 1 "$d/patterns/mic.sofa" --receiver-sofa 2 "$d/patterns/mic.sofa"

python -m cabinrir verify-early "$d/early.h5" \
    --sofa "$d/patterns/mic.sofa" --sofa "$d/patterns/source.sofa"

python - "$d/early.h5" <<'PY'
import sys
import numpy as np
from cabinrir.rendering import render_microphones
from cabinrir.solvers.rir_tensor import load_hdf5

stored = load_hdf5(sys.argv[1])
rate = stored.sample_rate_hz
tracks = np.random.default_rng(37).standard_normal((2, rate))
mixed = render_microphones(stored, tracks, sample_rate_hz=rate)
assert stored.rirs.shape == (2, 3, round(0.08 * rate))
assert mixed.shape == (3, rate + stored.rirs.shape[-1] - 1)
assert stored.metadata["latency_samples"] == round(0.015 * rate)
assert not mixed[2].any()
PY
```

All six direct paths are visible. The first source has a local +Y pressure gain of 0.6 with 110 µs of extra delay. The middle microphone adds a gain of 0.5 and 50 µs, giving 0.3 and 160 µs together on that path. The last microphone faces away from both sources and has a rear null. Its output is silent. The example returns three tracks of 17,279 samples at 16 kHz or 51,839 at 48 kHz.

The [regression tests](../../tests/test_sofa.py) check gains and phase after float32 storage, compare the mix with direct convolution and repeat the build with the same seed. To include specular reflections set `--max-order` to 1, 2 or 3 and provide files covering all required bearings. The generated three-angle files cover this direct example. The renderer needs only the stored tensor and dry tracks once the patterns have been applied.

## Channel and time conventions

| Array | Shape | Meaning |
| --- | --- | --- |
| `tensor.rirs` | `[S, R, L]` | Response of length L from each physical source to each receiver |
| `signals` | `[S, N]` | One finite real track of length N per source in `metadata["source_positions"]` order |
| Return value | `[R, N + L - 1]` | Float64 microphone signals in `metadata["receiver_positions"]` order |

For microphone *r*, sum the full linear convolutions of each track *x*ₛ with its response *h*ₛᵣ.

```text
y[r, n] = Σ_s Σ_k h[s, r, k] x[s, n − k]     0 ≤ k < L
```

Input samples outside the track are zero. All tracks start at the same instant. Insert leading zeros to delay a source and trailing zeros to match track lengths. Even a single source needs a row of shape `[1, N]`. Pass the actual track rate as `sample_rate_hz`. It must equal the tensor's integer rate of 16000 or 48000 Hz. Convert mismatched sources before rendering.

The renderer uses SciPy's [overlap-add convolution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.oaconvolve.html), accumulating one path at a time. It preserves the full response and input scale. Integer values retain their numerical amplitude. Float samples may exceed ±1. Choose a common output gain before encoding audio if needed.

## Two sources, three microphones

This synthetic example needs no simulation. At the first microphone the two sources arrive together with opposite polarity. At the second, the last input sample contributes to the very last output sample.

```python
import numpy as np

from cabinrir.rendering import render_microphones
from cabinrir.solvers.rir_tensor import RIRTensor

paths = np.zeros((2, 3, 4), dtype=np.float32)
paths[0, 0, 1], paths[1, 0, 0] = 2, -0.5
paths[1, 1, 3], paths[0, 2, 0] = -0.25, -1
metadata = {
    "cabin_spec": {"fixture": "synthetic"},
    "material_spec": {"fixture": "synthetic"},
    "source_positions": [[0.7, 0.4, 0.5], [0.7, -0.4, 0.5]],
    "receiver_positions": [[1.2, 0, 1], [1.2, 0.2, 1], [1.2, -0.2, 1]],
    "direction": "reciprocal",
    "solver_version": "render-example 1",
    "seed": 13,
    "c0": 343.0,
    "crossover_hz": None,
}
tensor = RIRTensor(paths, 48000, metadata)
dry = [[3, 0, 0], [0, 4, 2]]
mics = render_microphones(tensor, dry, sample_rate_hz=48000)
np.testing.assert_allclose(
    mics, [[0, 4, -1, 0, 0, 0], [0, 0, 0, 0, -1, -0.5], [-3, 0, 0, 0, 0, 0]], atol=1e-13
)
```

## Scope

As specified in [ADR-0003](../adr/0003-rir-tensor-hdf5.md), reciprocal files already have physical source and receiver axes. Do not transpose them again. The renderer uses each supplied path as stored. A scalar response alone lacks the arrival and departure directions needed to apply arbitrary directional patterns. To add road, wind or HVAC recordings after convolution, [mix synchronized microphone noise](noise.md). For [amplifier clipping or loudspeaker distortion](playback.md), process the playback tracks before convolution. Use the [early reflection reference](early_reflections.md) to apply directional gains to individual paths. To check a speech model with known word boundaries, [train on simulated paths and recognize digits through measured responses](../context/SPOKEN_DIGITS.md). Calibrated full-band directional synthesis remains open in [#13](https://github.com/KasenDing/CabinRIR/issues/13).

Run the [offline tests](../../tests/test_rendering.py) with `python -m pytest tests/test_rendering.py` after installing the development and rendering extras.
