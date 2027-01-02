# Specification: Parametric Automotive Cabin Geometry

This specification defines the ~30 physical parameters, semantic surface tags, vehicle class presets, and mesh-quality invariants for CabinRIR's procedural cabin generator (`src/cabinrir/geometry/`).

## 1. Coordinate frame and minimum feature size

Use the [right-handed cabin frame](../adr/0002-cabin-coordinate-frame.md) for all positions and directions. The origin lies on the floor centerline below the windshield base. +X points rearward, +Y to vehicle right and +Z upward.

Use `c0 / (4 * target_transition_hz)` as the minimum size of a resolved feature or air gap. Compare against the unrounded value. The examples below use `c0 = 343 m/s`. This simplification rule is separate from a solver's CFL stability condition, which depends on its grid or elements and time stepping scheme.

| Transition Frequency *f*<sub>trans</sub> | Minimum Feature Size (≈ λ / 4) | Practical Cabin Implications |
| :--- | :--- | :--- |
| 710 Hz | `0.12077 m` | Cabin shell, glass rake, major seat blocks, dashboard |
| 1,420 Hz | `0.06039 m` | Headrests, armrests, center console, A/B-pillar recesses |
| 2,840 Hz | `0.03019 m` | Smaller trim details |

### Keep vs. Omit Rules

- **Preserve major geometry** including the cabin envelope, raked windshield and rear glass, A/B/C pillars, separate seats (cushion, backrest, headrest), center console and armrest, dashboard contour, and seated bodies and heads. Simplify details below the selected floor.
- **Omit small details** such as buttons, switches, HVAC vent slats, stitching and cup-holder bevels. Account for omitted detail in the high-frequency GA band through scattering (*s* ≥ 0.1, seats `0.4–0.7`, occupied zones `0.7–0.8`).

## 2. Core Parameter Schema (~30 Parameters)

The [Python loader](../../src/cabinrir/geometry/spec.py) reads a UTF-8 JSON object or a YAML mapping (`.yaml` or `.yml`, with the optional `yaml` extra). The [minimal sedan](../../configs/examples/sedan_envelope.json) illustrates the three required fields. The [full sedan](../../configs/vehicles/sedan.json) produces the same empty shell. Its two rows at X = 0.84 and 1.64 m seat two and three people respectively. Seats 1 and 5 (driver and rear right) are occupied.

- `body_class` takes one of the six identifiers in Section 3. It does not supply missing dimensions or enforce the typical preset angles.
- `target_transition_hz` is a positive, finite frequency in Hz. Call `spec.minimum_feature_size_m(c0=343.0)` to calculate the feature floor for a given sound speed in m/s.
- `envelope` contains all nine fields in Section 2.1. Use finite JSON numbers in meters or degrees and a JSON boolean for `cargo_coupled`.

The optional sections are `interior`, `occupants` and `transducers`. Unknown or duplicate keys, missing required fields, non-finite values and booleans in numeric fields are errors in either format. Use arrays in files and tuples in Python constructors. `spec.to_dict()` returns JSON-compatible data and omits absent sections. Mesh checks are separate from input validation.

### 2.1 Cabin Envelope (9 parameters)

The validator supports the inclusive ranges below to catch unit errors such as a length of `2450` instead of `2.45` m. These bounds describe current coverage and can be extended with a documented example. Roof width cannot exceed shoulder width. Coupled cargo is part of `cabin_length` and has positive depth. A sealed cabin requires zero cargo depth.

| Parameter | Unit | Supported Range | Description |
| :--- | :--- | :--- | :--- |
| `cabin_length` | `m` | `1.70 – 3.40` | Longitudinal interior length (firewall to rear glass / cargo wall) |
| `cabin_width_shoulder` | `m` | `1.30 – 1.65` | Interior width at shoulder height |
| `cabin_width_roof` | `m` | `1.05 – 1.40` | Interior width at headliner (controls tumblehome / side glass tilt) |
| `cabin_height` | `m` | `1.08 – 1.45` | Floor pan (`Z=0`) to central headliner apex |
| `windshield_rake_deg` | `deg` | `25 – 42` | Angle of windshield from horizontal (critical for dash tweeter reflection) |
| `rear_glass_rake_deg` | `deg` | `20 – 88` | Rear glass angle from horizontal, including the steep pickup range |
| `roof_arch_height` | `m` | `0.02 – 0.08` | Longitudinal dome height of roof panel |
| `cargo_coupled` | `bool` | `true` / `false` | Whether cargo air volume communicates with the passenger space |
| `cargo_length` | `m` | `0.00 – 1.10` | Acoustically coupled rear cargo depth when `cargo_coupled=true` |

#### Empty cabin shells

The [builder](../../src/cabinrir/geometry/shell.py) uses the same construction for all [six synthetic presets](../../configs/vehicles). It validates any layout fields but omits seats, occupants, devices and interior blocks from the mesh.

Compare volumes only for equivalent closed air boundaries. The Camry crash model connects to the exterior through the [footwells](../context/VEHICLE_CHECKS.md#does-the-camry-mesh-enclose-passenger-air) and to the trunk through the [rear shelf](../context/VEHICLE_CHECKS.md#does-the-rear-shelf-separate-the-trunk). See the [closed Camry v5a cavity comparison](../context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes) for explicit floor, shelf, firewall and trunk-bulkhead closures, retained interior solids, uncertainties and unmodeled trim limits.

- The floor spans the shoulder width. The window sill sits at 55% of cabin height. Above it, the width narrows linearly to the specified roof width at the apex. Side glass triangles connect each roof chord to the sill point below the crown. This avoids thin triangles between adjacent roof chords and short sill edges below steep rear glass.
- The front and rear glass rise at their configured angles to the cabin height minus the roof arch height. A circular arc through the glass tops and crown uses six equal chords, or four if the end chord's X projection would fall below the feature floor. The builder rejects insufficient roof span and checks the final triangles in either case.
- Sealed cabins have a flat floor at Z = 0. A coupled bay starts at X = `cabin_length - cargo_length`. A step raises the load floor to 20% of cabin height, a synthetic assumption shared by all coupled presets. Air flows freely above the step to the tailgate. The floor, step and load floor use `carpet`.
- The firewall uses `dashboard_trim` and the side and rear lower panels use `door_panel`. The windshield uses `glass_windshield`, the remaining glass uses `glass_side_rear` and the roof uses `headliner`.

For example, the hatchback has a 1.90 m passenger floor and a 0.42 m bay within its 2.32 m envelope. To model the same passenger length with sealed cargo, set `cabin_length` to 1.90 m, `cargo_coupled` to `false` and `cargo_length` to 0. At fixed total length, extending the bay shortens the passenger floor and removes air equal to the extra depth times the shoulder width times the step height.

Use `build_shell(spec, seed=0, c0=343.0)` from `cabinrir.geometry.shell`. The fixed shape makes no random draws. The result contains a Trimesh mesh, one tag per face in mesh order and a verification report. The CLI accepts the same seed and sound speed via `--seed` and `--c0`. A grouped OBJ preserves face order and tag names.

### 2.2 Seats & Interior Architecture

When `interior` is present, supply the fields below. Only a three-row layout takes `row3_x`. The optional `seats_per_row` array defaults to `[2, 3]` or `[2, 3, 3]`. For example, use `[2, 2, 3]` for a seven-seat MPV.

Seat order runs front to rear and from vehicle left (negative Y) to right within a row. Each reference point and each shifted seat must lie behind the dashboard and preceding row, and ahead of `cabin_length - cargo_length`. Slide and recline accept a shared number or one value for each seat.

| Parameter | Unit | Supported Range | Description |
| :--- | :--- | :--- | :--- |
| `num_rows` | `int` | `2` or `3` | Two-row (sedan/SUV/pickup) or three-row (MPV/large SUV) |
| `seats_per_row` | `list[int]` | `1–3` seats per row | Optional counts in row order |
| `row1_x` | `m` | `0.75 – 1.05` | Longitudinal reference position of front seat H-point |
| `row2_x` | `m` | `1.60 – 2.05` | Longitudinal reference position of second-row H-point |
| `row3_x` | `m` | `2.40 – 2.85` | Third-row H-point (used when `num_rows=3`) |
| `seat_center_y` | `m` (per seat) | Strictly inside the shoulder width | Optional array of absolute seat centers in cabin Y, increasing within each row |
| `seat_fore_aft_offset` | `m` (per seat) | `-0.12 – +0.12` | Individual seat slide adjustment |
| `seatback_recline_deg` | `deg` (per seat) | `18 – 32` | Backrest recline from vertical |
| `headrest_height` | `m` | `0.18 – 0.28` | Vertical height of headrest above backrest top |
| `headrest_width` | `m` (per seat) | `0 < w < 0.36` | Optional lateral span, default 0.18. The mesh can impose tighter limits. |
| `seat_trim_type` | `enum` | `fabric` / `leather` | Switches seat boundary impedance model |
| `dash_depth` | `m` | `0.45 – 0.70` | Longitudinal intrusion of dashboard from firewall |
| `console_width` / `console_height` | `m` | `0.18–0.32` / `0.25–0.45` | Center console & armrest divider dimensions |
| `pillar_width` | `m` | `0.08 – 0.14` | Width along X at the sill for pillar trim |
| `a_pillar_depth` | `m` | Optional, positive | Lateral cut at each lower windshield corner |
| `b_pillar_depth` | `m` | Optional, positive | Lateral projection into the cabin on each side |
| `rear_pillar_depth` | `m` | Optional, positive | Lateral cut at each lower rear glass corner |

#### Dashboard and center console

Use `build_cabin(spec, seed=0, c0=343.0)` from [`cabinrir.geometry.interior`](../../src/cabinrir/geometry/interior.py) or pass `--interior` to `build-shell`. Both require a validated `interior` section. The result has the same mesh, tag and report format as `build_shell`, with the space occupied by two rectangular blocks removed. Seats, occupants and trim at the [A pillars](#optional-a-pillar-trim), [B pillars](#optional-b-pillar-trim) and [rear glass](#optional-rear-pillar-trim) are optional. Device points do not displace air.

- The dashboard fills the shoulder width from the firewall to X = `dash_depth` and from the floor to the sill at 55% of cabin height. This approximation omits under-dash footwells.
- The center console starts at the dashboard and ends halfway between the first two row references. Seat slide offsets leave this fixed trim in place. The console is centered on Y = 0 and rises from the floor to `console_height` across the specified `console_width`.
- Both blocks expose only `dashboard_trim` faces to the air. The floor under the blocks and the shared contact face are excluded. The remaining floor and any coupled cargo surfaces keep their `carpet` tags.

Calculate the air volume removed by the dashboard and console in m³.

```text
dash_depth * cabin_width_shoulder * (0.55 * cabin_height)
+ ((row1_x + row2_x) / 2 - dash_depth) * console_width * console_height
```

The builder divides the dashboard face at each console side before sewing the air boundary in CadQuery. This avoids thin triangles across the console opening. [Interior tests](../../tests/test_interior.py) compare the displaced volume with the formula for all six presets, check the hatchback against an independent Boolean cut and vary the three trim dimensions over 100 seeds.

#### Optional A-pillar trim

Set `interior.a_pillar_depth` to cut the two corners where the windshield meets the dashboard and side glass. Measure `pillar_width` along X on the side window and the depth along Y on the windshield. Each cut forms a diagonal on the dashboard. Join its endpoints to the original upper windshield corner to form one `door_panel` triangle per side. This [synthetic taper](../adr/0009-windshield-trim.md) leaves the headliner and B-pillar locations unchanged. Set any combination of the three depths.

Both removed legs must meet the [feature floor](#5-automated-watertightness-verification-gate). Depth must be less than half the shoulder width and leave enough glass between the cuts. For width *w*, depth *d* and vertical distance *h* from sill to eave, the two cuts displace *wdh* / 3 m³ and remove *wd* m² of dashboard. With the configured hatchback driver and 90 mm A-pillar depth, the air volume falls from 2.508657 to 2.507338 m³ at 343.2 m/s. Including the 90 mm B pillars gives 2.498405 m³.

Check the [front pillar microphones](#headrest-and-front-pillar-pairs) without changing their positions. This example uses the geometry, materials and rendering dependencies for the [offline wave placement check](pffdtd_scene.md#check-point-clearance-offline). No external engine is needed.

```python
from dataclasses import replace
from pathlib import Path

from cabinrir.geometry import load_cabin_spec, pillar_microphones
from cabinrir.geometry.interior import build_cabin
from cabinrir.solvers.pffdtd_adapter import wave_clearance

for path in sorted(Path("configs/vehicles").glob("*.json")):
    spec = load_cabin_spec(path)
    layout = replace(spec.interior, a_pillar_depth=0.09)
    trimmed = replace(spec, interior=layout)
    cabin = build_cabin(trimmed, c0=343.2)
    points = wave_clearance(
        cabin,
        spec=trimmed,
        source_positions=[[1.26, 0, 0.74]],
        receiver_positions=[p.position_m for p in pillar_microphones(trimmed)],
    )
    print(path.stem, round(1000 * points[1].gap_m, 2), points[1].supported_ppw(fcc=False))
```

For this dashboard and console comparison, the left and right microphones have equal clearance. The nearest surface can be the side glass or the trim. At 90 mm depth the gaps are 57.74 mm (coupe), 58.75 mm (hatchback), 55.59 mm (three-row MPV), 53.72 mm (pickup), 58.04 mm (sedan) and 56.80 mm (SUV). All six pass the [Cartesian distance check](pffdtd_scene.md#check-point-clearance-offline) at 8, 10 and 12 PPW. Check the complete scene and voxelized stencils before simulation.

To check the acoustic effect, repeat the [occupied 4 × 2 hybrid example](crossover.md#render-an-experimental-hybrid-array) with only `a_pillar_depth=0.09` changed, keeping the configured devices and using a new output file. On the 10 PPW grid, the direct, first- and second-order counts remained 4, 29 and 69. The specular pressure traces also matched through order two. The full array changed by 6.62% in ℓ₂ relative to the original array. For S4/M1 the [minimum coherent fraction](crossover.md#inspect-cancellation-before-replay) fell from 0.05488 to 0.01320 at 1524 Hz. This comparison includes the voxelized geometry and a new patch of `door_panel` material. The [grid sensitivity](crossover.md#resolve-the-s4m1-dip-by-reflection-order) limits conclusions about the depth of the dip.

#### Optional B-pillar trim

Set `interior.b_pillar_depth` to project a pair of trim panels from the side glass toward the center of the cabin. Omit all three pillar depths to recover the original uninterrupted windows. The [decision](../adr/0008-b-pillar-trim.md) keeps this choice with the spec so a saved run records the dimensions. Use the geometry extra for this example. The 90 mm depth is a synthetic test input. With a saved spec, `build-shell --interior` includes the trim and `build-shell` alone still produces an empty envelope.

```python
from dataclasses import replace
from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin

spec = load_cabin_spec("configs/vehicles/hatchback.json")
layout = replace(spec.interior, b_pillar_depth=0.09)
trimmed = replace(spec, interior=layout)
for case in (spec, trimmed):
    shell = build_cabin(case, occupants=True, c0=343.2)
    print(round(shell.report.volume_m3, 6), round(shell.report.area_by_tag_m2["door_panel"], 6))
```

With the configured driver, the hatchback's air volume changes from 2.508657 to 2.499724 m³. The exposed `door_panel` area increases from 2.853600 to 3.170241 m². The [interior tests](../../tests/test_interior.py) check the same projection on all six occupied presets and on the coupe without seats.

The two posts extend from the sill to the faceted roof. The [rear posts](#optional-rear-pillar-trim) have a separate depth. The side trim stops at the sill. The [front pillar microphones](#headrest-and-front-pillar-pairs) are separate point placements.

1. Along X center a sill segment of width `pillar_width` at the midpoint of `row1_x` and `row2_x`. Seat slide leaves the sill footprint fixed.
2. Choose the roof chord whose X midpoint is nearest to the sill center. On a tie take the front chord. For a chord spanning less than twice the sill width along X, use the entire chord. Otherwise measure one sill width along X from its nearer endpoint. This allows a sloped pillar in a short cabin. The upper width and rake depend on the roof discretization.
3. Translate the resulting side-glass patch inward along Y by the requested depth. The inner face, fore and aft returns and sill cap use `door_panel`. Shorten the `headliner` across the top. For the pair, displaced volume equals twice the depth times the area of one patch projected onto XZ.

The depth must be positive and less than half the cabin roof width. The [mesh checks](#5-automated-watertightness-verification-gate) also apply to the returns, adjacent glass and trim. A depth above the minimum edge length can still leave a narrow triangle. For sill width *w* and depth *d*, each rectangular cap triangle has minimum altitude *wd* / √(*w*² + *d*²). On the coupe, a 90 mm width and 80 mm depth give 59.79 mm against a 60.42 mm minimum at 343.2 m/s. Increasing the depth to 120 mm leaves only 52.38 mm to the first seat. With seats or occupants present, the builder checks their clearances against the new surfaces. [Scene export](../../tests/test_pffdtd_scene.py) rejects points in the trim.

#### Optional rear pillar trim

Set `interior.rear_pillar_depth` at the two rear glass corners. On a sedan these approximate the C pillars. On a longer body the rearmost posts may be called D pillars. The [rear trim model](../adr/0010-rear-glass-trim.md) leaves the side pane between the B pillar and the rear window continuous.

Measure width *w* = `pillar_width` forward from the rear wall along each sill and depth *d* inward along Y on the rear glass. Depth must be positive and less than half the shoulder width. Join the diagonal to the existing rear roof corner. A triangular cap facing downward closes the cut without removing air below the sill. Both exposed faces use `door_panel`. The pair displaces *wdh* / 3 m³, where *h* is the rise from sill to rear eave. The caps together add *wd* m² of trim. Each cap needs altitude *wd* / √(*w*² + *d*²) at least as large as the feature floor. The remaining glass, walls, seats and occupants must still clear the other geometry checks.

```python
from dataclasses import replace
from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin

spec = load_cabin_spec("configs/vehicles/hatchback.json")
for depth in (None, 0.09):
    layout = replace(spec.interior, rear_pillar_depth=depth)
    cabin = build_cabin(replace(spec, interior=layout), occupants=True, c0=343.2, seed=19)
    areas = cabin.report.area_by_tag_m2
    print(round(cabin.report.volume_m3, 6), round(areas["door_panel"], 6))
```

The configured driver and a 90 mm rear cut give 2.507338 m³ of air and 2.931545 m² of `door_panel`, compared with 2.508657 m³ and 2.853600 m² without the cut. Setting all three depths to 90 mm gives 2.497086 m³. The [point checks](../../tests/test_pffdtd_adapter.py) exclude points on and inside the cap. A point 10 mm below it lies in air but fails the [interpolation clearance](pffdtd_scene.md#check-point-clearance-offline) on every supported grid.

#### Individual seats

Use `build_cabin(spec, seats=True)` or `build-shell --seats` to include the dashboard, console and every seat, even when the occupant mask is empty. The [seat builder](../../src/cabinrir/geometry/seats.py) uses synthetic dimensions in meters. Seat numbers start at 1 in the order defined above.

Supply `seat_center_y` as one flat array in mask order, including vacant seats. A scalar cannot specify the layout. The [crew cab example](../context/VEHICLE_CHECKS.md#crew-cab-seat-centers) uses `[-0.455, 0.455, -0.455, 0, 0.455]` for two seats followed by three. Each occupant moves with the seat. Body-mounted channels stay fixed. Read `InteriorSpec.seat_rows_y` to get the resolved centers grouped by row without CAD. The loader checks coordinate order and shoulder bounds. Build the cabin to check actual gaps to the console, other seats and sloping glass.

- Add each slide offset to the row's X reference. A positive offset moves that seat rearward. When lateral coordinates are omitted, two seats have centers at Y = `±(console_width / 2 + 0.27)`. A single front seat uses the negative-Y position. A single rear seat is centered. Three seats use Y = `−0.44, 0, +0.44`. A front center seat that intersects the console fails the clearance check.
- Each cushion spans X from −0.22 to +0.10 relative to its shifted reference. It is 0.36 wide and 0.11 thick, with the top at 22% of cabin height. A solid mount tapers from the cushion footprint to a 0.16 × 0.20 rectangle at the floor.
- The backrest spans the cushion width and the rear 0.12 of its depth. Its top shifts rearward by `rise * tan(recline)`, with recline measured from vertical. A centered upright headrest is 0.12 deep and rises by `headrest_height` above the backrest.
- The nominal backrest rise is 34% of cabin height. For low rear glass, limit the rise for the whole row to leave 0.08 normal clearance at zero slide, 25° recline and a 0.21 headrest. The rise stays fixed when adjusting a seat. A pose that leaves insufficient clearance fails the build.

Use one `headrest_width` for all seats or a flat array in mask order, including empty seats. For example, `[0.20, 0.20, 0.18, 0.18, 0.18]` widens only the sedan's front pair. Omitting the field preserves the original 0.18 m geometry and leaves it out of serialized configurations. Read `InteriorSpec.headrest_widths` for the resolved tuple used by CAD and the [mouth center check](../context/VEHICLE_CHECKS.md#can-the-mouth-centers-align-with-the-headrests).

Each upright box occupies `0.12 × headrest_height × width` m³. When comparing with contoured foam, check [position relative to the glass](../context/VEHICLE_CHECKS.md#how-far-behind-the-glass-are-the-front-headrests) as well as [volume and projected width](../context/VEHICLE_CHECKS.md#does-matching-width-also-match-volume).

Check both the headrest top and the exposed ledges on the backrest. For width `w`, the narrowest rectangle has span `a = min(w, (0.36 − w) / 2)` and depth `d = 0.12` m. Splitting along its diagonal gives a shortest triangle altitude of `a d / sqrt(a² + d²)`. This must reach the [feature floor](#1-coordinate-frame-and-minimum-feature-size), even if both sides already do. The final mesh check also covers the triangles that join the occupant to the seat. See the [wider headrest experiment](../context/VEHICLE_CHECKS.md#which-direct-paths-cross-a-wider-headrest).

CadQuery checks the distance from each seat to the other seats and every cabin panel except the passenger floor. It subtracts the solids from the air cavity. The exposed seat surfaces use `seat_fabric` or `seat_leather` according to `seat_trim_type`. The floor under each mount is excluded. Matching subdivisions on the floor and adjacent panels limit thin triangles around these openings.

[Seat tests](../../tests/test_seats.py) check individual seat motion, floor contact, exposed areas and displaced volume. The 100-seed sweep varies the trim type, slides (±0.015 m), reclines (±2°) and headrest height (±0.008 m) around the six example layouts. The builder itself makes no random draws.

### 2.3 Occupants & Arbitrary Acoustic Devices

`occupants` requires an interior and one boolean for every seat, including vacant seats. Stature, yaw and pitch take a shared value or an array in the same order as the mask. See the [SUV](../../configs/vehicles/suv.json).

`transducers` requires speaker and microphone layouts. Choose a channel preset below or provide a nonempty list of device poses, as in the [coupe](../../configs/vehicles/coupe.json). `arbitrary_devices` defaults to an empty list. For poses from another right-handed survey frame, [register the origin and axes together](../context/VEHICLE_CHECKS.md#register-a-device-with-local-microphone-offsets) before assigning local offsets. Use [`resolve_transducers`](#resolve-channel-counts) to expand the channel counts when needed.

| Parameter | Unit | Supported Range | Description |
| :--- | :--- | :--- | :--- |
| `occupant_mask` | `list[bool]` | per seat | Presence of driver and passengers |
| `occupant_stature` | `m` | `1.55 – 1.90` | Scales seated torso height, shoulder width, and mouth elevation |
| `head_yaw_deg` / `head_pitch_deg` | `deg` | `-45..+45` / `-20..+20` | Talker head orientation for directional speech radiation |
| `speaker_layout` | `preset` / `list` | `4ch`, `6ch`, `8ch`, `12ch` | Door woofers, dash tweeters, rear door/deck, optional headrest speakers |
| `mic_array_layout` | `preset` / `list` | `2ch`, `4ch`, `6ch`, `8ch` | Overhead console, mirror, A-pillar, or seat-zone mic arrays |
| `arbitrary_devices` | `list[DeviceSpec]` | `0–N` devices | Unspecified devices (dash mount phone, handheld, console/lap) with 6DoF pose |

#### Seated occupants

Use `build_cabin(spec, occupants=True)` or `build-shell --occupants`. This requires the `occupants` section and includes every seat. Each true entry adds one [torso and head](../../src/cabinrir/geometry/occupants.py). An all-false mask produces the same mesh as `seats=True`. Use the same flags when calling `verify_shell` directly.

The following synthetic dimensions approximate large obstructions. The model omits limbs and facial details. It does not position an acoustic source.

- With stature *h* in meters, the shoulders span 0.20 *h* at 0.21 *h* above the cushion. Their front and rear edges lie 0.30 and 0.15 m forward of the headrest front plane. The torso replaces the exposed cushion top and front of the backrest. These two contact faces contribute no surface area. The remaining upholstery keeps its trim tag.
- An upright head measures 0.18 × 0.16 × 0.19 m along X, Y and Z. Its center lies 0.205 m forward of the headrest front plane on the seat centerline. Its neutral crown rises `(0.32 cos(recline) + 0.115) h` above the cushion. Rotate about the center with `Rz(yaw) Ry(pitch)`. From forward (−X), positive yaw turns toward −Y and positive pitch points up.
- Triangles join the chin to the shoulders. The torso and head expose only `occupant` faces. CadQuery sews the seat and silhouette into one solid before cutting the cavity. The head must clear the headrest front plane by the feature floor. The combined solid must clear other seats, occupants, trim and cabin panels.

The loader validates input ranges. A pose can still fail a clearance or triangle check. In the coupe the example seats both occupants in front because the rear window intersects the original right rear pose. [Tests](../../tests/test_occupants.py) retain that rejected case and vary masks, stature and head angles over 100 reproducible configurations. These tests cover neighborhoods of the presets, not every combination of schema limits.

#### Device poses

Each `DeviceSpec` contains two three-component arrays. For explicit layouts, validation errors identify the zero-based entry. For example, `transducers.mic_array_layout[1].position_m` refers to the position of the second microphone.

```json
{"position_m": [0.52, -0.22, 0.85], "orientation_deg": [0, 0, 90]}
```

Position follows the XYZ cabin frame. The loader checks the bounding box from the firewall to the back wall, within half the shoulder width on either side and between floor and roof height. Exact clearance from sloped glass and interior objects requires geometry. Orientation is roll, pitch, yaw in degrees with rotation `Rz(yaw) Ry(pitch) Rx(roll)` acting on column vectors. Roll and yaw accept ±180°, pitch ±90°. The example rotates a local +X direction toward vehicle right. [Resolve local microphone or loudspeaker positions](rendering.md#place-microphones-on-a-device) before simulating their paths.

The [pickup](../../configs/vehicles/pickup.json) places its synthetic device at (0.86, 0.18, 0.69) m, on the console side of the right front passenger. At 180° yaw the [example offsets](rendering.md#place-microphones-on-a-device) of −0.06 and +0.06 m along local X give cabin X coordinates of 0.92 and 0.80 m respectively. Both points and the origin clear the configured passenger by about 0.07 m. Recheck each point against the built mesh after changing the pose or occupants. The [preset tests](../../tests/test_occupants.py) cover explicit device origins with seats alone and with the supplied occupant masks.

#### Front-seat phone poses

[`front_phone_pose(spec, seat_index=0, placement="handheld")`](../../src/cabinrir/geometry/layouts.py) returns a synthetic `DeviceSpec` for one of three alternative placements. Choose a zero-based index within the first row, from vehicle left to right. Let *x* be the first-row reference plus that seat's travel, *y* its lateral center, *D* dashboard depth, *S* sill height and *C* cushion height. Coordinates are meters. Angles are roll, pitch and yaw in degrees.

| Placement | XYZ origin | Orientation |
| --- | --- | --- |
| `dashboard` | (*D* − 0.04, 0.5 *y*, *S* + 0.11) | (90, 0, 90) |
| `handheld` | (*x* − 0.24, 0.45 *y*, *S* + 0.06) | (0, −65, 180) |
| `lap` | ((*D* + *x* − 0.22) / 2, *y*, *C* + 0.14) | (0, 0, 90) |

The mount stays fixed during seat travel. The handheld pose moves with the seat. The lap proxy sits halfway between the dashboard and cushion front, so it follows half the travel. The torso covers the cushion and the model omits hands, legs and the phone body. These choices specify acoustic points only. They do not model a grip or body contact.

The [six-preset checks](../../tests/test_occupants.py) cover both front seats, the origin and offsets ±0.06 m along local X with seats alone and with the configured occupants. Recheck all points on a custom build and check wave-grid support separately. [Render the three alternatives](rendering.md#compare-three-front-seat-phone-positions) by writing explicit receiver coordinates.

#### Resolve channel counts

[`resolve_transducers(spec)`](../../src/cabinrir/geometry/layouts.py) returns a `TransducerSpec` with ordered pose tuples. It needs only the base installation. It expands each named group independently, keeps any explicit group in the supplied order and leaves `arbitrary_devices` separate. The original configuration is unchanged. To save explicit poses instead of counts, call `dataclasses.replace(spec, transducers=devices).to_dict()` with the returned object as `devices`.

A count requires an interior. The minimal sedan omits transducers. The full sedan uses `6ch` speakers and `4ch` microphones. The [synthetic layouts](rendering.md#render-a-configured-array) describe point locations fixed to the body. They use nominal row references even if seats move. They do not describe measured hardware, grilles or driver bandwidths.

**Coordinates in meters.** Let *H* and *W* be cabin height and shoulder width, *D* the dashboard depth, *S* the sill height (0.55 *H*), *E* the eave height (*H* minus roof arch height), and *x*₁, *x*₂, *x*₃ the row references. Each row below contributes a pair, negative Y first. Take the first *N* channels for an *N*ch preset. The local +X axis faces inward on the doors (yaw +90° on the left and −90° on the right), downward on the roof (pitch +90°) and rearward on the dash and mirror. All other angles are zero.

| Speakers | X | Absolute Y | Z |
| --- | --- | --- | --- |
| 1–2 front doors | (*D* + *x*₁) / 2 | *W* / 2 − 0.05 | 0.36 |
| 3–4 rear doors | *x*₂ − 0.22 | *W* / 2 − 0.05 | 0.36 |
| 5–6 outer dash | *D* − 0.10 | *W* / 4 | *S* + 0.08 |
| 7–8 upper front doors | Same as 1–2 | Same as 1–2 | *S* − 0.07 |
| 9–10 upper rear doors | Same as 3–4 | Same as 3–4 | *S* − 0.07 |
| 11–12 inner dash | *D* − 0.10 | 0.10 | *S* + 0.08 |

| Microphones | X | Absolute Y | Z |
| --- | --- | --- | --- |
| 1–2 front roof | *x*₁ | 0.05 | *E* − 0.08 |
| 3–4 roof between rows | (*x*₁ + *x*₂) / 2 | 0.05 | *E* − 0.10 |
| 5–6 mirror area | *D* + 0.06 | 0.05 | 0.76 *H* |
| 7–8 roof, three rows | *x*₃ | 0.05 | *E* − 0.08 |
| 7–8 roof, two rows | *x*₁ | 0.16 | *E* − 0.08 |

The resolver checks the envelope. The [mesh tests](../../tests/test_occupants.py) also check every channel of the longest layouts in all six interiors with seats alone and with occupants. For a custom build, check actual points against the final air volume and [inspect wave-grid clearance](pffdtd_scene.md#check-point-clearance-offline). A point inside the air can still have an obstructed path to another device.

#### Inspect device positions

Use the `geometry` extra to check every physical point against the trimmed mesh before preparing a solver scene. If the points come from a separate survey, [register the survey using landmarks](../context/VEHICLE_CHECKS.md#register-a-survey-from-paired-landmarks) before calling this function. [Bound the movement of each device](../context/VEHICLE_CHECKS.md#how-far-can-a-device-move-if-the-landmarks-barely-move) from the spacing of the landmarks and an independent tolerance. Include local microphone offsets before checking clearance. This example uses the configured driver.

```python
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.geometry.clearance import inspect_overhead, inspect_points
from cabinrir.geometry.interior import build_cabin

spec = load_cabin_spec("configs/vehicles/hatchback.json")
shell = build_cabin(spec, seats=True, occupants=True)
mics = resolve_transducers(spec).mic_array_layout
points = [mic.position_m for mic in mics]
for item in inspect_points(shell, spec=spec, positions=points):
    print(item.tag, item.gap_m, item.closest_m)
```

Both points are 0.102759 m from the headliner. Pass a nonempty array of XYZ rows in meters and the same sound speed as the build (default 343 m/s). The [diagnostic](../../src/cabinrir/geometry/clearance.py) checks the shell report and frame bounds and returns one result per row, keeping duplicates. A positive gap means air, zero means within 1 nm of the boundary and a negative gap means outside the air, including inside an occupant. At a tie it reports one nearest face's tag and closest point.

For a vertical mount, `inspect_overhead(shell, spec=spec, positions=points)` follows +Z to the first surface, including any intervening trim. Each result gives `gap_m` (0.104238 m here) and sorted `tags` for all surfaces within 1 nm of the contact. Points on or outside the air boundary return `None`.

The [measured speaker comparison](../context/VEHICLE_CHECKS.md#locate-the-built-in-speakers-and-microphones) shows why a full report helps. It leaves all points in place. The solver still requires strict interior placement, and a positive gap alone does not guarantee enough room for a wave stencil.

#### Headrest and front pillar pairs

Use these [placement functions](../../src/cabinrir/geometry/layouts.py) to [render an explicit two-by-two array](rendering.md#headrest-speakers-to-pillar-microphones). Both return tuples of `DeviceSpec` in vehicle left-to-right order. The count presets stay unchanged. Regenerate the tuples after changing dimensions or moving a seat. Saved poses are fixed coordinates.

- `headrest_speakers(spec, seat_index=0)` selects one seat in zero-based occupant mask order, including vacant seats. The two points face forward (yaw 180°). They sit 0.05 m forward of the headrest face at mid-height and ±0.065 m from the seat centerline. This helper requires a width of at least 0.13 m on the selected seat to preserve that spacing. The face follows the [seat dimensions](../../src/cabinrir/geometry/_seat_frame.py), including individual seat travel, recline and the backrest height limit under the rear glass.
- `pillar_microphones(spec)` places points near the front glass edges halfway up from sill to eave. At that height, move rearward from the windshield by 0.06 m divided by the sine of its rake, giving 0.06 m normal clearance. Move each point inward 0.06 m along Y from the local side glass. Yaw is +90° on the left and −90° on the right. The placement follows the original glass. Enabling [A-pillar trim](#optional-a-pillar-trim) changes the clearance without moving either point.

On all six presets with seats alone and with their configured occupants, the [mesh checks](../../tests/test_occupants.py) place every headrest pair and both microphones in cabin air. Minimum surface distances exceed 0.047 m for the speakers and 0.057 m for the microphones. Check custom layouts and the intended wave grid separately.

## 3. Six Canonical Vehicle Presets

The [six example configurations](../../configs/vehicles) are synthetic and use the ranges in this document. They contain no measured vehicle data. These volumes are indicative design targets. The synthetic empty sedan encloses about 3.54 m³, above the indicative sedan range. Adding the dashboard, console, five seats and two occupants reduces its air volume to [2.6645 m³](../context/VEHICLE_CHECKS.md#synthetic-air-volumes). The broader volume check in Section 5 catches invalid builds and does not establish agreement with a particular vehicle.

| Preset ID | Cabin Vol (approx.) | `num_rows` | `cargo_coupled` | `rear_glass_rake_deg` | Typical Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sedan` | `2.6 – 3.3 m³` | 2 | `false` | `25 – 32°` | Standard passenger car baseline |
| `hatchback` | `2.4 – 3.0 m³` | 2 | `true` | `45 – 60°` | Compact ICE/EV hatchbacks |
| `suv` | `3.2 – 4.2 m³` | 2 | `true` | `60 – 75°` | Mid-size 5-seat SUV |
| `mpv_3row` | `4.5 – 6.0 m³` | 3 | `true` | `75 – 85°` | 7/8-seat minivan |
| `pickup` | `2.5 – 3.2 m³` | 2 | `false` | `82 – 88°` | Crew-cab pickup (vertical rear glass reflection) |
| `coupe` | `1.9 – 2.5 m³` | 2 | `false` | `20 – 26°` | Low roofline, steep windshield, compact rear zone |

## 4. Semantic Surface Tags (Mandatory Export Contract)

Every exported cavity mesh must assign each face/triangle to exactly one semantic material tag:

1. `glass_windshield`
2. `glass_side_rear`
3. `seat_fabric` or `seat_leather`
4. `headliner`
5. `carpet`
6. `dashboard_trim`
7. `door_panel`
8. `occupant`

## 5. Automated Watertightness Verification Gate

Before any generated mesh enters a solver, the geometry test suite must assert:

- `is_watertight == True` (zero boundary/open edges, zero non-manifold edges).
- Every vertex belongs to a triangle. All triangles connect through shared edges and the surface has Euler characteristic 2. Two closed shells touching at two vertices can pass the Euler check alone.
- Consistent inward-facing normals pointing into the air cavity.
- Positive enclosed air volume within expected bounds (1.5 m³ ≤ *V* ≤ 7.0 m³).
- Every triangle carries a valid tag from Section 4.
- Resolved features, air gaps and minimum mesh edges meet the floor in Section 1.

The [mesh checks](../../src/cabinrir/geometry/verify.py) require the six shell tags for both empty cabins and fixed trim. With `seats=True` or `occupants=True`, they also require the configured upholstery. The `occupant` tag is required only when `occupants=True` and the mask includes a person. Extra tags are rejected.

Inward winding gives negative signed volume. Its magnitude must agree with the CadQuery solid. Both builders check the roof rise, shortest mesh edge and smallest triangle altitude against the unrounded floor. An envelope can pass input validation and still fail at the requested resolution.
