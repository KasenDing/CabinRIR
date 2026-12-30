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

The current [Python implementation](../../src/cabinrir/geometry/spec.py) reads a UTF-8 JSON object with three required fields. See [sedan.json](../../configs/vehicles/sedan.json) for a synthetic example.

- `body_class` takes one of the six identifiers in Section 3. It does not supply missing dimensions or enforce the typical preset angles.
- `target_transition_hz` is a positive, finite frequency in Hz. Call `spec.minimum_feature_size_m(c0=343.0)` to calculate the feature floor for a given sound speed in m/s.
- `envelope` contains all nine fields in Section 2.1. Use finite JSON numbers in meters or degrees and a JSON boolean for `cargo_coupled`.

Missing, duplicate and unknown fields are errors. Sections 2.2 and 2.3 describe planned extensions. Validation covers input parameters only. Mesh checks are defined separately in Section 5.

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

#### Empty sedan shell

The [builder](../../src/cabinrir/geometry/shell.py) accepts a sedan with sealed cargo. It uses the following modeling assumptions for the [synthetic example](../../configs/vehicles/sedan.json).

- A rectangular floor extends from the firewall to the rear bulkhead at shoulder width. The window sill is at 55% of the cabin height. Above it, the width narrows linearly to the specified roof width at the apex.
- The front and rear glass rise at their configured angles to the cabin height minus the roof arch height. A circular arc through the two glass tops and the central crown is sampled at six equal intervals. Matching transverse sections keep the glass and roof edges aligned. Combinations that leave insufficient roof span are rejected.
- The floor uses `carpet`, the firewall uses `dashboard_trim` and the side and rear lower panels use `door_panel`. The windshield uses `glass_windshield`, the remaining glass uses `glass_side_rear` and the roof uses `headliner`. There are no internal obstacles or air gaps in this model.

Use `build_shell(spec, seed=0, c0=343.0)` from `cabinrir.geometry.shell`. The fixed shape makes no random draws. The result contains a Trimesh mesh, one tag per face in mesh order and a verification report. The CLI accepts the same seed and sound speed via `--seed` and `--c0`. A grouped OBJ preserves face order and tag names.

### 2.2 Seats & Interior Architecture (11 parameters)

| Parameter | Unit | Typical Range | Description |
| :--- | :--- | :--- | :--- |
| `num_rows` | `int` | `2` or `3` | Two-row (sedan/SUV/pickup) or three-row (MPV/large SUV) |
| `row1_x` | `m` | `0.75 – 1.05` | Longitudinal reference position of front seat H-point |
| `row2_x` | `m` | `1.60 – 2.05` | Longitudinal reference position of second-row H-point |
| `row3_x` | `m` | `2.40 – 2.85` | Third-row H-point (used when `num_rows=3`) |
| `seat_fore_aft_offset` | `m` (per seat) | `-0.12 – +0.12` | Individual seat slide adjustment |
| `seatback_recline_deg` | `deg` (per seat) | `18 – 32` | Backrest recline from vertical |
| `headrest_height` | `m` | `0.18 – 0.28` | Vertical height of headrest above backrest top |
| `seat_trim_type` | `enum` | `fabric` / `leather` | Switches seat boundary impedance model |
| `dash_depth` | `m` | `0.45 – 0.70` | Longitudinal intrusion of dashboard from firewall |
| `console_width` / `console_height` | `m` | `0.18–0.32` / `0.25–0.45` | Center console & armrest divider dimensions |
| `pillar_width` | `m` | `0.08 – 0.14` | A/B-pillar structural recess width |

### 2.3 Occupants & Arbitrary Acoustic Devices (10 parameters)

| Parameter | Unit | Typical Range | Description |
| :--- | :--- | :--- | :--- |
| `occupant_mask` | `list[bool]` | per seat | Presence of driver and passengers |
| `occupant_stature` | `m` | `1.55 – 1.90` | Scales seated torso height, shoulder width, and mouth elevation |
| `head_yaw_deg` / `head_pitch_deg` | `deg` | `-45..+45` / `-20..+20` | Talker head orientation for directional speech radiation |
| `speaker_layout` | `preset` / `list` | `4ch`, `6ch`, `8ch`, `12ch` | Door woofers, dash tweeters, rear door/deck, optional headrest speakers |
| `mic_array_layout` | `preset` / `list` | `2ch`, `4ch`, `6ch`, `8ch` | Overhead console, mirror, A-pillar, or seat-zone mic arrays |
| `arbitrary_devices` | `list[DeviceSpec]` | `0–N` devices | Unspecified devices (dash mount phone, handheld, console/lap) with 6DoF pose |

## 3. Six Canonical Vehicle Presets

These volumes are indicative design targets. The synthetic empty sedan encloses about 3.54 m³, above the indicative sedan range. It omits the dashboard volume, seats and occupants. The broader volume check in Section 5 catches invalid builds and does not establish agreement with a particular vehicle.

| Preset ID | Cabin Vol (approx.) | `num_rows` | `cargo_coupled` | `rear_glass_rake_deg` | Typical Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sedan` | `2.6 – 3.3 m³` | 2 | `false` | `25 – 32°` | Standard passenger car baseline |
| `hatchback` | `2.4 – 3.0 m³` | 2 | `true` | `45 – 60°` | Compact ICE/EV hatchbacks |
| `suv` | `3.2 – 4.2 m³` | 2 | `true` | `60 – 75°` | Mid-size 5-seat SUV |
| `mpv_3row` | `4.5 – 6.0 m³` | 3 | `true` | `75 – 85°` | 7/8-seat minivan (aligns with `In-Car McVAMPIRE`) |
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
- Consistent inward-facing normals pointing into the air cavity.
- Positive enclosed air volume within expected bounds (1.5 m³ ≤ *V* ≤ 7.0 m³).
- Every triangle carries a valid tag from Section 4.
- Resolved features, air gaps and minimum mesh edges meet the floor in Section 1.

The [empty-shell checks](../../src/cabinrir/geometry/verify.py) require one connected closed surface, consistent winding and negative signed volume for inward normals. Reported air volume is its positive magnitude and must agree with the CadQuery solid. The builder checks the roof rise, shortest mesh edge and smallest triangle altitude against the unrounded floor. An envelope can pass input validation and still fail at the requested resolution.
