# Specification: Parametric Automotive Cabin Geometry

This specification defines the ~30 physical parameters, semantic surface tags, vehicle class presets, and mesh-quality invariants for CabinRIR's procedural cabin generator (`src/cabinrir/geometry/`).

---

## 1. Acoustic Detail Relevance & CFL Mesh Floor

In explicit time-domain wave solvers (FDTD / DG-FEM), global runtime scales inversely with the smallest mesh edge or air gap (CFL stability limit). Following verified acoustic modeling practice (Treble detail-relevance rules and COMSOL car cabin FEM guidelines), the effective geometric resolution required is approximately $\lambda_{\text{trans}} / 4$:

| Transition Frequency $f_{\text{trans}}$ | Minimum Required Feature Size ($\approx \lambda/4$) | Practical Cabin Implications |
| :--- | :--- | :--- |
| 710 Hz | `0.10 m` | Captures cabin shell, glass rake, major seat blocks, dashboard |
| 1,420 Hz | `0.05 m` | Captures headrests, armrests, center console, A/B-pillar recesses |
| 2,840 Hz | `0.025 m` | Upper practical limit for macro-trim; finer details add steep CFL penalty |

### Keep vs. Omit Rules
- **Mandatory macro-geometry ($\ge 0.05\text{ m}$)**: Cabin enclosure volume and envelope, raked windshield and rear glass, A/B/C pillar recesses, **individually separated seats** (cushion, backrest, headrest—never merged into a single solid box), center console and armrest, dashboard contour, and seated occupant bodies/heads.
- **Omit ($\lt 0.025\text{--}0.05\text{ m}$)**: Buttons, switches, HVAC vent slats, stitching, cup-holder bevels, door handles, steering-wheel spokes. Compensate omitted micro-geometry in the high-frequency GA band by assigning realistic scattering coefficients ($s \ge 0.1$; seats `0.4–0.7`; occupied zones `0.7–0.8`).

---

## 2. Core Parameter Schema (~30 Parameters)

All lengths in meters (`m`), angles in degrees (`deg`).

### 2.1 Cabin Envelope (9 parameters)
| Parameter | Symbol / Unit | Typical Range | Description |
| :--- | :--- | :--- | :--- |
| `cabin_length` | `m` | `1.70 – 3.40` | Longitudinal interior length (firewall to rear glass / cargo wall) |
| `cabin_width_shoulder` | `m` | `1.30 – 1.65` | Interior width at shoulder height |
| `cabin_width_roof` | `m` | `1.05 – 1.40` | Interior width at headliner (controls tumblehome / side glass tilt) |
| `cabin_height` | `m` | `1.08 – 1.45` | Floor pan (`Z=0`) to central headliner apex |
| `windshield_rake_deg` | `deg` | `25 – 42` | Angle of windshield from horizontal (critical for dash tweeter reflection) |
| `rear_glass_rake_deg` | `deg` | `20 – 85` | Steep (`70–85°`) for SUV/MPV/Pickup; shallow (`20–35°`) for Sedan/Coupe |
| `roof_arch_height` | `m` | `0.02 – 0.08` | Longitudinal dome height of roof panel |
| `cargo_coupled` | `bool` | `true / false` | `false` for sealed 3-box sedan/pickup; `true` for hatchback/SUV/MPV |
| `cargo_length` | `m` | `0.00 – 1.10` | Acoustically coupled rear cargo depth when `cargo_coupled=true` |

### 2.2 Seats & Interior Architecture (11 parameters)
| Parameter | Unit | Typical Range | Description |
| :--- | :--- | :--- | :--- |
| `num_rows` | `int` | `2 | 3` | Two-row (sedan/SUV/pickup) or three-row (MPV/large SUV) |
| `row1_x` | `m` | `0.75 – 1.05` | Longitudinal reference position of front seat H-point |
| `row2_x` | `m` | `1.60 – 2.05` | Longitudinal reference position of second-row H-point |
| `row3_x` | `m` | `2.40 – 2.85` | Third-row H-point (used when `num_rows=3`) |
| `seat_fore_aft_offset` | `m` (per seat) | `-0.12 – +0.12` | Individual seat slide adjustment |
| `seatback_recline_deg` | `deg` (per seat) | `18 – 32` | Backrest recline from vertical |
| `headrest_height` | `m` | `0.18 – 0.28` | Vertical height of headrest above backrest top |
| `seat_trim_type` | `enum` | `fabric | leather` | Switches seat boundary impedance model |
| `dash_depth` | `m` | `0.45 – 0.70` | Longitudinal intrusion of dashboard from firewall |
| `console_width` / `console_height` | `m` | `0.18–0.32` / `0.25–0.45` | Center console & armrest divider dimensions |
| `pillar_width` | `m` | `0.08 – 0.14` | A/B-pillar structural recess width |

### 2.3 Occupants & Arbitrary Acoustic Devices (10 parameters)
| Parameter | Unit | Typical Range | Description |
| :--- | :--- | :--- | :--- |
| `occupant_mask` | `list[bool]` | per seat | Presence of driver and passengers |
| `occupant_stature` | `m` | `1.55 – 1.90` | Scales seated torso height, shoulder width, and mouth elevation |
| `head_yaw_deg` / `head_pitch_deg` | `deg` | `-45..+45` / `-20..+20` | Talker head orientation for directional speech radiation |
| `speaker_layout` | `preset | list` | `4ch | 6ch | 8ch | 12ch` | Door woofers, dash tweeters, rear door/deck, optional headrest speakers |
| `mic_array_layout` | `preset | list` | `2ch | 4ch | 6ch | 8ch` | Overhead console, mirror, A-pillar, or seat-zone mic arrays |
| `arbitrary_devices` | `list[DeviceSpec]` | 0–N devices | Unspecified devices (dash mount phone, handheld, console/lap) with 6DoF pose |

---

## 3. Six Canonical Vehicle Presets

| Preset ID | Cabin Vol (approx.) | `num_rows` | `cargo_coupled` | `rear_glass_rake_deg` | Typical Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sedan` | `2.6 – 3.3 m³` | 2 | `false` | `25 – 32°` | Standard passenger car baseline |
| `hatchback` | `2.4 – 3.0 m³` | 2 | `true` | `45 – 60°` | Compact ICE/EV hatchbacks |
| `suv` | `3.2 – 4.2 m³` | 2 | `true` | `60 – 75°` | Mid-size 5-seat SUV |
| `mpv_3row` | `4.5 – 6.0 m³` | 3 | `true` | `75 – 85°` | 7/8-seat minivan (aligns with `In-Car McVAMPIRE`) |
| `pickup` | `2.5 – 3.2 m³` | 2 | `false` | `82 – 88°` | Crew-cab pickup (vertical rear glass reflection) |
| `coupe` | `1.9 – 2.5 m³` | 2 | `false` | `20 – 26°` | Low roofline, steep windshield, compact rear zone |

---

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

---

## 5. Automated Watertightness Verification Gate

Before any generated mesh enters a solver, the geometry test suite must assert:
- `is_watertight == True` (zero boundary/open edges, zero non-manifold edges).
- Consistent inward-facing normals pointing into the air cavity.
- Positive enclosed air volume within expected bounds ($1.5\text{ m}^3 \le V \le 7.0\text{ m}^3$).
- Every triangle carries a valid tag from Section 4.
