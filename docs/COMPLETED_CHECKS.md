# Completed checks

Find an experiment by topic. Follow the linked specification or study for its inputs, method and limits. The [script index](../scripts/README.md) lists active tools and archived experiments. The [roadmap](ROADMAP.md#current-milestone) tracks open questions and acceptance checks.

| Area | Checks |
| --- | --- |
| Project setup | [Engineering conventions and specifications](#project-setup) |
| Cabin geometry | [Presets and variations](#cabin-generation-and-seeded-variations) · [Dimensions and clearance](#vehicle-dimensions-registration-and-device-clearance) |
| Materials and calibration | [Models and sampling](#surface-models-and-sampling) · [Linings and carpet](#linings-rear-loads-and-carpet-mountings) · [Seats and clothing](#seats-coverings-and-clothing) · [Measurement and fitting](#material-profiles-measurement-and-fitting) · [Measured responses](#measured-responses-arrival-times-and-calibration) |
| Simulation | [Wave simulation](#storage-boundary-fitting-and-wave-simulation) · [Modes and predictions](#wave-grids-modes-and-microphone-predictions) · [Rays and early paths](#ray-tracing-directivity-and-early-paths) · [Hybrid arrays](#crossover-and-hybrid-arrays) |
| Rendering and speech | [Layouts and playback](#channel-layouts-device-placement-and-playback) · [Directional rendering](#directional-rendering-and-reflection-orders) · [Noise and echo cancellation](#noise-nonlinear-playback-and-adaptive-echo-cancellation) · [Beamforming and speech](#beamforming-speech-benchmarks-and-spoken-digits) |

## Project setup

<details>
<summary>v0.1 — Foundation & governance (4 checks)</summary>

- [x] Repository setup, MIT license, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, GitHub issue/PR templates
- [x] `AGENTS.md` engineering manual, coordinate conventions, and license hygiene policy
- [x] `docs/PROBLEM_STATEMENT.md`, `docs/ARCHITECTURE.md`, `docs/context/ECOSYSTEM_SURVEY.md`, and `ADR-0001`
- [x] Initial specifications: `docs/specs/parametric_cabin_spec.md` and `docs/specs/material_impedance_spec.md`

</details>

## Cabin geometry

### Cabin generation and seeded variations

<details>
<summary>v0.1 — Parametric shells, interiors, seats & occupants (14 checks)</summary>

- [x] Validate the JSON envelope subset of `CabinSpec` with units, cargo consistency and a configurable sound speed for the feature floor
- [x] Configure a CPU-only [check workflow](../.github/workflows/checks.yml) for the synthetic sedan example, pytest and Ruff
- [x] Generate and verify the empty sedan shell ([#2](https://github.com/KasenDing/CabinRIR/issues/2)). [Tests](../tests/test_shell.py) check the mesh, tag coverage, parameter changes and repeat builds.
- [x] Validate interior, occupant and transducer layouts in JSON and optional YAML ([#3](https://github.com/KasenDing/CabinRIR/issues/3)). [Layout tests](../tests/test_layouts.py) and [YAML tests](../tests/test_yaml.py) cover round trips and invalid inputs.
- [x] Build [empty shells](specs/parametric_cabin_spec.md#empty-cabin-shells) for all six presets and check sealed and coupled cargo volumes ([#10](https://github.com/KasenDing/CabinRIR/issues/10)).
- [x] Build a dashboard and center console for all six layouts. [Interior tests](../tests/test_interior.py) check displaced air, tagged surface areas, a separate Boolean cut and 100 seeded variations in trim dimensions.
- [x] Fit individual cushions, reclining backrests and headrests ([#11](https://github.com/KasenDing/CabinRIR/issues/11)). [Seat tests](../tests/test_seats.py) check clearance, displacement, tags and 100 seeded variations across six layouts.
- [x] Add [optional B-pillar trim](specs/parametric_cabin_spec.md#optional-b-pillar-trim) between the first two rows. Check displaced air, material areas and clearance to seats and occupants on six presets ([#161](https://github.com/KasenDing/CabinRIR/issues/161)).
- [x] Add [A-pillar trim](specs/parametric_cabin_spec.md#optional-a-pillar-trim) at both windshield corners. Check the effect on microphone clearance and the hybrid array ([#168](https://github.com/KasenDing/CabinRIR/issues/168)).
- [x] Close the rear glass corners with [optional pillar trim](specs/parametric_cabin_spec.md#optional-rear-pillar-trim). Verify the underside of the cut, glass, seats and nearby devices ([#171](https://github.com/KasenDing/CabinRIR/issues/171)).
- [x] Fit [seated torsos and heads](specs/parametric_cabin_spec.md#seated-occupants) by seat mask, stature, yaw and pitch for geometric occlusion ([#11](https://github.com/KasenDing/CabinRIR/issues/11)).
- [x] Ship [six complete layouts](../configs/vehicles) and retain the [minimal sedan](../configs/examples/sedan_envelope.json) with an identical empty mesh ([#104](https://github.com/KasenDing/CabinRIR/issues/104)). Run validation and mesh generation in CI.
- [x] Verify empty shells across [100 seeded variations](../tests/test_shell.py) near the six presets. The sweep varies length, height, both glass angles and coupled cargo depth.
- [x] Check [100 occupied configurations](../tests/test_occupants.py) across six layouts, including masks spanning three rows, head rotation, exposed tags and mesh quality.

</details>

### Vehicle dimensions, registration and device clearance

<details>
<summary>v0.1 — CCSA Camry, GM references & McVAMPIRE clearance (18 checks)</summary>

- [x] Check [Camry v5a usage notes, axes, scale and front headrest spans](context/VEHICLE_CHECKS.md#front-headrests-in-the-camry). The synthetic sedan leaves a 33 mm wider projected gap ([#356](https://github.com/KasenDing/CabinRIR/issues/356)).
- [x] Compare [net foam volume and box displacement](context/VEHICLE_CHECKS.md#does-matching-width-also-match-volume). Matching the Camry widths increases the sedan's excess volume per headrest from 6.94% to about 50% ([#396](https://github.com/KasenDing/CabinRIR/issues/396)).
- [x] Compare the [windshield chord and floor coverage](context/VEHICLE_CHECKS.md#does-the-front-floor-reach-the-windshield-base). The front floor starts at least 158 mm behind the lower glass edge ([#362](https://github.com/KasenDing/CabinRIR/issues/362)).
- [x] Compare [front headrest positions](context/VEHICLE_CHECKS.md#how-far-behind-the-glass-are-the-front-headrests) relative to the lower glass ([#462](https://github.com/KasenDing/CabinRIR/issues/462)). Both [dashboard projections](context/VEHICLE_CHECKS.md#does-the-dashboard-change-the-headrest-comparison) shift the reference by more than the 30 mm shortfall ([#516](https://github.com/KasenDing/CabinRIR/issues/516)).
- [x] Measure [roof and floor sections](context/VEHICLE_CHECKS.md#how-much-space-separates-the-roof-and-front-floor) at matched stations. Check the tunnel rise, roof members and missing intersections. Distinguish [local carpet supports](context/MATERIAL_CHECKS.md#is-the-carpet-a-fixed-distance-above-the-floor) from a constant trim offset ([#368](https://github.com/KasenDing/CabinRIR/issues/368)).
- [x] Trace [two paths from the cabin to the exterior](context/VEHICLE_CHECKS.md#does-the-camry-mesh-enclose-passenger-air) through the Camry reference geometry. Each clears a 30 mm square through the front floor ([#430](https://github.com/KasenDing/CabinRIR/issues/430)).
- [x] Locate [Camry v5a cabin-facing surfaces, interior foam solids, explicit floor/shelf/firewall/bulkhead closures, and comparable closed air volumes](context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes) (`--camry ZIP --cavity`). The synthetic sedan matches the unlined-roof/bare-floor Camry structural reference within −2.91% empty (`3.5383` vs `3.6445 ± 0.0616 m³`), −9.97% fixed trim with open footwells (−4.40% without footwells), and −2.46% seated unoccupied (`2.7504` vs `2.8196 ± 0.0709 m³`); occupied reference volume is unavailable in v5a (lumped dummy masses only) ([#15](https://github.com/KasenDing/CabinRIR/issues/15)).
- [x] Vary [headrest widths and seat spacing independently](context/VEHICLE_CHECKS.md#which-direct-paths-cross-a-wider-headrest). Wider front headrests block the same three direct paths at both spacings in the synthetic sedan ([#358](https://github.com/KasenDing/CabinRIR/issues/358)).
- [x] Compare [published dimensions, channel counts and synthetic volumes](context/VEHICLE_CHECKS.md) with a reproducible offline command. The measurement and simulation channel counts differ. The pickup [row spacing](context/VEHICLE_CHECKS.md#crew-cab-row-spacing) is 34 mm shorter than the GM crew cab reference.
- [x] Test [three-row seat spacing](context/VEHICLE_CHECKS.md#three-row-seat-spacing-and-headrest-clearance) at fixed volume and device positions. Two mouth paths change visibility between 24 and 25 mm of second-row slide ([#262](https://github.com/KasenDing/CabinRIR/issues/262)).
- [x] [Check front and rear glass projections](context/VEHICLE_CHECKS.md#gm-ux-van-glass-projections) on the occupied MPV against the GM U/X van. The rear pillar cut can match the drawn width. The panes still share a height ([#214](https://github.com/KasenDing/CabinRIR/issues/214)).
- [x] Support [lateral seat centers](specs/parametric_cabin_spec.md#individual-seats) in occupant order. Check both [crew cab spans](context/VEHICLE_CHECKS.md#crew-cab-seat-centers) against the GM drawings and compare early paths with fixed transducers ([#131](https://github.com/KasenDing/CabinRIR/issues/131)).
- [x] Screen [measured point spans](context/VEHICLE_CHECKS.md#check-point-spans-before-registration) before registration. LS3 and LS4 span 1.65 m across the cabin, exceeding the MPV box width by 0.05 m ([#15](https://github.com/KasenDing/CabinRIR/issues/15)). The [mouth center check](context/VEHICLE_CHECKS.md#can-the-mouth-centers-align-with-the-headrests) also rules out aligning both second-row outer centers with the preset headrest spans ([#286](https://github.com/KasenDing/CabinRIR/issues/286)).
- [x] [Register a device and its local axes](context/VEHICLE_CHECKS.md#register-a-device-with-local-microphone-offsets). Verify both capsule positions and their responses alongside the installed pair ([#197](https://github.com/KasenDing/CabinRIR/issues/197)).
- [x] [Bound displacement from survey landmark spacing](context/VEHICLE_CHECKS.md#how-far-can-a-device-move-if-the-landmarks-barely-move) ([#378](https://github.com/KasenDing/CabinRIR/issues/378)). [Check which direct paths stay clear or blocked](context/VEHICLE_CHECKS.md#which-direct-paths-need-another-position-check) under these bounds in the seated MPV ([#380](https://github.com/KasenDing/CabinRIR/issues/380)).
- [x] [Register device coordinates from paired landmarks](context/VEHICLE_CHECKS.md#register-a-survey-from-paired-landmarks) with one rotation and translation. Check a withheld point and retain placement conflicts in the occupied cabin ([#190](https://github.com/KasenDing/CabinRIR/issues/190)).
- [x] Report [signed distances and nearest tags](specs/parametric_cabin_spec.md#inspect-device-positions) for all [six measured speakers and 14 microphones](context/VEHICLE_CHECKS.md#locate-the-built-in-speakers-and-microphones) under two common translations ([#177](https://github.com/KasenDing/CabinRIR/issues/177)).
- [x] Check all [88 measured mouth positions and 14 microphones](context/VEHICLE_CHECKS.md#check-all-mouth-positions-against-the-wave-grid) in the seated MPV. Report the channels failing wave clearance at three heights and six grids ([#97](https://github.com/KasenDing/CabinRIR/issues/97)).

</details>

## Materials and calibration

### Surface models and sampling

<details>
<summary>v0.1 — Causal impedance models, defaults & SI-bounded sampling (9 checks)</summary>

- [x] Implement rigid-backed Miki and JCA layers and constant resistive boundaries. [Tests](../tests/test_materials.py) cover complex reference values, the open Miki interval (0.01 < *f* / σ < 1.00) and passivity.
- [x] Test [frozen single-layer fits](context/TUBE_IMPEDANCE.md#can-the-fitted-layers-predict-a-stack) against a stacked tube sweep and a [double-thickness automotive trim](context/MATERIAL_CHECKS.md#two-commercial-automotive-trims). Separate the layer-order and discrete boundary errors ([#276](https://github.com/KasenDing/CabinRIR/issues/276)).
- [x] Sample intact constructions from explicit candidate profiles. [Tests](../tests/test_material_randomizer.py) check seven draws per seed, both seat options, passivity, provenance and exact replay for 100 seeds ([#7](https://github.com/KasenDing/CabinRIR/issues/7)). [Check SI limits](specs/material_impedance_spec.md#check-limits-for-one-experiment) on every candidate before the draw ([#249](https://github.com/KasenDing/CabinRIR/issues/249)).
- [x] [Check parameter combinations](specs/material_impedance_spec.md#check-parameters-from-the-same-specimen) before sampling. Keep the 16 reported polyester pairs and reject 240 unreported combinations that pass individual limits ([#438](https://github.com/KasenDing/CabinRIR/issues/438)).
- [x] [Keep matched trim together](specs/material_impedance_spec.md#keep-matched-trim-together) ([#392](https://github.com/KasenDing/CabinRIR/issues/392)) or [choose candidates by zone](specs/material_impedance_spec.md#reproduce-a-controlled-draw) ([#492](https://github.com/KasenDing/CabinRIR/issues/492)). Replay the occupied array and check all 15 carpet and clothing pairs across 100 seeds.
- [x] [Save a material draw](specs/material_impedance_spec.md#save-a-draw-for-an-array) on a supplied grid and replay it through an occupied array. Check which paths respond to three carpet prototypes ([#139](https://github.com/KasenDing/CabinRIR/issues/139)). Reject repeated design bands and ray rates before checking, sampling or rendering ([#428](https://github.com/KasenDing/CabinRIR/issues/428)).
- [x] Check [declared source frequencies](specs/material_impedance_spec.md#declared-source-frequencies) before sampling, fitting wave boundaries or evaluating ray and early responses. Preserve each limit through JSON and HDF5 ([#7](https://github.com/KasenDing/CabinRIR/issues/7)).
- [x] Publish the literature-sourced seven-zone default profile ([`default_automotive_materials.json`](../configs/materials/default_automotive_materials.json), 500–2000 Hz common band) and [compare carpet and headliner predictions against Pyzik (2016) and Aretz (2012)](context/MATERIAL_CHECKS.md#sourced-default-profile-versus-in-car-readings). [Tests](../tests/test_default_automotive_materials.py) verify schema, primary-source provenance, absorption trends, CLI validation and PFFDTD passive boundary fitting at normal and oblique incidence ([#4](https://github.com/KasenDing/CabinRIR/issues/4)).
- [x] Publish the [literature-sourced seven-zone candidate population](specs/material_impedance_spec.md#4-sampling-material-profiles) (`automotive_material_bounds`, 3,240 combinations over 500–2000 Hz) and verify across 200 seeds that all sampled SI parameters stay within `AUTOMOTIVE_SI_LIMITS`, preserve `AUTOMOTIVE_ALLOWED_COMBINATIONS`, maintain passivity and reject out-of-bounds or cross-specimen inputs ([#7](https://github.com/KasenDing/CabinRIR/issues/7)).

</details>

### Linings, rear loads and carpet mountings

<details>
<summary>v0.1 — Layered porous stacks, cavities & incidence checks (26 checks)</summary>

- [x] [Compare seat, roof and floor models together](context/MATERIAL_CHECKS.md#can-we-add-the-effects-of-changing-three-surfaces) across reflection orders ([#372](https://github.com/KasenDing/CabinRIR/issues/372)). Test [fixed trim](context/EARLY_WINDOWS.md#do-the-three-trim-changes-improve-the-microphone-response) ([#376](https://github.com/KasenDing/CabinRIR/issues/376)) or [two saved profiles](context/EARLY_WINDOWS.md#compare-two-saved-material-profiles) ([#490](https://github.com/KasenDing/CabinRIR/issues/490)) against direct sound on the measured minivan array.
- [x] Compare [two JCAL fits for the same panel, headliner and floor constructions and a measured jute felt spectrum](context/MATERIAL_CHECKS.md) with the illustrative assumptions.
- [x] Check [ordered porous layers and a rear air gap](specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap) against independent interface equations and retain layer order through sampling and wave export. Compare [the fitted foam, 70 mm numerical case and six simulated layer orders](context/MATERIAL_CHECKS.md#layer-order-in-automotive-absorbers) with the cited sources ([#59](https://github.com/KasenDing/CabinRIR/issues/59)).
- [x] [Terminate a porous stack at a measured load](specs/material_impedance_spec.md#specify-the-load-behind-a-lining). Check the [placement of a 20 mm air space](context/TUBE_IMPEDANCE.md#where-does-the-rear-load-start) using separate tube sweeps and compare with the assembled stack ([#312](https://github.com/KasenDing/CabinRIR/issues/312)).
- [x] [Test measured reflection behind fixed front layers](specs/material_impedance_spec.md#can-changing-the-backing-explain-the-sweep). Check the [effect of discarding phase on stack 41](context/TUBE_IMPEDANCE.md#can-a-passive-backing-rescue-the-reversed-order) with both layer orders ([#352](https://github.com/KasenDing/CabinRIR/issues/352)).
- [x] Check [rear air gaps against installed roof and floor readings](context/MATERIAL_CHECKS.md#can-a-rear-air-gap-explain-the-installed-readings). At 1 kHz the example roof misses the nominal complex reflection by at least 0.132 over all rigid-backed air gaps ([#400](https://github.com/KasenDing/CabinRIR/issues/400)).
- [x] Check [one cavity across a sweep](specs/material_impedance_spec.md#can-one-rear-gap-explain-the-whole-sweep). Compare the shared depth with independent frequency choices on carpet absorption and complex tube reflections ([#412](https://github.com/KasenDing/CabinRIR/issues/412)).
- [x] [Bound the absorption of a four-layer headliner](context/MATERIAL_CHECKS.md#can-a-different-backing-recover-the-headliner-peak) for any passive load behind the screen. Check which measured points remain out of reach before fitting the support ([#350](https://github.com/KasenDing/CabinRIR/issues/350)).
- [x] Check [a compressed PET roof with six rear cavities](context/MATERIAL_CHECKS.md#a-pet-board-under-a-double-roof) against normal-incidence data. Distinguish the effective cavity and ear-level noise changes in the installed tractor roof ([#145](https://github.com/KasenDing/CabinRIR/issues/145)).
- [x] Compare layer order and equivalent flow resistance for a [PET headliner](context/MATERIAL_CHECKS.md#can-one-layer-represent-a-two-layer-pet-headliner) ([#360](https://github.com/KasenDing/CabinRIR/issues/360)). [Inspect frequency limits](specs/material_impedance_spec.md#check-a-profile-before-simulation) before using a [whole assembly reading](context/MATERIAL_CHECKS.md#can-a-whole-headliner-supply-one-miki-input) ([#486](https://github.com/KasenDing/CabinRIR/issues/486)).
- [x] Swap a [resistive screen and foam](context/MATERIAL_CHECKS.md#which-side-of-the-foam-holds-the-screen) under a headliner face and compare with tube measurements ([#470](https://github.com/KasenDing/CabinRIR/issues/470)).
- [x] Keep [air between two absorbers](specs/material_impedance_spec.md#place-air-between-layers) in an ordered stack. Compare [moving the space to the wall](context/MATERIAL_CHECKS.md#can-an-internal-air-space-move-to-the-wall) at fixed total thickness ([#370](https://github.com/KasenDing/CabinRIR/issues/370)).
- [x] Compare [reflection phase across four polyester mountings](context/MATERIAL_CHECKS.md#polyester-reflection-phase-with-a-rear-cavity) using absorption-fitted parameters and a four-microphone characterization ([#166](https://github.com/KasenDing/CabinRIR/issues/166)).
- [x] Compare [in-car floor and roof readings](context/MATERIAL_CHECKS.md#passenger-car-floor-and-roof-measurements) with the example across octave bands and check the limits of transferring tube impedance to the car ([#207](https://github.com/KasenDing/CabinRIR/issues/207)). Check [assembled roof, door and dashboard absorption](context/MATERIAL_CHECKS.md#assembled-roof-doors-and-dashboard) in the diffuse field separately ([#238](https://github.com/KasenDing/CabinRIR/issues/238)).
- [x] Check how incidence affects [roof, seat and window absorption](context/MATERIAL_CHECKS.md#can-the-angle-of-incidence-explain-the-in-car-absorption) and test a [limited angle range for the dashboard, cushion and headrest](context/MATERIAL_CHECKS.md#can-incidence-explain-the-dashboard-trend) in another car ([#484](https://github.com/KasenDing/CabinRIR/issues/484)).
- [x] Compare [two commercial automotive trim fits](context/MATERIAL_CHECKS.md#two-commercial-automotive-trims) with tube absorption and check both reaction models against a separate chamber test for the polyfelt.
- [x] Compare local and extended reaction for [two automotive pads](context/MATERIAL_CHECKS.md#diffuse-absorption-of-automotive-pads) and [three surfaces in an occupied hatchback](specs/material_impedance_spec.md#does-extended-reaction-always-increase-the-total) under diffuse incidence ([#402](https://github.com/KasenDing/CabinRIR/issues/402)).
- [x] [Sample whole octaves and third octaves](specs/material_impedance_spec.md#check-an-octave-or-third-octave) and compare [two trim mats in a tube and a chamber](context/MATERIAL_CHECKS.md#do-the-same-mats-match-both-tube-and-chamber-readings) ([#476](https://github.com/KasenDing/CabinRIR/issues/476)).
- [x] [Check both sliding roof cover states](context/MATERIAL_CHECKS.md#can-a-different-backing-explain-both-roof-cover-states) against band absorption limits for a fixed lining on any passive backing ([#480](https://github.com/KasenDing/CabinRIR/issues/480)).
- [x] Check [three compressed carpet prototypes at two mountings](context/MATERIAL_CHECKS.md#compressed-carpets-with-and-without-a-rear-cavity) against independent tube readings. Verify the fixed gaps, specimen inputs and source bands across 100 seeds per mounting ([#91](https://github.com/KasenDing/CabinRIR/issues/91)).
- [x] Place an [airtight barrier inside a porous stack](specs/material_impedance_spec.md#put-a-barrier-behind-the-exposed-layer) and check the [effect of its position](context/MATERIAL_CHECKS.md#where-does-the-heavy-layer-go) using a published floor layout and illustrative fluid properties ([#260](https://github.com/KasenDing/CabinRIR/issues/260)).
- [x] Trace [foam and sheet inputs](context/MATERIAL_CHECKS.md#which-foam-properties-belong-to-the-floor-model) and [replay the air conditions](specs/material_impedance_spec.md#replay-the-air-conditions) from a material check in an early array ([#474](https://github.com/KasenDing/CabinRIR/issues/474)).
- [x] Compare [mass-law transmission with laminated glass measurements](context/MATERIAL_CHECKS.md#when-does-the-heavier-pane-transmit-more-sound) and trace early windshield reflections ([#472](https://github.com/KasenDing/CabinRIR/issues/472)).
- [x] Check [oblique plane-wave reflection](context/MATERIAL_CHECKS.md#does-the-incidence-angle-matter) against local reaction for three carpet models and two mountings. At 60° the 30 mm cavity increases the largest complex reflection difference for every carpet ([#258](https://github.com/KasenDing/CabinRIR/issues/258)).
- [x] Check [four carpet installation pairs](context/MATERIAL_CHECKS.md#how-much-does-installing-carpet-change-the-level) on one vehicle body. Separate the effects of other trim, level rounding and mechanical excitation ([#281](https://github.com/KasenDing/CabinRIR/issues/281)).
- [x] Compare [paired changes in tube absorption](context/MATERIAL_CHECKS.md#how-much-does-a-rear-cavity-change-absorption) with the model. Separate the effects of [rear cavity and carpet choice](specs/material_impedance_spec.md#separate-the-backing-from-the-carpet) on the occupied array ([#144](https://github.com/KasenDing/CabinRIR/issues/144)).

</details>

### Seats, coverings and clothing

<details>
<summary>v0.1 — Membranes, woven facings & occupant layers (12 checks)</summary>

- [x] Compare [fabric and leather in two measured sedans](context/MATERIAL_CHECKS.md#can-seat-area-explain-the-sedan-trim-difference) with both seat models on the same synthetic geometry. Check whether changing the exposed area alone explains the difference ([#436](https://github.com/KasenDing/CabinRIR/issues/436)).
- [x] Test passivity and absorption with the [limp membrane model](specs/material_impedance_spec.md#35-impervious-limp-membrane-over-a-porous-layer) over Miki and JCA backings.
- [x] Trace [synthetic leather facing mass](context/MATERIAL_CHECKS.md#automotive-synthetic-leather) separately from the cushion and retain both sources through sampling.
- [x] Check [a moving textile over foam](context/MATERIAL_CHECKS.md#woven-fabric-on-recycled-foam) against two tube specimens ([#40](https://github.com/KasenDing/CabinRIR/issues/40)). Compare motion with the [stationary limit](specs/material_impedance_spec.md#stationary-resistive-facing) by [predicting 80 covered sweeps](context/TUBE_IMPEDANCE.md#can-a-bare-backing-predict-a-covered-surface) from separate sheet and backing tests ([#302](https://github.com/KasenDing/CabinRIR/issues/302)).
- [x] Compare the [synthetic occupant layer](context/MATERIAL_CHECKS.md#scarf-airflow-and-the-occupant-layer) with the thickness and airflow resistance of a single scarf. Record which measurements are still needed for a worn garment.
- [x] Compare [25 knits and garment spacing](context/MATERIAL_CHECKS.md#worn-clothing-and-the-occupant-layer) ([#135](https://github.com/KasenDing/CabinRIR/issues/135)). [Draw paired cotton inputs](specs/material_impedance_spec.md#reproduce-a-controlled-draw) and check [mean absorption and peak frequency](context/MATERIAL_CHECKS.md#can-the-mean-hide-a-misplaced-peak) at fixed gaps ([#488](https://github.com/KasenDing/CabinRIR/issues/488)).
- [x] Compare [eight passenger arrangements](context/MATERIAL_CHECKS.md#what-changes-when-passengers-switch-seats) with measured left and right ear level ranges. Check the effect of removing body reflections while preserving blockage ([#384](https://github.com/KasenDing/CabinRIR/issues/384)).
- [x] Reproduce [two air-backed sheet tests](context/MATERIAL_CHECKS.md#does-the-sheet-move-in-the-tube) with the [profile models](specs/material_impedance_spec.md#textile-over-a-rigid-air-gap). Check which array paths change when the textile can move ([#354](https://github.com/KasenDing/CabinRIR/issues/354)).
- [x] Compare [equivalent absorption by exposed area](context/MATERIAL_CHECKS.md#how-seat-trim-changes-the-hatchback-estimate) for both seat coverings with and without the driver. Verify the diffuse estimate by analytical and numerical integration. Compare [four depths with one uniform layer of equal volume](specs/material_impedance_spec.md#does-mean-thickness-preserve-absorption) ([#498](https://github.com/KasenDing/CabinRIR/issues/498)).
- [x] [Fit an entire leather seat assembly](specs/material_impedance_spec.md#fit-a-complete-leather-seat) from complex impedance. Preserve the source and band through sampling and wave export ([#196](https://github.com/KasenDing/CabinRIR/issues/196)).
- [x] Check [two automotive seat cutouts](context/MATERIAL_CHECKS.md#automotive-seat-cutouts) against tube data and [compare installed seat regions](context/MATERIAL_CHECKS.md#can-one-boundary-describe-an-installed-leather-seat). Support [sealed and permeable moving covers](specs/material_impedance_spec.md#fit-a-complete-leather-seat) without assigning one to every leather seat ([#307](https://github.com/KasenDing/CabinRIR/issues/307)).
- [x] Allow propagation along a porous backing under a thin cover. [Check both seat cutouts](context/MATERIAL_CHECKS.md#does-propagation-inside-the-seat-change-the-array) at two sample rates with the same paths and swapped endpoints ([#309](https://github.com/KasenDing/CabinRIR/issues/309)).

</details>

### Material profiles, measurement and fitting

<details>
<summary>v0.1 — Tube impedance sweeps, repeats & passive fitting (21 checks)</summary>

- [x] [Check a carpet against normal absorption intervals](specs/material_impedance_spec.md#check-normal-absorption-intervals). Compare the lower bound with [42 complex repeat sweeps](context/TUBE_IMPEDANCE.md#what-can-absorption-alone-rule-out) and identify a failure missed without phase ([#386](https://github.com/KasenDing/CabinRIR/issues/386)).
- [x] [Compare absorption intervals before fitting](specs/material_impedance_spec.md#compare-absorption-intervals-before-fitting). Check [three headliner laminates](context/MATERIAL_CHECKS.md#can-three-laminates-share-one-response) and identify [a repeat conflict hidden by phase loss](context/TUBE_IMPEDANCE.md#which-repeat-conflict-needs-phase) across 21 tube assemblies ([#434](https://github.com/KasenDing/CabinRIR/issues/434)).
- [x] Validate every [surface tag](specs/parametric_cabin_spec.md#4-semantic-surface-tags-mandatory-export-contract), including both seat trim options. Reject missing tags, invalid model inputs, unresolved references and scattering outside [0.1, 1].
- [x] Check [CPU frequency coverage](specs/cpu_ray_tracing.md#using-a-material-profile) and retain sources in HDF5 ([#27](https://github.com/KasenDing/CabinRIR/issues/27)). [Trace configured arrays](specs/cpu_ray_tracing.md#trace-the-configured-array) with synthetic materials at both rates ([#444](https://github.com/KasenDing/CabinRIR/issues/444)).
- [x] [Check a constant scattering fraction](specs/material_impedance_spec.md#check-a-scattering-fraction-against-paired-losses) against paired losses. Identify conflicting bands on a [corrugated surface](context/MATERIAL_CHECKS.md#can-one-scattering-fraction-cover-the-band) without changing vehicle defaults ([#336](https://github.com/KasenDing/CabinRIR/issues/336)).
- [x] [Compare a local complex impedance sweep](specs/material_impedance_spec.md#compare-a-profile-with-a-local-sweep) without fitting. Test [two backings on the same specimen](context/TUBE_IMPEDANCE.md#check-the-backing-with-the-same-fitted-model) on 152 common frequencies ([#186](https://github.com/KasenDing/CabinRIR/issues/186)).
- [x] Read [paired pressure and normal velocity](specs/material_impedance_spec.md#read-paired-pressure-and-velocity) directly through comparison, fitting and repeat checks. Test a one-sample timing error and retain the original file digests ([#404](https://github.com/KasenDing/CabinRIR/issues/404)).
- [x] [Vary source and probe heights](context/MATERIAL_CHECKS.md#how-do-source-and-probe-heights-affect-reflection) over a single surface and compare plane and spherical image estimates against its known reflection ([#424](https://github.com/KasenDing/CabinRIR/issues/424)).
- [x] Recover face impedance from [two tube microphones](specs/material_impedance_spec.md#read-a-two-microphone-tube-transfer) and check the reference distance against [90 recorded sweeps](context/TUBE_IMPEDANCE.md#which-microphone-is-closest-to-the-sample) ([#416](https://github.com/KasenDing/CabinRIR/issues/416)).
- [x] [Reject rescaled copies](context/TUBE_IMPEDANCE.md#does-changing-the-drive-count-as-a-repeat) before accepting a repeat. Check that removing front air preserves a purely resistive load through fitting ([#420](https://github.com/KasenDing/CabinRIR/issues/420)).
- [x] [Inspect one surface at normal incidence](specs/material_impedance_spec.md#inspect-one-surface-at-normal-incidence) with its mounting assumptions. Distinguish [dashboard transmission from reflection](context/MATERIAL_CHECKS.md#dashboard-transmission-and-reflection) before calibration ([#176](https://github.com/KasenDing/CabinRIR/issues/176)).
- [x] [Check a complete material profile](specs/material_impedance_spec.md#check-a-profile-before-simulation) before installing a solver. Distinguish unsupported models, declared limits and unknown bands ([#101](https://github.com/KasenDing/CabinRIR/issues/101)) across all requested frequency groups, including before sampling ([#398](https://github.com/KasenDing/CabinRIR/issues/398)).
- [x] [Save a fitted profile from a local CSV](specs/material_impedance_spec.md#save-a-fitted-profile-from-a-csv). Preserve units, measurement air, digest and budget for dimensional impedance, [normalized impedance](specs/material_impedance_spec.md#read-an-air-normalized-sweep) or [complex pressure reflection](specs/material_impedance_spec.md#read-a-complex-pressure-reflection-sweep) ([#293](https://github.com/KasenDing/CabinRIR/issues/293)). [Remove a known front air path](specs/material_impedance_spec.md#move-a-known-upstream-reference-plane-to-the-face) before comparing or fitting a face impedance ([#244](https://github.com/KasenDing/CabinRIR/issues/244)).
- [x] [Check repeats before export](specs/material_impedance_spec.md#check-a-second-measurement-before-export). Both [changed backings](context/TUBE_IMPEDANCE.md#reject-a-changed-mounting-before-export) fail. At a fixed mounting, 18 of 21 assemblies pass [both repeats](context/TUBE_IMPEDANCE.md#can-one-acquisition-predict-two-repeats) ([#294](https://github.com/KasenDing/CabinRIR/issues/294)). [Recheck a saved model](context/TUBE_IMPEDANCE.md#check-both-repeats-in-one-command) in both file orders ([#393](https://github.com/KasenDing/CabinRIR/issues/393)). Verify [acquisition records](specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) before and after export ([#448](https://github.com/KasenDing/CabinRIR/issues/448), [#468](https://github.com/KasenDing/CabinRIR/issues/468)).
- [x] [Compare repeats before fitting](specs/material_impedance_spec.md#compare-sweeps-before-fitting). Check [21 fixed mountings](context/TUBE_IMPEDANCE.md#can-any-response-meet-the-limit) jointly at normal incidence and across angles under local reaction ([#343](https://github.com/KasenDing/CabinRIR/issues/343), [#364](https://github.com/KasenDing/CabinRIR/issues/364), [#422](https://github.com/KasenDing/CabinRIR/issues/422)). Test the [worst and best peaks for one reference-plane shift](context/TUBE_IMPEDANCE.md#can-reference-plane-error-change-the-decision) on both repeats ([#382](https://github.com/KasenDing/CabinRIR/issues/382), [#442](https://github.com/KasenDing/CabinRIR/issues/442)) and check the worst peak before export ([#496](https://github.com/KasenDing/CabinRIR/issues/496)).
- [x] Reject repeated single-valued CLI options. Check how silently replacing [the reference plane](context/TUBE_IMPEDANCE.md#does-moving-the-plane-change-the-repeat-check) could change the conclusion for two of the 21 assemblies ([#432](https://github.com/KasenDing/CabinRIR/issues/432)).
- [x] [Screen narrow fitted resonances](specs/material_impedance_spec.md#check-for-missed-resonances) using only training samples. Check support for influential peaks and tails that reach either band edge ([#205](https://github.com/KasenDing/CabinRIR/issues/205), [#221](https://github.com/KasenDing/CabinRIR/issues/221), [#230](https://github.com/KasenDing/CabinRIR/issues/230)).
- [x] [Fit a passive surface to complex impedance](specs/material_impedance_spec.md#fit-a-complex-impedance-sweep), test withheld frequencies and retain the dimensional model and its band through sampling and wave export ([#123](https://github.com/KasenDing/CabinRIR/issues/123)).
- [x] [Check local reflection error over incidence angle](specs/material_impedance_spec.md#check-a-fit-at-oblique-incidence) on training, withheld and repeat sweeps. Compare the [frozen and retried fits](context/TUBE_IMPEDANCE.md#does-the-normal-fit-hold-at-other-angles) on 21 assemblies ([#326](https://github.com/KasenDing/CabinRIR/issues/326)). [Recheck a saved profile](context/TUBE_IMPEDANCE.md#check-a-saved-profile-on-a-repeat) without refitting ([#366](https://github.com/KasenDing/CabinRIR/issues/366)).
- [x] [Predict the other backing](context/TUBE_IMPEDANCE.md#predict-a-second-mounting-with-the-same-layer) from each tube specimen. Check for a search limit before treating a fitted layer as a physical bound ([#204](https://github.com/KasenDing/CabinRIR/issues/204)).
- [x] Compare [six public tube sweeps](context/TUBE_IMPEDANCE.md) with passive fits. Check for algebraic dependence and test both layer orders, air gaps and scattering matrix passivity ([#125](https://github.com/KasenDing/CabinRIR/issues/125)).

</details>

### Measured responses, arrival times and calibration

<details>
<summary>v0.2 — McVAMPIRE download, metrics & inverse checks (7 checks)</summary>

- [x] Provide an [opt-in In-Car McVAMPIRE downloader](context/IN_CAR_MCVAMPIRE.md) with resume, checksum verification and [offline tests](../tests/test_download_mcvampire.py) ([#5](https://github.com/KasenDing/CabinRIR/issues/5)).
- [x] Evaluate [multi-channel RIR metrics](specs/rir_metrics.md) on [synthetic fixtures](../tests/test_calibration_metrics.py) at 16, 24 and 48 kHz ([#5](https://github.com/KasenDing/CabinRIR/issues/5)).
- [x] Check [all 1,316 McVAMPIRE paths](context/IN_CAR_MCVAMPIRE.md#measured-results) at the published 24 kHz, including channel order, relative arrival times and fit coverage ([#29](https://github.com/KasenDing/CabinRIR/issues/29)). The [M13 polarity check](context/IN_CAR_MCVAMPIRE.md#does-m13-have-the-same-relative-polarity) also compares turned mouths, driving noise and a separate anechoic recording ([#287](https://github.com/KasenDing/CabinRIR/issues/287)).
- [x] Prototype [one-parameter inverse fitting](context/HEADLINER_FIT.md) on four measured seats and evaluate four held-out seats at three heights ([#105](https://github.com/KasenDing/CabinRIR/issues/105)). All selections hit the upper bound. Direct sound alone gives a lower held-out loss.
- [x] [Add simulated headliner paths](context/HEADLINER_FIT.md#does-adding-roof-paths-improve-the-array-prediction) with and without other reflections ([#414](https://github.com/KasenDing/CabinRIR/issues/414)). Both comparisons raise mean held-out loss at all three placements.
- [x] Check [predicted roof delays against measured peaks](context/HEADLINER_FIT.md#check-roof-arrivals-before-fitting) at 11 mouth angles per seat. Mismatched yaw controls gave comparable counts at all three placements ([#116](https://github.com/KasenDing/CabinRIR/issues/116)).
- [x] Compare [two profiles in the same passband](context/EARLY_WINDOWS.md#compare-the-seven-zone-example-with-the-measured-array) and [omit one material’s reflected paths at a time](context/EARLY_WINDOWS.md#which-reflections-change-the-loss). Keep positions, signs and the direct control fixed ([#607](https://github.com/KasenDing/CabinRIR/issues/607)).

</details>

## Simulation

### Storage, boundary fitting and wave simulation

<details>
<summary>v0.2–v0.3 — RIRTensor HDF5, PFFDTD export & CPU wave engine (12 checks)</summary>

- [x] Define the [RIRTensor HDF5 format](specs/rir_tensor.md) and verify [lossless storage](../tests/test_rir_tensor.py) at 16 and 48 kHz ([#6](https://github.com/KasenDing/CabinRIR/issues/6)).
- [x] Export [PFFDTD scenes](specs/pffdtd_scene.md) with per-material triangles and ordered point locations. Check the upstream reader at all four build steps for every preset ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).
- [x] Check [reciprocity, energy and grid sensitivity](specs/pffdtd_scene.md#run-the-cpu-reference) in the external CPU engine with synthetic resistors and a 1 kHz burst on the occupied hatchback.
- [x] Fit and export [one passive boundary](specs/pffdtd_boundary.md) at the actual time step. Check the complex reflection against the physical model and the discrete state updates ([#37](https://github.com/KasenDing/CabinRIR/issues/37)).
- [x] [Preserve passive resonances on the wave clock](specs/pffdtd_boundary.md#when-the-search-misses-a-resonance) when refitting misses the budget. Compare six clocks with a complete tube specimen and recheck the original sweep ([#332](https://github.com/KasenDing/CabinRIR/issues/332)).
- [x] [Check local reflection error over incidence angle](specs/pffdtd_boundary.md#check-oblique-incidence) on six wave clocks. Test the optional refit on an occupied hatchback with leather seats ([#277](https://github.com/KasenDing/CabinRIR/issues/277)).
- [x] [Recover the discrete boundaries from hybrid HDF5](specs/pffdtd_boundary.md#recover-the-actual-fits-from-a-hybrid-response) and check their errors against the continuous profile without refitting ([#198](https://github.com/KasenDing/CabinRIR/issues/198)).
- [x] [Check oblique wave reflection in hybrid runs](specs/crossover.md#check-wave-boundaries-at-oblique-incidence) and preserve the error scope per surface in HDF5 ([#390](https://github.com/KasenDing/CabinRIR/issues/390)).
- [x] Assign [fitted profile boundaries](specs/pffdtd_scene.md#run-with-a-fitted-profile) by exposed tag and verify the loaded coefficients, reciprocal paths and energy on the occupied hatchback in the external CPU engine.
- [x] Compare the [compiled double-precision CPU engine](specs/pffdtd_scene.md#compare-the-compiled-cpu-engine) with Python at every interpolation corner and microphone on Cartesian and folded FCC grids for both boundary profiles ([#119](https://github.com/KasenDing/CabinRIR/issues/119)).
- [x] Run [omnidirectional point batches](specs/pffdtd_scene.md#run-omnidirectional-point-batches) on verified shells in the isolated CPU engine. Check energy and all six reciprocal paths on an occupied hatchback and compare the direct burst with free-field propagation in an empty sedan ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).
- [x] Generate [400–1800 Hz wave responses](specs/pffdtd_scene.md#run-a-band-limited-impulse) with explicit latency. Verify impulse scaling and timing at 16 and 48 kHz, post-drive energy and reciprocal paths ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).

</details>

### Wave grids, modes and microphone predictions

<details>
<summary>v0.3 — Dispersion, rigid modes & low-frequency field prediction (19 checks)</summary>

- [x] Separate [plane-wave dispersion and point interpolation](specs/wave_grid.md) for three directions and 49 overlap frequencies on both grids at 8, 10 and 12 PPW. Verify the [first two CPU updates and microphone readout](specs/wave_grid.md#verify-the-cpu-updates) at fixed sedan points ([#65](https://github.com/KasenDing/CabinRIR/issues/65)).
- [x] Inspect [wave-grid clearance](specs/pffdtd_scene.md#check-point-clearance-offline) offline and identify offending physical channels before launching the CPU solver ([#76](https://github.com/KasenDing/CabinRIR/issues/76)).
- [x] Check [directional probe clearance](specs/pffdtd_scene.md#check-the-configured-gradient-probes) on six occupied presets using the actual Cartesian link directions. Verify all hatchback probes with two burst drives ([#330](https://github.com/KasenDing/CabinRIR/issues/330)).
- [x] [Move both endpoints together](specs/wave_grid.md#move-both-endpoints-within-a-cell) on two Cartesian grids. Compare direct wave transfer to the exact point and trilinear corner references without a delay fit ([#181](https://github.com/KasenDing/CabinRIR/issues/181)).
- [x] Check [free-field spreading and phase](specs/wave_grid.md#check-spherical-spreading) at the native clock across 12 paths and 113 frequencies. Bound grid-face returns and test energy and reciprocity on both grids ([#78](https://github.com/KasenDing/CabinRIR/issues/78)).
- [x] Check [three axial and three tangential modes](specs/wave_grid.md#check-rigid-cavity-modes) in a rigid rectangular cavity. Verify wall placement, the discrete spectrum and convergence on two Cartesian grids ([#124](https://github.com/KasenDing/CabinRIR/issues/124)).
- [x] Predict the [complete rigid-box microphone waveform](specs/wave_grid.md#predict-the-microphone-waveform) from the drive and both positions. Check both directions and quantify the effect of a 500 Hz truncation in two windows ([#154](https://github.com/KasenDing/CabinRIR/issues/154)).
- [x] [Remove and reinstall the seats](specs/wave_grid.md#does-installing-seats-lower-the-longitudinal-frequencies) in the unoccupied rigid MPV. Compare the first two longitudinal shapes across three grids with the grouping reported in a separate minivan study ([#374](https://github.com/KasenDing/CabinRIR/issues/374)).
- [x] Compute [rigid MPV modes](specs/wave_grid.md#check-the-rigid-mpv-spectrum) with and without the preset occupants. Check the enclosed region and spacing on three Cartesian grids ([#141](https://github.com/KasenDing/CabinRIR/issues/141)).
- [x] [Drive both rigid MPV states](specs/wave_grid.md#drive-the-rigid-mpv) in the CPU engine. Verify signed modal traces and compare the close pair with short microphone spectra ([#280](https://github.com/KasenDing/CabinRIR/issues/280)).
- [x] Compare [the two close MPV modes](specs/wave_grid.md#do-the-two-close-modes-keep-their-shapes) on shared air points. Check source and receiver coupling in both directions and track the pair across grid resolutions ([#146](https://github.com/KasenDing/CabinRIR/issues/146)). [Sample the three neighboring modes](specs/wave_grid.md#can-the-microphone-layout-distinguish-nearby-modes) at the measured microphone positions and check sensitivity to missing sites ([#246](https://github.com/KasenDing/CabinRIR/issues/246)).
- [x] Predict [complex pressure at omitted microphone sites](specs/wave_grid.md#can-the-rigid-modes-predict-another-microphone-site) in the measured 140–160 Hz field. On both grids, rigid modes 7–9 beat a zero prediction for only two of eight forward mouths and one of six built-in loudspeakers ([#261](https://github.com/KasenDing/CabinRIR/issues/261)).
- [x] [Predict omitted sites from low-frequency wave responses](context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site). Compare two grids and wall settings with spherical spreading and a second-order shoebox. Check the effect of removing relative phase ([#282](https://github.com/KasenDing/CabinRIR/issues/282)).
- [x] Compare [four measured paths at a time](context/IN_CAR_MCVAMPIRE.md#what-remains-after-cancelling-microphone-and-source-gains) to cancel fixed endpoint gains. Both reference grids beat Direct at 140–160 Hz and lose at 293–313 Hz ([#321](https://github.com/KasenDing/CabinRIR/issues/321)).
- [x] Check [recurrent spectral peaks](context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) in the measured minivan and distinguish them from adjacent modes using a two-pulse control ([#136](https://github.com/KasenDing/CabinRIR/issues/136)).
- [x] Compare [pressure patterns across source families](context/IN_CAR_MCVAMPIRE.md#do-the-peaks-share-a-pressure-pattern) at both peaks. A single pattern explains less than 40% on average within either measured family ([#388](https://github.com/KasenDing/CabinRIR/issues/388)).
- [x] [Move the Cartesian grid across a fixed floor](specs/wave_grid.md#shift-the-grid-across-a-fixed-rigid-floor) and compare the physical image with the blocked-link midpoint at 8, 10 and 12 PPW ([#189](https://github.com/KasenDing/CabinRIR/issues/189)).
- [x] Isolate [one rigid floor reflection](specs/wave_grid.md#isolate-one-rigid-reflection) from the direct wave and check both grids against discrete solutions and a continuous pressure image ([#89](https://github.com/KasenDing/CabinRIR/issues/89)).
- [x] Check a [resistive floor](specs/wave_grid.md#check-a-resistive-floor) with both discrete stencils and a finite-distance monopole solution. Measure the error of the plane-wave approximation on the same records ([#110](https://github.com/KasenDing/CabinRIR/issues/110)).

</details>

### Ray tracing, directivity and early paths

<details>
<summary>v0.2–v0.3 — CPU rays, gradients & specular early orders (17 checks)</summary>

- [x] Run a [forward CPU ray-tracing baseline](specs/cpu_ray_tracing.md) using pyroomacoustics 0.11.1 ([#6](https://github.com/KasenDing/CabinRIR/issues/6)). [Integration tests](../tests/test_cpu_cabin.py) check driver occlusion, two-channel simulation and HDF5 output. Pin the [fractional-delay settings](specs/cpu_ray_tracing.md#timing-and-reproducibility) and reject unregistered boundary types before serialization ([#126](https://github.com/KasenDing/CabinRIR/issues/126)). [Compare direct gains](specs/cpu_ray_tracing.md#compare-direct-gains-across-solvers) at both sample rates and record the chosen reference in HDF5 ([#245](https://github.com/KasenDing/CabinRIR/issues/245)).
- [x] [Group CPU rays by octave scattering](specs/cpu_ray_tracing.md#octave-dependent-scattering) so a fully absorbed band cannot redirect the surviving reflection. Compare each band with its own reference trace ([#267](https://github.com/KasenDing/CabinRIR/issues/267)).
- [x] [Rotate first-order sources in CPU ray tracing](specs/cpu_ray_tracing.md#rotate-a-ray-source). Check signed direct pressure, energy at launch and a reflection into a cardioid's rear null ([#464](https://github.com/KasenDing/CabinRIR/issues/464)). [Separate motion from rotation](context/EARLY_WINDOWS.md#does-turning-a-cardioid-predict-the-measured-level-change) on 80 measured pairs ([#466](https://github.com/KasenDing/CabinRIR/issues/466)).
- [x] Record [Cartesian pressure gradients](specs/pffdtd_scene.md#record-a-pressure-gradient) at a physical source or microphone with CPU point batching. Verify the spherical wave and both cabin excitation orders ([#270](https://github.com/KasenDing/CabinRIR/issues/270)).
- [x] Apply [ideal first-order patterns](specs/rendering.md#rotate-a-first-order-wave-pattern) at one wave source or receiver. Check the spherical near field and rigid reflection on three Cartesian grids ([#273](https://github.com/KasenDing/CabinRIR/issues/273)).
- [x] [Render an ideal first-order source or microphone in both hybrid bands](specs/crossover.md#rotate-a-hybrid-source-or-microphone). Verify the drive clock and physical channels in both excitation directions ([#408](https://github.com/KasenDing/CabinRIR/issues/408)).
- [x] [Render both directional endpoints together](specs/crossover.md#rotate-both-ends-of-a-hybrid-path). Check a transverse dipole pair, measure the mixed term in an occupied hatchback and reverse the CPU solve ([#410](https://github.com/KasenDing/CabinRIR/issues/410)).
- [x] Rotate [a wave source and microphone together](specs/rendering.md#rotate-the-source-and-microphone-together). Compare mixed derivatives on an occupied cabin under reversed excitation and check the near-field error against exact spherical pulses ([#328](https://github.com/KasenDing/CabinRIR/issues/328)).
- [x] Apply [ideal source and microphone patterns](specs/early_reflections.md#rotate-ideal-early-patterns) to individual early paths. Check signed gains, rotated reflections, endpoint reversal and mixed SOFA arrays at the file boundary ([#340](https://github.com/KasenDing/CabinRIR/issues/340)).
- [x] Render [narrower design intervals](specs/early_reflections.md#choose-a-smaller-design-interval) without extrapolating. Compare [seat cutouts on the same array](context/MATERIAL_CHECKS.md#how-seat-cutouts-change-the-early-response) at both sample rates ([#133](https://github.com/KasenDing/CabinRIR/issues/133)).
- [x] Render [400–6000 Hz early impulses](specs/early_reflections.md#render-finite-early-impulses) by reflection order at 16 and 48 kHz. Check complex transfer, common latency and blocked pairs separately from wave-grid error ([#57](https://github.com/KasenDing/CabinRIR/issues/57)).
- [x] [Locate a failed early path](specs/early_reflections.md#locate-a-failed-finite-path) by channel, reflection sequence and spectral peaks. Verify the same physical order in reciprocal hybrid runs ([#334](https://github.com/KasenDing/CabinRIR/issues/334)).
- [x] Compare [three hatchback monitors](specs/early_reflections.md#compare-three-monitors-with-both-wave-grids) across seat states, reflection orders and both wave grids without fitting gains or delays. The second order restores two paths on the far side but reduces the complex residual in only 5 of 12 comparisons ([#57](https://github.com/KasenDing/CabinRIR/issues/57)).
- [x] Compare [early energy windows](context/EARLY_WINDOWS.md) on 90 common paths between the measured minivan and the generic MPV. Test three placements and split times. A median deficit remains after two reflections ([#80](https://github.com/KasenDing/CabinRIR/issues/80)). [Test the third order](context/EARLY_WINDOWS.md#does-a-third-reflection-help) against both window energies and the relative microphone field ([#253](https://github.com/KasenDing/CabinRIR/issues/253)). At 24 kHz, [compare 476 within-seat delays and the same energy windows](context/EARLY_WINDOWS.md#compare-the-wave-and-geometric-predictions-on-a-shared-band) across two wave grids and three geometric placements ([#240](https://github.com/KasenDing/CabinRIR/issues/240)).
- [x] [Bound the effect of scalar scattering](context/EARLY_WINDOWS.md#can-changing-scattering-close-the-energy-gap) on 90 pairs ([#338](https://github.com/KasenDing/CabinRIR/issues/338)). Compare CPU rays with [two specular orders](context/EARLY_WINDOWS.md#do-cpu-rays-close-the-energy-gap) ([#446](https://github.com/KasenDing/CabinRIR/issues/446)) and [pooled energy at equal ray counts](context/EARLY_WINDOWS.md#should-we-split-a-fixed-ray-count-across-seeds) ([#454](https://github.com/KasenDing/CabinRIR/issues/454)).
- [x] Hold out [the 22 paths blocked by the seat-only MPV](context/EARLY_WINDOWS.md#when-the-model-blocks-direct-sound) from sweep timing estimates. Compare released and band-filtered arrivals with straight flight, specular paths and two wave grids ([#271](https://github.com/KasenDing/CabinRIR/issues/271)).
- [x] [Pair adjacent mouth angles on the same microphone](context/EARLY_WINDOWS.md#does-turning-the-source-delay-a-blocked-arrival) when modeled visibility changes. Compare onset changes with the specular delay at three heights and check sensitivity to endpoint displacement ([#406](https://github.com/KasenDing/CabinRIR/issues/406)).

</details>

### Crossover and hybrid arrays

<details>
<summary>v0.3 — 1.5–4.0 kHz GPU hybrid crossover & diffuse tail (14 checks)</summary>

- [x] Verify [complementary FIR filters and fractional alignment](specs/crossover.md) on coherent CPU signals. [Tests](../tests/test_crossover.py) cover known signed delays, flat reconstruction, inter-microphone timing and physical order at 16 and 48 kHz ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).
- [x] Check a [1500 Hz direct-path crossover](specs/crossover.md#cross-an-isolated-direct-path) at 16 and 48 kHz using isolated wave captures and geometric pressure, with known latency, reciprocal checks and no per-channel fit ([#83](https://github.com/KasenDing/CabinRIR/issues/83)).
- [x] Check [one shared lag on direct and reflected pressure](specs/crossover.md#cross-a-direct-path-and-one-reflection) against a known clock. The fitted lag improved both receivers together in only one of twelve floor cases ([#112](https://github.com/KasenDing/CabinRIR/issues/112)).
- [x] [Separate grid and reflection-order effects](specs/crossover.md#resolve-the-s4m1-dip-by-reflection-order) on the occupied hatchback S4/M1 path. Check complex pressure, reciprocity and energy decay at 10 and 12 PPW ([#164](https://github.com/KasenDing/CabinRIR/issues/164)).
- [x] Compare [blocked grid links at two cabin reflections](specs/wave_grid.md#locate-grid-links-at-two-cabin-reflections) with the continuous side glass and seat at 10 and 12 PPW ([#206](https://github.com/KasenDing/CabinRIR/issues/206)).
- [x] [Isolate endpoint interpolation](specs/wave_grid.md#isolate-the-hatchback-endpoint-weights) on the hatchback direct path and two pressure images. Check both directions and all 64 corner pairs per path at 10 and 12 PPW ([#216](https://github.com/KasenDing/CabinRIR/issues/216)).
- [x] [Compare the isolated inclined rigid returns](specs/wave_grid.md#isolate-the-two-inclined-rigid-returns) with endpoint-weighted images. Check the full 3-D update, work balance, source reversal and every cut from 14 to 18 ms ([#220](https://github.com/KasenDing/CabinRIR/issues/220)).
- [x] [Check the propagation phase along each leg](specs/wave_grid.md#check-propagation-along-each-reflection-leg) in unbounded air and compare the two-leg estimate with each rigid return ([#229](https://github.com/KasenDing/CabinRIR/issues/229)).
- [x] Export an [experimental wave and early tensor](specs/crossover.md#render-an-experimental-hybrid-array) at 16 and 48 kHz. Preserve the full clock, check reciprocal order and report missing paths and cancellation per channel ([#157](https://github.com/KasenDing/CabinRIR/issues/157)).
- [x] [Render a hybrid array from the command line](specs/crossover.md#run-from-the-command-line) and report direction, missing specular paths and crossover cancellation in physical channel order ([#174](https://github.com/KasenDing/CabinRIR/issues/174)).
- [x] [Use a limited material band in a hybrid array](specs/crossover.md#use-a-limited-material-band). Keep both transitions clear of the crossover and check the wave boundaries independently ([#324](https://github.com/KasenDing/CabinRIR/issues/324)).
- [x] [Select the reflection order in a hybrid array](specs/crossover.md#choose-the-early-reflection-order). Check an occluded MPV path and separate third-order pressure from wave grid changes on the hatchback ([#346](https://github.com/KasenDing/CabinRIR/issues/346)).
- [x] Integrate and verify [compiled PFFDTD CUDA GPU execution (`solvers-gpu`)](specs/pffdtd_scene.md#run-on-cuda-gpu-solvers-gpu) on RTX 4090 (CUDA 13.0, 11-branch passive fits, double & single precision, 3.43×–6.71× speedup vs CPU, GPU-vs-CPU ≤ 7.89 × 10⁻¹⁴, reciprocity −273 to −299 dB on double and −76 to −88 dB on single, including pressure gradients and mixed-gradient directivity) ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).
- [x] Audit [AcoustiX (`7c0ec9a`)](context/ECOSYSTEM_SURVEY.md#1-open-source-acoustic-solvers) and implement [1.5–4.0 kHz full-band GPU hybrid crossover, sub-sample group-delay alignment, continuity diagnostics, deterministic Green-normalized octave-band diffuse tail, and configurable full-decay duration](specs/crossover.md#full-band-gpu-crossover-1540-khz-and-diffuse-tail). Verified on RTX 4090 across 1.5, 2.5, and 4.0 kHz at 16 and 48 kHz (reciprocity ≤ −228 dB / −∞ dB, bit-identical HDF5 roundtrip) and compared 250 ms full-decay `sedan` and `mpv_3row` GPU anchors against measured In-Car McVAMPIRE V1.0 medians ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).

</details>

## Rendering and speech

### Channel layouts, device placement and playback

<details>
<summary>v0.4 — Installed/phone arrays & linear rendering (9 checks)</summary>

- [x] Render [linear microphone mixtures](specs/rendering.md) from HDF5 responses and synchronized source tracks. Check direct convolution, gain, delay and physical channel order at 16 and 48 kHz ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Resolve [device-local microphone and loudspeaker positions](specs/rendering.md#place-microphones-on-a-device) from explicit poses. Simulate the configured two-microphone device, preserve channel order in HDF5 and reject placement inside a driver ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Check [explicit device positions](specs/parametric_cabin_spec.md#device-poses) against the air volume with seats alone and with occupants. Verify that both example microphone offsets on the pickup clear the front passenger ([#72](https://github.com/KasenDing/CabinRIR/issues/72)).
- [x] Resolve [door and dash speakers, roof and mirror microphones](specs/parametric_cabin_spec.md#resolve-channel-counts) from all named counts. Check [direct paths and channel order through HDF5](specs/rendering.md#render-a-configured-array) on all six occupied interiors ([#74](https://github.com/KasenDing/CabinRIR/issues/74)).
- [x] [Generate early array responses from the CLI](../README.md#simulate-the-configured-array) with explicit materials and seed. Verify all six occupied presets and retain silent channels in HDF5 ([#120](https://github.com/KasenDing/CabinRIR/issues/120)).
- [x] [Render a microphone WAV](specs/rendering.md#render-a-microphone-wav) from synchronized PCM or floating-point tracks. Replay both early and hybrid arrays without installing a solver ([#175](https://github.com/KasenDing/CabinRIR/issues/175)).
- [x] Place [headrest speakers and A-pillar microphones](specs/parametric_cabin_spec.md#headrest-and-front-pillar-pairs) in all six cabins. Check [driver occlusion and channel order](specs/rendering.md#headrest-speakers-to-pillar-microphones) with an explicit layout ([#148](https://github.com/KasenDing/CabinRIR/issues/148)).
- [x] [Record installed and device microphones together](specs/rendering.md#add-device-microphones-to-the-installed-array) from either simulation command. Preserve physical channel order through reciprocal execution and WAV replay ([#194](https://github.com/KasenDing/CabinRIR/issues/194)).
- [x] Define [dashboard, handheld and lap phone poses](specs/parametric_cabin_spec.md#front-seat-phone-poses). Check both microphones in all six cabins and [compare three pickup responses](specs/rendering.md#compare-three-front-seat-phone-positions) in HDF5 ([#150](https://github.com/KasenDing/CabinRIR/issues/150)).

</details>

### Directional rendering and reflection orders

<details>
<summary>v0.4 — SOFA directivity, phase centers & reflection orders (13 checks)</summary>

- [x] Verify [local departure and arrival bearings](specs/rendering.md#check-a-direct-path) and complex pressure gains for an unobstructed pair. Test opposite microphone orientations, phase and distance scaling ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Read [single-radius SOFA transfer functions](specs/rendering.md#use-sofa-directivity-on-a-visible-path) for a source and microphone. Check complex ratios at measured bearings on a direct path ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Apply pressure gains before summing [visible direct sound and first-order reflections](specs/early_reflections.md). Check both legs for occlusion, preserve complex material phase and verify reciprocity on generated cabins ([#53](https://github.com/KasenDing/CabinRIR/issues/53)).
- [x] Check [second-order paths](specs/early_reflections.md#check-the-far-side-microphone) against 18 box images, an obstructed middle leg and the far-side hatchback microphone. Reverse the surfaces and directional gains when checking reciprocity ([#57](https://github.com/KasenDing/CabinRIR/issues/57)).
- [x] [Show which paths use each material](specs/early_reflections.md#which-paths-use-a-material) in an early array. Preserve per-order counts through HDF5, including visible paths with zero directional gain ([#314](https://github.com/KasenDing/CabinRIR/issues/314)).
- [x] Compare [a front-row glass patch with whole-roof coverage](specs/early_reflections.md#treat-part-of-a-surface) on the synthetic sedan and replay the selection from HDF5 ([#482](https://github.com/KasenDing/CabinRIR/issues/482)).
- [x] [Compare local and extended reaction](specs/early_reflections.md#compare-local-and-extended-reaction) per surface in the early renderer. Preserve the choice in HDF5 and check both rates ([#266](https://github.com/KasenDing/CabinRIR/issues/266)).
- [x] Trace [third-order paths](specs/early_reflections.md#include-third-order-reflections) with directional gains. Check 38 box images, occlusion on all four legs and physical channel order at both rates ([#252](https://github.com/KasenDing/CabinRIR/issues/252)).
- [x] Render [directional early impulses](specs/early_reflections.md#apply-sofa-patterns-to-an-early-batch) for ordered device arrays, applying SOFA pressure ratios on each visible path. Verify directional nulls, phase and order at 16 and 48 kHz ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Assign [SOFA files by channel](specs/rendering.md#render-an-array-through-directional-hdf5) in `simulate-early`, including device mics ([#494](https://github.com/KasenDing/CabinRIR/issues/494)). Preserve the common filter delay and compare the microphone mix to direct convolution at both rates ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] [Hold out 36 horizontal bearings per measured ear](specs/rendering.md#hold-out-measured-receiver-bearings) and check the MIT KEMAR SOFA mirror convention against all 710 source directions ([#187](https://github.com/KasenDing/CabinRIR/issues/187)).
- [x] Offer [bounded SOFA interpolation](specs/rendering.md#interpolate-between-measured-bearings) on early paths ([#418](https://github.com/KasenDing/CabinRIR/issues/418)). On [six withheld elevation rings](specs/rendering.md#hold-out-entire-elevation-rings), median complex error fell and 95th percentile level error rose relative to nearest lookup.
- [x] [Align SOFA interpolation to a known phase center](specs/rendering.md#align-a-known-phase-center) per channel ([#460](https://github.com/KasenDing/CabinRIR/issues/460)). Check the sign against both measured ears and keep the elevation results separate.

</details>

### Noise, nonlinear playback and adaptive echo cancellation

<details>
<summary>v0.4 — Driving noise, playback nonlinearity & AEC replay (10 checks)</summary>

- [x] Mix [synchronized microphone noise](specs/noise.md) at a target array SNR with one seeded offset and shared gain. Check replay, channel balance, silence and duration ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Read [synchronized McVAMPIRE driving noise](specs/noise.md#replay-a-measured-driving-condition) and check [SNR improvement at all 14 speeds](context/BEAMFORMING.md#driving-noise) with the same simulated steering weights and eight measured mouth positions ([#93](https://github.com/KasenDing/CabinRIR/issues/93)). [Check M13 sensitivity](context/BEAMFORMING.md#how-sensitive-is-steering-to-m13-polarity) with the same sign applied to speech paths and noise ([#288](https://github.com/KasenDing/CabinRIR/issues/288)).
- [x] Apply [amplifier clipping and loudspeaker memory polynomials](specs/playback.md) to playback tracks before linear rendering. Check harmonic distortion, clipping bounds and the complete signal chain at 16 and 48 kHz ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Preserve [digital transfer gain](context/ECHO_REPLAY.md#verify-digital-transfer-gain) when converting measured impulse weights. Check all 28 LS5 and LS6 paths at 16 and 48 kHz ([#155](https://github.com/KasenDing/CabinRIR/issues/155)).
- [x] Compare [adaptive echo cancellation](context/ECHO_REPLAY.md) on 28 measured loudspeaker paths with uniform, free-space, shoebox and MPV tap weights. Reverse the pilot and test utterances and report paired changes ([#107](https://github.com/KasenDing/CabinRIR/issues/107)).
- [x] [Extend adaptation to one second](context/ECHO_REPLAY.md#extend-adaptation-to-one-second) on the same held-out recordings. Compare paired changes and ranking reversals across 28 paths and six splits ([#180](https://github.com/KasenDing/CabinRIR/issues/180)).
- [x] [Hold two test recordings fixed](context/ECHO_REPLAY.md#hold-the-test-utterances-fixed) across three adaptation pilots and check when individual paths switch rank against Box ([#165](https://github.com/KasenDing/CabinRIR/issues/165)).
- [x] Test [hybrid echo priors against Box and MPV](context/ECHO_REPLAY.md#compare-hybrid-priors-on-a-shared-clock) on 28 measured replay paths at two resolutions and in both speech splits ([#159](https://github.com/KasenDing/CabinRIR/issues/159)).
- [x] [Compare two and three reflections](context/ECHO_REPLAY.md#compare-hybrid-reflection-orders) on the same wave field. Check the four paths identified at 10 PPW again at 12 PPW with both pilot durations and all 28 paths retained ([#348](https://github.com/KasenDing/CabinRIR/issues/348)).
- [x] [Score cancellation after steering](context/ECHO_REPLAY.md#does-cancellation-improve-after-steering) toward eight passenger seats. Compare echo priors on the same beams, speakers and six speech splits ([#426](https://github.com/KasenDing/CabinRIR/issues/426)).

</details>

### Beamforming, speech benchmarks and spoken digits

<details>
<summary>v0.4–v1.0 — Beamforming & multi-vehicle GPU sim-to-real benchmarks (11 checks)</summary>

- [x] Evaluate [simulated steering on measured responses](context/BEAMFORMING.md) for all 56 ordered seat pairs. Compare the nearest microphone, free space, shoebox images and MPV paths through second order at three heights ([#90](https://github.com/KasenDing/CabinRIR/issues/90)).
- [x] Compare [wave steering on two grids](context/BEAMFORMING.md#band-limited-wave-steering) with matched controls across all 56 seat pairs at 500–1800 Hz. Check energy, M1 reciprocity and both output clocks ([#99](https://github.com/KasenDing/CabinRIR/issues/99)).
- [x] Evaluate [wave and early steering over 500–4000 Hz](context/BEAMFORMING.md#wave-and-early-steering-through-the-crossover) with one 1500 Hz crossover on the seated MPV. Both grids beat Box on 19 of 56 ordered pairs. Individual channels show deep cancellation ([#114](https://github.com/KasenDing/CabinRIR/issues/114)). The [relative 14-channel field](context/BEAMFORMING.md#compare-the-measured-array-at-the-crossover) at 1200–1800 Hz beats Box at 2 of 8 seats on both grids ([#237](https://github.com/KasenDing/CabinRIR/issues/237)).
- [x] [Test fixed steering when either passenger turns](context/BEAMFORMING.md#hold-the-beam-fixed-while-either-passenger-turns). Compare all 6776 combinations of distinct seats and measured angles. Turning just the target reduced the 10 PPW hybrid result by a paired median of 1.29 dB ([#212](https://github.com/KasenDing/CabinRIR/issues/212)).
- [x] [Update the target mouth position](context/BEAMFORMING.md#update-the-target-mouth-position) in 560 measured steering tasks. Check angle reversal, phase and level separately. Free improved on 540 tasks and the two-reflection MPV on 469 ([#223](https://github.com/KasenDing/CabinRIR/issues/223)).
- [x] [Omit one group of first reflections at a time](context/BEAMFORMING.md#which-first-reflections-affect-steering). Separate target and interferer gains and compare the measured array with a matched synthetic target ([#226](https://github.com/KasenDing/CabinRIR/issues/226)).
- [x] [Compare side-window delays with measured peaks](context/EARLY_WINDOWS.md#can-the-side-windows-be-identified-by-timing). Keep one set of paths across three placements, check two-bounce neighbors and test both clocks against mismatched yaw ([#228](https://github.com/KasenDing/CabinRIR/issues/228)).
- [x] Run a [paired steering and echo benchmark](context/SPEECH_BENCHMARK.md) from verified measurements, with the same placement for Box, MPV and the optional hybrid. Retain fallback paths and report every speech split ([#236](https://github.com/KasenDing/CabinRIR/issues/236)).
- [x] Train a [spoken-digit classifier](context/SPOKEN_DIGITS.md) on dry speech or simulated paths and test on eight measured seat responses with one speaker held out per fold. MPV 3 gained 121 and lost 117 decisions against Box across 300 clips at eight seats ([#255](https://github.com/KasenDing/CabinRIR/issues/255)).
- [x] Build the [multi-vehicle sim-to-real speech harness](context/SPEECH_BENCHMARK.md#multi-vehicle-sim-to-real-harness) (`cabinrir.augmentation.mixtures`, `generate_sim2real_corpus.py`, `run_sim2real_benchmark.py`, `train_eval_sim2real_gpu.py`) with strict Guardrail #5 linearity isolation and offline CPU unit tests covering nonlinear playback, AEC/BF mixtures, metrics, dataset hygiene, and deterministic training builders ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Run the [v0.4 → v1.0 multi-vehicle GPU sim-to-real AEC and 4-mic beamforming evaluation](context/SPEECH_BENCHMARK.md#multi-vehicle-gpu-sim-to-real-benchmarks-v04--v10) comparing 60 matched HDF5 tensors (`shoebox_ism`, `cpu_ga`, `cabinrir_hybrid` v0.3) across held-out speakers and real vehicles (In-Car McVAMPIRE, Microsoft AEC-Challenge, and AISHELL-5 Dev with verified `DX05`/`DX06` → `DX01` `+7.2–9.4 ms` synchronization audit). `neural:cabinrir_hybrid` beat Shoebox in real single-talk ERLE across all three benchmarks (`+27.99 dB` `32/32`, `+14.07 dB` `36/40`, `+9.69 dB` `19/19`) and achieved the lowest neural CER (`68.65%`) on live AISHELL-5, while honestly documenting double-talk SDR trade-offs vs. `cpu_ga` and blind unconditioned beamformer permutation limits vs. `delay_sum_naive` ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).

</details>
