# CabinRIR Roadmap

Our goal is to generate reproducible, physically grounded multi-channel cabin impulse responses on a single workstation and validate them against real vehicles.

## Current milestone

**Build a traceable seven-zone material library** ([#4](https://github.com/KasenDing/CabinRIR/issues/4)). The [illustrative profile](../configs/materials/illustrative_cabin.json) covers every surface tag. [Passenger-car measurements](context/MATERIAL_CHECKS.md#passenger-car-floor-and-roof-measurements) show discrepancies at both the floor and roof. A headliner with a roughly 50 mm installed cavity gives different reflection phase in the car and in the tube. Prioritize one assembly with a repeatable dimensional impedance sweep, measured air conditions, layer order, backing and gap on the same specimen.

- [ ] Verify the remaining trim, seat, clothing and scattering inputs against primary sources. Record which [illustrative layer assumptions](specs/material_impedance_spec.md#what-the-example-establishes) hold for an installed assembly.
- [ ] Publish the sourced default profile and compare its impedance and absorption to reference data over the common valid bands.

### Where to start

For a small contribution, [trace one material input or test one dimension](../CONTRIBUTING.md#first-contributions). The [quickstart](../README.md#quickstart) runs on CPU. The table links each ongoing question to a reproducible check.

| Open question | What you can run today |
| --- | --- |
| [#4](https://github.com/KasenDing/CabinRIR/issues/4) Which layer properties apply after installation? | [Inspect the sources for all nine tags](specs/material_impedance_spec.md#check-a-profile-before-simulation) and compare [seat models on the same array](context/MATERIAL_CHECKS.md#how-seat-cutouts-change-the-early-response). |
| [#7](https://github.com/KasenDing/CabinRIR/issues/7) What variation is supported across vehicles? | [Draw a profile and replay it](specs/material_impedance_spec.md#save-a-draw-for-an-array) using three carpet prototypes at one fixed mounting. A population still needs verification. |
| [#15](https://github.com/KasenDing/CabinRIR/issues/15) Which cabin dimensions and enclosed volumes are comparable? | [Check synthetic volumes](context/VEHICLE_CHECKS.md#synthetic-air-volumes) and [measured point spans](context/VEHICLE_CHECKS.md#check-point-spans-before-registration). Vehicle model terms and registration remain open. |
| [#12](https://github.com/KasenDing/CabinRIR/issues/12) Which acoustic features can a solver reproduce? | Check [measured spectral peaks](context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) and [rigid MPV modes](specs/wave_grid.md#check-the-rigid-mpv-spectrum) separately. |
| [#13](https://github.com/KasenDing/CabinRIR/issues/13) How well do simulated paths transfer to speech tasks? | [Render the configured array](../README.md#simulate-the-configured-array), then review the [echo](context/ECHO_REPLAY.md) and [beamforming](context/BEAMFORMING.md) comparisons with measured paths. |

<details>
<summary>Completed material checks and supporting evidence</summary>

- [x] Validate every [surface tag](specs/parametric_cabin_spec.md#4-semantic-surface-tags-mandatory-export-contract), including both seat trim options. Reject missing tags, invalid model inputs, unresolved references and scattering outside [0.1, 1].
- [x] Test passivity and absorption with the [limp membrane model](specs/material_impedance_spec.md#35-impervious-limp-membrane-over-a-porous-layer) over Miki and JCA backings.
- [x] Check [CPU solver frequency coverage](specs/cpu_ray_tracing.md#using-a-material-profile) per exposed material and retain profile sources in HDF5 ([#27](https://github.com/KasenDing/CabinRIR/issues/27)).
- [x] Compare [two JCAL fits for the same panel, headliner and floor constructions and a measured jute felt spectrum](context/MATERIAL_CHECKS.md) with the illustrative assumptions.
- [x] Trace [synthetic leather facing mass](context/MATERIAL_CHECKS.md#automotive-synthetic-leather) separately from the cushion and retain both sources through sampling.
- [x] Check [a permeable textile over foam](context/MATERIAL_CHECKS.md#woven-fabric-on-recycled-foam) against two unperforated tube specimens. Record the discrepancies and limits on transferring those parameters to seats ([#40](https://github.com/KasenDing/CabinRIR/issues/40)).
- [x] Compare the [synthetic occupant layer](context/MATERIAL_CHECKS.md#scarf-airflow-and-the-occupant-layer) with the thickness and airflow resistance of a single scarf. Record which measurements are still needed for a worn garment.
- [x] Compare [25 knitted fabrics, garment spacing and backed sheets](context/MATERIAL_CHECKS.md#worn-clothing-and-the-occupant-layer). Check which measurements can constrain the synthetic occupant ([#135](https://github.com/KasenDing/CabinRIR/issues/135)).
- [x] Check [ordered porous layers and a rear air gap](specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap) against independent interface equations and retain layer order through sampling and wave export. Compare [the fitted foam, 70 mm numerical case and six simulated layer orders](context/MATERIAL_CHECKS.md#layer-order-in-automotive-absorbers) with the cited sources ([#59](https://github.com/KasenDing/CabinRIR/issues/59)).
- [x] Check [a compressed PET roof with six rear cavities](context/MATERIAL_CHECKS.md#a-pet-board-under-a-double-roof) against normal-incidence data. Distinguish the effective cavity and ear-level noise changes in the installed tractor roof ([#145](https://github.com/KasenDing/CabinRIR/issues/145)).
- [x] Compare [reflection phase across four polyester mountings](context/MATERIAL_CHECKS.md#polyester-reflection-phase-with-a-rear-cavity) using absorption-fitted parameters and a four-microphone characterization ([#166](https://github.com/KasenDing/CabinRIR/issues/166)).
- [x] Compare [in-car floor and roof readings](context/MATERIAL_CHECKS.md#passenger-car-floor-and-roof-measurements) with the example across octave bands and check the limits of transferring tube impedance to the car ([#207](https://github.com/KasenDing/CabinRIR/issues/207)).
- [x] Compare [two commercial automotive trim fits](context/MATERIAL_CHECKS.md#two-commercial-automotive-trims) with tube absorption and check the local-reaction prediction against a separate chamber test for the polyfelt.
- [x] Compare [equivalent absorption by exposed area](context/MATERIAL_CHECKS.md#how-seat-trim-changes-the-hatchback-estimate) for both seat coverings with and without the driver. Check the diffuse estimate against an analytical resistor and independent angular integration.
- [x] [Compare a local complex impedance sweep](specs/material_impedance_spec.md#compare-a-profile-with-a-local-sweep) without fitting. Test [two backings on the same specimen](context/TUBE_IMPEDANCE.md#check-the-backing-with-the-same-fitted-model) on 152 common frequencies ([#186](https://github.com/KasenDing/CabinRIR/issues/186)).
- [x] [Inspect one surface at normal incidence](specs/material_impedance_spec.md#inspect-one-surface-at-normal-incidence) with its mounting assumptions. Distinguish [dashboard transmission from reflection](context/MATERIAL_CHECKS.md#dashboard-transmission-and-reflection) before calibration ([#176](https://github.com/KasenDing/CabinRIR/issues/176)).
- [x] [Fit an entire leather seat assembly](specs/material_impedance_spec.md#fit-a-complete-leather-seat) from complex impedance. Preserve the source and band through sampling and wave export ([#196](https://github.com/KasenDing/CabinRIR/issues/196)).
- [x] Check [two automotive seat cutouts](context/MATERIAL_CHECKS.md#automotive-seat-cutouts) against the tube plots and repeat the hatchback comparison. Preserve [facing and foam order](specs/material_impedance_spec.md#36-material-profiles) through sampling and passive wave export ([#81](https://github.com/KasenDing/CabinRIR/issues/81)).
- [x] Check [three compressed carpet prototypes at two mountings](context/MATERIAL_CHECKS.md#compressed-carpets-with-and-without-a-rear-cavity) against independent tube readings. Verify the fixed gaps, specimen inputs and source bands across 100 seeds per mounting ([#91](https://github.com/KasenDing/CabinRIR/issues/91)).
- [x] Compare [paired changes in tube absorption](context/MATERIAL_CHECKS.md#how-much-does-a-rear-cavity-change-absorption) with the model. Separate the effects of [rear cavity and carpet choice](specs/material_impedance_spec.md#separate-the-backing-from-the-carpet) on the occupied array ([#144](https://github.com/KasenDing/CabinRIR/issues/144)).
- [x] [Check a complete material profile](specs/material_impedance_spec.md#check-a-profile-before-simulation) before installing a solver. List each source and distinguish unsupported model frequencies, declared limits and unknown bands ([#101](https://github.com/KasenDing/CabinRIR/issues/101)).
- [x] [Save a fitted profile from a local CSV](specs/material_impedance_spec.md#save-a-fitted-profile-from-a-csv). Keep the measurement conditions, digest and error budget with the selected assembly ([#200](https://github.com/KasenDing/CabinRIR/issues/200)).
- [x] [Check a second impedance sweep before export](specs/material_impedance_spec.md#check-a-second-measurement-before-export) with the first fit frozen. Both changed backings fail the [tube control](context/TUBE_IMPEDANCE.md#reject-a-changed-mounting-before-export) at the upper endpoint ([#213](https://github.com/KasenDing/CabinRIR/issues/213)).
- [x] [Screen narrow fitted resonances](specs/material_impedance_spec.md#check-for-missed-resonances) against the training grid before testing the withheld frequencies ([#205](https://github.com/KasenDing/CabinRIR/issues/205)).
- [x] [Fit a passive surface to complex impedance](specs/material_impedance_spec.md#fit-a-complex-impedance-sweep), test withheld frequencies and retain the dimensional model and its band through sampling and wave export ([#123](https://github.com/KasenDing/CabinRIR/issues/123)).
- [x] [Predict the other backing](context/TUBE_IMPEDANCE.md#predict-a-second-mounting-with-the-same-layer) from each tube specimen. Check for a search limit before treating a fitted layer as a physical bound ([#204](https://github.com/KasenDing/CabinRIR/issues/204)).
- [x] Compare [six public tube sweeps](context/TUBE_IMPEDANCE.md) with passive fits. Check for algebraic dependence and test both layer orders, air gaps and scattering matrix passivity ([#125](https://github.com/KasenDing/CabinRIR/issues/125)).

</details>

The [CPU example](specs/cpu_ray_tracing.md) connects cabin geometry, multichannel RIR generation, [storage](specs/rir_tensor.md) and [metrics](specs/rir_metrics.md). Its uniform energy coefficients are synthetic. The [measured reference](context/IN_CAR_MCVAMPIRE.md#measured-results) covers relative geometry and acoustic descriptors.

## Phase 0 — Foundation, Context & Governance

**Goal**: Establish transparent technical specifications, open-source governance, and agent-ready context before writing solver code.

- [x] Repository setup, MIT license, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, GitHub issue/PR templates
- [x] `AGENTS.md` engineering manual, coordinate conventions, and license hygiene policy
- [x] `docs/PROBLEM_STATEMENT.md`, `docs/ARCHITECTURE.md`, `docs/context/ECOSYSTEM_SURVEY.md`, and `ADR-0001`
- [x] Initial specifications: `docs/specs/parametric_cabin_spec.md` and `docs/specs/material_impedance_spec.md`

### Ongoing outreach

- [x] Publish initial `good first issue` tickets for geometry and materials. Maintainers continue engineering work regardless of ticket assignment.

## Phase 1 — Cabin Geometry

**Goal**: Generate watertight, semantically tagged 3D cabin cavities across all 6 core vehicle classes from a single YAML/JSON spec.

- [x] Validate the JSON envelope subset of `CabinSpec` with units, cargo consistency and a configurable sound speed for the feature floor
- [x] Configure a CPU-only [check workflow](../.github/workflows/checks.yml) for the synthetic sedan example, pytest and Ruff
- [x] Generate and verify the empty sedan shell ([#2](https://github.com/KasenDing/CabinRIR/issues/2)). [Tests](../tests/test_shell.py) check the mesh, tag coverage, parameter changes and repeat builds.
- [x] Validate interior, occupant and transducer layouts in JSON and optional YAML ([#3](https://github.com/KasenDing/CabinRIR/issues/3)). [Layout tests](../tests/test_layouts.py) and [YAML tests](../tests/test_yaml.py) cover round trips and invalid inputs.
- [x] Build [empty shells](specs/parametric_cabin_spec.md#empty-cabin-shells) for all six presets and check sealed and coupled cargo volumes ([#10](https://github.com/KasenDing/CabinRIR/issues/10)).
- [x] Build a dashboard and center console for all six layouts. [Interior tests](../tests/test_interior.py) check displaced air, tagged surface areas, a separate Boolean cut and 100 seeded variations in trim dimensions.
- [x] Fit individual cushions, reclining backrests and headrests ([#11](https://github.com/KasenDing/CabinRIR/issues/11)). [Seat tests](../tests/test_seats.py) check clearance, displacement, tags and 100 seeded variations across six layouts.
- [x] Compare [published dimensions, channel counts and synthetic volumes](context/VEHICLE_CHECKS.md) with a reproducible offline command. The measurement and simulation channel counts differ. The pickup [row spacing](context/VEHICLE_CHECKS.md#crew-cab-row-spacing) is 34 mm shorter than the GM crew cab reference.
- [x] [Check front and rear glass projections](context/VEHICLE_CHECKS.md#gm-ux-van-glass-projections) on the occupied MPV against the GM U/X van. The rear pillar cut can match the drawn width. The panes still share a height ([#214](https://github.com/KasenDing/CabinRIR/issues/214)).
- [x] Support [lateral seat centers](specs/parametric_cabin_spec.md#individual-seats) in occupant order. Check both [crew cab spans](context/VEHICLE_CHECKS.md#crew-cab-seat-centers) against the GM drawings and compare early paths with fixed transducers ([#131](https://github.com/KasenDing/CabinRIR/issues/131)).
- [x] Screen [measured point spans](context/VEHICLE_CHECKS.md#check-point-spans-before-registration) before registration. LS3 and LS4 span 1.65 m across the cabin, exceeding the MPV box width by 0.05 m ([#15](https://github.com/KasenDing/CabinRIR/issues/15)).
- [x] [Register a device and its local axes](context/VEHICLE_CHECKS.md#register-a-device-with-local-microphone-offsets). Verify both capsule positions and their responses alongside the installed pair ([#197](https://github.com/KasenDing/CabinRIR/issues/197)).
- [x] [Register device coordinates from paired landmarks](context/VEHICLE_CHECKS.md#register-a-survey-from-paired-landmarks) with one rotation and translation. Check a withheld point and retain placement conflicts in the occupied cabin ([#190](https://github.com/KasenDing/CabinRIR/issues/190)).
- [x] Report [signed distances and nearest tags](specs/parametric_cabin_spec.md#inspect-device-positions) for all [six measured speakers and 14 microphones](context/VEHICLE_CHECKS.md#locate-the-built-in-speakers-and-microphones) under two common translations ([#177](https://github.com/KasenDing/CabinRIR/issues/177)).
- [x] Check all [88 measured mouth positions and 14 microphones](context/VEHICLE_CHECKS.md#check-all-mouth-positions-against-the-wave-grid) in the seated MPV. Report the channels failing wave clearance at three heights and six grids ([#97](https://github.com/KasenDing/CabinRIR/issues/97)).
- [ ] Verify the FE model terms, global frame and acoustic closure before comparing equivalent air volumes ([#15](https://github.com/KasenDing/CabinRIR/issues/15)).
- [x] Add [optional B-pillar trim](specs/parametric_cabin_spec.md#optional-b-pillar-trim) between the first two rows. Check displaced air, material areas and clearance to seats and occupants on six presets ([#161](https://github.com/KasenDing/CabinRIR/issues/161)).
- [x] Add [A-pillar trim](specs/parametric_cabin_spec.md#optional-a-pillar-trim) at both windshield corners. Check the effect on microphone clearance and the hybrid array ([#168](https://github.com/KasenDing/CabinRIR/issues/168)).
- [x] Close the rear glass corners with [optional pillar trim](specs/parametric_cabin_spec.md#optional-rear-pillar-trim). Verify the underside of the cut, glass, seats and nearby devices ([#171](https://github.com/KasenDing/CabinRIR/issues/171)).
- [x] Fit [seated torsos and heads](specs/parametric_cabin_spec.md#seated-occupants) by seat mask, stature, yaw and pitch for geometric occlusion ([#11](https://github.com/KasenDing/CabinRIR/issues/11)).
- [x] Ship [six complete layouts](../configs/vehicles) and retain the [minimal sedan](../configs/examples/sedan_envelope.json) with an identical empty mesh ([#104](https://github.com/KasenDing/CabinRIR/issues/104)). Run validation and mesh generation in CI.
- [x] Verify empty shells across [100 seeded variations](../tests/test_shell.py) near the six presets. The sweep varies length, height, both glass angles and coupled cargo depth.
- [x] Check [100 occupied configurations](../tests/test_occupants.py) across six layouts, including masks spanning three rows, head rotation, exposed tags and mesh quality.

## Phase 2 — Causal Acoustic Material Library & Calibration

**Goal**: Provide physically grounded, causal boundary impedance models for all 7 cabin zones plus an in-situ calibration workflow.

- [x] Implement rigid-backed Miki and JCA layers and constant resistive boundaries. [Tests](../tests/test_materials.py) cover complex reference values, the open Miki interval (0.01 < *f* / σ < 1.00) and passivity.
- [ ] Publish `configs/materials/default_automotive_materials.json` covering glass, fabric seats, leather seats, headliner, carpet, plastic/soft trim, and seated occupants
- [x] Sample intact constructions from explicit candidate profiles. [Tests](../tests/test_material_randomizer.py) check seven draws per seed, both seat options, passivity, provenance and exact replay for 100 seeds ([#7](https://github.com/KasenDing/CabinRIR/issues/7)).
- [x] [Save a material draw](specs/material_impedance_spec.md#save-a-draw-for-an-array) on a supplied grid and replay it through an occupied array. Check which paths respond to three carpet prototypes ([#139](https://github.com/KasenDing/CabinRIR/issues/139)).
- [x] Check [declared source frequencies](specs/material_impedance_spec.md#declared-source-frequencies) before sampling, fitting wave boundaries or evaluating ray and early responses. Preserve each limit through JSON and HDF5 ([#7](https://github.com/KasenDing/CabinRIR/issues/7)).
- [ ] Source a population of compatible automotive constructions including clothing variations. Document the supported mounting conditions and frequency ranges before enabling default draws.
- [x] Provide an [opt-in In-Car McVAMPIRE downloader](context/IN_CAR_MCVAMPIRE.md) with resume, checksum verification and [offline tests](../tests/test_download_mcvampire.py) ([#5](https://github.com/KasenDing/CabinRIR/issues/5)).
- [x] Evaluate [multi-channel RIR metrics](specs/rir_metrics.md) on [synthetic fixtures](../tests/test_calibration_metrics.py) at 16, 24 and 48 kHz ([#5](https://github.com/KasenDing/CabinRIR/issues/5)).
- [x] Check [all 1,316 McVAMPIRE paths](context/IN_CAR_MCVAMPIRE.md#measured-results) at the published 24 kHz, including channel order, relative arrival times and fit coverage ([#29](https://github.com/KasenDing/CabinRIR/issues/29)).
- [x] Prototype [one-parameter inverse fitting](context/HEADLINER_FIT.md) on four measured seats and evaluate four held-out seats at three heights ([#105](https://github.com/KasenDing/CabinRIR/issues/105)). All selections hit the upper bound. Direct sound alone gives a lower held-out loss.
- [x] Check [predicted roof delays against measured peaks](context/HEADLINER_FIT.md#check-roof-arrivals-before-fitting) at 11 mouth angles per seat. Mismatched yaw controls gave comparable counts at all three placements ([#116](https://github.com/KasenDing/CabinRIR/issues/116)).
- [ ] Verify the array placement and reflected arrivals against surveyed dimensions before fitting multiple material parameters.

## Phase 3 — Hybrid Wave + Ray-Tracing Solver Pipeline

**Goal**: End-to-end automated generation of full-band (16 kHz / 48 kHz) multi-channel cabin RIRs on a single GPU.

- [x] Define the [RIRTensor HDF5 format](specs/rir_tensor.md) and verify [lossless storage](../tests/test_rir_tensor.py) at 16 and 48 kHz ([#6](https://github.com/KasenDing/CabinRIR/issues/6)).
- [x] Export [PFFDTD scenes](specs/pffdtd_scene.md) with per-material triangles and ordered point locations. Check the upstream reader at all four build steps for every preset ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).
- [x] Check [reciprocity, energy and grid sensitivity](specs/pffdtd_scene.md#run-the-cpu-reference) in the external CPU engine with synthetic resistors and a 1 kHz burst on the occupied hatchback.
- [x] Fit and export [one passive boundary](specs/pffdtd_boundary.md) at the actual time step. Check the complex reflection against the physical model and the discrete state updates ([#37](https://github.com/KasenDing/CabinRIR/issues/37)).
- [x] [Recover the discrete boundaries from hybrid HDF5](specs/pffdtd_boundary.md#recover-the-actual-fits-from-a-hybrid-response) and check their errors against the continuous profile without refitting ([#198](https://github.com/KasenDing/CabinRIR/issues/198)).
- [x] Assign [fitted profile boundaries](specs/pffdtd_scene.md#run-with-a-fitted-profile) by exposed tag and verify the loaded coefficients, reciprocal paths and energy on the occupied hatchback in the external CPU engine.
- [x] Compare the [compiled double-precision CPU engine](specs/pffdtd_scene.md#compare-the-compiled-cpu-engine) with Python at every interpolation corner and microphone on Cartesian and folded FCC grids for both boundary profiles ([#119](https://github.com/KasenDing/CabinRIR/issues/119)).
- [x] Run [omnidirectional point batches](specs/pffdtd_scene.md#run-omnidirectional-point-batches) on verified shells in the isolated CPU engine. Check energy and all six reciprocal paths on an occupied hatchback and compare the direct burst with free-field propagation in an empty sedan ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).
- [x] Generate [400–1800 Hz wave responses](specs/pffdtd_scene.md#run-a-band-limited-impulse) with explicit latency. Verify impulse scaling and timing at 16 and 48 kHz, post-drive energy and reciprocal paths ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).
- [x] Separate [plane-wave dispersion and point interpolation](specs/wave_grid.md) for three directions and 49 overlap frequencies on both grids at 8, 10 and 12 PPW. Verify the [first two CPU updates and microphone readout](specs/wave_grid.md#verify-the-cpu-updates) at fixed sedan points ([#65](https://github.com/KasenDing/CabinRIR/issues/65)).
- [x] Inspect [wave-grid clearance](specs/pffdtd_scene.md#check-point-clearance-offline) offline and identify offending physical channels before launching the CPU solver ([#76](https://github.com/KasenDing/CabinRIR/issues/76)).
- [x] [Move both endpoints together](specs/wave_grid.md#move-both-endpoints-within-a-cell) on two Cartesian grids. Compare direct wave transfer to the exact point and trilinear corner references without a delay fit ([#181](https://github.com/KasenDing/CabinRIR/issues/181)).
- [x] Check [free-field spreading and phase](specs/wave_grid.md#check-spherical-spreading) at the native clock across 12 paths and 113 frequencies. Bound grid-face returns and test energy and reciprocity on both grids ([#78](https://github.com/KasenDing/CabinRIR/issues/78)).
- [x] Check [three axial and three tangential modes](specs/wave_grid.md#check-rigid-cavity-modes) in a rigid rectangular cavity. Verify wall placement, the discrete spectrum and convergence on two Cartesian grids ([#124](https://github.com/KasenDing/CabinRIR/issues/124)).
- [x] Predict the [complete rigid-box microphone waveform](specs/wave_grid.md#predict-the-microphone-waveform) from the drive and both positions. Check both directions and quantify the effect of a 500 Hz truncation in two windows ([#154](https://github.com/KasenDing/CabinRIR/issues/154)).
- [x] Compute [rigid MPV modes](specs/wave_grid.md#check-the-rigid-mpv-spectrum) with and without the preset occupants. Check the enclosed region and spacing on three Cartesian grids ([#141](https://github.com/KasenDing/CabinRIR/issues/141)).
- [x] Compare [the two close MPV modes](specs/wave_grid.md#do-the-two-close-modes-keep-their-shapes) on shared air points. Check source and receiver coupling in both directions and track the pair across grid resolutions ([#146](https://github.com/KasenDing/CabinRIR/issues/146)).
- [x] Check [recurrent spectral peaks](context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) in the measured minivan and distinguish them from adjacent modes using a two-pulse control ([#136](https://github.com/KasenDing/CabinRIR/issues/136)).
- [x] [Move the Cartesian grid across a fixed floor](specs/wave_grid.md#shift-the-grid-across-a-fixed-rigid-floor) and compare the physical image with the blocked-link midpoint at 8, 10 and 12 PPW ([#189](https://github.com/KasenDing/CabinRIR/issues/189)).
- [x] Isolate [one rigid floor reflection](specs/wave_grid.md#isolate-one-rigid-reflection) from the direct wave and check both grids against discrete solutions and a continuous pressure image ([#89](https://github.com/KasenDing/CabinRIR/issues/89)).
- [x] Check a [resistive floor](specs/wave_grid.md#check-a-resistive-floor) with both discrete stencils and a finite-distance monopole solution. Measure the error of the plane-wave approximation on the same records ([#110](https://github.com/KasenDing/CabinRIR/issues/110)).
- [ ] Extend the CPU experiment to a calibrated wave response with 11-band passive boundaries, GPU execution and HDF5 extraction.
- [x] Run a [forward CPU ray-tracing baseline](specs/cpu_ray_tracing.md) using pyroomacoustics 0.11.1 ([#6](https://github.com/KasenDing/CabinRIR/issues/6)). [Integration tests](../tests/test_cpu_cabin.py) check driver occlusion, two-channel simulation and HDF5 output. Pin the [fractional-delay settings](specs/cpu_ray_tracing.md#timing-and-reproducibility) and reject unregistered boundary types before serialization ([#126](https://github.com/KasenDing/CabinRIR/issues/126)).
- [ ] Add SOFA directivity to the CPU path and evaluate the AcoustiX GPU backend for phase-preserving ray tracing.
- [ ] Extend point batching to pressure gradients for directional devices and talkers.
- [x] Verify [complementary FIR filters and fractional alignment](specs/crossover.md) on coherent CPU signals. [Tests](../tests/test_crossover.py) cover known signed delays, flat reconstruction, inter-microphone timing and physical order at 16 and 48 kHz ([#12](https://github.com/KasenDing/CabinRIR/issues/12)).
- [x] Render [narrower design intervals](specs/early_reflections.md#choose-a-smaller-design-interval) without extrapolating. Compare [seat cutouts on the same array](context/MATERIAL_CHECKS.md#how-seat-cutouts-change-the-early-response) at both sample rates ([#133](https://github.com/KasenDing/CabinRIR/issues/133)).
- [x] Render [400–6000 Hz early impulses](specs/early_reflections.md#render-finite-early-impulses) by reflection order at 16 and 48 kHz. Check complex transfer, common latency and blocked pairs separately from wave-grid error ([#57](https://github.com/KasenDing/CabinRIR/issues/57)).
- [x] Compare [three hatchback monitors](specs/early_reflections.md#compare-three-monitors-with-both-wave-grids) across seat states, reflection orders and both wave grids without fitting gains or delays. The second order restores two paths on the far side but reduces the complex residual in only 5 of 12 comparisons ([#57](https://github.com/KasenDing/CabinRIR/issues/57)).
- [x] Compare [early energy windows](context/EARLY_WINDOWS.md) on 90 common paths between the measured minivan and the generic MPV. Test three placements and split times. A median deficit remains after two reflections ([#80](https://github.com/KasenDing/CabinRIR/issues/80)).
- [x] Check a [1500 Hz direct-path crossover](specs/crossover.md#cross-an-isolated-direct-path) at 16 and 48 kHz using isolated wave captures and geometric pressure, with known latency, reciprocal checks and no per-channel fit ([#83](https://github.com/KasenDing/CabinRIR/issues/83)).
- [x] Check [one shared lag on direct and reflected pressure](specs/crossover.md#cross-a-direct-path-and-one-reflection) against a known clock. The fitted lag improved both receivers together in only one of twelve floor cases ([#112](https://github.com/KasenDing/CabinRIR/issues/112)).
- [x] [Separate grid and reflection-order effects](specs/crossover.md#resolve-the-s4m1-dip-by-reflection-order) on the occupied hatchback S4/M1 path. Check complex pressure, reciprocity and energy decay at 10 and 12 PPW ([#164](https://github.com/KasenDing/CabinRIR/issues/164)).
- [x] Compare [blocked grid links at two cabin reflections](specs/wave_grid.md#locate-grid-links-at-two-cabin-reflections) with the continuous side glass and seat at 10 and 12 PPW ([#206](https://github.com/KasenDing/CabinRIR/issues/206)).
- [x] [Isolate endpoint interpolation](specs/wave_grid.md#isolate-the-hatchback-endpoint-weights) on the hatchback direct path and two pressure images. Check both directions and all 64 corner pairs per path at 10 and 12 PPW ([#216](https://github.com/KasenDing/CabinRIR/issues/216)).
- [x] Export an [experimental wave and early tensor](specs/crossover.md#render-an-experimental-hybrid-array) at 16 and 48 kHz. Preserve the full clock, check reciprocal order and report missing paths and cancellation per channel ([#157](https://github.com/KasenDing/CabinRIR/issues/157)).
- [x] [Render a hybrid array from the command line](specs/crossover.md#run-from-the-command-line) and report direction, missing specular paths and crossover cancellation in physical channel order ([#174](https://github.com/KasenDing/CabinRIR/issues/174)).
- [ ] Apply the crossover to calibrated wave and phase-preserving ray responses. Check path-dependent offsets and preserve the emission time in HDF5.
- [ ] Verification gate: reciprocity error < −40 dB, smooth crossover energy/phase continuity, and modal comparison against a cleaned CCSA vehicle anchor

## Phase 4 — Multi-Device Rendering & Speech ML Benchmarks

**Goal**: Make CabinRIR directly actionable for automotive AEC, beamforming, ICC, and KWS training.

- [x] Render [linear microphone mixtures](specs/rendering.md) from HDF5 responses and synchronized source tracks. Check direct convolution, gain, delay and physical channel order at 16 and 48 kHz ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Resolve [device-local microphone and loudspeaker positions](specs/rendering.md#place-microphones-on-a-device) from explicit poses. Simulate the configured two-microphone device, preserve channel order in HDF5 and reject placement inside a driver ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Check [explicit device positions](specs/parametric_cabin_spec.md#device-poses) against the air volume with seats alone and with occupants. Verify that both example microphone offsets on the pickup clear the front passenger ([#72](https://github.com/KasenDing/CabinRIR/issues/72)).
- [x] Resolve [door and dash speakers, roof and mirror microphones](specs/parametric_cabin_spec.md#resolve-channel-counts) from all named counts. Check [direct paths and channel order through HDF5](specs/rendering.md#render-a-configured-array) on all six occupied interiors ([#74](https://github.com/KasenDing/CabinRIR/issues/74)).
- [x] [Generate early array responses from the CLI](../README.md#simulate-the-configured-array) with explicit materials and seed. Verify all six occupied presets and retain silent channels in HDF5 ([#120](https://github.com/KasenDing/CabinRIR/issues/120)).
- [x] [Render a microphone WAV](specs/rendering.md#render-a-microphone-wav) from synchronized PCM or floating-point tracks. Replay both early and hybrid arrays without installing a solver ([#175](https://github.com/KasenDing/CabinRIR/issues/175)).
- [x] Place [headrest speakers and A-pillar microphones](specs/parametric_cabin_spec.md#headrest-and-front-pillar-pairs) in all six cabins. Check [driver occlusion and channel order](specs/rendering.md#headrest-speakers-to-pillar-microphones) with an explicit layout ([#148](https://github.com/KasenDing/CabinRIR/issues/148)).
- [x] [Record installed and device microphones together](specs/rendering.md#add-device-microphones-to-the-installed-array) from either simulation command. Preserve physical channel order through reciprocal execution and WAV replay ([#194](https://github.com/KasenDing/CabinRIR/issues/194)).
- [x] Define [dashboard, handheld and lap phone poses](specs/parametric_cabin_spec.md#front-seat-phone-poses). Check both microphones in all six cabins and [compare three pickup responses](specs/rendering.md#compare-three-front-seat-phone-positions) in HDF5 ([#150](https://github.com/KasenDing/CabinRIR/issues/150)).
- [x] Verify [local departure and arrival bearings](specs/rendering.md#check-a-direct-path) and complex pressure gains for an unobstructed pair. Test opposite microphone orientations, phase and distance scaling ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Read [single-radius SOFA transfer functions](specs/rendering.md#use-sofa-directivity-on-a-visible-path) for a source and microphone. Check complex ratios at measured bearings on a direct path ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Apply pressure gains before summing [visible direct sound and first-order reflections](specs/early_reflections.md). Check both legs for occlusion, preserve complex material phase and verify reciprocity on generated cabins ([#53](https://github.com/KasenDing/CabinRIR/issues/53)).
- [x] Check [second-order paths](specs/early_reflections.md#check-the-far-side-microphone) against 18 box images, an obstructed middle leg and the far-side hatchback microphone. Reverse the surfaces and directional gains when checking reciprocity ([#57](https://github.com/KasenDing/CabinRIR/issues/57)).
- [x] Render [directional early impulses](specs/early_reflections.md#apply-sofa-patterns-to-an-early-batch) for ordered device arrays, applying SOFA pressure ratios on each visible path. Verify directional nulls, phase and order at 16 and 48 kHz ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Build a [filtered early RIRTensor and replay a directional array](specs/rendering.md#render-an-array-through-directional-hdf5). Preserve the common filter delay and compare the microphone mix to direct convolution at both rates ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] [Hold out 36 horizontal bearings per measured ear](specs/rendering.md#hold-out-measured-receiver-bearings) and check the MIT KEMAR SOFA mirror convention against all 710 source directions ([#187](https://github.com/KasenDing/CabinRIR/issues/187)).
- [ ] Validate speech mouth and microphone patterns on measured devices. Extend directional evaluation beyond two reflections and account for diffuse energy.
- [x] Mix [synchronized microphone noise](specs/noise.md) at a target array SNR with one seeded offset and shared gain. Check replay, channel balance, silence and duration ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Read [synchronized McVAMPIRE driving noise](specs/noise.md#replay-a-measured-driving-condition) and check [SNR improvement at all 14 speeds](context/BEAMFORMING.md#driving-noise) with the same simulated steering weights and eight measured mouth positions ([#93](https://github.com/KasenDing/CabinRIR/issues/93)).
- [x] Apply [amplifier clipping and loudspeaker memory polynomials](specs/playback.md) to playback tracks before linear rendering. Check harmonic distortion, clipping bounds and the complete signal chain at 16 and 48 kHz ([#13](https://github.com/KasenDing/CabinRIR/issues/13)).
- [x] Evaluate [simulated steering on measured responses](context/BEAMFORMING.md) for all 56 ordered seat pairs. Compare the nearest microphone, free space, shoebox images and MPV paths through second order at three heights ([#90](https://github.com/KasenDing/CabinRIR/issues/90)).
- [x] Compare [wave steering on two grids](context/BEAMFORMING.md#band-limited-wave-steering) with matched controls across all 56 seat pairs at 500–1800 Hz. Check energy, M1 reciprocity and both output clocks ([#99](https://github.com/KasenDing/CabinRIR/issues/99)).
- [x] Preserve [digital transfer gain](context/ECHO_REPLAY.md#verify-digital-transfer-gain) when converting measured impulse weights. Check all 28 LS5 and LS6 paths at 16 and 48 kHz ([#155](https://github.com/KasenDing/CabinRIR/issues/155)).
- [x] Compare [adaptive echo cancellation](context/ECHO_REPLAY.md) on 28 measured loudspeaker paths with uniform, free-space, shoebox and MPV tap weights. Reverse the pilot and test utterances and report paired changes ([#107](https://github.com/KasenDing/CabinRIR/issues/107)).
- [x] [Extend adaptation to one second](context/ECHO_REPLAY.md#extend-adaptation-to-one-second) on the same held-out recordings. Compare paired changes and ranking reversals across 28 paths and six splits ([#180](https://github.com/KasenDing/CabinRIR/issues/180)).
- [x] [Hold two test recordings fixed](context/ECHO_REPLAY.md#hold-the-test-utterances-fixed) across three adaptation pilots and check when individual paths switch rank against Box ([#165](https://github.com/KasenDing/CabinRIR/issues/165)).
- [x] Test [hybrid echo priors against Box and MPV](context/ECHO_REPLAY.md#compare-hybrid-priors-on-a-shared-clock) on 28 measured replay paths at two resolutions and in both speech splits ([#159](https://github.com/KasenDing/CabinRIR/issues/159)).
- [x] Evaluate [wave and early steering over 500–4000 Hz](context/BEAMFORMING.md#wave-and-early-steering-through-the-crossover) with one 1500 Hz crossover on the seated MPV. Both grids beat Box on 19 of 56 ordered pairs. Individual channels show deep cancellation ([#114](https://github.com/KasenDing/CabinRIR/issues/114)).
- [ ] Reproducible sim-to-real benchmark comparing shoebox ISM (`pyroomacoustics`) vs. pure GA vs. CabinRIR hybrid RIRs on real in-car AEC and beamforming evaluation sets
