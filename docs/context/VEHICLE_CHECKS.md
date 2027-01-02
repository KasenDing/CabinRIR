# Vehicle evidence and comparison limits

These checks separate published vehicle descriptions from dimensions and air volumes produced by CabinRIR. The Camry model gives front headrest [spans](#front-headrests-in-the-camry) and [positions relative to the windshield](#how-far-behind-the-glass-are-the-front-headrests). GM drawings give crew cab and three-row seat spacing and van glass dimensions. In-Car McVAMPIRE provides measured minivan impulse responses.

Run the [comparison script](../../scripts/check_vehicle_evidence.py) from the repository root. The first comparison needs only the base package. With the geometry extra, check the MPV glass or rebuild every available cabin. The optional row comparison uses a [local verified archive](IN_CAR_MCVAMPIRE.md). All comparisons run offline.

```bash
python scripts/check_vehicle_evidence.py
python -m pip install -e ".[geometry]"
python scripts/check_vehicle_evidence.py --glazing
python scripts/check_vehicle_evidence.py --volumes
python scripts/check_vehicle_evidence.py --row-spacing data/mcvampire/In-Car_McVAMPIRE_V1.0.zip
```

## Published dimensions and channel counts

The relative difference is (preset − published) / published. The first two rows compare the synthetic width parameter with OEM shoulder room. Their measurement locations may differ, so the percentages cannot establish geometry accuracy.

| Quantity | Preset | Published | Absolute difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| SUV vs Rogue front shoulder room (m) | 1.53 | 1.43764 | 0.09236 | +6.42% |
| SUV vs Rogue second-row shoulder room (m) | 1.53 | 1.41986 | 0.11014 | +7.76% |
| Pickup vs GM crew cab longitudinal H-point spacing (m) | 0.86 | 0.894 | 0.034 | -3.80% |
| Pickup vs GM front outboard span (m) | 0.85 | 0.91 | 0.06 | -6.59% |
| Pickup vs GM rear outboard span (m) | 0.88 | 0.91 | 0.03 | -3.30% |
| MPV vs GM U/X windshield Y span (m) | 1.6 | 1.539 | 0.061 | +3.96% |
| MPV vs GM U/X windshield Z span (m) | 0.569 | 0.4495 | 0.1195 | +26.59% |
| MPV vs GM U/X rear glass Y span (m) | 1.6 | 1.4366 | 0.1634 | +11.37% |
| MPV vs GM U/X rear glass Z span (m) | 0.569 | 0.516 | 0.053 | +10.27% |
| MPV rows | 3 | 3 | 0 | +0.00% |
| MPV seats | 8 | 8 | 0 | +0.00% |
| MPV built-in speaker channels | 12 | 6 | 6 | +100.00% |
| MPV microphone channels | 8 | 14 | 6 | -42.86% |

### Front headrests in the Camry

How much space separates the headrests in front of a rear passenger? The [sedan](../../configs/vehicles/sedan.json) puts the two headrest centers closer together than the Camry model does. Its narrower headrests still leave **33 mm more space** between the inner edges in lateral projection.

#### Reproduce the comparison

Download **2012 Toyota Camry Detailed Finite Element Model, v5a, June 2016** from [CCSA](https://www.ccsa.gmu.edu/models/2012-toyota-camry/). Keep the original ZIP outside Git. The base installation suffices.

```bash
python scripts/check_vehicle_evidence.py --camry /path/to/2012-toyota-camry-detailed-v5a.zip
```

Credit the **Center for Collision Safety and Analysis (CCSA) at George Mason University** and the **Federal Highway Administration (FHWA)**. The archive README and vehicle file header require users to verify their own results, disclaim responsibility and request acknowledgment in resulting publications. [Ling et al. (2024), §1.3 and Fig. 2](https://www.mdpi.com/2075-1702/12/9/596#sec1dot3-machines-12-00596) list the Camry among public-domain crash models. The archive has no explicit redistribution license. This check reads the local release and publishes aggregate dimensions only.

The [reader](../../scripts/_camry.py) checks the catalog SHA-384 before reading any records. Its fixed fields and part IDs apply only to v5a. In `camry-detailed-v5a.key` collect the distinct `*NODE` references of the `*ELEMENT_SOLID` records for left foam 2005052 (`1130_headrest`) and right foam 2001053 (`1132_headrestR`). Each uses 3,532 nodes. Exclude the support bars, seat backs and added masses.

For each undeformed part, take the minimum and maximum lateral coordinates in meters. Width is their difference. Use the midpoint of each interval for spacing and the two inner endpoints for the gap. The [synthetic seats](../specs/parametric_cabin_spec.md#individual-seats) center the headrests on the seat references. The [mesh test](../../tests/test_seats.py) checks those centers and widths at the top faces.

| Front headrests | Sedan | Camry v5a | Absolute difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Left width (m) | 0.18 | 0.252911 | 0.0729111 | -28.83% |
| Right width (m) | 0.18 | 0.252923 | 0.0729228 | -28.83% |
| Midpoint spacing (m) | 0.76 | 0.799818 | 0.0398184 | -4.98% |
| Inner gap (m) | 0.58 | 0.546901 | 0.0330986 | +6.05% |

Differences use the unrounded FE projections as reference. The printed digits help reproduce the calculation. Vehicle tolerances and the effect of covers, loading and adjustment are unknown. A projected gap alone cannot establish an unobstructed acoustic path. Changing seat spacing alone to match the FE midpoints would increase the synthetic gap to about 0.620 m.

#### Does matching width also match volume?

No. The sedan boxes are narrower than the foam, yet each already occupies **6.94% more volume**. Matching the foam widths raises that difference to about **50%**. Keep the preset for baseline comparisons. The [wider pair](#which-direct-paths-cross-a-wider-headrest) tests the effect on paths.

The [same command](#reproduce-the-comparison) compares each box (0.12 m deep, 0.20 m high) with the net solid volume of the corresponding undeformed foam. The support bars, posts and any cover are outside this comparison.

| Front solid (m³) | Sedan box | Camry v5a foam | Absolute difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Left preset | 0.00432 | 0.00403955 | 0.000280453 | +6.94% |
| Left at foam width | 0.00606987 | 0.00403955 | 0.00203032 | +50.26% |
| Right preset | 0.00432 | 0.00403955 | 0.000280455 | +6.94% |
| Right at foam width | 0.00607015 | 0.00403955 | 0.0020306 | +50.27% |

Each part contains 2,584 eight-node bricks and 272 wedges with repeated final pairs of nodes. Cancel shared faces with opposite winding. Each remaining edge occurs once in each direction across 1,596 quadrilaterals and 24 triangles. This keeps the channel through the foam open.

For each triangle multiply its signed XY area by its mean height above a common horizontal plane. Sum these contributions, averaging the two diagonal splits of each quadrilateral. Half the sum of the absolute differences between splits bounds the change from choosing either diagonal independently on every face. This gives ±3.258 × 10⁻⁶ m³ per part (about 0.081%). Vehicle tolerances and deformation remain unknown.

For an independent check, integrate each trilinear brick including the repeated node slots. Sum the Jacobian determinants at all eight combinations of ±1/√3 on the reference cube [−1, 1]³, with unit weights. All 22,848 samples per part were positive. The totals (left 0.00403954736 m³, right 0.00403954525 m³) agreed with the surface calculation to within 10⁻¹⁶ m³ before rounding.

With the geometry extra, check the change in **synthetic** air volume at fixed seat centers and the [2000 Hz geometry target](#which-direct-paths-cross-a-wider-headrest). Widening the front pair displaces an extra `0.12 × 0.20 × (0.2529111 + 0.2529228 − 2 × 0.18) = 0.0035000136` m³. CAD gives the same decrease with seats alone (2.750359 → 2.746859 m³) and with the configured driver and rear passenger (2.664504 → 2.661004 m³). The Camry's enclosed air volume remains unknown.

```python
from dataclasses import replace

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin

sedan = replace(load_cabin_spec("configs/vehicles/sedan.json"), target_transition_hz=2000)
widths = (0.2529111, 0.2529228, *sedan.interior.headrest_widths[2:])
wide = replace(sedan, interior=replace(sedan.interior, headrest_width=widths))
for occupied in (False, True):
    for case in (sedan, wide):
        cabin = build_cabin(case, seats=True, occupants=occupied, seed=19, c0=343)
        print(cabin.report.volume_m3)
```

#### Check the Camry axes and scale

The archive gives lengths in mm. Before translation, map coordinates to the [cabin axes](../adr/0002-cabin-coordinate-frame.md) with (−*X*, −*Y*, *Z*) / 1000. This is a 180° rotation around the vertical axis with determinant +1 before scaling. Translation cancels in the headrest dimensions and volumes above.

To check the signs independently, match `*DATABASE_HISTORY_NODE_ID` labels to `*NODE` in `set-camry-detailed-v5a.key`.

- Engine top 9000024 lies forward of rear floor nodes 9000008 and 9000016 and above engine bottom 9000032.
- The right point has greater transformed Y in three left/right pairs. Check the rear floor (9000008/9000016), brake calipers (9000036/9000041) and rockers (9000066/9000058).

In the main vehicle file take the absolute X difference between wheel rotation axes. Use the first nodes of revolute joints 7 and 9 on the left (3582811/3582936) and 8 and 10 on the right (3582815/3582931). Both sides give 2.789996 m to six places. The [technical summary](https://doi.org/10.13021/G8N889), Table 2, gives 2790 mm for the FE model and 2769 mm for the separate 2014 test vehicle. Use the FE column for this scale check.

Node 9000074 is labeled centerline. Its position alone cannot establish the [floor origin](#does-the-front-floor-reach-the-windshield-base).

#### Which direct paths cross a wider headrest?

In the occupied synthetic sedan, widening just the front headrests blocks **S2→M3, S3→M2 and S4→M1** at either seat spacing. All three pairs retain first and second reflections. Moving only the seat centers changes some reflections but leaves direct visibility unchanged. These are simulated paths for a fixed 6 × 4 array. The two projected foam widths and midpoint spacing above are inputs to a sensitivity check. They do not predict measured sound in a Camry.

| Front spacing (m) | Front widths (m) | Direct | Single | Double |
| ---: | --- | ---: | ---: | ---: |
| 0.760 | 0.180 / 0.180 | 17 | 83 | 160 |
| 0.79981835 | 0.180 / 0.180 | 17 | 85 | 158 |
| 0.760 | 0.2529111 / 0.2529228 | 14 | 83 | 159 |
| 0.79981835 | 0.2529111 / 0.2529228 | 14 | 82 | 157 |

Keep the [geometry target](../specs/parametric_cabin_spec.md#individual-seats) at 2000 Hz in all four runs. The shortest triangle altitude with the wider pair is 48.89 mm. At 343 m/s the preset's 1420 Hz target requires 60.39 mm and the build fails. At 2000 Hz it requires 42.875 mm. Check wave solver stability separately.

Run from the repository root with the geometry and rendering extras. The seated driver follows the seat. The rear row and all transducers stay fixed. Each printed row sums the forward path counts over all 24 pairs.

```python
from dataclasses import replace

import numpy as np
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.materials import load_material_profile
from cabinrir.rendering import early_rir_tensor

sedan = replace(load_cabin_spec("configs/vehicles/sedan.json"), target_transition_hz=2000)
array = resolve_transducers(sedan)
profile = load_material_profile("configs/materials/illustrative_cabin.json")
half = 0.79981835 / 2
for widths in (None, (0.2529111, 0.2529228, 0.18, 0.18, 0.18)):
    for centers in (None, (-half, half, -0.44, 0, 0.44)):
        seats = replace(sedan.interior, headrest_width=widths, seat_center_y=centers)
        result = early_rir_tensor(
            replace(sedan, interior=seats),
            profile=profile,
            sources=array.speaker_layout,
            receivers=array.mic_array_layout,
            sample_rate_hz=16000,
            occupants=True,
            seed=19,
            max_order=2,
        )
        print(np.sum(result.metadata["path_counts"], axis=(0, 1)))
```

The [regression test](../../tests/test_headrest_paths.py) uses two synthetic 0.253 m widths at the original spacing. It checks the lost paths independently by intersecting each segment with the front headrest boxes and tracing the omnidirectional paths in reverse.

#### Does the foam block the same segments as the wider boxes?

**Of the three newly blocked paths above, only S2→M3 touches the foam at the preset spacing. At the Camry spacing none do.** With the geometry extra, add `--headrest-paths` to the [local Camry command](#reproduce-the-comparison). It checks the 24 sedan segments against the two front headrests alone.

| Center spacing (m) | Preset box contacts | Wider box contacts | Foam contacts | Extra foam contacts over preset |
| ---: | ---: | ---: | ---: | --- |
| 0.760000 | 4 | 8 | 6 | S1→M4, S2→M3 |
| 0.79981835 | 4 | 8 | 4 | None |

S1→M4 already lacks a direct path in the occupied sedan. Count it in this isolated test only. The foam pair retains all four preset contacts at both spacings.

Translate each undeformed foam by its bounding-box center to the sedan box center. For the second spacing set Y to ±0.399909175 m. Keep X, Z, orientation and array fixed. Split each [exterior quad](#does-matching-width-also-match-volume) from its lowest node ID to the opposite corner, then repeat with the other diagonal. Both splits and both tracing directions agree. The comparison excludes posts, covers, loading and the rest of the cabin. It tests the effect of shape on line of sight without registering a Camry array or changing the preset.

### Does the front floor reach the windshield base?

**The front floor starts behind the entire lower glass edge.** Projecting that edge vertically misses the part labeled `116_floorfront`. The [cabin frame](../adr/0002-cabin-coordinate-frame.md) needs a floor reference below the windshield base.

Run the [same offline command](#reproduce-the-comparison) with the CCSA and FHWA Camry v5a ZIP. The [reader](../../scripts/_camry.py) uses the undeformed `*ELEMENT_SHELL` connectivity. The windshield midlayer, top and bottom (2000290, 2000647 and 2000648) each have 12,595 elements with identical connectivity on the same 12,794 nodes. Count the perimeter once. The reference shell omits the offsets to the glass faces. The exposed area behind trim is unknown.

1. Count unordered edges per part, ignoring the repeated fourth corner of a triangle. Edges used once form the boundary. The glass has one loop of 441 edges. Split it at the Y extremes. The two arcs increase in Y from vehicle left to right.
2. Cut at the midpoint of the glass Y span. Interpolate X and Z linearly along each crossing edge. The arc with lower Z there has 158 edges. The other has 283. Use the rearward run and rise between crossings to compute the chord angle from horizontal. The [generic sedan](../specs/parametric_cabin_spec.md#21-cabin-envelope-9-parameters) uses a planar windshield from sill to roof eave. A curved glass chord gives no local reflection normal.
3. For part 2000125, subtract the largest X on the lower glass arc from the smallest X of all referenced floor nodes. The projected intervals are **0.158116 m apart**. In the mid-width section alone, subtract the lower glass crossing X from the first floor boundary crossing X. The separation is **0.344048 m**. These distances measure longitudinal coverage only.

| Windshield chord | Sedan | Camry v5a | Absolute difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Rearward run (m) | 0.737595 | 0.820547 | 0.0829519 | -10.11% |
| Rise (m) | 0.479 | 0.393155 | 0.0858447 | +21.83% |
| Rake from horizontal (°) | 33 | 25.6008 | 7.39915 | +28.90% |

These comparisons cancel any common translation. The width midpoint defines a repeatable cut through the glass. Keep this cut for the roof sections and footwell openings below.

#### How far behind the glass are the front headrests?

The sedan puts both centers **451 mm farther forward along X** than the Camry model does, measured from each lower windshield edge. The X difference is independent of the floor estimate. The exposed glass edge behind the dash and the Camry seat adjustments are unknown. Keep the generic preset unchanged.

Run the [same command](#reproduce-the-comparison). Average Y over the [four wheel joint nodes](#check-the-camry-axes-and-scale), 1.159 mm left of the glass width midpoint. Use X at the lower glass crossing there. For Z use the paired floor estimate below. Subtract the resulting structural origin from each point after axis conversion, keeping Z vertical. Take the midpoint of each axis range of the [foam nodes](#reproduce-the-comparison). These are bounding-box centers, independent of foam density.

| Front box center (m) | Sedan | Camry foam bounds | Sedan − Camry |
| --- | ---: | ---: | ---: |
| Left X | 1.047590 | 1.499063 | -0.451473 |
| Left Y | -0.380000 | -0.399805 | +0.019805 |
| Left Z | 0.783200 | 0.876016 | -0.092816 |
| Right X | 1.047590 | 1.499063 | -0.451473 |
| Right Y | 0.380000 | 0.400013 | -0.020013 |
| Right Z | 0.783200 | 0.876087 | -0.092887 |

At the sedan's 1.22 m height the [seat geometry](../specs/parametric_cabin_spec.md#individual-seats) limits X to `1.05 + 0.12 + 0.04 + 0.34 × 1.22 × tan(32°) = 1.469196 m`. The terms are the row reference, slide, backrest midpoint offset and lean. Even at these limits the center falls **30 mm short** relative to the lower glass. The [dash comparison](#does-the-dashboard-change-the-headrest-comparison) tests this choice of reference.

For each lateral offset, average the left and right heights of part 2000125 at distance *x* behind the glass, splitting quads along nodes 1–3. Call this *H(x)*. Extrapolate the line through 0.40 and 0.60 m to get *H(0) = 3 H(0.40) − 2 H(0.60)*. Glass height is the lower crossing Z minus *H(0)*. Check the largest absolute height residual at 0.50, 0.70 and 0.80 m.

| Lateral offset per side (m) | Glass height (m) | Max check residual (m) |
| ---: | ---: | ---: |
| 0.30 | 0.688366 | 0.016959 |
| 0.40 | 0.704857 | 0.000753 |
| 0.50 | 0.703951 | 0.000979 |

Use ±0.40 m near the foam centerlines to avoid the [raised tunnel](#how-much-space-separates-the-roof-and-front-floor). Varying the offset moves both Z values by up to 16.5 mm. The residuals check the line only over the sampled panel. They cannot locate the carpet under the glass or establish an [enclosed air volume](#does-the-camry-mesh-enclose-passenger-air).

#### Does the dashboard change the headrest comparison?

**The 30 mm shortfall depends on where the exposed glass begins.** The [same command](#reproduce-the-comparison) locates the front edge of `937_dashmain` (2000685) in the Camry v5a model. At each Y offset from the wheel centerline, take the smallest X where a shell edge crosses the cut. Some edges belong to three faces, so keep every occurrence and require a unique first crossing.

Project that point vertically onto the windshield and also find the closest point in the same XZ cut. Split glass quads along corners 1–3 and restrict each closest point to its triangle's cut segment. Both X offsets below start at the **local** lower glass edge. Changing the diagonal to 2–4 moves the reported distances by less than 0.003 mm.

| Y offset (m) | Vertical X (m) | Vertical gap (m) | Nearest X (m) | Distance in cut (m) |
| ---: | ---: | ---: | ---: | ---: |
| -0.40 | 0.037656 | 0.015240 | 0.031059 | 0.013217 |
| 0.00 | 0.039904 | 0.018991 | 0.031522 | 0.016310 |
| 0.40 | 0.041510 | 0.017115 | 0.034092 | 0.014846 |

Subtract only the **centerline** X offsets from 1.499063 m. Using the vertical projection would put both foam centers at X = 1.459159 m. The nearest projection gives 1.467541 m. Both fit the sedan's longitudinal range. To reproduce those X positions with `build_cabin(spec, seats=True)`, set both front slides to +0.12 m, both front reclines to 32° and `row1_x` to 1.039963 or 1.048345 m respectively. Keep the rear seats unchanged.

At the centerline the leading dash edge still lies 16 mm from the nearest glass point in the cut. These reference sheets leave the seal and exposed edge unresolved. Keep the structural origin and preset unchanged until the exposed edge and actual seat setting are known.

#### How much space separates the roof and front floor?

Run the [same Camry check](#reproduce-the-comparison). At 1.00 m behind the lower glass, the middle of the front floor sits **143 mm above** the mean of the two side samples. The outer roof rises by only 16 mm over the same span. The [empty synthetic sedan](../specs/parametric_cabin_spec.md#empty-cabin-shells) has a flat floor and no lateral roof curvature. A single adjustment to its height cannot match both the middle and sides.

Use the [lower windshield crossing](#does-the-front-floor-reach-the-windshield-base) as the horizontal reference. Move rearward by the X offset and cast vertical lines at Y offsets −0.40, 0 and +0.40 m. At each location subtract front floor Z (2000125) from outer roof Z (2000222). All distances in the table are in metres. Floor rise is the middle floor Z minus the mean of left and right floor Z. A dash marks a missing intersection.

| X offset | Left | Middle | Right | Floor rise | Roof member | Drop at middle |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1.00 | 1.196567 | 1.068609 | 1.196210 | 0.143357 | 2000277 | 0.021266 |
| 1.25 | 1.240596 | 1.117103 | 1.243588 | 0.137276 | 2000624 | 0.014300 |
| 1.40 | 1.249188 | — | 1.251123 | — | — | — |
| 1.50 | 1.252453 | 1.202822 | 1.252893 | 0.061594 | 2000286 | 0.012783 |
| 1.55 | 1.253464 | 1.212732 | 1.254824 | 0.053170 | 2000286 | 0.026870 |
| 1.60 | 1.253664 | 1.217126 | 1.253793 | 0.048386 | — | — |

The final columns give the lowest of four selected roof parts at mid-width and its drop below the outer sheet. Check the front header bracket (2000277), two crossmembers (2000624 and 2000287) and the roof bow (2000286). Moving just 50 mm rearward from X = 1.50 m changes the bow drop by 14.1 mm. Record the position relative to each reinforcement when measuring a headliner.

The [reader](../../scripts/_camry.py) splits each quadrilateral along corners 1–3, interpolates Z using barycentric coordinates in XY and counts a shared edge once. Distinct heights on the same part would be ambiguous. As a sensitivity check, cycling each quad by one corner selects diagonal 2–4. Both splits give 18 roof hits and 17 floor hits. The middle at X = 1.40 m misses part 2000125 on both splits. Leave it open. The maximum changes are below 0.075 mm for the 17 spans, 0.019 mm for floor rise and 0.009 mm for the reported roof drops. These figures quantify interpolation sensitivity only.

**These are structural spans.** The planes in `combine.key` and the mass entries in `set-camry-detailed-v5a.key` serve other purposes. The ground wall for node set 1000003 sets road height to zero. Under `Added Masses (for missing components)`, the roof and front floor receive about 15 and 11 kg respectively. Those entries add no surfaces. The table excludes seat and console solids, panel thicknesses and [local carpet supports](MATERIAL_CHECKS.md#is-the-carpet-a-fixed-distance-above-the-floor). It cannot set the cabin floor origin, headliner air gap or enclosed air volume.

#### Does the Camry mesh enclose passenger air?

**No. Two paths reach the exterior through the front floor. Two others reach the [trunk](#does-the-rear-shelf-separate-the-trunk).** Check every element along the paths because another part could cover a hole in one panel.

Use the [same local CCSA and FHWA v5a ZIP](#reproduce-the-comparison). The optional second pass keeps all vehicle nodes in memory and streams the elements. The base installation suffices.

```bash
python scripts/check_vehicle_evidence.py --camry /path/to/2012-toyota-camry-detailed-v5a.zip --openings
```

Use metres, X rearward and Y to the right from the [lower glass crossing](#does-the-front-floor-reach-the-windshield-base). Keep Z above the road. The common start (1.000, 0, 1.130) lies between the front floor at Z = 0.3410 and outer roof at 1.4096. Move forward to X, sideways to Y, down to Z = 0.050, then out to Y = −1.100 on the left or +1.100 on the right. Both ends lie beyond all main-file nodes in Y.

| Side | X | Y | Forward | Sideways | Down | Out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Left | 0.737 | −0.596 | 0.1380298 | 0.0242288 | 0.0154536 | 0.1081499 |
| Right | 0.736 | +0.591 | 0.1370298 | 0.0259849 | 0.0153062 | 0.1066079 |

The last four columns give lower bounds on clearance in metres. The [check](../../scripts/_camry_openings.py) encloses each of the main file's 2,032,594 shells, 218,785 solids and 5,886 beam axes in its axis-aligned box. Use the first two nodes for beams. For each straight leg and box, take the largest of their three interval gaps, counting overlap as zero. Keep the minimum across boxes and report the limiting part ID. This bound holds for either diagonal of a quadrilateral. Expanding each leg by 0.015 m in all directions, including its ends, leaves the boxes disjoint. Contact or overlap would leave that route unresolved.

Both minima occur on the front floor (2000125). The vertical lines miss this sheet at the chosen positions and hit it 0.030 m forward and rearward. Each path clears a square 0.030 m across.

Separate checks on this release place all nine auxiliary instrument solids in `set-camry-detailed-v5a.key` at X ≤ −0.262 m or X ≥ 1.761 m. The translated impact wall in `combine.key` is at X ≈ −1.159 m and the ground at Z = 0. Mass points and discrete connectors supply no enclosing faces.

#### Does the rear shelf separate the trunk?

**Both paths through the rear shelf clear a square 0.100 m across.** The [same `--openings` command](#does-the-camry-mesh-enclose-passenger-air) checks all four routes in one pass over the main file's elements. Closing the front floor alone still leaves the luggage space connected.

From the same start, rise to Z = 1.200 m. Move rearward along Y = 0 to X = 2.650 m, lower to Z = 1.110 m and continue rearward to X = 2.795 m. The smallest clearance bound is **0.055253 m** over the rear seat foam (2001025). Turn sideways to Y = −0.395 m on the left or +0.385 m on the right, then descend to Z = 0.700 m.

Both descents miss the shelf (2000147). The trunk floor (2000204) below each endpoint is near Z = 0.451 m. Moving either vertical line 0.100 m forward or rearward hits the shelf between the descent heights. The shelf sets the clearance bounds on the descents, about 0.062121 m left and 0.061057 m right. We selected the positions by inspecting openings in XY. These checks give no maximum opening size.

A separate check puts the nine auxiliary solids below Z = 0.886 m and forward of X = 2.462 m, clear of both routes. These checks omit shell thicknesses, beam sections, offsets, seals and missing coverings. They cannot establish leakage in a real car. Before comparing [air volumes](#synthetic-air-volumes), document how the reconstructed boundary blocks all four paths and which solids it retains. Verify closure over the entire surface. The paths add no features to the acoustic mesh.

#### Cabin-facing surfaces, closures and comparable air volumes

With the `geometry` extra and the same local CCSA and FHWA Camry v5a ZIP, locate every cabin-facing surface group in the [structural reference frame](#how-far-behind-the-glass-are-the-front-headrests), audit the explicit closures and included foam solids, and compare closed passenger air volumes against the [synthetic sedan](../../configs/vehicles/sedan.json):

```bash
python scripts/check_vehicle_evidence.py --camry /path/to/2012-toyota-camry-detailed-v5a.zip --cavity
```

The [cavity analyzer](../../scripts/_camry_cavity.py) verifies the archive SHA-384, maps all 2,255,339 undeformed nodes to cabin axes relative to the structural origin `(1.153533, 0.000000, 0.263689)` m, and reports axis-aligned bounds for 15 cabin-facing structural, glazing, trim and seat groups.

| Surface group | Parts | Elements | X range (m) | Y range (m) | Z range (m) |
| --- | ---: | ---: | --- | --- | --- |
| Windshield (2000290/647/648) | 1 | 12,595 | [-0.000, 0.908] | [-0.741, 0.744] | [0.697, 1.098] |
| Rear glass (2000291/977/978) | 1 | 10,410 | [2.297, 3.153] | [-0.661, 0.666] | [0.791, 1.113] |
| Front side glass (2000369, 2000554) | 2 | 7,002 | [0.446, 1.452] | [-0.813, 0.813] | [0.635, 1.092] |
| Rear side glass (2000365/547/364/546) | 4 | 9,804 | [1.496, 2.505] | [-0.805, 0.805] | [0.686, 1.096] |
| Roof outer sheet (2000222) | 1 | 25,004 | [0.812, 2.358] | [-0.576, 0.578] | [1.070, 1.181] |
| Roof headers and bows (8 parts) | 8 | 23,900 | [0.808, 2.358] | [-0.529, 0.532] | [1.066, 1.179] |
| Front and rear floor pans (2000125/143/134/123) | 4 | 100,348 | [0.267, 2.700] | [-0.714, 0.714] | [-0.102, 0.228] |
| Firewall and cowl (2000082/173/172) | 3 | 42,079 | [-0.009, 0.394] | [-0.741, 0.741] | [-0.035, 0.727] |
| Rear parcel shelf (2000147) | 1 | 12,937 | [2.557, 3.175] | [-0.522, 0.521] | [0.584, 0.780] |
| Interior door trims (front and rear) | 30 | 72,958 | [0.295, 2.480] | [-0.798, 0.800] | [0.076, 0.792] |
| A/B-pillar interior trims (10 parts) | 10 | 19,403 | [0.169, 1.557] | [-0.752, 0.753] | [0.046, 1.062] |
| Dashboard and steering assembly | 64 | 75,452 | [0.040, 0.892] | [-0.737, 0.741] | [0.065, 0.839] |
| Center console assembly | 13 | 19,044 | [0.358, 1.508] | [-0.193, 0.181] | [-0.015, 0.513] |
| Front seats (solids and frames) | 112 | 137,945 | [0.776, 1.577] | [-0.660, 0.660] | [-0.019, 0.983] |
| Rear seats (bench, 60/40 back, bolsters) | 41 | 110,460 | [1.688, 2.566] | [-0.743, 0.742] | [0.063, 0.913] |

**Included interior solids.** Integrating all 2×2×2 Gauss–Legendre Jacobian samples across the 19 cabin-interior `*ELEMENT_SOLID` parts yields strictly positive Jacobians everywhere:

- **Front seat foams (6 parts: `2005050`, `2005049`, `2005052`, `2000920`, `2000919`, `2001053`):** `0.078374 m³` (`0.039187 m³` per seat).
- **Rear seat foams and side airbags (7 parts: `2001015`, `2001024`, `2001025`, `2001026`, `2001031`, `2001044`, `2001045`):** `0.083549 m³`.
- **Total seat foam solids (13 parts):** `0.161923 m³`. With seat shells and hollow rear bench/backrest enclosures (`1160_benchseatbase`, `1191–1194`), installing all 153 seat parts reduces enclosed cabin air by `0.4883 m³` at 10 mm resolution (versus `0.2278 m³` for the five solid synthetic sedan seats).
- **Interior door trim foams (6 parts: `2000898`, `2000908`, `2000981`, `2001034`, `2001033`, `2001043`):** `0.004129 m³`.

**Explicit closure assumptions and verification.** At `h = 10 mm` (checked against `h = 15 mm` for grid convergence), the cavity builder closes the open crash model with four explicit structural patches and verifies watertight enclosure over the entire 3D surface (zero contact with the exterior domain border):

1. **Front and rear floor pans (`2000125`, `2000143`, `2000134`, `2000123`, `2000135`, `2000136`, `2000082`):** 2D XY topological hole-filling (`554` voxels at 10 mm) seals both documented footwell passages (`floor_left` and `floor_right` verified blocked).
2. **Rear parcel shelf (`2000147` and side shelf panels):** 2D XY topological hole-filling (`686` voxels) seals both documented trunk passages through the shelf (`shelf_left` and `shelf_right` verified blocked).
3. **Firewall and cowl (`2000082`, `2000173`, `2000172` and lower supports):** 2D YZ hole-filling (`330` voxels) closes pedal, HVAC and steering-column pass-through cutouts.
4. **Rear trunk bulkhead plane (`X = 2.557 m`, forward edge of `171_shelfpanel`, `|Y| ≤ 0.74 m`, `0.05 ≤ Z ≤ 0.78 m`):** separates the passenger space from the trunk behind the folding 60/40 rear seatback (`11,026` voxels) so seat-free and seated cavities share a consistent trunk boundary.
5. **Perimeter seal radius (`30 mm`) and hollow-shell IP/console solidification:** seals residual unmodeled glass-to-cowl (`~16 mm`) and door weatherstrip gaps before geodesic dilation back to the structural wall (`~occ`), and closes the hollow interiors behind the thin-shell dashboard fascia (`Z ≥ 0.25 m`, preserving open under-dash footwells) and inside the center console (`1171–1185`). A second dashboard variant extends the solid dashboard vertically to the floor to match the synthetic sedan's [no-footwell approximation](../specs/parametric_cabin_spec.md#dashboard-and-center-console).

**Which volumes are comparable, and what remains unavailable.** Comparing against the [synthetic sedan](../../configs/vehicles/sedan.json):

- **Comparable (unlined roof / bare floor structural reference):** `Empty shell` (retaining Camry interior door and A/B-pillar trims, whose inner spacing matches `cabin_width_shoulder = 1.46 m`), `Fixed trim` (adding solidified dashboard, steering and console), and `With seats` (unoccupied, all 153 seat parts retained).
- **Unavailable (`With occupants`):** `set-camry-detailed-v5a.key` models the HIII 50th driver (`DUM_1 = 78.5 kg`) and HIII 5th passenger (`DUM_2 = 62.2 kg`) solely as ten lumped `*ELEMENT_MASS` point nodes with zero surface or solid geometry. Occupied reference air volume is reported as `unavailable` rather than estimated.
- **Unmodeled trim bias (headliner and carpet):** `set-camry-detailed-v5a.key` represents omitted interior linings only via `*ELEMENT_MASS_PART` added masses on the roof outer sheet (`2000222`: `15 kg`), front floor (`2000125`: `11 kg`), and rear floor pans (`2000143`: `16 kg`, `2000134`: `16 kg`). Because actual Camry headliner and carpet surfaces are absent, all Camry v5a volumes below represent an unlined-roof, bare-floor upper-bound structural reference cavity.

Each Camry midpoint volume is `V_free + 0.5 × V_boundary`, which cancels first-order `O(h)` zero-thickness shell rasterization bias; `Half-voxel ±` reports `0.5 × V_boundary` at `h = 10 mm`, and `Grid Δ` reports the midpoint shift from `h = 15 mm` to `h = 10 mm` (`≤ 0.015 m³`, `< 0.5%`).

| Configuration | Sedan (m³) | Camry v5a (m³) | Half-voxel ± (m³) | Grid Δ (m³) | Absolute difference (m³) | Relative difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty shell (with door/pillar trims) | 3.5383 | 3.6445 | 0.0616 | +0.0099 | 0.1062 | -2.91% |
| Fixed trim (open footwells) | 2.9782 | 3.3079 | 0.0642 | +0.0129 | 0.3298 | -9.97% |
| Fixed trim (no-footwell dash) | 2.9782 | 3.1153 | 0.0599 | +0.0144 | 0.1371 | -4.40% |
| With seats (open footwells) | 2.7504 | 2.8196 | 0.0709 | +0.0132 | 0.0693 | -2.46% |
| With seats (no-footwell dash) | 2.7504 | 2.6270 | 0.0666 | +0.0147 | 0.1234 | +4.70% |
| With occupants | 2.6645 | unavailable | — | — | — | — |

The sensitivity cases below quantify the impact of excluding interior door trims, shifting the rear trunk bulkhead `+93 mm` rearward (to `X = 2.650 m`), leaving the thin-shell dashboard and console hollow, or increasing the perimeter seal radius from `30 mm` to `35 mm`:

| Variant | Free voxels (m³) | Midpoint (m³) | Half-voxel ± (m³) |
| --- | ---: | ---: | ---: |
| Empty structural steel (excluding door trims) | 3.8130 | 3.8831 | 0.0701 |
| Empty shell (rear bulkhead at X=2.650 m) | 3.6144 | 3.6762 | 0.0618 |
| With seats (hollow unsealed IP and console shells) | 2.9536 | 3.0304 | 0.0768 |
| With seats (perimeter seal radius 35 mm) | 2.7666 | 2.8454 | 0.0788 |

Omitting under-dash footwells accounts for `0.1926 m³` in the Camry (`Fixed trim` shifts from `3.3079` to `3.1153 m³`, reducing the synthetic sedan's relative difference from `-9.97%` to `-4.40%`; `With seats` shifts from `-2.46%` to `+4.70%`). These figures are structural FE cavity bounds for one 2012 Camry model and do not validate real headliner/carpet thicknesses, seat compression, or occupied air volume.

### Rogue geometry candidate

George Mason University's Center for Collision Safety and Analysis (CCSA) lists the [2020 Nissan Rogue FE Model v3](https://www.ccsa.gmu.edu/models/2020-nissan-rogue/) (August 2024). [Pages 2–3 of the presentation](https://www.ccsa.gmu.edu/wp-content/uploads/2024/08/2020-nissan-rogue-documentation-v3.pdf#page=2) identify the S FWD vehicle. The [DataCite record](https://api.datacite.org/dois/10.13021/xb7g-8z06) covers the presentation and lists no license. Terms for using, adapting and redistributing the v3 model remain unverified. No model files were used here.

Nissan's [2020 Rogue specifications](https://usa.nissannews.com/en-US/releases/2020-nissan-rogue-press-kit) give front and second-row shoulder room of 56.6 and 55.9 inches. Conversion uses exactly 0.0254 m per inch. If rounded to the nearest tenth of an inch, the quoted values carry up to 0.00127 m of rounding error. Measurement uncertainty is unavailable. The [synthetic SUV](../../configs/vehicles/suv.json) uses one `cabin_width_shoulder` for both rows. Check seat reference points, height and trim boundaries before fitting it.

Once permissions are clear, verify the following before comparing air volumes.

- **Scale.** Confirm the model's length unit independently. Check wheel centers against Nissan's 106.5 in wheelbase (2.70510 m) and 62.8 in front and rear tracks (1.59512 m). These exterior dimensions serve only as scale checks.
- **Axes.** [Page 7](https://www.ccsa.gmu.edu/wp-content/uploads/2024/08/2020-nissan-rogue-documentation-v3.pdf#page=7) shows local accelerometer ZA pointing up. The [inertia diagram on p. 9](https://www.ccsa.gmu.edu/wp-content/uploads/2024/08/2020-nissan-rogue-documentation-v3.pdf#page=9) shows +Z down. Neither establishes the global mesh frame. Record the transform to [CabinRIR coordinates](../adr/0002-cabin-coordinate-frame.md), including any reflection and the floor origin below the windshield base. Verify +Z toward the roof. Check the left/right node pairs on p. 7 after transformation. The right node should have greater Y on both the rear crossmember (3881155/3881156) and the rear sills (3881120/3881127). Both midpoints should have greater X than engine-top node 3881154.
- **Closure.** Document sealed openings, cargo coupling and retained interior solids. Verify a watertight air boundary for the same configuration as the synthetic cabin.

### Crew cab row spacing

The [pickup preset](../../configs/vehicles/pickup.json) places the rear hip reference point (H-point) **34 mm closer** to the front one than GM's nominal crew cab drawing does. Compare the longitudinal separation along +X. Subtracting positions removes the need to locate the firewall in the drawing.

- **Drawing.** General Motors, [*Full Size C/K Light Duty Pickups – 2007*, printed p. 41](https://www.gmupfitter.com/wp-content/uploads/2021/05/2007_LD_LDPickups.pdf#page=45), drawing ANC32358.5 marked “GMT 900 2007”. Use the lower view, CK 100 43. The [model chart on printed p. 1](https://www.gmupfitter.com/wp-content/uploads/2021/05/2007_LD_LDPickups.pdf#page=5) identifies 43 as the four-door crew cab. The upper view shows an extended cab (53). The two H-point dimensions from the same vertical datum give (2361.0 − 1467.0) mm = 0.894 m. The bracketed inch values give (92.95 − 57.76) in × 0.0254 m/in = 0.893826 m. Use the metric values to avoid rounding the dimensions twice.
- **Preset.** Subtract the [row references](../specs/parametric_cabin_spec.md#22-seats--interior-architecture) before any individual seat slides. Here `row2_x − row1_x` = 1.80 − 0.94 = 0.86 m and all slides are zero. The comparison excludes lateral and vertical displacement. It uses the design H-points, independent of how the cushions deform under load.

If the metric dimensions were rounded to the nearest 0.1 mm, rounding alone contributes at most 0.1 mm to their difference. Seat adjustment, manufacturing tolerance and measurement uncertainty are unknown. [CCSA's 2007 Chevrolet Silverado validation report](https://www.ccsa.gmu.edu/wp-content/uploads/2016/11/2007-chevy-silverado-detailed-validation-v3.pdf#page=2) describes a four-door, short-box crew cab on p. 2. That body description cannot establish the seat settings in the FE model. No FE data entered the comparison. Row spacing alone leaves the [pickup air volume](#synthetic-air-volumes) unverified.

### Crew cab seat centers

The same GM manual shows the outboard H-points 455.0 mm on either side of the centerline, 910.0 mm apart. See the two lower A95 and AN3 views on [printed p. 39, ANC32358.3](https://www.gmupfitter.com/wp-content/uploads/2021/05/2007_LD_LDPickups.pdf#page=43) and the lower A68 crew cab view on [printed p. 40, ANC32358.4](https://www.gmupfitter.com/wp-content/uploads/2021/05/2007_LD_LDPickups.pdf#page=44). The upper rear-seat views are for cab 53. Compare the metric spans directly. Rounding to the nearest 0.1 mm would contribute at most 0.05 mm to each quoted span. The drawing gives no measurement uncertainty.

Assume each H-point lies on its seat's lateral centerline. The generic pickup gives 850 mm in front and 880 mm at the rear. Its two-seat rule reaches only 860 mm at the largest supported console width. To change the spans alone, supply [absolute Y coordinates](../specs/parametric_cabin_spec.md#individual-seats) in meters. The following experiment leaves the longitudinal discrepancy, seat shape, shell and fixed array untouched.

```sh
python -m pip install -e ".[geometry,calibration,rir]"
out=$(mktemp -d)
python - <<'PY' > "$out/crew.json"
import json
from cabinrir.geometry import load_cabin_spec

data = load_cabin_spec("configs/vehicles/pickup.json").to_dict()
data["interior"]["seat_center_y"] = [-0.455, 0.455, -0.455, 0, 0.455]
print(json.dumps(data))
PY
python -m cabinrir build-shell "$out/crew.json" --occupants
for cabin in configs/vehicles/pickup.json "$out/crew.json"; do
    for order in 1 2; do
        python -m cabinrir simulate-early "$cabin" --occupants --seed 19 --max-order "$order" \
            --materials configs/materials/illustrative_cabin.json \
            --output "$out/$(basename "$cabin")-$order.h5"
    done
done
```

Both occupied meshes enclose 3.1834 m³. In the [early array experiment](../../README.md#simulate-the-configured-array) at 16 kHz, both have 16 direct paths among 24 pairs. At first order the generic pickup has a path for every pair. With wider spacing, speakers 1 and 2 each have no path to microphones 3 and 4. Second order adds 2, 1, 1 and 2 paths to these four pairs in speaker-major order. A silent first-order channel therefore depends on the modeling choices. This simulation checks sensitivity to position. The drawings provide no acoustic measurement, trim validation or independent volume reference.

### Three-row seat spacing and headrest clearance

Can a seat slide change which microphones have a path while air volume stays fixed? [GM *Full Size C/K Utilities – 2021*, p. 16](https://www.gmupfitter.com/wp-content/uploads/2021/05/2021_R_FULL_LD_Util_043020.pdf#page=19) gives nominal longitudinal H-points from the front axle in drawing ANC32358.9, revised 2020-04-30. Read the metric dimensions. Both views give 1493.0 and 2418.0 mm for rows 1 and 2. Row 3 is at 3252.0 mm for CK10706 (upper) and 3302.0 mm for CK10906 (lower). The inch callouts are rounded separately.

| Spacing (mm) | MPV | GM | Absolute difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Rows 1–2, both | 900 | 925 | 25 | −2.70% |
| Rows 2–3, CK10706 | 850 | 834 | 16 | +1.92% |
| Rows 2–3, CK10906 | 850 | 884 | 34 | −3.85% |
| Rows 1–3, CK10706 | 1750 | 1759 | 9 | −0.51% |
| Rows 1–3, CK10906 | 1750 | 1809 | 59 | −3.26% |

Use the first row as a common datum. The [comparison](../../scripts/_row_spacing.py) adds 25 mm to every second-row seat and 9 or 59 mm to every third-row seat via `seat_fore_aft_offset`. Keeping `row2_x` fixed also keeps the console fixed. The shell, transducers and occupant mask stay the same. The nominal spacings give no tolerance for actual seat settings. These are different vehicles and the MPV anchors only approximate H-points.

Run `--row-spacing ZIP` for forward path counts at 343.2 m/s with seed 19. The first array uses the five preset occupants. The second keeps all seats without occupants and fixes the eight forward mouth positions and fourteen microphones at the [lower wave placement](#check-all-mouth-positions-against-the-wave-grid) with M1 at (0.635, −0.420, 1.21) m. We translated relative positions from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No measured audio enters these counts.

| Array | Spacing | Air (m³) | Direct | First | Second |
| --- | --- | ---: | ---: | ---: | ---: |
| Occupied | Preset | 5.193610 | 48 | 333 | 781 |
| Occupied | CK10706 | 5.193610 | 48 | 320 | 799 |
| Occupied | CK10906 | 5.193610 | 48 | 322 | 808 |
| Mouths | Preset | 5.404096 | 90 | 493 | 927 |
| Mouths | CK10706 | 5.404096 | 96 | 487 | 942 |
| Mouths | CK10906 | 5.404096 | 96 | 497 | 963 |
| Mouths | Row 2 +24 mm | 5.404096 | 94 | n/a | n/a |
| Mouths | Row 2 +25 mm | 5.404096 | 96 | n/a | n/a |

For the 12 × 8 occupied array, S1→M7 and S2→M8 have no path through order two at the preset spacing. Both GM trials connect these channels within two reflections. For the 8 × 14 mouth array, S3 and S5 gain direct paths to M9–M12 and S7 loses direct paths to M2 and M3. The second row alone reproduces these direct changes.

S5→M10 and S5→M12 just clear the second-row headrests at +25 mm. Check the threshold directly from the [seat frame](../../src/cabinrir/geometry/_seat_frame.py). The original front edge is at `x = 1.81 − 0.02 + 0.34 × 1.42 × tan(24°)` m and the top is at `z = 0.56 × 1.42 + 0.22` m. Interpolate each segment at that height and subtract the front-edge X. Both crossings occur at a slide of 24.604 mm. At +25 mm the vertical clearance at the edge is only 0.142 mm. Real trim, pose and registration uncertainty could reverse this result. These ray counts test sensitivity within one synthetic shell. They cannot establish measured pressure, real seat settings or a reference air volume.

### GM U/X van glass projections

GM's [2006 U/X Crossover Sport Van manual, printed p. 6](https://www.gmupfitter.com/wp-content/uploads/2021/05/2006_LD_UXCrossoverSportVan.pdf#page=8) shows the X88 van labeled 122″ in drawing ANB01673b, “Glass Area – U/X12200”. The [model chart on printed p. 1](https://www.gmupfitter.com/wp-content/uploads/2021/05/2006_LD_UXCrossoverSportVan.pdf#page=3) identifies X88 as Chevrolet. Read the front and rear views at the bottom of the sheet. Divide the metric dimensions by 1,000 to obtain the Y and Z spans in meters. Bracketed values are inches.

**The drawing gives a rear pane 0.0665 m taller than the windshield.** In the [MPV preset](../../configs/vehicles/mpv_3row.json) both panes span the full sill width. Both rise from the sill at 55% of cabin height to the same roof height, giving a vertical span of 0.45 × 1.42 − 0.07 = 0.569 m. Changing the glass angles or adding pillar trim leaves this shared height unchanged.

Run `--glazing` to check the projected spans against the occupied mesh at 343 m/s with seed 19. The script takes the Y and Z ranges of the glass vertices. The rear pane shares the `glass_side_rear` tag with the side windows. Its inward normal points toward the front and lies in the XZ plane.

```text
Both preset panes project to 1.6 × 0.569 m (Y × Z).
A-pillar depth 0.0305 m falls below the 0.0603873 m minimum.
Rear pillar depth 0.0817 m gives rear glass 1.4366 × 0.569 m.
```

Each width trial uses half the excess sill width per side. The [front cut](../adr/0009-windshield-trim.md) would violate the minimum feature size of 343 / (4 × 1420) m. Building the [rear cut](../adr/0010-rear-glass-trim.md) alone matches the drawn width and leaves the rear pane 0.053 m taller. These are orthographic spans. The drawing supplies no measurement uncertainty and cannot establish exposed acoustic area, enclosed air volume or the identity of the McVAMPIRE vehicle.

### In-Car McVAMPIRE channel mapping

[In-Car McVAMPIRE V1.0](IN_CAR_MCVAMPIRE.md) by Kaspar Müller and Tobias Wolff (Cerence GmbH, 2024, CC BY 4.0) documents [eight seat positions with eleven mouth orientations each](https://doi.org/10.5281/zenodo.12806684). These give 88 mouth conditions in addition to the six built-in loudspeakers. The 14 microphones are overhead.

The [synthetic MPV](../../configs/vehicles/mpv_3row.json) has a 2/3/3 row layout and five occupied seats. Its mask selects seats 1, 2, 3, 5 and 8 in front-to-rear, negative-to-positive Y order. The [channel resolver](../specs/parametric_cabin_spec.md#resolve-channel-counts) supplies synthetic positions for its named counts. The eight measured mouth locations represent alternative source positions. They carry no information about simultaneous occupancy.

K. Müller, M. Buck, S. Doclo, J. Østergaard and T. Wolff (2025), [*A Steered Response Power Method for Sound Source Localization with Generic Acoustic Models*](https://doi.org/10.1109/TASLPRO.2025.3611789), [Section V-A1 and Figure 6](https://arxiv.org/html/2509.15702v1#S5.SS1.SSS1), use six roof microphones, two per row, 0.30 m above mouth height and five frontal talker positions. This subset cannot identify all 14 channels.

The [V1.0 geometry and WAV checks](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates) now confirm a 2/3/3 seat layout, 14 microphone channels and six loudspeakers. The reader maps all 94 source conditions into cabin axes relative to microphone 1. [Arrival times](IN_CAR_MCVAMPIRE.md#measured-results) support the authors' 7 cm mouth offset. The [early-window comparison](EARLY_WINDOWS.md) places the measured 0° mouth and microphone coordinates together in the generic MPV with seats and no occupants. Its three trial translations preserve relative distances. Identifying a specific measured reflection still requires a known floor origin, matched directivity and comparable boundaries.

### Check point spans before registration

Use the [verified V1.0 archive](IN_CAR_MCVAMPIRE.md#download-and-inspect) with the `calibration` extra. The command reads the 94 measured source conditions locally and reports point spans in cabin axes. It skips acoustic metric calculations and needs no CAD software. Pass the local ZIP as a positional argument if it is outside the default directory.

```bash
python scripts/measure_mcvampire.py --spans configs/vehicles/mpv_3row.json
```

For each axis compute max(position) − min(position). A common translation preserves this span. Subtract it from the corresponding cabin length, shoulder width or height. The table reports the smallest difference and its axis. This difference is the available translation interval along that axis in the outer box, before accounting for the tapered roof, glass, cargo floor or interior solids. A strictly interior fit requires all three differences to be positive. Values are rounded to four decimals for display.

| Point set | Count | X span (m) | Y span (m) | Z span (m) | Limiting axis | Box minus span (m) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Microphones | 14 | 1.9400 | 1.1300 | 0.0000 | Y | +0.4700 |
| Built-in | 6 | 2.1600 | 1.6500 | 0.1800 | Y | -0.0500 |
| Mouth | 88 | 1.8600 | 1.1200 | 0.0000 | Y | +0.4800 |
| Mouth + microphones | 102 | 2.0600 | 1.1350 | 0.3000 | Y | +0.4650 |
| All | 108 | 2.4100 | 1.6500 | 1.0000 | Y | -0.0500 |

Derived from Müller and Wolff's [V1.0 `geometry.mat` and documentation](IN_CAR_MCVAMPIRE.md#attribution-and-reuse) (2024, CC BY 4.0). The count includes 88 alternative mouth reference points with their orientation-dependent 0.07 m offsets, six supplied speaker positions and one set of 14 microphones. A positive margin for the mouths and microphones still requires a measured floor origin, mounting information and [point-in-air checks](../../src/cabinrir/solvers/_cavity.py).

**LS3 and LS4 rule out translation alone for the full set.** The three left/right speaker separations are 1.50, 1.65 and 1.40 m. At best, centering the widest pair leaves each point 0.025 m outside the generic MPV's 1.60 m width. Even the [current 1.65 m specification limit](../../src/cabinrir/geometry/spec.py) permits at most boundary contact on both sides. The solver requires interior point sources.

These are nominal positions of built-in loudspeakers. The archive does not establish coordinate uncertainty or a displacement from each mounting surface to an equivalent point source. Do not use the span as a measured cabin width or move the points inward to pass validation. A comparison of the built-in channels needs documented speaker mounting and a compatible source representation.

### Can the mouth centers align with the headrests?

The [same `--spans` command](#check-point-spans-before-registration) also checks 2/3/3 layouts. It uses the simulator centers from the eight forward conditions, before the 70 mm acoustic offset. With [microphone 13 on the centerline](EARLY_WINDOWS.md#placement-assumptions), subtract each [seat center Y](../specs/parametric_cabin_spec.md#individual-seats) from the corresponding simulator Y. Positive offsets point toward vehicle right. All entries below are in mm.

| Row | Y offsets in seat order | Outer center distance | Inner edge gap | Lower bound |
| --- | --- | ---: | ---: | ---: |
| 1 | -5.0, +35.0 | 830.241 | 610.000 | 0.000 |
| 2 | +100.0, +10.0, -100.0 | 680.074 | 700.000 | 9.963 |
| 3 | -40.0, +0.0, +60.0 | 980.459 | 700.000 | 0.000 |

**S3 and S5 each fall 10 mm outside the lateral span of their assigned headrest.** Could another rigid placement bring both inside? For each row, take the 3D distance *d* between the two outer simulator centers. No rigid transform can give them a Y separation greater than *d*. To find the gap between the inner edges, subtract half of each outer headrest's width from the seat center spacing (90 mm per side here). If this gap exceeds *d*, at least one center must lie outside its span by at least half the difference. A zero lower bound leaves alignment unresolved.

Derived from Müller and Wolff, [In-Car McVAMPIRE V1.0](IN_CAR_MCVAMPIRE.md#attribution-and-reuse) (2024, CC BY 4.0), `geometry.mat` and dataset notes §§1.1 and 2. The authors positioned a stand-mounted simulator at passenger mouth height. No measured headrest coordinates or position tolerances are given. The bound tests a hypothesis about the synthetic MPV at nominal coordinates. It cannot identify a blocked path or explain the [second-row prediction errors](IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site) on its own.

### Register a survey from paired landmarks

If you have a local survey and independently identified points in the [cabin frame](../adr/0002-cabin-coordinate-frame.md), fit **one rigid transform** for the entire array. Convert both sets to meters and right-handed frames before fitting. Use corresponding landmarks in the same row order. Choose well-separated fixed points across the volume. Keep additional check points and the devices out of the fit.

The [registration helper](../../src/cabinrir/geometry/registration.py) requires NumPy. The full example uses the `geometry` extra for the final [clearance check](../specs/parametric_cabin_spec.md#inspect-device-positions). All coordinates below are synthetic. The survey uses right, forward and up axes with its origin one meter rearward of the cabin origin. The 2 mm limit is a demonstration choice.

```python
import numpy as np

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.clearance import inspect_points
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.registration import fit_registration

survey = [[0, 1, 0], [0.6, 1, 0], [0, -1, 0], [0, 0, 1.23]]
cabin = [[0, 0, 0], [0, 0.6, 0], [2, 0, 0], [1, 0, 1.23]]
fit = fit_registration(survey, cabin, max_error_m=0.002)
assert not fit.coplanar
print(np.round(fit.rotation, 6), np.round(fit.translation_m, 6))

check = fit.apply([[-0.5, -0.401, 0.42]])
error = np.linalg.norm(check[0] - [1.4, -0.5, 0.42])
np.testing.assert_allclose(error, 0.001, atol=1e-12)

devices = [[0, 0.15, 0.31], [-0.355, 0.215, 0.9], [0.735, -0.4, 0.42]]
spec = load_cabin_spec("configs/vehicles/hatchback.json")
shell = build_cabin(spec, seats=True, occupants=True)
for point in inspect_points(shell, spec=spec, positions=fit.apply(devices)):
    print(point.tag, round(1000 * point.gap_m, 2))
```

The four anchors map a survey point (x, y, z) to cabin coordinates (1 − y, x, z) to roundoff. The independent check point has a deliberate 1 mm offset. The three devices retain their order and pairwise distances.

| Device | Transformed XYZ (m) | Nearest tag | Signed gap (mm) |
| --- | --- | --- | ---: |
| 1 | (0.85, 0, 0.31) | `dashboard_trim` | +20 |
| 2 | (0.785, −0.355, 0.90) | `occupant` | −70 |
| 3 | (1.40, 0.735, 0.42) | `door_panel` | −25 |

The fit minimizes the sum of squared residuals with equal weights and a rotation of determinant +1. For column vectors it applies $R p + t$. It accepts at least three distinct noncollinear pairs and rejects a fit if any individual residual exceeds `max_error_m`. Choose that tolerance from your survey and landmark uncertainties. Inspect `residuals_m` in anchor order. A small training residual alone cannot establish the accuracy of a device far from the landmarks.

If `coplanar` is true, the anchors alone cannot verify handedness. Check a point away from the plane and confirm the axis directions. Near-coplanar or noisy data can still be ambiguous. Registration preserves scale and does not move an excluded point into air. Use the full pose below when offsets or local bearings matter.

The McVAMPIRE archive supplies relative positions. Without matched survey control points, the [two translations below](#locate-the-built-in-speakers-and-microphones) remain hypotheses. Keep the fitting errors, independent checks and actual mounting offsets with any future vehicle comparison.

### Register a device with local microphone offsets

Continue the [synthetic survey](#register-a-survey-from-paired-landmarks) with the same `fit` and `spec`. Supply the device origin in meters and its local-to-survey roll, pitch and yaw in degrees. `apply_pose` composes the rotations in order, then translates only the origin. The returned [device pose](../specs/parametric_cabin_spec.md#device-poses) is in the cabin frame. When the local X axis is vertical, yaw is set to zero and roll retains the remaining rotation. Compare transformed axes when angles are ambiguous.

In this example the survey's X axis points toward vehicle right. A phone aligned with the survey has a cabin yaw of 90°. Save the registered device without changing the installed microphones. Use new filenames and the `geometry` and `rendering` extras.

```python
import json
from dataclasses import replace
from pathlib import Path

from cabinrir.rendering import device_positions

phone = fit.apply_pose(position_m=(-0.22, 0.48, 0.85), orientation_deg=(0, 0, 0))
offsets = [[-0.06, 0, 0], [0.06, 0, 0]]
points = device_positions(phone, offsets)
np.testing.assert_allclose(points, [[0.52, -0.28, 0.85], [0.52, -0.16, 0.85]])

layout = replace(spec.transducers, arbitrary_devices=(phone,))
registered = replace(spec, transducers=layout)
with Path("registered.json").open("x", encoding="utf-8") as out:
    json.dump(registered.to_dict(), out, indent=2)
assert load_cabin_spec("registered.json") == registered
```

```sh
python -m cabinrir simulate-early registered.json --occupants --seed 19 \
    --materials configs/materials/illustrative_cabin.json \
    --device-mic 0 -0.06 0 0 --device-mic 0 0.06 0 0 --output registered.h5
```

The [unrotated example](../specs/rendering.md#add-device-microphones-to-the-installed-array) has the same center but places the capsules along cabin X. Both placements clear the cabin. Each capsule moves 84.85 mm between placements. In this synthetic case S1 reaches the two phone channels by three first-order reflections each with the registered orientation and two each with the unrotated orientation. The two overhead responses per source are unchanged.

### How far can a device move if the landmarks barely move?

**Check the spread of landmarks before a survey.** In the [measured minivan layout](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates), M5–M8 span 1.13 m across the cabin but only 30 mm front to back. A rotation that moves each of those four microphones by **0.5 mm** can move the sixth mouth point by **31.78 mm**. Using M1, M4, M10 and M12 as landmarks instead limits the movement of every forward mouth point to **1.28 mm** under the same constraint.

The [registration helper](../../src/cabinrir/geometry/registration.py) needs only NumPy. Pass at least three distinct noncollinear landmarks and the points of interest as XYZ rows in the same survey frame. The result gives one upper bound in meters per point, in input order. The comparison is between **two proper rigid placements** of those coordinates. Check handedness independently, especially with coplanar landmarks.

Set `max_anchor_shift_m` to a bound on the distance **between** the placements at each landmark. If each placement can miss the same targets by 2 mm, use 4 mm. To compare one known fit with a placement satisfying that tolerance, use `max(fit.residuals_m) + 0.002`. Include any uncertainty in the correspondence itself. Independent offsets of a capsule or a mouth relative to its mount need a separate allowance.

<details>
<summary>Why the bound holds for finite rotations</summary>

Let *b* be the landmark shift limit, *r* the distance of a device to the landmark centroid and *h* the smallest RMS distance of the landmarks to a line through that centroid. Compute *h* as the root sum of squares of the two smaller singular values of the centered landmark matrix divided by the square root of the number of landmarks.

For the relative motion let *t* be the distance moved by the centroid and *q* = 2 sin(θ/2) for a rotation angle θ between 0 and π. A point at distance *d* from the rotation axis through the centroid moves *qd* due to rotation. These rotation displacements sum to zero over the landmarks, so their cross term with the translation cancels in the mean square. Hence $t^2+q^2 h^2 \leq b^2$. The device moves by at most $t+qr$. Cauchy–Schwarz bounds that sum by $b \sqrt{1+(r/h)^2}$. A half turn also limits it to $b+2r$. Take the smaller value.

The [offline tests](../../tests/test_registration.py) include a rotation and translation attaining the first bound. A bound larger than a clearance leaves the outcome open. A smaller bound than the distance to a fixed surface keeps the point on the same side, but a ray connecting two points can still meet a different obstruction.

</details>

#### Compare four landmarks at a time

Use the [verified local archive](IN_CAR_MCVAMPIRE.md#download-and-inspect) and the `calibration` extra. From the repository root run

```python
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scripts.download_mcvampire import ARCHIVE, verify_archive

from cabinrir.calibration.mcvampire import iter_responses
from cabinrir.geometry.registration import registration_displacement_bounds

path = Path("data/mcvampire") / ARCHIVE
verify_archive(path)
with ZipFile(path) as archive:
    forward = [r for r in iter_responses(archive) if r.mouth_angle_deg == 0]
mics = forward[0].microphones_m
mouths = np.stack([r.source_m for r in forward])
for group in ([5, 6, 7, 8], [1, 4, 10, 12]):
    anchors = mics[np.array(group) - 1]
    limits = registration_displacement_bounds(anchors, mouths, max_anchor_shift_m=0.0005)
    print(group, np.round(1000 * limits, 3))
```

| Landmarks | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M5–M8 | 33.307 | 34.292 | 15.124 | 10.019 | 15.131 | 35.585 | 31.153 | 35.053 |
| M1, M4, M10, M12 | 1.034 | 1.061 | 0.687 | 0.596 | 0.689 | 1.274 | 1.162 | 1.258 |

Values are upper bounds in mm for the eight acoustic points, including the 70 mm mouth offset. Use the unrounded values for clearance checks. The 0.5 mm limit is hypothetical. The archive gives **relative positions** only.

#### Check a rotation that changes direct visibility

Start with the [1.21 m placement](EARLY_WINDOWS.md#placement-assumptions) in the synthetic MPV. Pitch the entire set of points about the +Y axis through the M5–M8 centroid. Each of the four landmarks lies 15 mm from this axis. With *q* = 1/30 they move 0.5 mm. S6 is 905 mm away along X and 300 mm below, so its displacement is √(905² + 300²) / 30 mm. Continue the example with `geometry` and `rendering` installed.

```python
from scipy.spatial.transform import Rotation

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import load_material_profile
from cabinrir.rendering import early_impulses

spec = load_cabin_spec("configs/vehicles/mpv_3row.json")
shell = build_cabin(spec, seats=True, occupants=False)
profile = load_material_profile("configs/materials/illustrative_cabin.json")
points = np.vstack([mics, mouths]) + [0.635, -0.420, 1.21]
center = points[4:8].mean(axis=0)
turn = Rotation.from_rotvec([0, 2 * np.arcsin(1 / 60), 0])
tilted = center + turn.apply(points - center)
shift_mm = 1000 * np.linalg.norm(tilted - points, axis=1)
print(shift_mm[4:8], shift_mm[14 + 5])

visibility = []
for layout in (points, tilted):
    response = early_impulses(
        shell,
        spec=spec,
        profile=profile,
        source_positions=layout[14:],
        receiver_positions=layout[:14],
        sample_rate_hz=16000,
        max_order=0,
    )
    visibility.append(response.path_counts[..., 0] > 0)
before, after = visibility
print(before.sum(), after.sum(), np.argwhere(before != after) + 1)
```

The 1.91° turn leaves all 22 points in air. Direct visibility increases from **90 to 94 of 112 pairs**. S1 gains M5 and M6. S2 gains M7 and M8. The simulation uses the same fabric seats and no occupants in both runs. The test cannot determine the actual tilt, visibility or mounting error in the measured vehicle.

#### Which direct paths need another position check?

Keep the MPV fixed. Apply the hypothetical 0.5 mm shift limit directly to the four landmarks. For every other endpoint use its displacement bound. The [visibility check](../specs/early_reflections.md#can-placement-uncertainty-change-a-direct-path) tests all motions within these radii, including independent endpoint movements.

```python
from cabinrir.solvers.visibility import direct_visibility

groups = ([5, 6, 7, 8], [1, 4, 10, 12], [1, 7, 10, 11])


def survey(layout, group, limit=0.0005):
    ids = np.array(group) - 1
    radii = registration_displacement_bounds(layout[ids], layout, max_anchor_shift_m=limit)
    radii[ids] = limit
    return direct_visibility(
        shell,
        spec=spec,
        source_positions=layout[14:],
        receiver_positions=layout[:14],
        source_radii_m=radii[14:],
        receiver_radii_m=radii[:14],
    )


for group in groups:
    check = survey(points, group)
    np.testing.assert_array_equal(check.visible, before)
    print(group, (check.stable & before).sum(), (check.stable & ~before).sum())
    print("Review these source and microphone pairs", np.argwhere(~check.stable) + 1)
    if group == [5, 6, 7, 8]:
        assert not check.stable[before != after].any()
```

| Landmarks | Stay clear | Stay blocked | Review |
| --- | ---: | ---: | ---: |
| M5–M8 | 71 | 0 | 41 |
| M1, M4, M10, M12 | 90 | 22 | 0 |
| M1, M7, M10, M11 | 90 | 22 | 0 |

All four paths that open in the pitch example appear among the 41 flagged pairs. The remaining 37 may or may not change. Both wider layouts rule out that pitch because it moves M1 by **36.17 mm**. These counts cover the eight forward mouth points only.

**Check the other orientations before accepting the layout.** Turning the mouth moves the acoustic point relative to its stand. Include all 11 angles, ordered by angle then seat, and repeat a single translation with the same seats and microphones.

```python
from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG

with ZipFile(path) as archive:
    poses = [r for r in iter_responses(archive) if r.mouth_angle_deg is not None]
angles = sorted(MOUTH_ANGLES_DEG)
sources = [r.source_m for angle in angles for r in poses if r.mouth_angle_deg == angle]
layout = np.vstack([mics, sources]) + [0.635, -0.420, 1.21]
shifted = survey(layout + [0, 0.00045, 0], groups[0], limit=0).visible
for group in groups:
    check = survey(layout, group)
    changed = check.visible != shifted
    assert not check.stable[changed].any()
    print(group, (~check.stable).sum())
    print([(angles[i // 8], i % 8 + 1, j + 1) for i, j in np.argwhere(changed).tolist()])
```

Of 1,232 paths, M5–M8 leave **414** unresolved. Both wider layouts leave the same **five**. At −30°, check S1–M14 and S2–M13. At −15°, check S2–M7 and S7–M1. At +15°, check S7–M4. Translating the whole array **0.45 mm toward vehicle right** blocks S2–M13 at −30°, reducing the visible count from 972 to 971. This tests sensitivity in the synthetic cabin. The real installation error remains unknown.

Positions derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), Zenodo 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used the published coordinates and transformed the points without scoring any recordings.

### Locate the built-in speakers and microphones

Use [the same verified archive](IN_CAR_MCVAMPIRE.md#download-and-inspect) to check **which** surfaces exclude each channel. The command reports all six speakers and all 14 microphones individually, including points outside the air. It accepts a local ZIP path before the flag.

```bash
python -m pip install -e ".[geometry,rendering,calibration]"
python scripts/archive/compare_measured_early.py --speaker-gaps
```

Apply the [mouth-based translation](EARLY_WINDOWS.md#placement-assumptions) to the complete layout, then repeat with every point 60 mm lower. Use the seated MPV without occupants at 343.2 m/s. M1 is at X = 0.635 m and Y = −0.420 m for both placements. Each [signed distance](../specs/parametric_cabin_spec.md#inspect-device-positions) is measured to the nearest mesh triangle. Ranges below summarize individual channels, in mm.

| Channels | M1 at Z = 1.27 m | Nearest tag | M1 at Z = 1.21 m | Nearest tag |
| --- | ---: | --- | ---: | --- |
| LS1–2 | −285.00 | `dashboard_trim` | −285.00 | `dashboard_trim` |
| LS3–4 | −25.00 | `door_panel` | −25.00 | `door_panel` |
| LS5–6 | +100.00 | `door_panel` | +100.00 | `door_panel` |
| M1–4 | +5.61 | `glass_windshield` | +52.89 | `glass_windshield` |
| M5–12 | +132.45 to +145.35 | `headliner` | +158.81 | `glass_side_rear` |
| M13–14 | +142.84 to +143.93 | `headliner` | +202.83 to +203.92 | `headliner` |

The archive documentation (§1) describes roof-mounted microphones. The second table in the command output tests a vertical mount. From M1–4, +Z reaches the **windshield** after 7.12 mm or 67.12 mm, respectively. From M5–14 it reaches the **headliner** after 132.66–145.38 mm or 192.66–205.38 mm, even when the nearest surface is side glass.

The modeled headliner starts at X = (1.350 − 0.781) / tan(38°) ≈ 0.728 m. M1–4 sit 93 mm forward of that seam at either height. Survey the local seam and bracket offsets relative to M1 before changing the placement. The mounting direction is an assumption.

Derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The translations preserve the measured relative positions. The lower placement improves M1–4 clearance but leaves LS1–4 outside the modeled air. Only the second speaker pair has a translation-independent width conflict in the box check above. The dashboard result depends on the assumed registration. These distances describe a synthetic cabin and cannot determine actual mounting offsets.

### Check all mouth positions against the wave grid

The [early-response comparison](EARLY_WINDOWS.md#placement-assumptions) uses eight forward-facing mouths. A turn moves the acoustic point on a 70 mm radius about its center. Test every measured orientation at the same three assumed translations before choosing a grid. Use the [local V1.0 archive](IN_CAR_MCVAMPIRE.md#download-and-inspect) and run from the repository root.

```bash
python -m pip install -e ".[geometry,rendering,calibration]"
python scripts/archive/compare_measured_early.py --clearance
```

The [command](../../scripts/archive/compare_measured_early.py) also accepts a local ZIP path. It verifies the archive and reads the sweeps in the published seat and microphone order. It uses only the geometry for this report. Check all 11 angles at each of the eight seats, using the actual direction vectors. Apply one translation per trial to the 88 alternative source positions and 14 microphones together. Keep the six built-in speakers out for the span limitation above.

Build the seated MPV without occupants at the [CPU wave experiment's](../specs/pffdtd_scene.md#check-point-clearance-offline) 343.2 m/s. Verify strict point containment in the nonconvex air volume and compute distances to the nearest mesh triangle. **Mouth** and **Mic** are the minimum gaps in each group. The last three columns list channels that **fail** the wall clearance test at each resolution. M1 denotes microphone 1. A source failure would identify its seat and signed angle, such as `S1@-90°`. A dash means every point passes.

| Mic 1 Z (m) | Grid | Mouth (mm) | Mic (mm) | 8 PPW | 10 PPW | 12 PPW |
| --- | --- | ---: | ---: | --- | --- | --- |
| 1.27 | Cartesian | 159.96 | 5.61 | M1, M2, M3, M4 | M1, M2, M3, M4 | M1, M2, M3, M4 |
| 1.27 | FCC | 159.96 | 5.61 | M1, M2, M3, M4 | M1, M2, M3, M4 | M1, M2, M3, M4 |
| 1.24 | Cartesian | 159.96 | 29.25 | M1, M2, M3, M4 | M1, M2, M3, M4 | M1, M2, M3, M4 |
| 1.24 | FCC | 159.96 | 29.25 | M1, M2, M3, M4 | M1, M2, M3, M4 | M1, M2, M3, M4 |
| 1.21 | Cartesian | 159.96 | 52.89 | — | — | — |
| 1.21 | FCC | 159.96 | 52.89 | M1, M2, M3, M4 | M1, M2, M3, M4 | M1, M2, M3, M4 |

All 102 positions lie in air at each placement. Three of the 18 combinations pass for the whole array. At 1.21 m the smallest gap of 52.89 mm exceeds the [Cartesian requirement](../adr/0019-cartesian-clearance.md) of 52.54 mm at 8 PPW and also passes at 10 and 12 PPW. Even the finest FCC grid here requires more than 69.76 mm. Use the unrounded gaps and strict inequalities in the code.

For a separate worker check at 1.21 m and 8 PPW, use the [Cartesian burst](../specs/pffdtd_scene.md#run-omnidirectional-point-batches) and the illustrative profile on the same seated MPV. Drive the forward-facing S1 mouth and monitor all 14 microphones. Then drive M1 and monitor all 88 alternative mouth positions. Both runs passed the voxelized stencil and energy checks. The relative waveform difference on their shared S1–M1 path was below 2.13 × 10⁻¹⁵.

These two drives check the translated points. Other pairs still need their own overlap checks. A passing case cannot identify the measured vehicle’s floor datum or establish that a point transducer reproduces the physical mount.

Derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed and translated the published coordinates and calculated distances in the synthetic cabin.

## Synthetic air volumes

| Synthetic preset | Empty (m³) | Fixed trim (m³) | With seats (m³) | With occupants (m³) |
| --- | ---: | ---: | ---: | ---: |
| coupe | 2.4603 | 2.0222 | 1.8691 | 1.7874 |
| hatchback | 3.3152 | 2.7839 | 2.5519 | 2.5087 |
| mpv_3row | 6.6119 | 5.8226 | 5.4041 | 5.1936 |
| pickup | 4.3332 | 3.5220 | 3.2774 | 3.1834 |
| sedan | 3.5383 | 2.9782 | 2.7504 | 2.6645 |
| suv | 4.7153 | 3.9485 | 3.6972 | 3.5696 |

Each column includes the previous column's solids. Fixed trim comprises the dashboard and console. The seat column includes the mounts, cushions, backrests and headrests. Occupied volumes include the configured torsos and heads. The hatchback, MPV and SUV include a coupled cargo bay. See the [mesh specification](../specs/parametric_cabin_spec.md) for closure assumptions.

For the `sedan` preset, the [closed Camry v5a comparison](#cabin-facing-surfaces-closures-and-comparable-air-volumes) provides reproducible structural reference volumes for the empty shell (`3.6445 ± 0.0616 m³`, sedan `-2.91%`), fixed trim (`3.3079 ± 0.0642 m³` with open footwells or `3.1153 ± 0.0599 m³` without footwells), and unoccupied seated cabin (`2.8196 ± 0.0709 m³` with open footwells, sedan `-2.46%`, or `2.6270 ± 0.0666 m³` without footwells, `+4.70%`), with unmodeled headliner and carpet surfaces documented via added masses. Occupied reference volumes (`With occupants`) remain unavailable in Camry v5a (lumped dummy masses only), and no equivalent closed reference air volumes or uncertainties are available from the cited descriptions for the other five body classes (`coupe`, `hatchback`, `mpv_3row`, `pickup`, `suv`). The pickup's 4.3332 m³ empty volume and 3.1834 m³ occupied volume describe different boundaries. The indicative design ranges provide no independent validation.
