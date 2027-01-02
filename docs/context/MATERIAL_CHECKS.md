# Material evidence for cabin surfaces

The [example profile](../../configs/materials/illustrative_cabin.json) uses published inputs for individual layers. To check the roof and floor against measurements, run the following from the repository root. All six topics work offline with NumPy.

```bash
python -m pip install -e ".[materials]"
python scripts/check_material_evidence.py --topic installed
```

Choose a topic below. Each name links to the calculations. Repeat `--topic` to combine groups in table order, or omit it for the full report.

| Topic | What to check |
| --- | --- |
| [`installed`](../../scripts/_material_checks/installed.py) | [Floor and roof measurements](#passenger-car-floor-and-roof-measurements), [carpet installation](#how-much-does-installing-carpet-change-the-level) and [assembled panels](#assembled-roof-doors-and-dashboard) |
| [`roof`](../../scripts/_material_checks/roof.py) | [Polyester orientation](#one-polyester-panel-two-orientations), [air gaps](#polyester-reflection-phase-with-a-rear-cavity) and [headliner layers](#what-changes-in-a-headliner-assembly) |
| [`seats`](../../scripts/_material_checks/seats.py) | [Trim cutouts](#automotive-seat-cutouts), [cover airflow](#can-seat-cover-airflow-supply-an-acoustic-model) and [installed leather seats](#can-one-boundary-describe-an-installed-leather-seat) |
| [`pads`](../../scripts/_material_checks/pads.py) | [Absorber pads](#diffuse-absorption-of-automotive-pads), [commercial trims](#two-commercial-automotive-trims) and [layer order](#layer-order-in-automotive-absorbers) |
| [`carpets`](../../scripts/_material_checks/carpets.py) | [Floor barriers](#where-does-the-heavy-layer-go) and [carpet mountings](#compressed-carpets-with-and-without-a-rear-cavity) |
| [`textiles`](../../scripts/_material_checks/textiles.py) | [Seat facing mass](#automotive-synthetic-leather), [woven covers](#woven-fabric-on-recycled-foam), [scarf airflow](#scarf-airflow-and-the-occupant-layer) and [clothing](#worn-clothing-and-the-occupant-layer) |

Append [`--cabin`](#how-seat-trim-changes-the-hatchback-estimate) for geometry or [`--jute-csv FILE`](#jute-felt-against-a-measured-spectrum) for a local spectrum. Run [`--export-carpets DIR`](../specs/material_impedance_spec.md#save-a-draw-for-an-array) separately.

The [complex impedance checks](TUBE_IMPEDANCE.md) use separate foam and fiber samples to test mounting and phase. One stack is algebraically linked to other columns. Its close agreement cannot establish independent validation.

## Can one scattering fraction cover the band?

**One reading can fit while the next rules out a shared value.** Test the illustrative door panel's *s* = 0.10 as a numerical control using Heimes et al. (2025), [*Database of Acoustic Bidirectional and Random-Incidence Scattering Coefficients*, v0.1.0](https://doi.org/10.5281/zenodo.17660108), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sinusoidal sample has a diameter of 0.78 m, structural depth of 0.0204 m and period of 0.0708 m. The example tests how to read the diffuse-field results. It supplies no installed door measurement.

Use `S1_sine/S1_sine.diffuse.scattering_random.sofa` from `S1_sine.zip`. Keep the two rows separate. Their independence is unknown. Use the recorded frequencies in Hz and the first seven one-third-octave centers through 8 kHz. Keep the original center values without rescaling or snapping to the [CPU octave grid](../specs/cpu_ray_tracing.md#octave-dependent-scattering).

| Row | Implied *s* at 1995.26 Hz | At 3981.07 Hz | At 7943.28 Hz | Peak absolute error with *s* = 0.10 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.05020 | 0.40759 | 0.60259 | 0.47514 |
| 1 | 0.05032 | 0.40761 | 0.60227 | 0.47484 |

At an illustrative error limit of 0.05 of incident energy, the lowest center in row 0 allows *s* up to 0.10441. The highest needs at least 0.54970. Across both rows the best constant is about 0.32982. It still misses by **0.25787** at those two centers, with opposite signs. Raising the measured value near 2 kHz to the 0.10 modeling floor would hide a difference of about 0.046 of incident energy.

To reproduce, install `.[materials,rir]`, download the archive from the linked record and set `sofa` to the extracted file. The conversion rounds the two losses to eight decimal places for this comparison. The file's scattering column agrees with the energy identity on the same observations. This tests the convention only.

```bash
out=$(mktemp -d)
python - "$sofa" "$out" <<'PY'
import hashlib
from pathlib import Path
import sys
import h5py
import numpy as np

path, out = map(Path, sys.argv[1:])
assert hashlib.sha256(path.read_bytes()).hexdigest() == (
    "4f8b59c8cdf21172fa7bc15b5d9f574dbca425bd192d2e3b507c8738ca753e43"
)
with h5py.File(path) as h:
    hz = h["N"][:].ravel()
    a = h["AbsorptionRandom"][:]
    loss = h["AbsorptionSpecular"][:]
    s = h["Data.Real"][:, 0, :]
np.testing.assert_allclose(1 - loss, (1 - a) * (1 - s), atol=1e-12, rtol=0)
for i in (0, 1):
    table = np.column_stack((hz, a[i], loss[i]))
    np.savetxt(out / f"row{i}.csv", table[:7], delimiter=",", fmt="%.8f")
PY
python -m cabinrir check-scattering configs/materials/illustrative_cabin.json \
    door_panel "$out/row0.csv" "$out/row1.csv" --max-specular-error 0.05
```

The [scattering check](../specs/material_impedance_spec.md#check-a-scattering-fraction-against-paired-losses) should exit with status 2. Pass either file alone to inspect its row. Check mounting, support, usable bands and repeatability on the intended assembly before interpreting a feasible interval as a material range.

## Can we add the effects of changing three surfaces?

**A path can couple changes at different surfaces.** Try the [trim comparison profile](../../configs/materials/trim_comparison.json) on the occupied hatchback. For the fabric seats, adding three separate changes reproduces the joint result through first order. Through third order it misses by **24.80%** of the original array norm.

Use these constructions on rigid backings, holding the geometry, scattering, hard surfaces and occupant fixed.

| Change | Model and source | Comparison interval |
| --- | --- | --- |
| Seats | [Jain cutouts](#automotive-seat-cutouts), moving scrim or sealed sheet and their respective foams | 500–4000 Hz |
| Roof | [Two PET layers](#can-one-layer-represent-a-two-layer-pet-headliner), decoration toward the cabin, no gap | 1500–4000 Hz for this experiment |
| Floor | [Compressed C4 carpet](#compressed-carpets-with-and-without-a-rear-cavity), one equivalent layer, no gap | 1500–4000 Hz |

C4 has the middle resistivity of the three carpet specimens. The PET inputs describe a prototype. The profile limits the PET model to the floor comparison band. The studies supply no common installed vehicle or measured scattering. The results quantify sensitivity to these choices.

Start with the [two CLI runs](../specs/material_impedance_spec.md#run-the-trim-comparison). To [isolate each zone](../specs/material_impedance_spec.md#replace-selected-zones) for both seat choices, run the following from the repository root in the same environment.

```python
from dataclasses import replace
import numpy as np
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import compose_material_profile, load_material_profile
from cabinrir.rendering import directional_impulses

base = load_material_profile("configs/materials/illustrative_cabin.json")
joint = load_material_profile("configs/materials/trim_comparison.json")
cases = [
    compose_material_profile(base, joint, zones=[zone], frequencies_hz=range(1500, 4001))
    for zone in ("seats", "headliner", "carpet")
]
car = load_cabin_spec("configs/vehicles/hatchback.json")
devices = resolve_transducers(car)
rate = 16000
for trim in ("fabric", "leather"):
    spec = replace(car, interior=replace(car.interior, seat_trim_type=trim))
    shell = build_cabin(spec, seats=True, occupants=True, seed=19)
    spectra = []
    for profile in [base, *cases, joint]:
        r = directional_impulses(
            shell,
            spec=spec,
            profile=profile,
            sample_rate_hz=rate,
            sources=devices.speaker_layout,
            receivers=devices.mic_array_layout,
            max_order=3,
            design_band_hz=(1500, 4000),
        )
        assert r.path_counts.sum(axis=(0, 1)).tolist() == [4, 29, 69, 126]
        f = np.fft.rfftfreq(r.by_order.shape[-1], 1 / rate)
        h = np.fft.rfft(r.by_order.cumsum(axis=2))
        spectra.append(h[..., (1700 <= f) & (f <= 3800)])
    for order in (1, 2, 3):
        x, seat, roof, floor, y = (h[:, :, order] for h in spectra)
        singles = [seat - x, roof - x, floor - x]
        changes = [*singles, y - x, y - x - sum(singles)]
        norm = np.linalg.norm
        print(trim, order, *(f"{100 * norm(d) / norm(x):.2f}" for d in changes))
```

Compare **complex** spectra at the 169 bins from 1700 to 3800 Hz inclusive. Each row includes direct sound through the stated order. Divide every norm by the norm of the original eight channels with that trim and order. The last column subtracts the three separate complex changes from the joint change **before** taking the norm. Both 16 and 48 kHz give these percentages to the precision shown.

| Trim | Order | Seats | Roof | Floor | Joint | Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fabric | 1 | 20.08 | 26.50 | 0.00 | 27.46 | 0.00 |
| Fabric | 2 | 38.89 | 22.68 | 22.07 | 53.80 | 17.96 |
| Fabric | 3 | 35.63 | 23.82 | 39.53 | 66.94 | 24.80 |
| Leather | 1 | 34.37 | 18.89 | 0.00 | 45.93 | 0.00 |
| Leather | 2 | 52.02 | 41.94 | 14.83 | 72.22 | 23.14 |
| Leather | 3 | 60.25 | 43.73 | 23.81 | 81.90 | 30.56 |

A path reflecting from the seat and roof contains the product of their pressure gains. Adding the individual changes omits the product of the two gain changes. Count distinct changed tags in each [reflection sequence](../specs/early_reflections.md#which-paths-use-a-material). Of 69 second-order paths, 18 visit a seat and the roof and two visit the roof and floor. Another 50 of 126 third-order paths visit at least two changed tags. Recompute the complete profile when a path can encounter several changes.

## How seat trim changes the hatchback estimate

Run `python scripts/check_material_evidence.py --cabin` with the `geometry` extra. Rebuild the [hatchback](../../configs/vehicles/hatchback.json) with seats, seed 37 and the indicated driver state. At 1 kHz, start with the [illustrative profile](../../configs/materials/illustrative_cabin.json) and default air. **Surface** is the total area facing the air. **A** is the [equivalent absorption area](../specs/material_impedance_spec.md#diffuse-absorption-area) for the indicated surfaces. Total A includes all exposed tags. Divide it by Surface to obtain Mean α.

| Models | Trim | Seated | Surface (m²) | Seat A (m²) | Driver A (m²) | Total A (m²) | Mean α |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Example | fabric | no | 18.107 | 4.679 | 0.000 | 7.091 | 0.3916 |
| Cutouts | fabric | no | 18.107 | 4.299 | 0.000 | 6.711 | 0.3706 |
| Example | fabric | yes | 18.533 | 4.460 | 0.261 | 7.133 | 0.3849 |
| Cutouts | fabric | yes | 18.533 | 4.098 | 0.261 | 6.770 | 0.3653 |
| Example | leather | no | 18.107 | 0.382 | 0.000 | 2.794 | 0.1543 |
| Cutouts | leather | no | 18.107 | 3.295 | 0.000 | 5.707 | 0.3152 |
| Example | leather | yes | 18.533 | 0.364 | 0.261 | 3.037 | 0.1638 |
| Cutouts | leather | yes | 18.533 | 3.141 | 0.261 | 5.814 | 0.3137 |

The example treats every seat face as bare foam or as foam under a sealed mass sheet. Its unoccupied seat share falls from 66% to 14%. Adding the driver increases total A by only 0.042 m² on fabric. The body covers some of the previously exposed seat. Adding 0.261 m² to the unoccupied total would count both surfaces at the contact.

**Cutouts** replaces only the two seat models with the constructions below. The fabric-to-leather difference in total A for empty seats falls from 4.297 to 1.004 m². Most of that change comes from the leather assembly. Both coverings and the foam underneath change between the two profiles, so this does not isolate a single physical parameter. Applying either cutout to all seat surfaces neglects seams, rigid backs and mounting. These diffuse estimates cannot establish a cabin decay time or a change in microphone level.

## Automotive seat cutouts

[S. K. Jain et al. (2013), SAE 2013-26-0105](https://doi.org/10.4271/2013-26-0105), Fig. 7 and Tables 2–3, pp. 4–5, give the seat sections and material inputs. The two-microphone tube follows ASTM E1050. Porosity and flow resistivity come from physical tests. The authors fitted tortuosity and characteristic lengths using tube absorption and impedance, so comparison with the same study is a consistency check.

| Foam | Depth (m) | Porosity | σ (Pa·s/m²) | Tortuosity | Λ (m) | Λ′ (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PU | 0.006 | 0.99 | 17280 | 2.79 | 0.000186 | 0.000187 |
| Cushion | 0.040 | 0.95 | 8510 | 1.54 | 0.000105 | 0.000105 |

Use the [local JCA and facing models](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap), default air and a rigid backing. The paper labels the cushion “Closed Cell” while reporting porosity and finite flow resistivity. The calculation assumes the reported porosity is connected.

- **Fabric** has a 0.0006 m scrim, then PU, then cushion. Use a mobile permeable sheet with mass per area 10 × 0.0006 = 0.006 kg/m² and specific resistance 50000 × 0.0006 = 30 Pa·s/m.
- **Leather** lies directly on the cushion. With the published density of 50 kg/m³ and thickness of 0.0015 m, the assumed sealed sheet has mass per area 0.075 kg/m². This is about one tenth of the separate [synthetic upholstery](#automotive-synthetic-leather) in the example. The table gives no flow resistivity for leather. A blank entry does not establish an airtight seal.

Run `python scripts/check_material_evidence.py --topic seats` with the `materials` extra. The script limits both model sources to the 500–4000 Hz comparison interval. The same limit applies when sampling. It is a choice for this comparison, with no extrapolation to the full solver grids.

| Predicted cutout | 500 Hz | 1 kHz | 1500 Hz | 2 kHz | 3 kHz | 4 kHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| seat_fabric | 0.5434 | 0.9848 | 0.9118 | 0.8085 | 0.9358 | 0.9096 |
| seat_leather | 0.4970 | 0.7546 | 0.4508 | 0.3824 | 0.4827 | 0.1770 |

On p. 5 the black experimental markers in Fig. 8 (fabric) read approximately 0.66, 0.98, 0.86, 0.81, 0.98 and 0.80 at those frequencies. The upper-right Fig. 9 (leather) gives about 0.41, 0.99, 0.65, 0.42, 0.25 and 0.30. Allow roughly 0.02 for reading the plots with 0.1 vertical divisions. Experimental uncertainty is unknown.

The fabric calculation comes close at 1 and 2 kHz but misses by about 0.11 at 4 kHz. Leather falls about 0.24 short at 1 kHz and exceeds the 3 kHz reading by about 0.23. Equation 9 specifies a sheet impedance without fixing the motion and leakage law used here. These are CabinRIR predictions. The separate four-seat chamber results in Fig. 4 cannot substitute for normal incidence or validate reflection phase. An installed baseline still needs evidence for the facing, mounting and exposed parts.

### Can seat cover airflow supply an acoustic model?

**None of the six complete covers gives a usable single Miki layer at 500–4000 Hz from this test.** A. Havelka, M. T. Hasan, M. Martinka and A. Mazari (2026), [Tables 1, 2 and 7](https://doi.org/10.3390/coatings16020267) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), report three ISO 9237 repeats at 100 Pa. We converted thickness and air speed to SI units and calculated the last four columns. Run `python scripts/check_material_evidence.py --topic seats`.

| Cover | Depth (m) | Speed ± SD at 100 Pa (m/s) | Apparent R (Pa·s/m) | Miki lower edge (Hz) | Fixed α at 1 kHz | Fixed α ceiling at +1 SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 0.00537 | 0.011 ± 0.0013 | 9090.9 | 16929.1 | 0.1566 | 0.1840 |
| M2 | 0.00485 | 0.007 ± 0.0015 | 14285.7 | 29455.1 | 0.1050 | 0.1310 |
| M3 | 0.00380 | 0.014 ± 0.0015 | 7142.9 | 18797.0 | 0.1920 | 0.2262 |
| M4 | 0.00483 | 0.018 ± 0.0013 | 5555.6 | 11502.2 | 0.2352 | 0.2735 |
| M5 | 0.00545 | 0.007 ± 0.0008 | 14285.7 | 26212.3 | 0.1050 | 0.1209 |
| M6 | 0.00606 | 0.010 ± 0.0012 | 10000.0 | 16501.7 | 0.1442 | 0.1690 |

Compare the PU foam laminates (M2, M3, M6) with the adhesive and polyester nonwoven versions (M1, M4, M5). Mean air speed falls with the PU version for the woven and brushed knit pairs, but rises for the double-layer knit pair. Thickness and backing textiles also change. Keep each construction together.

- **Bulk layer.** Divide 100 Pa by mean speed to get *R*, then by depth to get apparent resistivity σ. [Miki](../specs/material_impedance_spec.md#31-reproduce-the-fabric-seat-example) requires *f* > σ/100. Even increasing each speed by one standard deviation leaves every lower edge above 10 kHz.
- **Stationary sheet.** Assume instead that *R* acts in series with the [example seat foam](../specs/material_impedance_spec.md#stationary-resistive-facing). At normal incidence and 1 kHz, bare foam gives α = 0.9380. For the last column recompute *R* at mean speed plus one standard deviation. Every *R* still exceeds the air impedance *Z*₀. A passive backing can only add resistance, so zero backing impedance maximizes absorption at 4 *R* *Z*₀ / (*R* + *Z*₀)².

The speed change tests sensitivity. The ceiling applies only to the fixed-sheet assumption. One steady pressure drop cannot determine small-signal resistance, sheet motion or reflection phase. Measure low-speed flow and the mounted complex response before assigning a seat boundary.

### Can seat area explain the sedan trim difference?

**At 1 kHz the cutouts give nearly the observed difference, yet both cabin means are about 0.11 too low.** Check the absolute levels as well as the change before using a trim comparison to select a model.

T. Worreschk, A. Kramer, R. Blumrich and M. Helfer, [*Messung der Innenraumabsorption bei Pkw für mittlere und höhere Frequenzen*](https://pub.dega-akustik.de/DAGA_1999-2008/data/articles/002443.pdf), DAGA 2006, pp. 513–514, estimated mean absorption from decay after bursting a balloon. The authors give a lower limit of about 1 kHz based on microphone clearance of at most 0.35 m. Use the two **type 2 sedans** in [Table 1 and Fig. 4](https://pub.dega-akustik.de/DAGA_1999-2008/data/articles/002443.pdf#page=2). Read the red triangles for fabric and green crosses for perforated leather. Exclude both wagons and the separate wind-tunnel comparison in Fig. 5.

| Approximate whole-cabin mean | 1000 Hz | 1250 Hz | 1600 Hz | 2000 Hz | 2500 Hz | 3150 Hz | 4000 Hz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fabric | 0.460 | 0.460 | 0.470 | 0.470 | 0.475 | 0.475 | 0.480 |
| Perforated leather | 0.410 | 0.405 | 0.390 | 0.390 | 0.365 | 0.355 | 0.340 |

The readings use steps of 0.005, with an allowance of ±0.01 per curve for reading the graph. The study gives neither the exact conversion from decay to mean absorption nor a measurement uncertainty here. Other differences between the cars may contribute.

Run `python scripts/check_material_evidence.py --topic seats --cabin` with the `geometry` extra for both sedan checks. The unoccupied [sedan preset](../../configs/vehicles/sedan.json) with all seats and seed 37 exposes 4.916 m² of seats out of 18.628 m². Switch only the material on that area. Both leather models assume sealed covers. Divide the [total diffuse absorption area](../specs/material_impedance_spec.md#diffuse-absorption-area) by the exposed area using default air and local reaction.

At 1 kHz the fabric and leather means are 0.3741 and 0.1479 for the example, 0.3541 and 0.3013 for the cutouts. The command prints all seven point comparisons. If only a fraction *q* of seat area changes, multiply each predicted difference *D* by *q*. Allow ±0.02 on each observed difference *d* for the two graph readings. Check whether [(d − 0.02) / D, (d + 0.02) / D] contains the same *q* in [0, 1] at every frequency.

- **Example.** At 1 kHz this requires *q* between about 0.13 and 0.31. At 4 kHz it requires 0.50–0.66. A single area change cannot explain both.
- **Cutouts.** The 1250 Hz reading permits at most about 0.87 of the seat area while 3150 Hz requires at least about 0.95. This conclusion is sensitive to reading precision. With ±0.02 per curve instead, *q* = 0.80 fits all seven **differences**. That does not establish the correct area or either absolute mean.

The preset is a different vehicle. A decay-based estimate can also differ from an area average under isotropic incidence. To test the seat contribution, measure the same car before and after a documented change, keeping the cushion, exposed area and other trim fixed. Record perforation and leakage separately before comparing complex reflections.

### Can cabin size explain the decay?

**All four trims miss at least one band at both the preset and published volume-to-area ratios.** Hold the exposed area fractions fixed.

[Zhang et al. (2014), Eq. 1 and Figs. 7–8](https://nvc.sjtu.edu.cn/CN/article/downloadArticleFile.do?attachType=PDF&id=1272#page=4) used a different, sealed sedan, four source positions, four headrest microphones and three repeats. The authors extrapolated a 20 dB decay to 60 dB. Read the mean times at 1250, 1600, 2000, 2500 and 3150 Hz as roughly 0.115 ± 0.005 s. This allowance describes plot reading only. Their Sabine estimate α = 0.163 *V* / (*S T*) gives 0.33 for 5.2 m³, 22.3 m² and 0.115 s. Figure 8 uses the same decay data.

The `--cabin` report uses [band samples](../specs/material_impedance_spec.md#diffuse-absorption-area). Assume ideal third octaves and allow any nonnegative weighting of the sampled cabin means within each band. Omit 4 kHz because the upper edge exceeds the cutout limit. Each band requires *V/S* between 0.110 × min(α) / 0.163 and 0.120 × max(α) / 0.163. Take the greatest lower bound and least upper bound across bands.

The preset has V/S = 0.14765 m. Compare the bounds for 0.110–0.120 s across five bands.

| Seats | Trim | Lower bound (m) | Set by (Hz) | Upper bound (m) | Set by (Hz) |
| --- | --- | ---: | ---: | ---: | ---: |
| Example | Fabric | 0.29259 | 3150 | 0.28730 | 1250 |
| Example | Leather | 0.12881 | 3150 | 0.11632 | 1250 |
| Cutouts | Fabric | 0.29188 | 3150 | 0.28144 | 1250 |
| Cutouts | Leather | 0.20872 | 2500 | 0.21036 | 1600 |

A lower bound above the upper bound rules out every ratio in this calculation. Only the leather cutout leaves an overlap, which excludes both the preset and the study's 0.233 m. Widening the allowance to ±0.010 s also admits both fabric models at other ratios. Multiply the lower bounds by 0.105/0.110 and the upper bounds by 0.125/0.120 to check. The study leaves trim and volume conventions uncertain. This diffuse estimate cannot identify an installed material or verify a simulated impulse response.

### Can one boundary describe an installed leather seat?

**Changing only the cover cannot reconcile either of the two backing examples with all the front backrest readings.** A second limitation applies even if the backing is free to change. One uniform `seat_leather` reflection cannot match all four reported regional means at once.

Marc Aretz (2012), [*Combined Wave And Ray Based Room Acoustic Simulations Of Small Rooms*, §9.2.1, pp. 143–146, Fig. 9.6](https://d-nb.info/1029471134/34#page=158) measured seats with perforated leather in a passenger car. Each Microflown curve averages five positions on a cushion or backrest on the passenger side. The tube specimens came from a separate seat of the same car model. The author could not verify that the interiors were identical.

Run `python scripts/check_material_evidence.py --topic seats` with the `materials` extra. To check the [inputs](../../scripts/_material_checks/seats.py), read the real and imaginary parts of `z = Z/Z₀` where the two dashed red curves cross each frequency grid line. The lighter red is the front passenger seat, the darker red the rear seat. The left column is the cushion, the right the backrest. The study uses [exp(+jωt)](https://d-nb.info/1029471134/34#page=25). Exclude the green tube curves, black model and third-octave absorption panels.

| Hz | Uniform lower bound | With reading allowance | Example Δz | Cutout Δz |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 0.118 | 0.099 | 0.69-1.98j | 1.44-1.06j |
| 1000 | 0.104 | 0.061 | -0.34-0.29j | 0.60-0.25j |
| 2000 | 0.161 | 0.113 | -0.38+1.01j | -0.55-0.14j |
| 4000 | 0.168 | 0.131 | 0.89+1.49j | 1.04+1.46j |

**One common reflection.** Convert each plotted mean to `R = (z−1)/(z+1)`. At each frequency the largest error of any one prediction must be at least half the largest pairwise distance in the complex R plane, by the triangle inequality. For example, at 2 kHz the front and rear backrests give about `0.83+0.54j` and `1.60+0.89j` in normalized impedance. Their reflections differ by 0.323. Converting a mean impedance need not give the mean of the individual reflections.

**Reading sensitivity.** Allow ±0.05 in resistance and ±0.10 in reactance, doubled for the two cushion readings at 4 kHz where the curves change rapidly. With *e* the hypotenuse of those two allowances and *d* = |1 + *z*|, the reflection can move by at most 2*e* / [*d*(*d* − *e*)]. Subtract both radii from each separation before taking the largest and halving it. This tests graph reading only. The positions are spatial averages, with no estimate here of repeatability or experimental error.

**One prescribed backing.** The last two columns give the [required sheet impedance](../specs/material_impedance_spec.md#can-changing-the-facing-alone-explain-a-measurement) in normalized units for the **front backrest**. Subtract the bare 80 mm illustrative Miki layer or the separate 40 mm JCA cutout cushion from the observed assembly, using default air for each model. At 2 kHz both differences have negative resistance even with the reading allowance. At 500 Hz both require negative reactance. Neither the sealed sheet nor a [moving permeable sheet](../specs/material_impedance_spec.md#fit-a-complete-leather-seat) can supply these differences. Neither cushion is identified with the tested car. Keep the mounting, backing and exposed region with any new measurement.

### How seat cutouts change the early response

Use the [array quickstart](../../README.md#simulate-the-configured-array) environment and run this from the repository root. Within each trim, compare the illustrative profile *X* with the corresponding cutout *Y* on the same occupied hatchback. Use direct and first-order paths only. The [design interval](../specs/early_reflections.md#choose-a-smaller-design-interval) stays inside the seat comparison range for **both** profiles.

```bash
python - <<'PY'
from dataclasses import replace
import numpy as np
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.materials import compose_material_profile, load_material_profile
from cabinrir.rendering import early_rir_tensor

base = load_cabin_spec("configs/vehicles/hatchback.json")
devices = resolve_transducers(base)
profile = load_material_profile("configs/materials/illustrative_cabin.json")
donor = load_material_profile("configs/materials/trim_comparison.json")
cutouts = compose_material_profile(profile, donor, zones=["seats"], frequencies_hz=range(500, 4001))
for rate in (16000, 48000):
    for trim in ("fabric", "leather"):
        spec = replace(base, interior=replace(base.interior, seat_trim_type=trim))
        spectra = []
        for material in (profile, cutouts):
            response = early_rir_tensor(
                spec, profile=material, sources=devices.speaker_layout,
                receivers=devices.mic_array_layout, occupants=True, seed=19,
                sample_rate_hz=rate, design_band_hz=(500, 4000),
            )
            f = np.fft.rfftfreq(response.rirs.shape[-1], 1 / rate)
            lo, hi = response.metadata["passband_hz"]
            h = np.fft.rfft(response.rirs.astype(float), axis=-1)
            spectra.append(h[..., (lo <= f) & (f <= hi)])
        x, y = spectra
        norm = np.linalg.norm
        print(rate, trim, norm(y - x) / norm(x), 20 * np.log10(norm(y) / norm(x)))
PY
```

Combine the eight complex spectra over 700–3800 Hz inclusive (12.5 Hz bins), without alignment or normalization. The results agree to the digits shown at both rates.

| Trim | Relative complex difference ‖Y − X‖₂ / ‖X‖₂ | Level change 20 log₁₀(‖Y‖₂ / ‖X‖₂) |
| --- | ---: | ---: |
| Fabric | 0.21966 | −0.065 dB |
| Leather | 0.45115 | −1.281 dB |

All four runs per rate retain four direct and 29 reflected paths. The fabric example shows how a small change in total level can accompany a larger change in complex pressure. Both the backing and the facing vary. Scattering stays fixed. This comparison measures sensitivity to a modeling choice. It cannot validate installed seat performance.

### Does propagation inside the seat change the array?

Keep the [two seat cutouts](#automotive-seat-cutouts), path geometry and scattering fixed. Vary only the [propagation in the foam](../specs/material_impedance_spec.md#plane-waves-in-continuous-porous-layers). This compares two early reflection calculations. A finite seat can also transmit sound between faces, as investigated by [Kano et al. (2011), §§2–3](https://doi.org/10.11188/seisankenkyu.63.235). Neither calculation here resolves that coupling.

Keep the setup through `cutouts = compose_material_profile(...)` in the [preceding example](#how-seat-cutouts-change-the-early-response). Replace the loop with the following code. Include second-order reflections and swap only the omnidirectional endpoints for the reciprocity check.

```python
src, mic = devices.speaker_layout, devices.mic_array_layout
norm = np.linalg.norm
for rate in (16000, 48000):
    for trim in ("fabric", "leather"):
        spec = replace(base, interior=replace(base.interior, seat_trim_type=trim))
        opts = dict(
            profile=cutouts,
            occupants=True,
            seed=19,
            max_order=2,
            sample_rate_hz=rate,
            design_band_hz=(500, 4000),
        )
        local = early_rir_tensor(spec, sources=src, receivers=mic, **opts)
        opts["extended_reaction_tags"] = ("seat_" + trim,)
        extended = early_rir_tensor(spec, sources=src, receivers=mic, **opts)
        reverse = early_rir_tensor(spec, sources=mic, receivers=src, **opts)
        assert local.metadata["path_counts"] == extended.metadata["path_counts"]
        f = np.fft.rfftfreq(local.rirs.shape[-1], 1 / rate)
        band = (700 <= f) & (f <= 3800)
        x, y, z = (np.fft.rfft(t.rirs.astype(float))[..., band] for t in (local, extended, reverse))
        change = norm(y - x, axis=-1) / norm(x, axis=-1)
        error = norm(y - z.swapaxes(0, 1), axis=-1) / norm(y, axis=-1)
        print(rate, trim, norm(y - x) / norm(x), change.max(), error.max())
```

| Cover and backing | Relative complex difference | Largest channel difference |
| --- | ---: | ---: |
| Moving scrim, PU and cushion | 10.34% | 15.96% |
| Sealed sheet and cushion | 6.75% | 11.11% |

Both rates give the same rounded changes across the 4 × 2 array. The paths remain 4 direct, 29 first order and 69 second order. The maximum relative error on swapping endpoints was below 10⁻⁶. These differences concern the complex spectra, without level matching or time shifts. The available normal-incidence cutout data cannot decide which treatment of oblique paths is closer to the installed seat.

## One polyester panel, two orientations

T. Yang et al. (2020), [*Characterization on Polyester Fibrous Panels and Their Homogeneity Assessment*](https://doi.org/10.3390/polym12092098), [Tables 1 and 2, sample 12](https://pmc.ncbi.nlm.nih.gov/articles/PMC7569921/#polymers-12-02098-t002). The thickness is 14.27 mm. The measured flow resistivity is 14,989 ± 285 Pa·s/m². The illustrative Miki model uses the central value.

The paper also gives two complete fits from four-microphone reflection and transmission experiments in a 30 mm tube with an anechoic termination. Turning the sample over changed the estimates. Keep each fit together, including its static thermal permeability.

| Orientation toward source | Porosity | Tortuosity | σ (Pa·s/m²) | Λ (µm) | Λ′ (µm) | k′₀ (m²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Front (direct) | 0.998 | 1 | 14,535 | 76 | 383 | 4.03 × 10⁻⁹ |
| Back (reverse) | 0.998 | 1 | 15,004 | 87 | 159 | 3.58 × 10⁻⁹ |

The fitted resistivities differ from the measured central value by −3.03% and +0.10%. In the discussion of Figure 7, the authors flag the direct thermal length as unreliable and compare only the reverse fit with measured resistivity. We include the direct fit solely to show sensitivity. The fitted porosity differs from the 0.9689 in Table 1. Substituting that value would break the fitted parameter set.

Use the [comparison](../../scripts/_material_checks/roof.py) from the repository root to calculate normal-incidence absorption with the [same air and rigid backing](../specs/material_impedance_spec.md#32-rigid-backing-and-phase-convention) for all three models.

```bash
python -m pip install -e ".[materials]"
python scripts/check_material_evidence.py --topic roof
```

| Rigid-backed prediction | 1 kHz | 2 kHz | 4 kHz |
| --- | ---: | ---: | ---: |
| Example | 0.1652 | 0.3826 | 0.7524 |
| JCAL direct | 0.2210 | 0.3804 | 0.6795 |
| JCAL reverse | 0.1974 | 0.3662 | 0.6700 |

These are calculations at octave centers within the 800–5500 Hz test sweep. The backing differs from the experiment. Neither orientation establishes the installed roof response, and the sweep gives no evidence for using this fit at the CPU solver's 125 Hz or 16 kHz edge centers.

## Polyester reflection phase with a rear cavity

A 45 mm air gap gives two similar absorption predictions at 1 kHz, yet their reflection phases differ by about 41°. Changing the mounting changes the discrepancy. This matters when predicted reflections add to a direct wave.

[Yujun Zhao, RMIT University, *Prediction of random incidence sound absorption coefficients of porous sound-absorbing materials*](https://doi.org/10.25439/rmt.30383722), §§4.5–4.6, describes sample H, a 15 mm polyester panel of density 140 kg/m³. Run `python scripts/check_material_evidence.py --topic roof` with the `materials` extra to compare two characterizations at normal incidence using default air and the four rigid-backed cavities from p. 49.

- **JCA** uses the parameters averaged over absorption fits for all four depths. Table 4.2 gives φ = 0.999, σ = 45065 Pa·s/m², α∞ = 1.182, Λ = 58 µm and Λ′ = 169 µm. Table 4.3 gives a measured σ of 45368 Pa·s/m². The fitted porosity reaches the upper bound in Table 4.1. None of these gaps was held out.
- **Song_L** uses the separate four-microphone determination of the complex characteristic impedance and wavenumber. At 1 kHz the solid black curves in [Fig. 4.5(h), p. 62](https://ndownloader.figshare.com/files/58875130#page=74) give approximately *Zc/Z₀* = 2.8 − 1.55j and *k/k₀* = 2.1 − 1.35j. Use the curve labels because the tube sizes in §4.6 are ambiguous.

Propagate unit pressure and zero velocity from the rigid wall through the gap and then the panel. At the exposed face, use *R* = (*p* − *Z₀v*) / (*p* + *Z₀v*) and α = 1 − |*R*|². Take the magnitude of the complex difference and the wrapped phase of *R* (Song_L) relative to *R* (JCA). For a sensitivity check, offset each of the four plotted components by ±0.1 independently. The ranges summarize those 16 corners only. The displayed digits help check the calculation and exceed the precision of the graph.

| Gap (mm) | JCA α | Song_L α | ‖ΔR‖ | Δφ (°) | ‖ΔR‖ at corners | Δφ at corners (°) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.314 | 0.172 | 0.177 | +10.4 | [0.135, 0.218] | [+8.2, +12.5] |
| 15 | 0.667 | 0.716 | 0.092 | +8.4 | [0.053, 0.130] | [+4.0, +12.2] |
| 30 | 0.857 | 0.904 | 0.170 | +26.2 | [0.131, 0.211] | [+17.4, +33.3] |
| 45 | 0.930 | 0.916 | 0.198 | +41.4 | [0.159, 0.244] | [+31.9, +51.7] |

Both columns predict the mounted response. Agreement on resistivity or absorption alone cannot verify surface phase. The plot supplies no installation details for a passenger car. Keep this specimen separate from the illustrative headliner.

## Passenger-car floor and roof measurements

**The example absorbs more at the floor and less at the roof than Pyzik's in-car octave readings near 1 kHz.** Check the two surfaces separately. Similar overall absorption could hide the difference in where energy is lost.

### Check the octave bands

Aleksandra Pyzik (2016), [*High frequency modelling of a car audio system*](https://hdl.handle.net/20.500.12380/241377), Chalmers 2016:79, §§4.1.1 and 5.1.2, pp. 24–26 and 49–50. The Volvo XC90 study used a Microflown pressure and particle velocity probe with the mirror source method. Read the **solid normal-incidence curves** on [p. 50](https://odr.chalmers.se/bitstreams/8d135d43-e0ed-412c-87b5-8d18b4b4c4ce/download#page=62). Divide the percent scale by 100. Read the four octaves at 500, 1000, 2000 and 4000 Hz in order.

- **Floor carpet**, Fig. 5.4a, about 0.17, 0.27, 0.44 and 0.58.
- **Floor under a seat**, Fig. 5.6b, about 0.18, 0.12, 0.21 and 0.36.
- **Headliner**, Fig. 5.5b, about 0.28, 0.38, 0.58 and 0.78.

Allow roughly 0.01 for reading the plots. Measurement uncertainty is separate. The author reports nearby reflections in the footwell and diffraction at the headliner. Exclude the converted random-incidence curves and edited ray-model inputs, including the extrapolation above 4 kHz.

Run `python scripts/check_material_evidence.py --topic installed` with the `materials` extra or [check another profile](../specs/material_impedance_spec.md#check-an-octave-or-third-octave) with `--absorption-band octave normal`. The first table uses default air and the rigid-backed [example](../../configs/materials/illustrative_cabin.json). The measurement's exact weighting is unknown.

| Example | Center (Hz) | α at center | Sampled minimum | Sampled maximum |
| --- | ---: | ---: | ---: | ---: |
| carpet | 500 | 0.236 | 0.168 | 0.334 |
| carpet | 1000 | 0.478 | 0.334 | 0.667 |
| carpet | 2000 | 0.858 | 0.667 | 0.956 |
| carpet | 4000 | 0.891 | 0.823 | 0.957 |
| headliner | 500 | 0.069 | 0.043 | 0.107 |
| headliner | 1000 | 0.165 | 0.107 | 0.253 |
| headliner | 2000 | 0.383 | 0.253 | 0.559 |
| headliner | 4000 | 0.752 | 0.559 | 0.889 |

At 1 kHz the carpet reading lies below the entire sampled range and the headliner reading above it. At 4 kHz the roof reading falls inside that range, while the carpet still lies below it. Neither the facing, adhesive, cavity depth nor the measurement reference plane is established for a matched simulation. Keep the examples illustrative.

**Could a different backing explain both floor readings?** Compare the two sites separately, allowing ±0.01 for plot reading. Hold the example's 30 mm commercial cab foam fixed and allow any [passive backing](../specs/material_impedance_spec.md#bound-band-absorption-before-choosing-a-backing).

```sh
d=$(mktemp -d)
printf 'Hz,alpha_min,alpha_max\n500,.16,.18\n1000,.26,.28\n2000,.43,.45\n4000,.57,.59\n' > "$d/carpet.csv"
printf 'Hz,alpha_min,alpha_max\n500,.17,.19\n1000,.11,.13\n2000,.20,.22\n4000,.35,.37\n' > "$d/seat.csv"
python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
    --response carpet --absorption-band octave normal --fixed-layers 1 \
    --compare-absorption "$d/carpet.csv" --compare-absorption "$d/seat.csv"
```

At 2 kHz the rigid example exceeds the two intervals by 0.217 and 0.447. With a passive backing the sampled minimum drops to 0.366. The range now includes the carpet interval but still misses the under-seat interval by 0.146. At 4 kHz even the passive minimum (0.685) exceeds both intervals. These sites may have different constructions. Keep them separate when checking repeatability.

### Sourced default profile versus in-car readings

[configs/materials/default_automotive_materials.json](../../configs/materials/default_automotive_materials.json) replaces the synthetic and single-panel illustrative defaults across all nine surface tags with literature-sourced constructions over a shared **500–2000 Hz** band ([material specification](../specs/material_impedance_spec.md#sourced-default-automotive-profile)). Run `python scripts/check_material_evidence.py --topic installed` with the `materials` extra to compare `carpet` ([Liu 2018 A1](#two-commercial-automotive-trims), 11.50 mm recycled polyfelt JCA) and `headliner` ([Andrä et al. 2009](#can-a-different-backing-recover-the-headliner-peak), four-layer Audi A6 JCA stack) against `illustrative_cabin.json`, [Pyzik's normal-incidence octave readings](#check-the-octave-bands) and [Aretz's 1 kHz in-car normalized impedances](#check-the-mounting-before-transferring-impedance) in default air.

| Surface | Profile | 500 Hz α | 1 kHz α | 2 kHz α | 1 kHz Z/Z₀ | 1 kHz |ΔR| vs car |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| carpet | Illustrative | 0.236 | 0.478 | 0.858 | 0.53-1.44j | 0.4915 |
| carpet | Default | 0.121 | 0.310 | 0.613 | 1.63-3.75j | 0.0468 |
| carpet | Pyzik / Aretz ref | 0.17 | 0.27 | 0.44 | 1.7-3.3j | — |
| headliner | Illustrative | 0.069 | 0.165 | 0.383 | 0.47-3.05j | 0.3054 |
| headliner | Default | 0.349 | 0.404 | 0.444 | 4.11-3.82j | 0.0462 |
| headliner | Pyzik / Aretz ref | 0.28 | 0.38 | 0.58 | 3.4-4.4j | — |

At 1 kHz the sourced default eliminates the illustrative carpet overestimation (0.310 vs 0.478 against Pyzik's 0.27) and headliner underestimation (0.404 vs 0.165 against Pyzik's 0.38), while reducing the 1 kHz complex pressure reflection error `|ΔR|` against Aretz's in-car readings from 0.4915 to 0.0468 (carpet) and from 0.3054 to 0.0462 (headliner). These constructions come from separate studies and different vehicles; they do not substitute for matched same-car complex sweeps, installed cavities, elastic frame motion near 800 Hz or measured scattering.

### Check the mounting before transferring impedance

Marc Aretz (2012), [*Combined Wave And Ray Based Room Acoustic Simulations Of Small Rooms*](https://d-nb.info/1029471134/34#page=151), Ch. 9, pp. 138, 141–142 and 147–151. This independent study covered two car models but measured the materials in only one. Keep these assemblies separate from Pyzik's.

- **Floor.** [§9.2.2 and Figs. 9.8–9.9](https://d-nb.info/1029471134/34#page=160) describe a porous carpet with a thin airtight backing glued to heavy foam of variable thickness. A removable mat adds another layer. The author covered nearby surfaces with absorbers to reduce reflections in the footwell. For mat over carpet, the car and rigid tube without the heavy foam give roughly 1.7 − 3.3*j* and 3.8 − 2.2*j* for *Z* / *Z*₀ at 1 kHz. The 50 mm foam depth is a modeling assumption.
- **Roof.** [§9.2.3 and Figs. 9.10–9.11](https://d-nb.info/1029471134/34#page=162) describe a thin porous facing with a light airtight backing about 50 mm from the metal roof. With the 48 mm tube gap, the sign of reactance differs from the in-car reading. At 1 kHz the in-car and tube curves give about 3.4 − 4.4*j* and 3.0 + 3.8*j* respectively. The text describes a rigid tube termination. The right plot also labels metal sheeting and an anechoic trap. Check the termination before using the comparison as a boundary condition.

Read real and imaginary parts at the 1 kHz tick of the right-hand panels, red for the car and green for the tube. The floor reading in the car averages two positions. Both tube curves average two samples. Treat the values as approximate to a few tenths. Applying (*z* − 1) / (*z* + 1) to the two normalized roof readings gives reflection phases near −16° and +19°. The upper absorption panels use third octaves. Clamping affected the roof samples, while diffraction and close reflections interfered in the car. The author ultimately used chamber measurements of the assembled roof for average absorption.

These checks cannot isolate the effect of the 2 mm difference in nominal gap. A usable [complex sweep](../specs/material_impedance_spec.md#fit-a-complex-impedance-sweep) still needs a matched layer stack and termination, air properties, reference plane, reliable frequency range and repeatability. Neither source provides scattering measurements for these assemblies.

**Check for reused data.** Katrin Nusser (2019) describes [3 mm felt on a simplified car floor](https://d-nb.info/1200637534/34#page=68). The actual carpet was unavailable for impedance measurements. The simulation used Aretz's measurement of a similar carpet without foam backing ([§5.5.2 and Fig. 5.22](https://d-nb.info/1200637534/34#page=89), [reference 2](https://d-nb.info/1200637534/34#page=147)). Count this as a reuse of the earlier source. The plotted absorption cannot supply an independent repeat on that felt.

#### Can a rear air gap explain the installed readings?

**Changing only the gap leaves at least 0.1324 complex reflection error at the nominal 1 kHz roof reading.** A general passive load could match that point. Keeping the example layer and adding 50 mm of air against a rigid wall increases the error from 0.3054 to 1.0718.

Run `python scripts/check_material_evidence.py --topic installed` with the `materials` extra. Compare each [Aretz reading](#check-the-mounting-before-transferring-impedance) above independently with the corresponding [illustrative layer](../../configs/materials/illustrative_cabin.json) in default air. Use exp(+*jωt*) and normal incidence ([Aretz, Eqs. 3.4 and 3.9](https://d-nb.info/1029471134/34#page=29)). Entries are absolute pressure reflection differences before scattering, relative to incident pressure.

| Layer | Reading | Flush | Nominal gap | Any passive load | Any gap | ±0.3 | ±0.5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| headliner | Car | 0.3054 | 1.0718 | 0.0000 | 0.1324 | 0.1111 | 0.0975 |
| headliner | Tube | 0.7810 | 1.1489 | 0.0000 | 0.0659 | 0.0382 | 0.0195 |
| carpet | Car | 0.4915 | — | 0.0000 | 0.0603 | 0.0146 | 0.0000 |
| carpet | Tube | 0.6065 | — | 0.0000 | 0.1244 | 0.0962 | 0.0795 |

Flush puts the layer directly on the rigid wall. Nominal gap uses 50 mm for the roof in the car and 48 mm for its tube comparison with the same ideal wall. The carpet's foam backing gives no corresponding air depth. The next two columns give the [minimum errors for any passive load and for a lossless rear air gap](../specs/material_impedance_spec.md#can-changing-the-backing-explain-the-sweep). The [test](../../tests/test_material_evidence.py) checks the in-car minima by sweeping a half wavelength of gap depths.

The last two columns give conservative lower bounds for **any gap** if each plotted component of *z* could differ by up to *e* = 0.3 or 0.5. Enclose that square in a disk of radius *q* = √2 *e*. Under *R* = 1 − 2/(1 + *z*), the disk maps to a disk centered at 1 − 2 conj(1 + *z*) / *D* with radius 2*q* / *D*, where *D* = |1 + *z*|² − *q*² > 0. Subtract this radius from the center's distance to the gap circle and floor at zero.

At an illustrative 0.10 limit the in-car roof still fails for ±0.3. The ±0.5 bound leaves the decision open. These are reading sensitivity checks. Measurement uncertainty, roof curvature, surface construction and the reference plane remain unresolved. Keep the original layers illustrative.

#### Can one moving sheet explain both roof readings?

**Changing sheet mass and gap together still fails for all three [sample 12 models](#one-polyester-panel-two-orientations).** Use only the red dashed in-car curve in [Aretz, Fig. 9.11](https://d-nb.info/1029471134/34#page=164). At 1 and 2 kHz read *Z/Z*₀ ≈ 3.4 − 4.4*j* and 0.6 − 2.4*j*. The polyester panel is a hypothetical facing. Its identity in the car is unknown.

Let *X*₁ and *X*₂ be the normalized reactances required **behind** the facing. For a sealed sheet moving over a rigid-backed air gap of depth *h*, the mass term ω*m′/Z*₀ doubles at the second frequency. It cancels in *X*₂ − 2*X*₁. A real resistance contributes nothing and a nonnegative spring stiffness can only increase the difference. For 0 < *h* < 85.75 mm in default air, including the reported approximate 50 mm, *u* = cot(2π × 1000 *h* / *c*₀) is positive with *h* in metres. The gap alone requires

*X*₂ − 2*X*₁ = 2*u* − cot(2 × 2π × 1000 *h* / *c*₀) = (3*u* + 1/*u*) / 2 ≥ √3 ≈ 1.73.

The same `python scripts/check_material_evidence.py --topic installed` run gives **upper bounds** on the difference, rounded up. Each ± value varies both components of each reading independently. The last columns also allow one common front plane shift in lossless air.

| Facing | Nominal | ±0.3 | ±0.5 | ±0.3 and ±1 mm | ±0.5 and ±1 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Example | -5.01 | -2.57 | -0.07 | -1.45 | 2.57 |
| JCAL direct | -5.39 | -2.27 | 1.57 | -0.42 | 7.03 |
| JCAL reverse | -5.28 | -2.71 | 0.08 | -1.48 | 3.32 |

Divide each reading square into 32 × 32 cells and map their enclosing disks to reflection as above. Split the plane interval into 32 parts. Rotate each disk center through the round-trip phase at the midpoint and enlarge its radius by the maximum center displacement to either endpoint. Invert the [layer transfer](../../src/cabinrir/materials/_backing.py) on each disk to bound the rear reactance. Combine the largest *X*₂ and smallest *X*₁ within each plane interval, then take the largest difference.

The last column leaves all three cases open. A [synthetic counterexample](../../tests/test_material_evidence.py) fits that wider allowance. Use JCAL direct, a 0.39 kg/m² sheet with damping resistance 1100 Pa·s/m and a 50 mm gap. Overcorrecting the front plane by 1 mm multiplies the face reflection by exp(+2*jω* × 0.001 / *c*₀). The resulting normalized impedances are 3.82 − 3.97*j* and 0.61 − 1.97*j*.

These allowances test sensitivity. They cannot establish measurement uncertainty or rule out other facings, coupled panel modes or a different termination. Measure the facing and reference plane at the same marked site before tuning the support.

### What varies between measurements in a car?

**Check the site with a reference sample.** [Tijs (2013), p. 161, Figs. 8-1 and 8-2](https://ris.utwente.nl/ws/portalfiles/portal/6033048/thesis_E_Tijs.pdf#page=162) describes measurements of the same 0.15 m square of rigid-backed melamine foam in the lab and at several sites inside a car. Opening the doors had little effect. In the footwell, absorption differed below 800 Hz, possibly because of nearby reflections. This threshold applies only to that setup. Record door state and check a reference sample near the target before interpreting [paired pressure and velocity](../specs/material_impedance_spec.md#read-paired-pressure-and-velocity) on installed carpet. Keep the reference separate from the carpet sweeps.

**Record excitation and door state together.** Nazli Che Din, Toru Otsuru, Reiji Tomiku, Mohd Zamri Jusoh and Mohamad Ngasri Dimon (2013), [*A practical application of ensemble averaged surface normal impedance measured in situ*](https://doi.org/10.15282/ijame.7.2012.22.0087), pp. 1080–1081, used two pressure microphones over a 50 mm glass wool sample on acrylic in two cars. With doors closed or open, ambient noise alone gave fluctuating absorption estimates. With added sound, the authors report agreement with the room comparison at 400–1200 Hz in Car-A and discrepancies below 500 Hz in Car-B. These bands apply to the carried sample and method. They cannot set a usable band for installed trim.

E. H. G. Tijs, [*Study and development of an in situ acoustic absorption measurement method*](https://ris.utwente.nl/ws/portalfiles/portal/6033048/thesis_E_Tijs.pdf#page=163), University of Twente, 2013, §8.2.1, pp. 162–164, compares a reference car with 25 other cars of the same make. Before each car, the researchers measured the reference car again.

- **Headliner** (Figs. 8-3 to 8-5). The reference spot was unmarked. Those 25 absorption measurements include position changes. Measurements at 25 positions across a larger area of an installed headliner varied more than the reference runs. Measurements on a typical felt sample varied little. The author suggests differences in the air gap or adhesive mounting. The experiment does not isolate either cause.
- **Passenger seat** (Fig. 8-6). The reference readings varied little, while readings on seats of the same type across cars varied appreciably. The roof and seat need separate checks.

The plots report mean absorption and its standard deviation. Tijs cautions that the absolute values still need validation. These results cannot set a tolerance on [complex reflection between sweeps](../specs/material_impedance_spec.md#check-a-second-measurement-before-export) or identify distributions of layer parameters. Keep four comparisons separate when collecting evidence.

| Comparison | What to record |
| --- | --- |
| Repeat acquisition | Keep the assembly installed. Mark the spot and record probe height, orientation and reference plane. Identify each independent sweep. |
| Remount | Repeat at the mark after reinstalling the assembly. Give the mounting a new ID and record the gap and attachment. |
| Spatial variation | Record distinct coordinates on the same installation and any local changes in support or backing. |
| Across vehicles | Use separate vehicle IDs, matching trim and corresponding marked sites. Retain repeats within each vehicle for the [sampling check](../specs/material_impedance_spec.md#what-stays-together). |

### How do source and probe heights affect reflection?

**Moving the probe can change the apparent reflection even with perfectly calibrated channels.** Record both heights and the reduction method with each acquisition. [Pyzik (2016), §4.1.1](https://odr.chalmers.se/bitstreams/8d135d43-e0ed-412c-87b5-8d18b4b4c4ce/download#page=37) used a mirror source for the [in-car comparison](#passenger-car-floor-and-roof-measurements). [Tijs (2013), §6.2, Figs. 6-1 and 6-2](https://ris.utwente.nl/ws/portalfiles/portal/6033048/thesis_E_Tijs.pdf#page=89) tested three laboratory specimens with source and probe 0.300 and 0.005 m from the surface. The mirror estimate could give negative absorption. Neither study supplies the synthetic readings below.

From the repository root with the `materials` extra, place an ideal point source and a pressure/velocity probe on the same normal. Give their distances from the face in metres, **source first**. The source must be farther from the face than the probe. At 0.300 and 0.010 m the direct path is 0.290 m.

```sh
for tag in headliner carpet; do
    python scripts/archive/check_surface_probe.py configs/materials/illustrative_cabin.json "$tag" \
        --heights-m 0.300 0.010 --frequencies 500 1000 2000 4000
done
```

The [forward calculation](../specs/material_impedance_spec.md#check-a-nearby-source-before-fitting) uses one infinite locally reacting surface. It reports the complex normal reflection *R* of the profile, two apparent reflections and each absolute complex difference from *R*. The plane estimate uses the same phase shift as `--front-air-m`. The image estimate assumes one spherical reflection. Air defaults to 1.204 kg/m³ and 343 m/s. Use `--air RHO0 C0` to change both. The script respects model and backing frequency limits and omits scattering.

Repeat the command with each pair of heights. At **1 kHz**, changing the source with the probe fixed gives the first three rows. The last three change the probe with the source fixed.

| Source (m) | Probe (m) | Roof plane error | Roof image error | Carpet plane error | Carpet image error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.150 | 0.010 | 0.216 | 0.183 | 0.146 | 0.250 |
| 0.300 | 0.010 | 0.105 | 0.095 | 0.067 | 0.127 |
| 0.600 | 0.010 | 0.052 | 0.048 | 0.032 | 0.064 |
| 0.300 | 0.000 | 0.000 | 0.101 | 0.000 | 0.134 |
| 0.300 | 0.005 | 0.056 | 0.098 | 0.036 | 0.130 |
| 0.300 | 0.020 | 0.184 | 0.091 | 0.113 | 0.123 |

At the face, *p/u* recovers the specified local impedance. At 0.010 m with the source at 0.300 m, the image estimate improves the roof result at 1 kHz and worsens the carpet result. At 500 Hz its magnitude on the carpet reaches 1.054. Keep the apparent negative absorption visible and check the setup before fitting.

**Can the image estimate explain the octave readings?** For the same 0.300 and 0.010 m heights, compute 1 − |*R*|² from each image estimate. At 1 kHz this gives 0.278 for the carpet, close to the plotted 0.27, and −0.018 for the roof, far from 0.38. Replace the four frequencies above with `$(python -c 'import numpy as np; print(*np.geomspace(1000/np.sqrt(2), 1000*np.sqrt(2), 257))')` to check the [same octave grid](#check-the-octave-bands). The carpet spans 0.049 to 0.561 and the roof −0.096 to 0.100. The assumed geometry and sampling cannot establish the vehicle's band average or correct its curves. Check the actual distances, finite trim, other reflectors, source directivity and probe response.

### Can the angle of incidence explain the in-car absorption?

**At 500 and 630 Hz, varying the angle alone leaves the illustrative roof and leather seat below the in-car readings on the sampled grid.** The window readings fall within the range of the illustrative glass model. These checks concern local reaction before scattering.

J. Mørkholt et al. (2009), [*Measurement of Absorption Coefficient, Surface Admittance, Radiated Intensity and Absorbed Intensity on the Panels of a Vehicle Cabin using a Dual Layer Array with Integrated Position Measurement*, Figs. 19–20](https://doi.org/10.4271/2009-01-2170), used four white-noise loudspeakers and a dual-layer array to scan surfaces inside a Volvo S60. They combined total and incident intensities in third octaves, averaged each over the surface and then took the ratio. Read the red bars in Fig. 20 at the tick marks for 500, 1000 and 2000 Hz and the bar immediately right of 500 Hz for 630 Hz. Fig. 19 maps only the 200 Hz band. Allow about 0.02 for reading the plot, separate from experimental uncertainty.

| In-car reading or sampled upper limit | 500 Hz | 630 Hz | 1000 Hz | 2000 Hz |
| --- | ---: | ---: | ---: | ---: |
| A, roof with thin foam | 0.36 | 0.31 | 0.29 | 0.28 |
| Headliner, maximum | 0.209 | 0.229 | 0.282 | 0.446 |
| B, leather-type seat | 0.56 | 0.62 | 0.44 | 0.17 |
| Leather seat, maximum | 0.420 | 0.340 | 0.248 | 0.119 |
| Leather cutout, maximum | — | 0.846 | 0.840 | 0.665 |
| C, window | 0.18 | 0.18 | 0.09 | 0.05 |
| Side glass, maximum | 1.000 | 1.000 | 1.000 | 1.000 |

Run `python scripts/check_material_evidence.py --topic installed` with the `materials` extra for [all results](../../scripts/_material_checks/installed.py), including normal and diffuse values at each center. The [cutout source](#automotive-seat-cutouts) starts at 500 Hz, above the lower edge of the 500 Hz band.

The calculation uses default air and [local reaction](../specs/material_impedance_spec.md#specular-pressure-gain-at-oblique-incidence) before scattering. For each of 129 log-spaced frequencies from *f* × 2^(−1/6) to *f* × 2^(1/6), peak absorption occurs at cos θ = min(1, ρ₀*c*₀/|*Z*|). No nonnegative mixture of incident powers on that grid can exceed the largest peak.

The example seat falls short in all four bands. The cutout permits higher absorption, but its mounting differs. The example window's 41,000 Pa·s/m resistance peaks near 89.4°. Coherence, near fields and finite panels limit transfer to the car. Keep these estimates separate from [same-site complex sweeps](../specs/material_impedance_spec.md#compare-sweeps-before-fitting).

#### How oblique must the sound reaching the roof be?

The [four-layer headliner](#can-a-different-backing-recover-the-headliner-peak) absorbs **more than the S60 estimates** in both bands if all incident waves stay within 75° of normal. Only nearly grazing incidence brings the predicted minimum down to the measured interval. The car's actual incidence distribution and layer stack are unknown.

Use the roof bars above with ±0.02 for plot reading. Of the four centers, only 630 and 1000 Hz have entire third octaves within the donor's 500–2000 Hz source band.

```bash
out=$(mktemp -d)
printf 'Hz,alpha_min,alpha_max\n630,.29,.33\n1000,.27,.31\n' > "$out/roof.csv"
for profile in configs/materials/illustrative_cabin.json configs/examples/layered_headliner.json; do
    python -m cabinrir check-materials "$profile" --response headliner \
        --absorption-band third-octave local-range --compare-absorption "$out/roof.csv"
done
```

| Band center | Roof interval | [Angle limit](../specs/material_impedance_spec.md#check-an-octave-or-third-octave), example | Angle limit, four layers |
| ---: | ---: | ---: | ---: |
| 630 Hz | 0.29–0.33 | Unreachable (maximum 0.229) | 88.79° |
| 1000 Hz | 0.27–0.31 | 60.09° | 88.62° |

These limits allow the weights to vary by band. The measurements cannot establish that enough power arrived near grazing to explain the readings.

### Can incidence explain the dashboard trend?

**No constant resistance can cover both the low and high readings if all waves arrive within 75° of normal.** This tests an assumed angle limit. [Treble's Volkswagen Passat study, Figs. 5–7](https://docs.treble.tech/validation/car-cabin#boundary-condition-acquisition) aimed for normal incidence but reports alignment difficulties. The probe was about 3 cm from each surface. The authors discarded negative absorption values before averaging across positions and found the impedance estimates too noisy to use.

Read the open circles immediately left and right of each tick, ignoring fitted curves. These are two nearby frequencies per cell, not band averages or repeated sweeps. Allow ±0.03 for plot reading separately from experimental uncertainty.

| Position averages | Near 500 Hz | Near 1000 Hz | Near 2000 Hz |
| --- | ---: | ---: | ---: |
| Passenger cushion (Fig. 5) | 0.45, 0.39 | 0.62, 0.43 | 0.58, 0.58 |
| Dashboard (Fig. 6) | 0.15, 0.12 | 0.26, 0.22 | 0.63, 0.69 |
| Front headrest (Fig. 7) | 0.45, 0.67 | 0.77, 0.75 | 0.15, 0.40 |

Run `python scripts/check_material_evidence.py --topic installed`. Give each model the full [angle range](../specs/material_impedance_spec.md#specular-pressure-gain-at-oblique-incidence) at each of 129 frequencies per ideal third octave. The entries span the lowest and highest sampled α under local reaction.

| Example, 0–75° | 500 Hz | 1000 Hz | 2000 Hz |
| --- | ---: | ---: | ---: |
| dashboard_trim | 0.054–0.192 | 0.054–0.192 | 0.054–0.192 |
| seat_fabric | 0.683–0.926 | 0.782–0.982 | 0.709–0.975 |
| seat_leather | 0.126–0.418 | 0.037–0.173 | 0.007–0.046 |

To span α ≤ 0.18 and α ≥ 0.60, a fixed resistance needs angles ≥ 77.28°.

To see why, the dashboard needs α ≤ 0.18 near 500 Hz and α ≥ 0.60 near 2 kHz even after widening the closest readings. For a fixed resistance *r*, set *x* = *r* cos θ / *Z*₀. The two solutions of α = 4*x*/(1 + *x*)² are *q*(α) = α/(1 + √(1 − α))² and its reciprocal. Even the closest pair requires a ratio of smaller to larger cosines at most *q*(0.18) / *q*(0.60) ≈ 0.220, below cos 75° ≈ 0.259. The same necessary limit holds for nonnegative mixtures because their average lies between the extremes.

Near 2 kHz both seat regions fall between the two example ranges. Keep the cushion and headrest separate when measuring. Neither the angular distribution nor the actual trim construction is established here. The averages cannot set a complex boundary.

## Can the side and rear windows share one mass?

**One value preserves the combined mass. At 1 kHz it overestimates the group’s ideal transmission loss by 0.14 dB.** The [glass example](../../configs/examples/camry_glass.json) uses 12.8075 kg/m² for the windshield and 9.049228 kg/m² for the other seven panes. With the `materials` extra, replace just the glass in the illustrative profile.

```bash
out=$(mktemp -d)
python -m cabinrir compose-materials configs/materials/illustrative_cabin.json \
    configs/examples/camry_glass.json --zones glass --design-band 500 4000 --output "$out/glass.json"
python -m cabinrir check-materials "$out/glass.json" --response glass_side_rear --frequencies 500 1000 4000
```

The command reports normal incidence. For the [diffuse mass-law comparison](../specs/material_impedance_spec.md#mass-law-panel) use default air and the same incident power per m² on each pane. At 1 kHz the shared tag gives **27.48 dB** of transmission loss. Weighting the individual transmitted fractions by area before converting to dB gives **27.34 dB**. The difference rises from 0.137 dB at 500 Hz to 0.153 dB at 4 kHz. The [offline test](../../tests/test_material_profile.py) checks the masses, angular average and difference in dB.

<details>
<summary>Recompute the inputs from the 2012 Camry detailed v5a model</summary>

Use the [verified local archive](VEHICLE_CHECKS.md#reproduce-the-comparison) from CCSA at George Mason University and FHWA. In `camry-detailed-v5a.key` follow each `*PART` to its `*SECTION_SHELL` and material. Multiply the common corner thickness (`t1` through `t4`) in mm by 10⁻³ and density `ro` in t/mm³ by 10¹². Sum thickness times density over plies.

| Pane group | Part IDs | Thickness (m) × density (kg/m³) | kg/m² | Area (m²) |
| --- | --- | --- | ---: | ---: |
| Windshield | 2000647, 2000290, 2000648 | 2 × 0.0024615 × 2500 + 0.0005 × 1000 | 12.8075 | 1.24198124 |
| Front doors | 2000369, 2000554 | 0.003 × 2573 | 7.719 | 0.70500283 |
| Rear doors, main | 2000365, 2000547 | 0.00414 × 2573 | 10.65222 | 0.56054574 |
| Rear doors, small | 2000364, 2000546 | 0.00381 × 2163 | 8.24103 | 0.10958639 |
| Rear window | 2000977, 2000291, 2000978 | 2 × 0.001734 × 2500 + 0.0005 × 1000 | 9.17 | 1.05844674 |

Use the undeformed `*NODE` coordinates in meters. For each `*ELEMENT_SHELL` average the two diagonal splits of the 3D quad. A repeated last node gives one triangle. Each laminate has three layers with identical connectivity, so count its area once. Each paired row includes the left and right panes. Divide the last four rows' total mass (22.022035 kg) by their total area (2.433582 m²), rounding only at the end.

</details>

The structural areas can include glass hidden behind trim. The 500–4000 Hz band and scattering of 0.10 are comparison choices. The [laminate measurements below](#when-does-the-heavier-pane-transmit-more-sound) show where mass alone fails. Bending, seals and installed reflection phase remain open.

## When does the heavier pane transmit more sound?

**At 1 kHz the heavier specimen blocks more sound. At 4 kHz the order reverses.** A [mass-law panel](../specs/material_impedance_spec.md#mass-law-panel) alone predicts the heavier pane will block more at every frequency for any common incidence angle.

J. Lu (2017), *Sound insulation panels having high interlayer thickness factors*, US 9,812,111 B1, [Example 1](https://patentimages.storage.googleapis.com/3a/a8/d8/dc8d3faf7ac88f/US9812111.pdf#page=19) and [Table 2](https://patentimages.storage.googleapis.com/3a/a8/d8/dc8d3faf7ac88f/US9812111.pdf#page=20). Both 500 × 800 mm specimens used 0.84 mm acoustic PVB between glass sheets. ASTM E90 measurements at 20 °C covered 200–10,000 Hz. Read the long dashes (C-LG5) and solid line (C-LG7) in [Fig. 4](https://patentimages.storage.googleapis.com/3a/a8/d8/dc8d3faf7ac88f/US9812111.pdf#page=4) to about 0.5 dB. Use the plotted bands here because the table and accompanying text disagree on C-LG7's loss at coincidence.

| Panel | Glass plies (mm) | Mass (kg/m²) | Measured loss at 1 / 4 kHz (dB) | Ideal diffuse loss at 1 / 4 kHz (dB) |
| --- | --- | ---: | ---: | ---: |
| C-LG5 | 1.6 + 0.7 | 6.6 | ≈31 / 38 | 25.08 / 35.80 |
| C-LG7 | 3.0 + 0.7 | 10.1 | ≈34 / 34.5 | 28.32 / 39.16 |

Use default air and evaluate at band centers. Average transmitted **power** over incident directions before converting to decibels. Scattering affects only the reflected part.

```python
import numpy as np
from cabinrir.materials import MassLawPanel, MaterialSpec

for mass in (6.6, 10.1):
    pane = MaterialSpec(
        model=MassLawPanel(mass), scattering=0.1, model_source="Lu", scattering_source="example"
    )
    tau = pane.diffuse_absorption([1000, 4000], extended_reaction=True)
    print(mass, -10 * np.log10(tau))
```

The 1 kHz *difference* is close despite an error of about 6 dB for each pane. The reversal near coincidence calls for bending and damping data. Room-to-room loss through a finite panel cannot establish the installed glass impedance or distinguish reflection from dissipation.

For a [hatchback sensitivity check](../specs/early_reflections.md#compare-local-and-extended-reaction), change only the illustrative `glass_windshield` model and its source. Use each mass with `--extended-reaction glass_windshield --design-band 500 2500`. Keep seed 19, occupants and third-order reflections. Over 700–2300 Hz, ‖C-LG7 − C-LG5‖ / ‖C-LG5‖ for the eight complex spectra is 0.453% at both sample rates. Seven pairs have windshield paths. S3→M2 has none and stays identical. These are simulated early responses.

### Where does a single pane lose insulation?

Tadeu and Mateus (2001), [§§3–4, Figs. 2–3](https://doi.org/10.1016/S0003-682X(00)00032-3), tested 4 and 8 mm glass between rooms. They report a dip above the critical frequency, more pronounced for the thinner pane. Use their single-pane properties with default air to check the [thin plate](../specs/material_impedance_spec.md#thin-plate). The two laminates above have different constructions.

```python
import numpy as np
from cabinrir.materials import MaterialSpec, ThinPlate

for h in (0.004, 0.008):
    plate = ThinPlate(2500 * h, 72e9 * h**3 / (12 * (1 - 0.22**2)))
    surface = MaterialSpec(
        model=plate, scattering=0.1, model_source="glass", scattering_source="example"
    )
    fc = plate.critical_frequency_hz()
    f = np.arange(int(0.93 * fc), int(1.15 * fc) + 1)
    loss = -10 * np.log10(surface.diffuse_absorption(f, extended_reaction=True))
    print(fc, f[loss.argmin()], loss.min())
```

**Predicted diffuse transmission loss.** At 4 mm the critical frequency is 2947.6 Hz and the local minimum on this 1 Hz grid is at 3035 Hz. At 8 mm the corresponding values are 1473.8 and 1517 Hz. Both minima are 14.58 dB. Doubling thickness doubles surface mass and multiplies rigidity by eight, so the ideal curves coincide when plotted against *f* / *f*<sub>c</sub>. The model reproduces the higher frequency of each minimum relative to onset but misses the difference in dip strength. The tests used finite, sealed panes and tenth-octave bands. No installed vehicle properties follow from this comparison.

For an [early response](../specs/early_reflections.md#compare-local-and-extended-reaction), repeat the hatchback check above with the 4 mm plate and a mass-law control of 10 kg/m². Over 700–2300 Hz the relative spectral difference is 0.059% at both rates. Extending the design band to 500–6000 Hz fails the [finite path check](../specs/early_reflections.md#locate-a-failed-finite-path) on S1→M1 near 5695 Hz. Use the frequency-domain response to inspect the coincidence peak.

**How much power reaches the exterior?** Try [viscous bending loss](../specs/material_impedance_spec.md#viscous-bending-loss) on the 4 mm pane. The viscosity here is synthetic. [Sievi and Schröder (2023), §3.1](https://dael.euracoustics.org/confs/fa2023/data/articles/000881.pdf) measured temperature-dependent losses on other glass constructions.

```python
from cabinrir.materials import KelvinVoigtPlate, MaterialSpec

plate = KelvinVoigtPlate(10, 72e9 * 0.004**3 / (12 * (1 - 0.22**2)), 0.001)
surface = MaterialSpec(
    model=plate, scattering=0.1, model_source="synthetic", scattering_source="example"
)
through = plate.diffuse_transmission([4000])
lost = surface.diffuse_absorption([4000], extended_reaction=True)
print(through, lost - through, lost)
```

At 4 kHz, 0.081% passes through and 1.337% dissipates in the plate. The transmitted fraction gives 30.94 dB of transmission loss. In the same 500–6000 Hz hatchback trial, 0.001 N·m·s passes the path checks at both rates. Reducing the viscosity to 0.0001 N·m·s still fails near 5695 Hz. Neither result establishes the damping of an installed windshield.

## How much does installing carpet change the level?

**The same carpet set lowered the driver's outer-ear level by 2.7 to 6.4 dB at 250–1250 Hz, depending on the other trim.** This is one vehicle and one receiver. The comparison changes an installed assembly, including a damping layer under the rear seat.

[Branislav Ivanov and Teik Huat Ong (2007), Chalmers 2007:149](https://hdl.handle.net/20.500.12380/72498) used one Volvo S80 body with the accessory holes sealed, doors and trunk lid fitted. A floor-mounted loudspeaker facing the firewall played equalized white noise. Its cone accelerometer supplied the reference. The authors used 61 microphone positions and 14 acoustic trim configurations ([pp. 7–12](https://odr.chalmers.se/bitstreams/5d0aa4f7-04bd-4ce7-927c-5abc986756e2/download#page=16)). They reused the same parts, including four unglued carpet pieces. IP means instrument panel. Seats include both rows. The parcel shelf assembly also includes pillar trim and damping ([Appendix A.1](https://odr.chalmers.se/bitstreams/5d0aa4f7-04bd-4ce7-927c-5abc986756e2/download#page=54)).

Run `python scripts/check_material_evidence.py --topic installed` with the `materials` extra. For all four pairs differing only in carpets, subtract the **Actual** A-weighted level without carpets from that with carpets in [Table 3.5, p. 21](https://odr.chalmers.se/bitstreams/5d0aa4f7-04bd-4ce7-927c-5abc986756e2/download#page=30). The original Delta column gives the empty-body level minus each configuration’s level. The table below gives changes in dB. Rounding each original level to 0.1 dBA allows ±0.1 dB in a pair, enough to include zero for both +0.1 entries.

| Other trim | 25–50 Hz | 50–250 Hz | 250–1250 Hz | Total | Recombined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty | -0.4 | +0.1 | -2.7 | -2.1 | -2.090 |
| IP | -0.7 | -3.3 | -4.7 | -4.1 | -4.124 |
| Seats + shelf | -0.2 | -1.0 | -6.4 | -4.1 | -4.204 |
| IP + seats + shelf | +0.1 | -1.7 | -3.8 | -3.0 | -2.952 |

250–1250 Hz interaction +4.6 dB, rounding interval [+4.2, +5.0] dB.

- **Arithmetic check.** The script uses levels relative to each pair’s carpet-off total. This shared offset cancels in the differences. Recombine each configuration's three band levels as 10 log₁₀(Σ 10^(*L* / 10)) before subtracting. Each sum agrees with its printed total within 0.1 dB. The difference of two sums can therefore differ from the Total column by up to 0.2 dB.
- **Interaction.** Adding the IP changes the upper-band carpet effect by −2.0 dB in the empty body and +2.6 dB with seats and shelf. Subtracting those changes gives +4.6 dB. Allow ±0.05 dB for each of eight printed levels. This bounds rounding alone. The four pairs cannot establish measurement repeatability, a surface impedance or a distribution across vehicles.
- **Separate mechanical test.** Hammer excitation covered six configurations. With IP, rear seats and shelf, adding carpets changed the 20–600 Hz level by −3.4 dB for Z excitation of the front suspension/chassis group and +0.6 dB for Z excitation of the rear group ([Table 3.9, p. 35](https://odr.chalmers.se/bitstreams/5d0aa4f7-04bd-4ce7-927c-5abc986756e2/download#page=44), Actual columns). That carpet-on configuration lacks an acoustic counterpart in Table 3.2. The excitation paths and frequency limits differ too.

## How does door trim spacing affect transmission?

**Moving 0.50 m along one front door changes the predicted normal transmission peak from 376 to 149 Hz.** The [door example](../../configs/examples/camry_door_trim.json) uses the first station as a sensitivity check. The [double panel](../specs/material_impedance_spec.md#double-panel) treats the shell separation as the spacing of two infinite parallel sheets.

Use the [verified Camry v5a archive](VEHICLE_CHECKS.md#reproduce-the-comparison) from CCSA at George Mason University and FHWA. In `camry-detailed-v5a.key` follow each `*PART` to its `*SECTION_SHELL` and `*MAT_PIECEWISE_LINEAR_PLASTICITY`. Convert the common corner thickness to m and density to kg/m³ [as for the glass](#can-the-side-and-rear-windows-share-one-mass). Lower trim 2000902 gives 0.00270 × 1050 = **2.835 kg/m²**. Inner sheet 2000359 gives 0.00070 × 7890 = **5.523 kg/m²**.

In the original vehicle coordinates, split undeformed shell quads on diagonal 1–3. At *Z* = 0.550 m cast a ray from *Y* = 0 along +*Y* through these two parts. Interpolate *Y* on each intersected triangle. Rounding the difference to 0.0001 m gives the same spacings with diagonal 2–4.

| Native X (m) | Trim Y (m) | Steel Y (m) | Spacing (m) | Normal peak (Hz) | Diffuse transmission at 500, 1000, 2000 Hz |
| ---: | ---: | ---: | ---: | ---: | ---: |
| −1.850 | 0.771354 | 0.784859 | 0.0135 | 376 | 0.06513, 0.01640, 0.00410 |
| −2.350 | 0.700321 | 0.784428 | 0.0841 | 149 | 0.02721, 0.00680, 0.00170 |

The [offline test](../../tests/test_double_panel.py) scans 125–500 Hz in 1 Hz steps with default air and checks the angular mean against repeated reflections. The shells are inclined and the clear air gap is unknown. The model excludes the outer skin, openings, attachments, frame and damping. The [whole doors below](#assembled-roof-doors-and-dashboard) lost about 0.34 at 1 kHz in a different assembly. These point predictions cannot establish installed absorption or phase.

Run the [seven-zone comparison](../specs/material_impedance_spec.md#combine-several-contributions) first. In the same shell with the `geometry` and `rendering` extras, replay the first station at both rates.

```bash
for rate in 16000 48000; do
    python -m cabinrir simulate-early configs/vehicles/hatchback.json --materials "$out/assembled.json" \
        --occupants --seed 19 --sample-rate "$rate" --design-band 500 2000 --max-order 2 \
        --extended-reaction door_panel --path-duration-s 0.2 --show-surfaces --output "$out/$rate.h5"
    python -m cabinrir verify-early "$out/$rate.h5"
done
```

All eight pairs have door reflections. Only the second source has occupant reflections, at both microphones. With extended reaction the default 80 ms record fails the [finite path check](../specs/early_reflections.md#extend-a-filtered-path) at 700 Hz on the first source and microphone. The 200 ms record passes at both rates. Local reaction passes at 80 ms. The passband is 700–1800 Hz.

## Assembled roof, doors and dashboard

**The example misses the frequency dependence of the hard trim.** At 1 kHz it predicts about one third of the door absorption. At 2 kHz the two values nearly coincide. A constant resistance cannot reproduce both points.

[M. Aretz and M. Vorländer, DAGA 2011, p. 805, Fig. 1](https://pub.dega-akustik.de/DAGA_2011/data/articles/000099.pdf) measured the complete headliner with roof, two doors and a dashboard in a reverberation chamber. The authors sealed the edges of the measurement boxes and compared against a flat wooden cover. Each result averages 36 measurements. The specimens fell below the minimum area in DIN EN ISO 354. Treat [Aretz (2012), §9.2.4, pp. 152–153](https://d-nb.info/1029471134/34#page=165) as context for the same work.

Read the solid mean curves at 500, 1000 and 2000 Hz in order. The blue headliner gives approximately **0.43, 0.36, 0.27**, the green door panel **0.46, 0.34, 0.12** and the red dashboard **0.34, 0.27, 0.16**. Allow about 0.02 for reading the plot. The surrounding curves give the authors' standard errors.

Run the [coefficient table](../specs/material_impedance_spec.md#2-seven-zone-reference-material-table) with `--frequencies 500 1000 2000` and read **Diffuse α**. At 2 kHz the door gives 0.116 under diffuse incidence and 0.064 at normal incidence. For the ranges, use [`--absorption-band third-octave diffuse`](../specs/material_impedance_spec.md#check-an-octave-or-third-octave) or `python scripts/check_material_evidence.py --topic installed`. The chamber's band weighting is unknown.

| Example | Center (Hz) | Diffuse α at center | Sampled minimum | Sampled maximum |
| --- | ---: | ---: | ---: | ---: |
| headliner | 500 | 0.105 | 0.093 | 0.119 |
| headliner | 1000 | 0.210 | 0.189 | 0.233 |
| headliner | 2000 | 0.376 | 0.344 | 0.411 |
| door_panel | 500 | 0.116 | 0.116 | 0.116 |
| door_panel | 1000 | 0.116 | 0.116 | 0.116 |
| door_panel | 2000 | 0.116 | 0.116 | 0.116 |
| dashboard_trim | 500 | 0.099 | 0.099 | 0.099 |
| dashboard_trim | 1000 | 0.099 | 0.099 | 0.099 |
| dashboard_trim | 2000 | 0.099 | 0.099 | 0.099 |

The blue curve falls from 500 Hz to 2 kHz while the illustrative rigid-backed panel rises. Compare the complete backing and roof cavity before fitting this trend. These measurements leave reflection phase, scattering and the contribution of individual parts unresolved.

A separate [whole-vehicle experiment by J. Becker and M. Heppelter, DAGA 2002, p. 194, §2 and Fig. 1](https://pub.dega-akustik.de/DAGA_1999-2008/data/articles/000639.pdf) found an increase in 500 Hz octave T₃₀ from about 93 to 109 ms when the rear bench cushion **and** headliner were removed together (solid and dashed curves, roughly 2 ms reading precision). That change includes both parts and cannot isolate a roof coefficient.

### How much lining can the chamber readings allow?

**At most about one fifth of the dashboard could behave like the [steel-backed insulator](#dashboard-transmission-and-reflection) under this test.** The specimens come from different studies. Use the [red curve in Fig. 1](https://pub.dega-akustik.de/DAGA_2011/data/articles/000099.pdf#page=1) above at 1, 2 and 4 kHz (about 0.27, 0.16 and 0.13). Allow ±0.02 for plot reading alone. Omit the 500 Hz band because its lower edge falls outside the insulator source range.

Run with the `materials` extra. The second file uses the [retracted roof cover](#can-a-different-backing-explain-both-roof-cover-states) below, widening each mean by one plotted standard error and 0.01 for reading. These intervals test sensitivity and leave other measurement errors open.

```sh
out=$(mktemp -d)
base=configs/materials/illustrative_cabin.json
printf 'Hz,alpha_min,alpha_max\n1000,.25,.29\n2000,.14,.18\n4000,.11,.15\n' > "$out/dash.csv"
printf 'Hz,alpha_min,alpha_max\n1000,.34,.38\n2000,.23,.27\n4000,.26,.32\n8000,.33,.41\n' > "$out/roof.csv"
for mode in diffuse extended-diffuse; do
    python -m cabinrir check-materials configs/examples/dash_insulator.json --response dashboard_trim \
        --absorption-band third-octave "$mode" --compare-absorption "$out/dash.csv"
    python -m cabinrir check-materials "$base" --response headliner --fixed-layers 1 \
        --absorption-band third-octave "$mode" --compare-absorption "$out/roof.csv"
done
```

At 4 kHz even a perfectly reflecting remainder limits the [exposed fraction](../specs/material_impedance_spec.md#how-much-of-the-assembly-could-use-one-material) to about 0.198 locally and 0.193 with extended reaction. Could the rest have **constant absorption**? On the local grid the liner has α ≥ 0.7576 at 4 kHz and α ≤ 0.9463 at 1 kHz. It must retain at least 80% of its 1 kHz absorption at 4 kHz, as must any mixture with a constant remainder. The chamber intervals allow at most 0.15 / 0.25 = 60%.

For the roof, the saved panel allows up to 0.508 locally and 0.443 with extended reaction. Allowing any passive backing raises these bounds to 0.668 and 0.519. In the latter case 4 and 8 kHz give almost identical limits (0.51904 and 0.51932). Raising the 4 kHz upper reading by 0.01 switches the limiting band to 8 kHz. Measure the exposed facing before using the result to choose a backing.

### Can a different backing explain both roof cover states?

**Check the exposed layer and its coverage first.** At 4 and 8 kHz even the lowest sampled absorption for the example panel exceeds both chamber readings. Changing the rear gap alone cannot close that difference under either reaction assumption on this grid.

[Aretz (2012), §9.2.3, Fig. 9.10](https://d-nb.info/1029471134/34#page=163) tested a complete headliner with metal roof sheeting in a damped rigid box with sealed edges. The reference was the same box closed by a rigid panel. Read the solid means and dashed standard errors for the sliding roof **cover** closed (red) and retracted (blue). Allow about 0.01 for plot reading separately. These are [diffuse third octaves](https://d-nb.info/1029471134/34#page=68). Keep the two configurations separate from each other and from the [in-car probe readings](#check-the-mounting-before-transferring-impedance).

| Hz | Closed α | Retracted α | Local minimum | Extended minimum |
| ---: | ---: | ---: | ---: | ---: |
| 1000 | 0.36 ± 0.01 | 0.36 ± 0.01 | 0.157 | 0.285 |
| 2000 | 0.27 ± 0.01 | 0.25 ± 0.01 | 0.265 | 0.448 |
| 4000 | 0.31 ± 0.01 | 0.29 ± 0.02 | 0.412 | 0.617 |
| 8000 | 0.46 ± 0.03 | 0.37 ± 0.03 | 0.614 | 0.789 |

To reproduce the last two columns with the `materials` extra, read **Passive min** for each [reaction assumption](../specs/material_impedance_spec.md#bound-band-absorption-before-choosing-a-backing). Keep the [example Miki layer](#one-polyester-panel-two-orientations) over the whole face in default air. Allow any passive backing independently at each frequency and angle.

```sh
for incidence in diffuse extended-diffuse; do
    python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
        --response headliner --frequencies 1000 2000 4000 8000 \
        --absorption-band third-octave "$incidence" --fixed-layers 1
done
```

At 1 kHz both means fall inside both sampled ranges. At 2 kHz the choice of reaction matters. At 4 kHz even the higher dashed curve plus 0.01 is below 0.34. Standard errors do not cover all measurement uncertainty. The finite assembly includes fittings and the sliding roof. Its facing, uniformity and chamber field remain uncertain. Record the cover position with the [setup](../specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) before comparing runs. Neither curve supplies reflection phase.

For a separate [front-seat glass example](../specs/early_reflections.md#treat-part-of-a-surface), compare which early paths reach a local treatment and which reach the rest of the lining. The dimensions come from a different car and cannot establish the coverage in this chamber test.

## What changes in a headliner assembly

K. Jagatheesan (2026), [*Development of Hemp/PLA based sustainable headliner for automotive interiors*](https://doi.org/10.56042/ijftr.v51i3.20383), [Sections 2.6, 2.7.8 and 3.7, Tables 3, 4 and 6](https://or.niscpr.res.in/index.php/IJFTR/article/download/20383/6561). From roof to cabin, the three bonded prototypes used a nominal 4 mm hemp/PLA board, 3 mm recycled PET and low-melt polyester nonwoven (70:30, 300 g/m²) and 2 mm knitted polyester facing (150 g/m²). Board serrations varied from one to three per 2 cm.

The ASTM E1050 / ISO 10534-2 tube results for HL1, HL2 and HL3 at 1 kHz were 0.30, 0.23 and 0.40 respectively. At 2 kHz they were 0.40, 0.70 and 0.80. These measurements describe different specimens from the single panel above. The study does not establish the installed roof gap, complex impedance or scattering. Its fabric air permeability measured under pressure cannot directly supply the static flow resistivity of the assembly. The example therefore remains illustrative.

### Can three laminates share one response?

**A match at 1 kHz can hide incompatible high-frequency behavior.** Koyama and Ueda's [US 2006/0013996 A1, paragraphs 0099–0102](https://patentimages.storage.googleapis.com/2b/61/5a/d5c0721205df7b/US20060013996A1.pdf#page=18) describe a headliner application with the decorative side facing the cabin and report ASTM E1050 normal-incidence absorption. The following comparison uses three separate specimens in this patent application. They are not repeated measurements of an installed roof.

Examples 18, 19 and 21 in [Table 5](https://patentimages.storage.googleapis.com/2b/61/5a/d5c0721205df7b/US20060013996A1.pdf#page=24) have a 0.130 kg/m² decorative layer, a 30 µm polyethylene hot-melt film, a 0.150 kg/m² nonwoven layer and backing Y. The tube tests used zero rear cavity. Read [paragraphs 0141–0155](https://patentimages.storage.googleapis.com/2b/61/5a/d5c0721205df7b/US20060013996A1.pdf#page=23) alongside the tables.

- 18 uses 5 mm holes and about 0.014 kg/m² of urethane adhesive across both film faces. 19 uses 3 mm holes and hot rollers. 21 uses 5 mm holes and moderate heat bonding. All three hole pitches are approximately 10 mm.
- 21 also changes the decorative surface temperature during forming. Paragraph 0141 gives 2 mm and a fibre blend for the nonwoven used in these examples. Table 5 lists 2.5 mm and describes PET. Keep the thickness and composition unresolved. The comparison cannot isolate hole diameter, bonding or temperature.

[Table 6](https://patentimages.storage.googleapis.com/2b/61/5a/d5c0721205df7b/US20060013996A1.pdf#page=25) gives 0.07 for all three at 1 kHz. At 5 kHz the entries are 0.72, 0.75 and 0.43. At 6.3 kHz they are 0.84, 0.78 and 0.52. For a sensitivity check treat these entries as point readings rounded to the nearest 0.01. The publication does not specify frequency averaging. If these are band averages, the calculation cannot establish a single-frequency reflection bound. The intervals below cover only rounding.

```sh
data=$(mktemp -d)
printf 'Hz,alpha_min,alpha_max\n1000,.065,.075\n5000,.715,.725\n6300,.835,.845\n' > "$data/18.csv"
printf 'Hz,alpha_min,alpha_max\n1000,.065,.075\n5000,.745,.755\n6300,.775,.785\n' > "$data/19.csv"
printf 'Hz,alpha_min,alpha_max\n1000,.065,.075\n5000,.425,.435\n6300,.515,.525\n' > "$data/21.csv"
python -m cabinrir compare-sweeps "$data/18.csv" "$data/19.csv" "$data/21.csv" --absorption
```

Under that assumption, the [minimum required error budget](../specs/material_impedance_spec.md#compare-absorption-intervals-before-fitting) is at least **0.14150** at 6.3 kHz for examples 18 and 21. At 5 kHz, 19 and 21 already require 0.12334. A shared prediction within 0.10 of every observation is ruled out even with free phase. Keep the complete construction with each measurement.

For comparison, use the same files with the [illustrative rigid-backed polyester panel](../../configs/materials/illustrative_cabin.json) and default air.

```sh
python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
    --response headliner --air 1.204 343 --compare-absorption "$data/18.csv" \
    --compare-absorption "$data/19.csv" --compare-absorption "$data/21.csv"
```

The three lower bounds on that model's peak error are 0.14036, 0.16070 and 0.38623. The panel has a different construction. Neither comparison supplies an installed air gap, manufacturing distribution, scattering fraction or complex impedance.

### Which side of the foam holds the screen?

**Keep the layer order.** In a modified SUV headliner, absorption was higher with the screen just under the facing than with it under the foam at all 16 tabulated frequencies. At 3150 Hz the values were 0.69 and 0.545.

D. R. Thompson, Jr. and X. Liu (2008), [US 7,320,739 B2, Example 1](https://patentimages.storage.googleapis.com/c9/0e/54/0f969347395acc/US7320739.pdf#page=15) and [Example 3, Table 1](https://patentimages.storage.googleapis.com/c9/0e/54/0f969347395acc/US7320739.pdf#page=16). The ASTM E1050 tube faced the fabric toward the source with no rear gap. The reported 10.8 mm cavity lies within the 11.7 mm assembly. From the cabin, Example 1 used 0.6 mm fabric, a 0.6 mm screen (ASTM C522, 1327 Pa·s/m), 3.9 mm foam, 0.3 mm scrim, a 6 mm core and a 0.3 mm impervious film. Example 3 swapped screen and foam and used spray adhesive to reassemble the sample. The in-car test in Example 4 used a different part with the fabric removed.

**Synthetic control.** Keep the measured resistance and collapse the [screen](../specs/material_impedance_spec.md#place-a-resistive-screen-inside-the-lining) to a stationary interface. Use the same [illustrative JCA properties](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap) for the face, foam and combined scrim and core. Put a rigid wall at the front of the film. Use default air and evaluate at the listed frequencies without band averaging or fitting.

```python
from cabinrir.materials import JCAModel, PorousStack, ResistiveSheet


def layer(depth: float) -> JCAModel:
    return JCAModel(0.96, 9000, 1.1, 100e-6, 200e-6, depth)


face, foam, rear = layer(0.0006), layer(0.0039), layer(0.0063)
screen = ResistiveSheet(1327)
front = PorousStack((face, screen, foam, rear))
deep = PorousStack((face, foam, screen, rear))
hz = [100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150]
print((front.absorption(hz) - deep.absorption(hz)).round(4))
```

The calculated difference has the observed sign at every point. At 1 kHz it is 0.1066 against 0.020 in the table (0.35 − 0.33). At 3150 Hz it is 0.0458 against 0.145. Layer order alone leaves substantial errors. Check the porous properties, screen motion and bonding before transferring this construction to a roof. The table supplies neither phase nor scattering.

For an [occupied hatchback](../specs/early_reflections.md#compare-local-and-extended-reaction), replace only the example headliner and its model source. Run each order with `--design-band 1500 3150`. Compare the eight complex spectra over 1700–2950 Hz using ‖deep − front‖ / ‖front‖. At both sample rates the difference is 15.49% with local reaction and 11.39% with `--extended-reaction headliner`. These are simulated early paths through order three.

### Can an internal air space move to the wall?

**At 4 kHz, moving 20 mm of air behind the second absorber changes predicted absorption by only 0.0052 but changes reflection phase by 17.4°.** Keep the order when a measured construction places an air space inside the lining.

T. Maeda, T. Yamashita and M. Nakamura (1990), [*Development of Honeycomb Noise Control Materials for Automobiles*, p. 45, Figs. 14–16](https://global.honda/jp/technical-review/PDF/002/002_39.pdf#page=7), show a paper core between two porous layers, with a permeable face and damping foam against the metal roof. Fig. 15 compares core depths of 10, 20 and 30 mm. Those are internal dimensions. The absorption curves give no reflection phase.

Use only the three depths in this **synthetic** control. Reuse the [8 mm felt and 15 mm foam](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap), default air, normal incidence and rigid termination. Compare felt → air → foam with felt → foam → air at the same total depth. The [air model](../specs/material_impedance_spec.md#place-air-between-layers) ignores the cell walls, face, damping foam and panel motion. These calculations cannot validate the Honda assembly.

```python
import numpy as np
from cabinrir.materials import AirLayer, JCAModel, MikiModel, PorousStack

face = MikiModel(16000, 0.008)
pad = JCAModel(0.96, 9000, 1.1, 100e-6, 200e-6, 0.015)
for d in (0.010, 0.020, 0.030):
    inside = PorousStack((face, AirLayer(d), pad))
    behind = PorousStack((face, pad), air_gap=d)
    for f in (1000, 4000):
        a, b = (m.plane_wave_reflection([f], incidence_cosine=1)[0] for m in (inside, behind))
        print(d, f, 1 - abs(a) ** 2, 1 - abs(b) ** 2, abs(a - b), np.angle(a / b, deg=True))
```

| Air (m) | Hz | α inside | α behind | Absolute complex R difference | Phase inside minus behind (°) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.010 | 1000 | 0.4771 | 0.5395 | 0.0446 | −0.16 |
| 0.010 | 4000 | 0.8038 | 0.8112 | 0.2068 | +27.23 |
| 0.020 | 1000 | 0.5886 | 0.7093 | 0.1026 | −0.83 |
| 0.020 | 4000 | 0.6940 | 0.6888 | 0.1680 | +17.39 |
| 0.030 | 1000 | 0.6798 | 0.8343 | 0.1592 | −1.30 |
| 0.030 | 4000 | 0.8672 | 0.7436 | 0.1420 | +0.41 |

For the 20 mm case, change only the headliner model and its source in the [occupied hatchback comparison](../specs/early_reflections.md#compare-local-and-extended-reaction). Keep scattering at 0.1 and include direct sound through third-order reflections. Compare the complex pressure spectra of the two layer orders over all eight channels from 1700 to 3800 Hz. Divide the norm of the difference by the norm with the air inside. The result is **13.333%** using local reaction and **6.461%** with `--extended-reaction headliner` on both profiles. Both sample rates give these values to the precision shown. The second case assumes continuous layers. Check for partitions before choosing either model.

### Can a whole headliner supply one Miki input?

**Check what the flow test covered.** [C. J. Cameron (KTH, 2011), pp. 21–25, Figs. 9 and 11](https://www.diva-portal.org/smash/get/diva2%3A402692/FULLTEXT02.pdf#page=33) reports static flow resistivity of 6.12–6.24 × 10⁶ Pa·s/m² for samples from the center of a production Saab 9-3 Sport Wagon headliner. The section includes reinforced skins and foam. The author describes the assembly as effectively impervious. The 6 mm nominal thickness was a structural modeling choice. Do not use it to convert these readings to sheet resistance.

Even the lowest reading would require *f* > 61,200 Hz as a single Miki input. That exceeds Nyquist at both 16 and 48 kHz. The [CLI test](../../tests/test_cli.py) deliberately substitutes that value in a synthetic profile. [Checking the limits](../specs/material_impedance_spec.md#check-a-profile-before-simulation) gives `none` across surfaces. Measure the exposed layers separately or obtain the mounted complex response. The flow test alone cannot establish the reflection phase or the permeability of the exposed foam.

### Can one layer represent a two-layer PET headliner?

**Matching total thickness and static flow resistance changes the predicted reflection.** At 4 kHz the two-layer calculation gives normal absorption 0.468. A single layer with both totals preserved gives 0.547. Reversing the original layers gives 0.587.

V. Schulz and H. Andrä, [*Acoustic trim optimization*, CFA/DAGA 2004, Table 1](https://pub.dega-akustik.de/DAGA_1999-2008/data/articles/001467.pdf#page=2), give the following inputs for a prototype from a passenger-car study with Audi. Compute each specific airflow resistance as σ times thickness for uniform flow through the layers in series.

| Part | Thickness (mm) | Flow resistivity σ (Pa·s/m²) | Specific resistance (Pa·s/m) |
| --- | ---: | ---: | ---: |
| Decoration | 3.0 | 48,000 | 144 |
| Base | 3.5 | 132,000 | 462 |
| Combined | 6.5 | — | 606 |
| [Example panel](#one-polyester-panel-two-orientations) | 14.27 | 14,989 | 213.89 |

The [proposed headliner range](../specs/material_impedance_spec.md#2-seven-zone-reference-material-table) gives 136.5 to 420 Pa·s/m even when thickness and resistivity vary independently. The prototype is thinner than the 13 mm lower limit and exceeds the maximum resistance. Keep the layers together when testing this construction. A single prototype cannot set sampling bounds across vehicles.

Run `python scripts/check_material_evidence.py --topic roof` with the materials extra. The [calculation](../../scripts/_material_checks/roof.py) assumes Miki layers in contact, decoration toward the cabin, a rigid wall, no air gap and default air. The single layer uses 606 / 0.0065 ≈ 93,231 Pa·s/m². The four models share the open interval 1320 < *f* < 14,989 Hz. The base layer excludes 1 kHz. The last column is the magnitude of the **complex difference** in normal pressure reflection from the decoration-first prediction.

| Rigid backing | Hz | Normal α | Pressure reflection R | Distance from decoration first |
| --- | ---: | ---: | ---: | ---: |
| Decoration first | 2000 | 0.1813 | 0.7488-0.5079j | 0.0000 |
| Decoration first | 4000 | 0.4675 | 0.3170-0.6573j | 0.0000 |
| Decoration first | 6000 | 0.7106 | -0.0137-0.5378j | 0.0000 |
| Base first | 2000 | 0.2455 | 0.7298-0.4710j | 0.0414 |
| Base first | 4000 | 0.5871 | 0.3349-0.5484j | 0.1104 |
| Base first | 6000 | 0.8220 | 0.0899-0.4122j | 0.1628 |
| Single layer | 2000 | 0.2190 | 0.7337-0.4926j | 0.0215 |
| Single layer | 4000 | 0.5474 | 0.3146-0.5946j | 0.0627 |
| Single layer | 6000 | 0.7914 | 0.0351-0.4554j | 0.0957 |
| Example | 2000 | 0.3826 | 0.2913-0.7297j | 0.5084 |
| Example | 4000 | 0.7524 | -0.3466-0.3571j | 0.7283 |
| Example | 6000 | 0.9013 | -0.2693+0.1618j | 0.7448 |

These are forward predictions. In [Fig. 3](https://pub.dega-akustik.de/DAGA_1999-2008/data/articles/001467.pdf#page=1) the authors compare left rear seat sound levels at 140 km/h. They calibrated the simulation input power against a road run without a headliner. Fig. 4 compares the prototype with a simulated 21.6 mm design at the same mass. Neither supplies the installed gap, adhesive, complex surface impedance or repeated measurements at a marked site.

### Can a different backing recover the headliner peak?

**At 800 Hz, changing the backing alone cannot reproduce the reported absorption.** With the blanket and screen fixed as rigid-frame JCA layers, the largest normal-incidence absorption is 0.473. The measured point in [Figure 6](https://pub.dega-akustik.de/NAG_DAGA_2009/data/articles/000089.pdf#page=4) is about 0.97.

H. Andrä, M. Kabel, M. Spies and H. Rieder (2009), [*Optimization of multilayered porous acoustic absorbers*](https://pub.dega-akustik.de/NAG_DAGA_2009/data/articles/000089.pdf#page=3), NAG/DAGA, pp. 1681–1682, Table 2 and Figure 6. Follow the order in [Fraunhofer ITWM, *Jahresbericht 2008*, p. 29](https://publica-rest.fraunhofer.de/server/api/core/bitstreams/d993d2a5-1f3c-42e8-b365-28830ae73613/content#page=29), from the blanket towards the hard wall. The report describes an Audi A6 headliner model. The conference paper credits the measurements to J. F. Allard, Y. Champoux and C. Depollier (1987), [*Modelization of layered sound absorbing materials with transfer matrices*](https://doi.org/10.1121/1.395796). Treat the comparison as a normal-incidence assembly check. These sources do not establish an in-car measurement at a marked roof site.

| Layer | Thickness (mm) | Porosity | σ (Pa·s/m²) | Tortuosity | Viscous length (µm) | Thermal length (µm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blanket | 4 | 0.98 | 34,000 | 1.18 | 60 | 87 |
| Screen | 0.8 | 0.80 | 3,200,000 | 2.56 | 6 | 24 |
| Polyurethane foam | 5 | 0.97 | 87,000 | 2.52 | 37 | 119 |
| Polycarbodiimide foam | 16 | 0.99 | 65,000 | 1.98 | 37 | 121 |

The screen's specific flow resistance is 3,200,000 × 0.0008 = 2,560 Pa·s/m, about 6.2 times the characteristic impedance of air. The [four-layer zone](../../configs/examples/layered_headliner.json) retains its thickness and frequency dependence. Run `python scripts/check_material_evidence.py --topic roof` with the `materials` extra to reproduce the table using default air, continuity of pressure and total-area velocity, and no fitted parameters.

| Hz | α, rigid wall | α range, load after screen | α range, load after both foams |
| ---: | ---: | ---: | ---: |
| 500 | 0.3493 | 0.0093–0.4658 | 0.1825–0.3648 |
| 700 | 0.3800 | 0.0178–0.4704 | 0.2506–0.3824 |
| 800 | 0.3896 | 0.0228–0.4732 | 0.2765–0.3901 |
| 1000 | 0.4038 | 0.0341–0.4794 | 0.3168–0.4041 |
| 2000 | 0.4444 | 0.1026–0.5179 | 0.4189–0.4569 |

The first prediction uses the four layers against a rigid wall. The next two columns give **per-frequency ranges** of 1 − |R|² for any passive load beginning at the named plane. After the screen, the load replaces both foams and the support. After both foams, it replaces only the support. Power entering the load counts towards the loss. A single physical backing need not attain all the extrema together.

**How to check the bound.** Start with the matrix with rows (1, −1) and (1, 1), then right-multiply the [layer transfer matrices](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap) in incident order using the state (pressure, air impedance × normal velocity). Call the resulting rows (a, b) and (c, d). For normalized load L, the front reflection is R = (aL + b)/(cL + d). Substituting L = (b − dR)/(cR − a) into Re(L) ≥ 0 and completing the square gives a disk including the rigid limit.

- Set D = 2 Re(c conj(d)), positive here. The center is C = (a conj(d) + b conj(c))/D and radius r = |ad − bc|/D.
- The smallest possible |R| is max(0, |C| − r) and the largest is |C| + r. Subtract their squares from one to get the upper and lower bounds. The [tests](../../tests/test_headliner_backing.py) check these limits independently.

**Compare with Figure 6.** Read the red marker centers and the green and magenta curves on the linear axes. Allow about ±0.01 for plot reading. Measurement uncertainty is separate.

| Figure 6 | 500 Hz | 700 Hz | 800 Hz | 1000 Hz | 2000 Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Measurement | 0.21 | 0.72 | 0.97 | 0.69 | 0.39 |
| Allard & Johnson | 0.41 | 0.46 | 0.48 | 0.50 | 0.54 |
| Biot | 0.18 | 0.98 | 0.86 | 0.65 | 0.49 |

Check the zone directly at the 800 Hz peak. Allowing ±0.01 for reading the plot, the [lower bound on pressure reflection error](../specs/material_impedance_spec.md#check-normal-absorption-intervals) is about 0.581 for the saved model and 0.526 for any passive load behind the screen. Phase remains unknown.

```sh
out=$(mktemp -d)
printf 'Hz,alpha_min,alpha_max\n800,0.96,0.98\n' > "$out/peak.csv"
python -m cabinrir check-materials configs/examples/layered_headliner.json \
    --response headliner --compare-absorption "$out/peak.csv" --air 1.204 343 --fixed-layers 2
```

The measured points at 700, 800 and 1000 Hz exceed even the bounds with both foams free to change. The paper's Allard & Johnson curve also differs from our four-layer JCA prediction. The reason for that difference remains open. The authors discuss frame motion below 1 kHz. Their Biot curve peaks near 700 Hz. Check the front layers, their mechanical coupling and the actual mounting before fitting a cavity. The plotted absorption alone cannot identify a cause or supply reflection phase.

### A PET board under a double roof

E. Ishida and M. Shinohara (2002), [*Development of Sound-Absorbing Inner-Roof for Tractor Cabin*](https://doi.org/10.1299/kikaic.68.774), pp. 774–779. This study connects a controlled rear cavity to a roof installed in an agricultural vehicle. It provides two different checks.

**Board and bench.** Sections 3.1 and 3.2.3 and Figure 4 describe a 1.3 kg/m² PET base, initially 20 mm thick, a 50 µm adhesive film and a 0.2 kg/m² PET facing. The authors also report a surface treatment of 0.007 kg/m². Forming compresses the assembly. Use the **finished 9 mm** board in Figures 9 and 10. The standalone comparison uses normal incidence, six rear air depths and a rigid wall in the calculation. The paper gives no independently measured flow resistivity or scattering coefficient.

Run `python scripts/check_material_evidence.py --topic roof` with the `materials` extra. The [roof calculation](../../scripts/_material_checks/pet_roof.py) treats the entire board as one homogeneous layer. Both models use the authors' inputs *σ* = 50,000 Pa·s/m², *ρ*₀ = 1.205 kg/m³ and *c*₀ = 340 m/s. There is no fitted sheet or added resistance. Compare 630–4000 Hz in 1 Hz steps. At 500 Hz the strict Miki lower limit excludes the sample.

- **Eqs. 3–9** uses the paper's characteristic impedance and propagation constant, with pressure and velocity continuous at the interfaces. For exp(+*jωt*) a forward wave decays as exp(−*γx*). Use α = 1 − |*P*ᵣ / *P*ᵢ|² following the incident and reflected arrows in Figure 8. Equation 2 appears to reverse the ratio. The [tests](../../tests/test_pet_roof.py) reconstruct the complex input impedance independently by reflecting waves from the wall.
- **Miki** uses CabinRIR's [porous stack](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap). For both models, search for the first cavity dip from 0.75 to 1.10 times *c*₀ / (2 *g*) for gap *g* > 0, clipped to the comparison band. Reject extrema at the search edges.

| Gap (m) | Model | α at 630 Hz | α at 1 kHz | First cavity dip (Hz / α) |
| ---: | --- | ---: | ---: | ---: |
| 0.000 | Eqs. 3–9 | 0.027 | 0.090 | — |
| 0.000 | Miki | 0.055 | 0.113 | — |
| 0.040 | Eqs. 3–9 | 0.646 | 0.901 | 3664 / 0.406 |
| 0.040 | Miki | 0.604 | 0.878 | 3684 / 0.362 |
| 0.080 | Eqs. 3–9 | 0.944 | 0.989 | 1974 / 0.180 |
| 0.080 | Miki | 0.918 | 0.996 | 1976 / 0.176 |
| 0.120 | Eqs. 3–9 | 0.997 | 0.773 | 1349 / 0.093 |
| 0.120 | Miki | 0.999 | 0.790 | 1349 / 0.109 |
| 0.160 | Eqs. 3–9 | 0.941 | 0.072 | 1025 / 0.051 |
| 0.160 | Miki | 0.958 | 0.093 | 1024 / 0.075 |
| 0.200 | Eqs. 3–9 | 0.747 | 0.786 | 826 / 0.028 |
| 0.200 | Miki | 0.762 | 0.759 | 825 / 0.055 |

Both rows for each gap are **predictions**. Read the experimental points in Figure 9 separately from the thin calculated curves. At 1 kHz the points give approximately 0.18 flush, 0.98 at 40 mm and 0.68 at 120 mm. Allow about ±0.03 for reading the plots. The Miki errors change sign across those cases. At 40 mm the first dip is noisy, around 3.8 kHz and 0.24, deeper than either prediction. At 120 and 200 mm the dips are near 1.35 kHz and 0.82 kHz, close to both predictions. Figure 10 shows real and imaginary impedance only at 200 mm and lacks explicit ordinate units. Do not infer a dimensional phase reference from the absorption curves.

**Installed roof.** Sections 2.1 and 4.4 and Figures 1, 2 and 14 describe a nonuniform 100–190 mm void partly occupied by air conditioning hardware. The authors infer an equivalent 120 mm cavity from acoustic behavior. At maximum no-load engine speed they report 2–2.4 dB(A) less overall noise at the operator's ears than with a polypropylene inner roof, with a 5–6 dB reduction in the 500 Hz band. The level change includes the excitation, structure and cabin. Even the comparison at 500 Hz is outside the model interval above.

The controlled gap helps locate a dip. It does not fix the peak or the facing response. The authors associate a lower experimental peak frequency with partial disruption of the adhesive film during forming. Transferring this board to a passenger car still requires its installed mounting, a verified frequency band and a complex pressure reference. Keep the [illustrative headliner](../specs/material_impedance_spec.md#what-the-example-establishes) separate.

## Diffuse absorption of automotive pads

[A. Zent and J. T. Long (2007), *Automotive Sound Absorbing Material Survey Results*](https://doi.org/10.4271/2007-01-2186), [pp. 2–4, Tables 2–4](https://cdn.mediavalet.com/usva/roush/gXhR2rI1N0ymWfnqk3XGPQ/LJN0CPlegkmoZFIxErm0sQ/Original/AutomotiveSoundAbsorbing.pdf#page=4), report Alpha Cabin averages for selected pads from a survey of 128. Among the individually tabulated samples, keep those without scrim or film, with specific airflow resistance σh in the nominal CARE+ range of 200–4000 Pa·s/m and with every ideal third octave inside the strict Miki range σ/100 < *f* < σ. Multiply mks rayls/mm by 1000 to obtain σ in Pa·s/m². A3 and C17 have σh of 276.8 and 945 Pa·s/m respectively.

Run `python scripts/check_material_evidence.py --topic pads` with the `materials` extra. Model each pad as one Miki layer on a rigid wall with default air and no rear gap. This simplifies the dual-layer shoddy in C17. Average the [diffuse absorption](../specs/material_impedance_spec.md#diffuse-absorption-area) at 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000 and 10000 Hz with equal weights.

| Pad | σ (Pa·s/m²) | Depth (m) | Chamber mean | Local mean | Extended mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| A3 | 34600 | 0.008 | 0.482 | 0.3205 | 0.4211 |
| C17 | 35000 | 0.027 | 0.897 | 0.7526 | 0.7792 |

Allowing propagation along the layer brings both means closer to the chamber averages. Both remain low even in a [sensitivity check on input rounding and frequency](https://github.com/KasenDing/CabinRIR/issues/4#issuecomment-8263624598). The chamber procedure includes a size correction and finite edges can diffract sound. These two pads come from opposite performance tails. Their means cannot establish sampling weights, reflection phase or installed behavior.

### Do the same mats match both tube and chamber readings?

Egab, Wang, Fard and Jazar ([ISMA 2012, Table 1 and §2](https://past.isma-isaac.be/downloads/isma2012/papers/isma2012_0102.pdf#page=3)) report two nonwoven trims. Both have porosity 0.99 and viscous and thermal lengths of 109 and 218 µm. Keep the other inputs together. SM200L has σ = 36,000 Pa·s/m², tortuosity 1.1 and thickness 13 mm. SM300L has 31,288 Pa·s/m², 1.5 and 21 mm.

Read the markers in [Figs. 5 and 6](https://past.isma-isaac.be/downloads/isma2012/papers/isma2012_0102.pdf#page=7) to roughly ±0.03 in α. This allowance covers plot reading only. The tube measures normal incidence. The Alpha Cabin uses decay times with and without a 1 m² sample and a 0.92 correction. [Reproduce the predictions](https://github.com/KasenDing/CabinRIR/issues/476) with each row in a rigid-backed JCA layer, default air and no gap. Sample an [ideal third octave](../specs/material_impedance_spec.md#check-an-octave-or-third-octave) around each marker to test sensitivity to frequency.

| Mat | Hz | Tube | Normal range | Chamber | Diffuse local range | Diffuse extended range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SM200L | 2000 | 0.40 | 0.357–0.454 | 0.58 | 0.393–0.461 | 0.529–0.607 |
| SM200L | 4000 | 0.80 | 0.698–0.821 | 0.91 | 0.611–0.686 | 0.750–0.808 |
| SM300L | 2000 | 0.75 | 0.735–0.868 | 0.87 | 0.688–0.772 | 0.757–0.829 |
| SM300L | 4000 | 0.94 | 0.950–0.997 | 0.96 | 0.898–0.930 | 0.919–0.926 |

At 2 kHz the SM200L tube reading falls inside the normal range. Only the extended model reaches the chamber reading. At 4 kHz even its sampled maximum falls about 0.10 short. Finite edges, mounting and angular weighting remain open. Neither test establishes installed reflection phase.

## Two commercial automotive trims

[Zhengqing Liu, RMIT PhD thesis (2018)](https://doi.org/10.25439/rmt.27599475) identifies A1 and B1 as commercial vehicle interior treatments in §6.2.2. [Table 6.1, p. 95](https://ndownloader.figshare.com/files/50766393#page=119) combines measured depths with the five parameters fitted to tube absorption in §3.3. Keep each row together. B1 already includes the double scrim.

| Specimen | Depth (m) | σ (Pa·s/m²) | φ | α∞ | Λ (m) | Λ′ (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 recycled polyfelt | 0.01150 | 120207 | 0.97 | 2.54 | 0.0001475 | 0.0001475 |
| B1 polyester and polypropylene | 0.01187 | 65795 | 0.98 | 1.00 | 0.0000157 | 0.0001462 |

The two impedance tubes cover 50–1600 and 500–6400 Hz (§3.2.1). Liu discusses low-frequency discrepancies and features near 1250 and 2490 Hz. For a rigid backing, run `python scripts/check_material_evidence.py --topic pads` with NumPy. We use the [total-area JCA equations](../specs/material_impedance_spec.md#33-equivalent-fluids), ρ₀ = 1.20 kg/m³, *c*₀ = 343.9 m/s and the other `Air` defaults. For a locally reacting diffuse estimate, average 1 − |(*uz* − 1) / (*uz* + 1)|² over *u* = cos θ from 0 to 1 with weight 2*u*. Here *z* is the normalized surface impedance. The script uses 64-point Gauss–Legendre quadrature.

For the thickness check, freeze the A1 fit from Table 3.2 and put two 11.50 mm layers in [perfect contact](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap) against the same rigid backing. The double-layer table gives normal-incidence predictions for this 23 mm stack. Compute Δα as double minus single at each of 129 log-spaced frequencies per ideal third octave, from *f* × 2^(−1/6) to *f* × 2^(1/6). The extrema show sensitivity within the band. The actual frequency weighting is unknown.

| Predicted absorption | 500 Hz | 1 kHz | 2 kHz | 3150 Hz | 4 kHz | 5 kHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 normal | 0.1210 | 0.3093 | 0.6113 | 0.8309 | 0.9075 | 0.9295 |
| B1 normal | 0.0992 | 0.2711 | 0.6058 | 0.8856 | 0.9667 | 0.9693 |
| A1 diffuse | 0.1886 | 0.4108 | 0.6823 | 0.8496 | 0.9109 | 0.9406 |
| A1 diffuse, extended | 0.1974 | 0.4274 | 0.6998 | 0.8583 | 0.9146 | 0.9413 |

| Center (Hz) | Double A1 α | Δα at center | Sampled min Δα | Sampled max Δα |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 0.3863 | +0.2653 | +0.2445 | +0.2829 |
| 1000 | 0.6071 | +0.2978 | +0.2840 | +0.3058 |
| 2000 | 0.7389 | +0.1276 | +0.0818 | +0.1698 |
| 3150 | 0.7805 | -0.0504 | -0.0829 | -0.0088 |
| 4000 | 0.8051 | -0.1024 | -0.1049 | -0.0846 |
| 5000 | 0.8436 | -0.0859 | -0.1032 | -0.0529 |

- **Tube fit.** At 1 and 2 kHz, the measured curves in Fig. 3.5a,c read roughly 0.29 and 0.57 for A1, 0.28 and 0.54 for B1. Allow about 0.02 for reading the plot. The B1 prediction runs about 0.07 high at 2 kHz. These data informed the fit and cannot verify its reflection phase.
- **Does the fit transfer to two layers?** Compare the red triangles in [Fig. 3.8a and b, p. 46](https://ndownloader.figshare.com/files/50766393#page=70). Liu combined two A1 specimens for the second tube measurement. At 1 kHz absorption rises from about 0.28 to 0.50, agreeing in direction with the prediction. At 3150 Hz it rises from about 0.81 to 0.95 and at 4 kHz from 0.90 to 0.97. Even allowing ±0.02 per plot reading, both changes remain positive. The model predicts a decrease at every sampled frequency in both bands. Actual compression and contact between the specimens are unresolved. This check cannot identify the cause of the discrepancy or establish complex reflection phase.
- **Separate chamber check.** A 1 m × 1 m specimen from the same batch lay on the floor of a 2.588 m³ Alpha Cabin (§§3.2.2–3.2.3). The A1 random-incidence results in Fig. 3.8a read about 0.36, 0.80 and 0.96 at 1, 2 and 3.15 kHz. Extended reaction moves the prediction closer at 2 kHz (0.6823 to 0.6998) and farther away at 1 kHz (0.4108 to 0.4274). The finite sample, chamber field and third-octave averaging differ from the angle integral at each center. The apparent value near 1.06 at 5 kHz cannot be used as a passive plane-wave coefficient.
- **Mounting.** The later one-third-scale cabin experiments (§§6.2 and 7.2) attach treatments to a flexible 1.2 mm aluminium panel. They do not establish installed roof or floor impedance, an air gap or any scattering coefficient for our cabins. Neither specimen changes the default inputs.

## Layer order in automotive absorbers

J. Liang, T. Zhu, W. Huang and B. Li (2026), [*Optimization of Layer Sequencing in Multi-Layer Porous Absorbers for Automotive NVH Applications*](https://doi.org/10.3390/wevj17020075), Sections 3–4 and Tables 1–3. Run `python scripts/check_material_evidence.py --topic pads` to calculate normal-incidence absorption for the three distinct comparisons below. We use [CabinRIR JCA](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap) with a rigid wall, no rear gap, *c*₀ = 343.9 m/s and ρ₀ = 1.197 kg/m³ from Liang's tube setup. We assume the remaining `Air` defaults and the same air for the other calculations. The input lengths in the [calculation](../../scripts/_material_checks/pads.py) are in meters.

| CabinRIR prediction | 500 Hz | 1 kHz | 2 kHz | 3150 Hz | 4 kHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| PU18 (10.14 mm) | 0.0498 | 0.0751 | 0.1302 | 0.2136 | 0.2877 |
| 2 / 3 / 1 (70 mm) | 0.7881 | 0.9866 | 0.9636 | 0.9666 | 0.9574 |
| C1 A/Y/P | 0.3877 | 0.6317 | 0.7393 | 0.7485 | 0.8077 |
| C2 A/P/Y | 0.3265 | 0.6426 | 0.9173 | 0.9337 | 0.9358 |
| C3 Y/A/P | 0.4539 | 0.6517 | 0.6859 | 0.6420 | 0.6621 |
| C4 Y/P/A | 0.4605 | 0.6797 | 0.6951 | 0.6038 | 0.6090 |
| C5 P/A/Y | 0.2543 | 0.5359 | 0.8812 | 0.9679 | 0.9787 |
| C6 P/Y/A | 0.3397 | 0.6302 | 0.8016 | 0.7907 | 0.8114 |

### Single foam specimen

Liang Sections 3.2–3.4 describe 30 and 100 mm disks measured at 22.3 °C and 51% RH with a B&K 4206 tube (ASTM E1050, 200–6300 Hz). For PU18 the measured flow resistivity is 9582 Pa·s/m² (ASTM C522). Porosity 0.96, tortuosity 1.20 and characteristic lengths 159 and 297 µm were fitted against absorption. The 10.14 mm specimen's measured curve in Figure 4b reads about 0.09, 0.13, 0.23 and 0.29 at 1, 2, 3.15 and 4 kHz. The predictions above differ by up to about 0.02 at those points. These are approximate plot readings on the fitting data. We have no raw spectrum to reproduce the 1.39% RMSE in Table 4.

We use our total-area density and bulk modulus and the Johnson square root. The printed Equation 1 has a power of −1 on the viscous correction where our model uses 1/2. Equations 1–2 also differ in porosity normalization. This comparison uses the published parameters and makes no inference about the code behind the plots.

### Three-layer numerical reference

C. Yu, Z. Luo, H. Luo and F. He (2022), [*Research on Acoustic Modeling and Acoustic Performance Prediction of Layered Porous Materials*](https://doi.org/10.11896/cldb.21040182), [original paper](https://www.mater-rep.com/CN/article/downloadArticleFile.do?attachType=PDF&id=5189), Section 2, Table 1 and Figures 5(c) and 7. Use samples 2, 3 and 1 from the incident side at **20, 30 and 20 mm**, respectively. These are the design thicknesses in Figure 5(c). Table 1 lists other thicknesses for the original specimens.

Liang Table 2 supplies the same fluid inputs. Figure 5's black trace reads about 0.79, 0.99, 0.97 and 0.97 at 500, 1000, 2000 and 4000 Hz, within about 0.013 of our predictions at those frequencies. Liang labels this comparison experimental. Yu's Figure 7 compares analytical and finite-element calculations. Yu's actual tube experiment in Section 3.2 used a separate 25 mm specimen with 15 and 25 mm rear gaps. Count the 70 mm comparison as numerical evidence only.

### Six simulated layer orders

A, Y and P denote A2 polyester felt, Yellow Foam and PU18, respectively. Each layer is 10 mm. The sequence runs from cabin to wall as specified by **Liang Table 3**. The original tube specimens were 15.00, 16.08 and 10.14 mm thick. The 30 mm combinations in Section 4.2 are simulations over 200–5000 Hz.

At 2 kHz Figure 6 gives approximately 0.74, 0.92, 0.69, 0.70, 0.89 and 0.80 in legend order C1–C6. Each differs from the table above by less than 0.01 at the displayed precision. At 3150 Hz the plotted C5 curve approaches 1.00 while our P/A/Y prediction is 0.968. The plot readings here and above have roughly 0.01 resolution. This describes reading precision only.

Two inconsistencies affect interpretation. Sections 4.2 and 5 describe P/Y/A as C5, while Table 3 assigns it to C6. At 2 kHz the C2 curve is also higher than C1 and C3 despite the discussion ranking C2 lower. Keep the explicit sequences when comparing designs. These results supply no measured complex impedance, mounting details or scattering for an installed headliner. The illustrative profile stays unchanged.

## Floor mat versus a foam layer

T. K. John (2008), [*Design & Analysis of Acoustically Improved Vehicle Floor Carpets*](https://doi.org/10.25439/rmt.27351066), Chapter 8, Sections 2–4, Table 8.1 and Figure 8.5. The production mat measured 8.71 mm thick. Prototype C3 (Model 1) combined polyethylene-backed tufting, a P830N airflow resistance layer and nominal 7 mm PT1 open-cell foam with scrim. The laminated mat measured 11.94 mm after shrinkage.

At 1 kHz the normal-incidence tube curves read roughly 0.10 for the production mat and 0.35 for the prototype. These are visual estimates from Figure 8.5. The separate in-car noise tests cannot establish installed surface impedance. The example uses 30 mm of polyurethane alone, with no facing or resistance layer. Neither mat supports treating that construction as a verified automotive floor.

### Can the whole carpet resistance go at the face?

**A stationary screen of 4337 Pa·s/m rules out the reported 4 kHz absorption for any passive backing.** S. Nishio and T. Hattori (2010), [*Automobile floor carpet and method for manufacturing the same*, US 7,846,282 B2, Table 4](https://patentimages.storage.googleapis.com/47/70/8a/a235b81d2e10b8/US7846282.pdf#page=9), report two laminates with needle-punched and polyester nonwovens bonded with polyethylene. Identify the columns by resistance. The [methods](https://patentimages.storage.googleapis.com/47/70/8a/a235b81d2e10b8/US7846282.pdf#page=10) use a 124.5 Pa permeability test across the whole carpet and separate ISO 10534-2 normal-incidence measurements.

| Whole resistance (Pa·s/m) | α at 1, 2 and 4 kHz | Maximum α with a fixed screen | Peak magnitude error bound, passive load per frequency | One rear gap |
| ---: | --- | ---: | ---: | ---: |
| 4337 | 0.11, 0.28, 0.63 | 0.318 | 0.21374 | 0.21374 |
| 493 | 0.08, 0.16, 0.47 | 0.992 | 0 | 0.01215 |

For a [stationary facing](../specs/material_impedance_spec.md#stationary-resistive-facing), let *r* be screen resistance divided by ρ₀*c*₀. Both cases have *r* > 1 in default air. A passive load adds nonnegative resistance, so the largest possible α is 4*r*/(1 + *r*)² at zero backing impedance. Allow ±0.005 for rounding each printed α. At 4 kHz the 4337 Pa·s/m case allows a reflection magnitude up to √(1 − 0.625) ≈ 0.6124. The screen requires at least (*r* − 1)/(*r* + 1) ≈ 0.8261.

[Replay both columns](https://github.com/KasenDing/CabinRIR/issues/594) with `--fixed-layers 1 --gap-range-m 0 0.1715`. The last column uses one rigid-backed gap for all frequencies. Half a wavelength at 1 kHz spans a full period for all three. This checks a proposed use of the airflow data. The small-signal sheet impedance, measurement uncertainty, installed backing and reflection phase remain unknown.

### Where does the heavy layer go?

John's [Chapter 3, Figure 3.1 and Eqs. 3.4–3.6, pp. 52–54](https://ndownloader.figshare.com/files/50729844#page=72) describes a production floor with **6.5 mm of tufting and substrate, a 1.7 kg/m² barrier, then 34 mm of PU decoupler**. Use the barrier alone for the internal sheet mass. Equation 3.3 includes the tufting and half the decoupler in a separate mechanical oscillator. Chapter 4, p. 67 lists a different 5 kg/m² barrier. Keep these cases separate.

Run `python scripts/check_material_evidence.py --topic carpets`. The [stack example](../specs/material_impedance_spec.md#put-a-barrier-behind-the-exposed-layer) uses the Chapter 3 dimensions and barrier mass only. Assume a Miki face with σ = 16,000 Pa·s/m² and the illustrative floor's five JCA parameters for the PU. Use default air, a rigid wall, normal incidence and an impervious, tension-free barrier. Compare the same layers with the sheet omitted, placed on the exposed side, or placed between the two fluids. Phase is the argument of the pressure reflection coefficient at the face.

| Barrier position | α at 500 Hz | α at 1 kHz | Phase at 1 kHz | α at 2 kHz | Phase at 2 kHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Omitted | 0.38739 | 0.74393 | −82.48° | 0.99652 | +163.04° |
| Exposed | 0.02530 | 0.00423 | +4.58° | 0.00133 | +2.21° |
| Internal | 0.05418 | 0.05567 | −11.61° | 0.11094 | −28.90° |

At 2 kHz the same mass in the two positions gives a phase difference of about 31°. The [in-car floor and roof study](#check-the-mounting-before-transferring-impedance) also reports buried airtight backings but supplies no matching mass for this calculation. These predictions test layer order. The cited dimensions alone cannot establish reflection phase, foam frame motion or installed absorption.

### Which foam properties belong to the floor model?

Karim and Brindhag (2021), [Lund TVSM-5251, §4.2, Fig. 4.2 and Tables 4.2–4.3](https://lup.lub.lu.se/student-papers/record/9061508/file/9061509.pdf#page=32), model a 400 mm square assembly supplied by Volvo Cars. A 2 mm rubber layer bonds to 23 mm of foam resting loose on 0.6 mm steel. The rubber density implies **2.2–5.6 kg/m²**. The foam's 3.48 × 10⁻⁸ N·s/mm⁴ gives **34,800 Pa·s/m²**, or 800.4 Pa·s/m through the foam alone.

The authors withhold exact values for porosity (0.86–0.98), tortuosity (1.68–3.21) and viscous and thermal lengths (10–45 and 230–380 µm). The ranges give no joint samples. [Table 4.3](https://lup.lub.lu.se/student-papers/record/9061508/file/9061509.pdf#page=34) lists Pr = 1.402 and γ = 0.71. CabinRIR requires γ > 1. Keep the reported density, sound speed and viscosity and **assume** the [default Pr and γ](../specs/material_impedance_spec.md#replay-the-air-conditions).

Use interval midpoints to isolate the exposed sheet at normal incidence. This control replaces the elastic frame and moving steel with a rigid-frame fluid and rigid wall.

```python
from cabinrir.materials import Air, JCAModel, LimpMembrane

air = Air(rho0=1.225, c0=343, viscosity=1.82e-5)
foam = JCAModel(0.92, 34800, 2.445, 27.5e-6, 305e-6, 0.023)
for face in (foam, LimpMembrane(3.9, foam)):
    print(face.absorption([250, 500, 1000], air=air))
```

Adding the sheet raises predicted α at 250 Hz (0.103 to 0.136) and lowers it at 1 kHz (0.789 to 0.0018). [The shaker test in §7.1](https://lup.lub.lu.se/student-papers/record/9061508/file/9061509.pdf#page=63) used a different 390 mm square assembly with 1 mm of rubber, 25 mm of foam and 0.73 mm steel. It cannot validate air-side reflection for this model.

### Is the carpet a fixed distance above the floor?

In the 2008 Accord, [Noguchi et al. (2007), §3.2, Figs. 2–6, pp. 73–74](https://global.honda/en/technical-review/PDF/019-2/Vol.19-2e.pdf#page=78) show a face, a porous layer, a heavy layer and a second porous layer. Moving frame members inside the cabin increased **average** carpet thickness by about 30% relative to the previous model. Fig. 6 shows an expanded polypropylene pad under only part of the section. Fig. 5 gives area fractions along a thin-to-thick axis without a millimetre scale.

Record local thickness and pad coverage at the measurement site. The percentage cannot set a uniform thickness multiplier or a distribution across vehicles. The [complete vehicle comparison](https://doi.org/10.69239/hondatechnicalreview.2007_19_2_13) also changes floor beads, dimples and damping sheets. It leaves the installed reflection phase open. Keep the Accord layout separate from both [John's barrier mass](#where-does-the-heavy-layer-go) and the [Camry structural sections](VEHICLE_CHECKS.md#how-much-space-separates-the-roof-and-front-floor).

### How much of a floor has each carpet thickness?

[Peng et al. (2024)](https://doi.org/10.32604/sv.2024.046940), [pp. 34–35, Tables 1–2](https://cdn.techscience.cn/files/sv/2024/TSP_SV-58-1/TSP_SV_46940/TSP_SV_46940.pdf#page=12) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), describe one PET/EVA/PUF floor design. The **whole carpet assembly** is 10, 20, 30 or 40 mm thick over 48%, 8%, 15% and 29% of the carpet area respectively. This gives a mean of 22.5 mm. The last share is 19% on p. 32, leaving 10% unaccounted for. Use Table 1 and the matching description on p. 34. Table 2 reports carpet coverage (99.4%) and leakage (0.30%) separately.

Keep those shares within the covered area of this design. They give neither sampling probabilities across cars nor the location of a reflection point. The floor transmission loss and carpet insertion loss cannot supply the installed complex reflection. [Test the effect of averaging thickness](../specs/material_impedance_spec.md#does-mean-thickness-preserve-absorption) with synthetic foam.

## Compressed carpets with and without a rear cavity

Deborah Lupescu, Mathieu Robert and Said Elkoun (2025), [*Development of Acoustic Insulating Carpets from Milkweed Fibers Using Air-Laid Spike Process*](https://doi.org/10.3390/fib13010004), *Fibers* 13(1), 4, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We read approximate values from Figures 7 and 9 and computed the predictions below. The specimens are automotive carpet prototypes.

**Inputs.** Table 1 reports four, five and six thermocompressed plies of milkweed and polylactic acid for C3, C4 and C5. All have the same mean total thickness of 8.65 mm, with standard deviations of 0.46, 0.42 and 0.51 mm. Figure 8 also gives 8.65 mm. The conclusion mentions 8.37 mm. Use the specimen table. Read the blue bars on the left scale of Figure 9(a) to the nearest 1000 Pa·s/m², giving 75,000, 99,000 and 121,000 Pa·s/m², respectively. Section 2.3.8 reports a separate airflow test on 99.8 mm specimens under ASTM C522-03.

**Tube readings.** Section 2.3.7 describes a 44 mm tube at 21 °C and 52% relative humidity under ASTM E1050, from 250 to 4300 Hz. The red curves in Figure 7(d–f) use direct mounting and the green curves have a 30 mm rear cavity. Approximate normal absorption below is readable to about 0.01–0.02. This describes plot reading precision only.

| Carpet | Gap (m) | 1500 Hz | 2 kHz | 3 kHz | 4 kHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| C3 | 0.000 | 0.25 | 0.37 | 0.60 | 0.79 |
| C4 | 0.000 | 0.28 | 0.48 | 0.71 | 0.86 |
| C5 | 0.000 | 0.36 | 0.54 | 0.78 | 0.91 |
| C3 | 0.030 | 0.93 | 0.97 | 0.90 | 0.80 |
| C4 | 0.030 | 0.92 | 0.92 | 0.87 | 0.81 |
| C5 | 0.030 | 0.89 | 0.89 | 0.85 | 0.82 |

**Predictions.** Run `python scripts/check_material_evidence.py --topic carpets` with the `materials` extra. Model each whole carpet as [one equivalent Miki layer](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap) with a rigid termination and default air at 343 m/s. Change only the air gap between runs. Limit the comparison to 1500–4000 Hz so all three inputs stay inside the Miki interval. The final column is the largest absolute change across the four frequencies when moving resistivity up or down by 1000 Pa·s/m². This tests rounding sensitivity at fixed thickness.

| Carpet | Gap (m) | 1500 Hz | 2 kHz | 3 kHz | 4 kHz | Max change (σ ± 1000 Pa·s/m²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C3 | 0.000 | 0.2251 | 0.3403 | 0.5607 | 0.7358 | 0.00282 |
| C4 | 0.000 | 0.2561 | 0.3846 | 0.6159 | 0.7830 | 0.00187 |
| C5 | 0.000 | 0.2815 | 0.4174 | 0.6490 | 0.8040 | 0.00134 |
| C3 | 0.030 | 0.9416 | 0.9734 | 0.8841 | 0.6638 | 0.00188 |
| C4 | 0.030 | 0.8996 | 0.9212 | 0.8472 | 0.6700 | 0.00236 |
| C5 | 0.030 | 0.8511 | 0.8688 | 0.8096 | 0.6677 | 0.00237 |

For C5 at 2 kHz the cavity increases measured absorption by about 0.35 and predicted absorption by 0.45. At 4 kHz with the cavity all three predictions are low by about 0.14–0.15. The difference is large compared with the effect of rounding resistivity. These results do not establish the termination impedance, installed floor assembly, reflection phase or scattering. Keep the two mounting conditions separate in [sampling](../specs/material_impedance_spec.md#4-sampling-material-profiles).

**Check the saved models.** [Export the profiles and readings](../specs/material_impedance_spec.md#check-normal-absorption-intervals) and pair each JSON with its CSV in the same directory. Allowing ±0.02 on absorption, the lower bound on complex pressure reflection error peaks at 4 kHz in all six cases. For C3, C4 and C5 respectively it is **0.03442, 0.06586 and 0.11104** flush and **0.11081, 0.11623 and 0.12920** with the cavity. This rules out a limit of 0.10 for C5 flush and all three cavity models. Unknown phase prevents certifying the other two. As a control, the foam in `illustrative_cabin.json` misses the flush C4 readings by at least 0.33082 at 2 kHz.

### How much does a rear cavity change absorption?

Subtract the direct reading from the cavity reading for each prototype at each frequency. Do the same subtraction with the model, keeping the **same** thickness and resistivity on both sides. The nominal prediction uses the inputs above. The last row for each carpet spans nine paired predictions. Cross the three resistivity choices above with mean thickness and mean ± one reported standard deviation. The [carpet check](../../scripts/_material_checks/carpets.py) prints this table with the preceding one.

| Carpet | Change in α | 1500 Hz | 2 kHz | 3 kHz | 4 kHz |
| --- | --- | ---: | ---: | ---: | ---: |
| C3 | Tube | +0.68 | +0.60 | +0.30 | +0.01 |
| C3 | Model | +0.7165 | +0.6331 | +0.3234 | -0.0720 |
| C3 | Nine inputs | [+0.6878, +0.7417] | [+0.5877, +0.6761] | [+0.2660, +0.3822] | [-0.1151, -0.0230] |
| C4 | Tube | +0.64 | +0.44 | +0.16 | -0.05 |
| C4 | Model | +0.6435 | +0.5366 | +0.2312 | -0.1130 |
| C4 | Nine inputs | [+0.6082, +0.6768] | [+0.4887, +0.5840] | [+0.1791, +0.2866] | [-0.1455, -0.0738] |
| C5 | Tube | +0.53 | +0.35 | +0.07 | -0.09 |
| C5 | Model | +0.5696 | +0.4514 | +0.1606 | -0.1363 |
| C5 | Nine inputs | [+0.5218, +0.6160] | [+0.3918, +0.5121] | [+0.1030, +0.2249] | [-0.1658, -0.0960] |

At 2 kHz, the nominal model overstates the gain by about 0.10 for C4 and C5. Allowing ±0.02 per plot reading gives ±0.04 on the difference. Even the lowest predictions at 2 kHz just exceed those ranges, by 0.009 and 0.002 respectively. All other spans overlap. At 4 kHz the approximate C3 change of +0.01 is too small to resolve its sign.

Treat this as a sensitivity check. The nine inputs sample individual thickness and resistivity choices. They provide neither statistical confidence limits nor a bound on model error. We lack paired thickness and flow measurements on the acoustically tested disks. Overlap for a difference can mask large absolute errors at **both** mountings, as for C5 at 4 kHz.

### Can one cavity match the four carpet readings?

**Each C4 reading can match a different gap. No single depth brings all four within 0.02 in reflection magnitude.** Use the [30 mm tube readings](#compressed-carpets-with-and-without-a-rear-cavity) for the C4 prototype. The [reproduction command](../specs/material_impedance_spec.md#can-one-rear-gap-explain-the-whole-sweep) first allows ±0.02 in **absorption** for reading the plot. Convert each interval to a reflection magnitude interval before applying the separate 0.02 pressure criterion.

At 343 m/s, all four frequencies are multiples of 500 Hz. Increasing a lossless rigid-backed cavity by 343 mm adds an integer number of half wavelengths at every point. Thus 0–343 mm covers all possible gaps in this model. It does not describe a likely range inside a car.

| C4 readings used | Example depth (mm) | Peak distance to the allowed magnitude intervals |
| --- | ---: | ---: |
| All four at the reported mounting | 30 | 0.11623 |
| Omit 1500 Hz | 24.68 | < 0.02 |
| Omit 2000 Hz | 258.15 | < 0.02 |
| Omit 3000 Hz | 279.27 | < 0.02 |
| Omit 4000 Hz | 29.83 | < 0.02 |
| All four at the best shared depth | 26.029 | 0.02663 |

The [offline test](../../tests/test_backing.py) evaluates the four three-point controls with the ordinary stack model. The last row rounds the depth after evaluating the full sweep. Deleting any one reading can therefore hide the mismatch. The result holds for the nominal 8.65 mm and 99,000 Pa·s/m². Uncertainty in those inputs, sample variation and tube errors are outside the plot allowance. Keep the reported 30 mm mounting with the specimen when [drawing profiles](../specs/material_impedance_spec.md#separate-the-backing-from-the-carpet).

### Does the incidence angle matter?

Keep the three nominal [compressed carpets](#compressed-carpets-with-and-without-a-rear-cavity), rigid wall and both mountings. Compare the [plane-wave calculation](../specs/material_impedance_spec.md#plane-waves-in-continuous-porous-layers) with local reaction before scattering. Both use the same incident angle. Only the plane-wave calculation allows propagation along the layers and through a continuous air cavity at that angle. The cited tube measurements cover normal incidence only.

Run `python scripts/check_material_evidence.py --topic carpets`. For each incidence angle from the normal (0°, 30°, 60°, 75°), sample 1500–4000 Hz every 25 Hz. Let ΔR denote the magnitude of the difference between the complex pressure coefficients and Δα the absolute difference in absorbed energy fractions (1 − |R|²). Take the two maxima separately over frequency. At 0° all six pairs agree. At 60° the largest sampled changes are

| Carpet | Gap (mm) | Max ΔR | Hz | Max Δα | Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| C3 | 0 | 0.120120 | 4000 | 0.111516 | 2500 |
| C3 | 30 | 0.510946 | 4000 | 0.259469 | 1500 |
| C4 | 0 | 0.084932 | 3800 | 0.077225 | 2250 |
| C4 | 30 | 0.401219 | 4000 | 0.241251 | 1500 |
| C5 | 0 | 0.064170 | 3575 | 0.057040 | 2075 |
| C5 | 30 | 0.327289 | 4000 | 0.213008 | 1500 |

For C4 at 2 kHz and 60°, adding the 30 mm gap increases ΔR from 0.0654 to 0.3215. With that gap the local model gives α = 0.9869 and the plane-wave model gives 0.8237. The largest ΔR on the whole grid is 0.5818 for C3 at 75°, 1500 Hz and 30 mm. These are differences between assumptions. Check whether the installed gap is continuous or partitioned and obtain angle-resolved measurements before choosing a model for a vehicle.

## Dashboard transmission and reflection

L. Dejaeger, J.-F. Rondeau, P. Chanudet and B. Auffray, [*Transmission Loss trim FEM simulation of lightweight automotive dashboard insulators with consideration of the instrument panel*](https://dael.euracoustics.org/confs/acoustics2012/data/articles/000201.pdf#page=3), Acoustics 2012 Nantes, §§1–2, Fig. 3, p. 723, compare two assemblies in coupled reverberation rooms. The baseline dash insulator has openings. Adding the instrument panel and under-panel increased transmission loss by about 3–4 dB overall. The paper also reports simulations separately.

Transmission loss describes power reaching the other room. The remaining incident power can be reflected or dissipated. Subtracting the transmitted fraction from one cannot separate those contributions, and neither quantity gives the phase of cabin-side pressure reflection.

**A separate steel-backed dash.** [S. K. Jain, P. Shravage and N. V. Karanth (2010), pp. 5–6, Tables 2–3 and Fig. 13](https://www.alfaacoustics.com/downloads/Sound-Package-Materials-for-Vehicle-interior-NVH-refinement_19.08.10.pdf#page=6) report an SAE J1400 test with a 0.8 mm steel plate. Compare the black squares and blue outlines at the nominal frequencies (allow about 1 dB for plot reading). The model uses default air, full hemispherical incidence and [a limp steel panel](../specs/material_impedance_spec.md#specify-the-load-behind-a-lining).

| Random-incidence transmission loss (dB) | 500 Hz | 1 kHz | 2 kHz | 4 kHz | 8 kHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bare steel, plot | 23 | 28 | 34 | 39 | 42 |
| Bare steel, [mass law](../specs/material_impedance_spec.md#mass-law-panel) | 19.5 | 24.7 | 30.0 | 35.4 | 40.8 |
| Lined steel, plot | 25 | 34 | 46 | 57 | 69 |
| Lined steel, prediction | 24.1 | 34.1 | 44.5 | 57.0 | 70.9 |

The [dash example](../../configs/examples/dash_insulator.json) assumes compressed felt faces the cabin and nonwoven felt touches the steel (7800 kg/m³ × 0.8 mm). The text calls the two films PVC while Table 3 says PE. Model one sealed sheet using 1400 kg/m³ × 2 × 28 µm. To reproduce the lined prediction, [replace one zone](../specs/material_impedance_spec.md#replace-selected-zones) with the `materials` extra.

```python
import numpy as np
from cabinrir.materials import compose_material_profile, load_material_profile

f = [500, 1000, 2000, 4000, 8000]
base = load_material_profile("configs/materials/illustrative_cabin.json")
profile = compose_material_profile(
    base, "configs/examples/dash_insulator.json", zones=["dashboard_trim"], frequencies_hz=f
)
dash = profile.surfaces["dashboard_trim"].model
print(-10 * np.log10(dash.diffuse_transmission(f)))
```

At 1 kHz the lined prediction is close, but the model overpredicts the benefit of the lining (9.5 dB versus about 6 dB). Check panel supports, openings, film construction and incidence before using this assembly. The plot leaves the cabin-side [`dashboard_trim` response](../specs/material_impedance_spec.md#inspect-one-surface-at-normal-incidence) unverified.

## Automotive synthetic leather

Hongfu Li, Ying Wu, Lingyan Wu, Changwei Cui and Kangmin Niu (2024), [*Innovative CF/PVC Foam Applicated for Automotive Synthetic Leather with High-Performance and Reduced VOC Emissions*](https://doi.org/10.3390/ma17051076), Sections 2.4 and 3.3.1, [Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10934881/#materials-17-01076-t002). The two average areal densities are 765 g/m² for the PVC foam construction and 773 g/m² for the carbon-fiber reinforced variant. The separate 800 ± 80 g/m² specification gives a manufacturing requirement. The two averages alone cannot define a sampling distribution.

Each mass covers the **complete facing**. The construction includes surface film, foamed PVC, base fabric and a polyurethane finish. The 0.3 mm sheet thickness precedes foaming. The seat cushion is a separate layer.

The [example profile](../../configs/materials/illustrative_cabin.json) uses the first column's mass, divided by 1000 to obtain kg/m². To isolate the effect of mass, the [comparison](../../scripts/_material_checks/textiles.py) holds the synthetic 80 mm Miki cushion (σ = 16,000 Pa·s/m²) fixed. It predicts normal-incidence absorption under the [impervious limp sheet assumption](../specs/material_impedance_spec.md#35-impervious-limp-membrane-over-a-porous-layer). The first row reproduces the earlier synthetic check.

| Facing | Mass (kg/m²) | 250 Hz | 500 Hz | 1 kHz |
| --- | ---: | ---: | ---: | ---: |
| Synthetic check | 0.500 | 0.9966 | 0.3498 | 0.1019 |
| PVC foam | 0.765 | 0.8333 | 0.1604 | 0.0447 |
| CF/PVC foam | 0.773 | 0.8243 | 0.1571 | 0.0438 |

The study reports no installed-seat acoustic impedance or permeability test. Sealing, tension, stiffness, perforations and cushion properties remain unverified. Use the table for **model sensitivity** only. An installed seat or natural leather needs its own evidence.

## Jute felt against a measured spectrum

X. Xu and P. Lin (2021), [*Parameter identification of sound absorption model of porous materials based on modified particle swarm optimization algorithm*](https://doi.org/10.1371/journal.pone.0250950), Sections 5.1–5.3, Tables 2 and 3. The authors identify vehicle ceilings, door interiors and seat backs as applications. Their rigid-backed felt specimens measured 18.93 and 18.65 mm thick. The ISO 10534-2 tubes cover 250–1600 and 500–6000 Hz, with an overlap combined by the authors.

We used their mean thickness of 18.79 mm and porosity of 0.96 with the complete MPSO fit (σ = 12,742 Pa·s/m², α∞ = 1, Λ = Λ′ = 267 µm). CabinRIR uses its default air properties and computes 1 − |R|². Numerical air properties are unspecified in the paper.

To reproduce, download Xu and Lin's [S1 Data](https://doi.org/10.1371/journal.pone.0250950.s001) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Export Sheet1 cells A3:D2878 as comma-separated numeric values without headers. Keep all four columns in their original order and use a decimal point. Run the command below with the local file.

```bash
python scripts/check_material_evidence.py --jute-csv path/to/s1.csv
```

The table summarizes CabinRIR's absolute absorption differences over all 2,876 frequencies (250–6000 Hz, every 2 Hz). Column B is the measured curve and column D is the authors' fitted prediction.

| Reference | RMS difference | Largest absolute difference | Frequency (Hz) |
| --- | ---: | ---: | ---: |
| Experimental | 0.008041 | 0.027409 | 322 |
| JCA-MPSO | 0.000666 | 0.001298 | 6000 |

The fit already used this measured spectrum. This comparison checks implementation and fit residuals only. Neither a separate validation specimen nor the complex reflection phase is available from these columns.

## Woven fabric on recycled foam

R. Atiénzar-Navarro, R. del Rey, J. Alba, V. J. Sánchez-Morcillo and R. Picó (2020), [*Sound Absorption Properties of Perforated Recycled Polyurethane Foams Reinforced with Woven Fabric*](https://doi.org/10.3390/polym12020401), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The SI conversions, midpoint choices, calculations and approximate graph readings below are ours.

### Inputs and mounting

Use only the **unperforated** recycled polyurethane in [Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7077668/#polymers-12-00401-t003) with the thickness in Section 4.1. The JCA parameters are 20 ± 1.5 mm depth, porosity 0.88, tortuosity 1.07, flow resistivity 20,400–20,500 Pa·s/m², viscous length 52.1 µm and thermal length 104.2 µm. Equation 3 applied to the tabulated densities gives 1 − 182/1250 = 0.8544. We retain the explicitly tabulated porosity 0.88 throughout.

For the [Table 2 fabrics](https://pmc.ncbi.nlm.nih.gov/articles/PMC7077668/#polymers-12-00401-t002), convert the thickness from centimeters, mass from g/m² and resistivity from kPa·s/m². Section 4.3.2 describes the indirect Ingard–Dear method.

| Fabric | Thickness (m) | Surface mass (kg/m²) | Flow resistivity (Pa·s/m²) | Specific resistance at midpoint (Pa·s/m) |
| --- | ---: | ---: | ---: | ---: |
| T1 | 0.0018 | 0.398 | 204,000–250,000 | 408.6 |
| T2 | 0.0014 | 0.478 | 270,000–274,000 | 380.8 |

Use the [thin sheet](../specs/material_impedance_spec.md#permeable-woven-facing) from Equation 16 and the series connection from Equation 17. For the foam we use CabinRIR's rigid termination −*jZ*<sub>c</sub> cot(*kh*) with the propagation wavenumber *k*. This equals *Z*<sub>c</sub> coth(*jkh*). Equations 13 and 17 print −*jZ*<sub>c</sub> coth(*kh*), which differs under this wavenumber convention. The calculations use the air values in Section 2.1 (343 m/s, 1.213 kg/m³, viscosity 1.84 × 10⁻⁵ Pa·s and Prandtl number 0.708) with γ = 1.4.

### Predictions and measurements

Run `python scripts/check_material_evidence.py --topic textiles`. The first four columns of absorption predictions use nominal depth and midpoint resistivities. The last column shows the span across combinations of thickness and resistivity endpoints at 1 kHz. This checks sensitivity at the endpoints only.

| Predicted assembly | 500 Hz | 1 kHz | 2 kHz | 3150 Hz | 1 kHz endpoint sweep |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bare foam | 0.1082 | 0.3479 | 0.7852 | 0.9824 | 0.3027–0.3954 |
| T1 on foam | 0.2601 | 0.6148 | 0.8926 | 0.9260 | 0.5500–0.6707 |
| T2 on foam | 0.2502 | 0.5996 | 0.8942 | 0.9354 | 0.5506–0.6445 |

[Figure 12](https://pmc.ncbi.nlm.nih.gov/articles/PMC7077668/#polymers-12-00401-f012) reports normal-incidence absorption in an impedance tube (ISO 10534-2, Section 4.3.1). Read the two curves **without circular markers** in each panel. The circles identify foam with 20% perforation. Allow roughly 0.01–0.02 for visual reading, separate from the plotted experimental uncertainty.

| Approximate reading | 500 Hz | 1 kHz | 2 kHz | 3150 Hz |
| --- | ---: | ---: | ---: | ---: |
| Bare foam | 0.22 | 0.58 | 0.93 | 0.90 |
| T1 on foam | 0.31 | 0.74 | 0.89 | 0.83 |
| T2 on foam | 0.31 | 0.73 | 0.89 | 0.83 |

At 1 kHz all three predictions fall below the graph readings, even at the largest tested endpoint values. At 2 kHz both covered predictions are close to 0.89, but the model predicts that the covers increase absorption while the graph shows a small decrease. At 3150 Hz the model overpredicts all three. The data do not establish reflection phase, seat fit, installed trim performance or a population for randomization. The illustrative vehicle profile stays unchanged.

## Scarf airflow and the occupant layer

S. Guha, A. Herman, I. A. Carr, D. Porter, R. Natu, S. Berman and M. R. Myers (2021), [*Comprehensive characterization of protective face coverings made from household fabrics*](https://doi.org/10.1371/journal.pone.0244626), Materials and methods, “Choice of fabrics” and “Step 1”, [Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7806137/#pone.0244626.t001) and [S1 Data](https://doi.org/10.1371/journal.pone.0244626.s002) ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)).

The **Scarf** row describes one knitted layer of 63% acrylic, 30% nylon and 7% wool (449 g/m²). The authors measured thickness with a 25 mm contact plate. For the filtration test they sealed fabric coupons to a flat plate and measured pressure drop at a nominal face velocity of 0.09 m/s and 18 ± 4% relative humidity.

Run `python scripts/check_material_evidence.py --topic textiles` to reproduce the comparison offline. The script averages the three thicknesses in S1 Data, `Table 1 - Material Measurements` D20:F20 (mm), and separately averages the three pressure drops in `Table 1 - Pressure Drop` C17:C19 (mmH₂O). Using 1 mmH₂O = 9.80665 Pa gives a mean pressure drop of about 5.12 Pa. We divide it by face velocity to obtain specific airflow resistance, then by mean thickness to obtain **apparent** resistivity. For the example's synthetic `occupant` layer, we calculate specific resistance as σ × thickness.

| Layer | Thickness (m) | Specific resistance (Pa·s/m) | Resistivity (Pa·s/m²) |
| --- | ---: | ---: | ---: |
| Scarf at 0.09 m/s | 0.00514 | 56.9 | 11,071 (apparent) |
| Synthetic occupant | 0.025 | 300 | 12,000 (input) |

The synthetic layer has about **5.3 times** the specific resistance of the scarf despite the similar numerical resistivities. One flow speed cannot establish static resistivity for Miki. The experiment supplies no worn thickness, air gap, body contact conditions or complex acoustic impedance. It cannot validate the 25 mm layer or set clothing sampling bounds.

## Worn clothing and the occupant layer

### What a textile coupon measures

I. Salopek Čubrić et al. (2022), [*Material and Structural Functionalization of Knitted Fabrics for Sportswear*](https://doi.org/10.3390/ma15093306), Sections 3.1–3.2 and Tables 2, 4 and 6 ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The authors let the knits relax for 48 hours and measured thickness under a 20 g/cm² load (ISO 5084). They measured flow at 50 Pa (ISO 9237). Y5 used a quarter of the other samples’ test area.

Run `python scripts/check_material_evidence.py --topic textiles` with the `materials` extra. The [calculation](../../scripts/_material_checks/apparel.py) pairs each yarn with each structure (SP, SM, ST, DP, DM). For each coupon, divide the reported flow in L/min by 60,000 and by the test area in m² to get velocity *v* in m/s. Calculate *R* = 50 Pa / *v* and divide by thickness *h* in meters before taking each range. The synthetic row uses σ*h*.

| Yarn at 50 Pa | Area (cm²) | Mass (kg/m²) | Thickness (mm) | Speed (m/s) | R (Pa·s/m) | R/h (Pa·s/m²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Y1 cotton | 20 | 0.26038–0.43340 | 1.23–1.92 | 0.643–1.718 | 29.11–77.78 | 18,900–43,211 |
| Y2 wool | 20 | 0.23819–0.45385 | 0.98–2.00 | 0.552–1.611 | 31.04–90.63 | 16,778–60,981 |
| Y3 PAN | 20 | 0.23373–0.45936 | 1.22–2.28 | 0.432–0.922 | 54.22–115.74 | 30,461–62,443 |
| Y4 wool/PAN | 20 | 0.23420–0.47154 | 1.00–2.06 | 0.541–1.624 | 30.79–92.45 | 16,292–47,551 |
| Y5 PA | 5 | 0.09268–0.23154 | 0.58–1.70 | 3.034–4.876 | 10.25–16.48 | 7,325–17,728 |
| Synthetic occupant (input) | — | — | 25 | — | 300 | 12,000 |

The 25 mm synthetic layer is about 11 times as thick as the thickest knit. Its specific resistance is 2.6 times the highest apparent value. The velocities here also exceed the [scarf test](#scarf-airflow-and-the-occupant-layer) velocity. A single pressure setting gives no low-speed limit for use as static flow resistivity.

### What changes in a driving posture

E. Mert, A. Psikuta, M.-A. Bueno and R. M. Rossi (2017), [*The effect of body postures on the distribution of air gap thickness and contact area*](https://doi.org/10.1007/s00484-016-1217-9), pp. 365–369, Tables 1–2 and Fig. 2g. The authors compared dressed and undressed manikin scans over four repetitions. Driving posture U5 sets elbow and hip angles to 120° and 110°. Fig. 2g gives the following approximate mean **abdominal gaps**.

| Garment | Fabric thickness | U5 gap |
| --- | ---: | ---: |
| Regular or loose jersey T-shirt, 186 g/m² | 0.83 mm | about 7 mm |
| Loose cotton twill jacket, 345 g/m² | 1.13 mm | about 15–16 mm |

The jacket gap is about 23 mm when standing (U1). The chair obscures the seated back and buttocks. A regional distance to cloth cannot supply a uniform porous thickness. These garments differ from the knits above, and the scans give no impedance.

### How reflective is a trouser leg?

H. Braren, M. Kohnen, M. Vorländer and J. Fels (2022), [*On the Influence of Knee Reflections in HRTF Measurements*](https://www.pub.dega-akustik.de/DAGA_2022/data/articles/000126.pdf#page=1), DAGA, p. 364, “Simulation”, report a reflection factor above 0.95 below 2 kHz for chino trousers with a rigid backing in a Kundt tube. The seated and standing manikin comparisons are simulations.

Run `python -m cabinrir check-materials configs/materials/illustrative_cabin.json --response occupant --frequencies 500 1000 1600`. Taking the magnitude of the complex pressure reflection before scattering gives 0.918, 0.785 and 0.600. These are predictions for the illustrative 25 mm porous layer. The paper gives no lower frequency limit, pointwise phase or air spacing for the trousers. The reported bound cautions against applying that porous layer to every body region. It cannot set a gap depth or identify a sheet impedance.

### Can the mean hide a misplaced peak?

**Yes.** With a 20 mm air gap, C-5 gives a predicted mean absorption of 0.790 against 0.773 in the tube. Its predicted maximum is 1455 Hz above the reported peak. At the reported 2626 Hz, the model gives 0.927 against 0.997.

[X. Tang et al. (2018), *Acoustical analysis of corduroy fabric for sound absorption*](https://doi.org/10.1177/1528083717725912), Tables 1, 2 and 4. Pair each cotton fabric's measured mass per area (g/m² divided by 1000) with its **indirectly estimated** specific airflow resistance. The authors averaged three ASTM E1050 tube runs and used 80 and 35 mm specimens for the lower and upper frequencies.

Run `python scripts/check_material_evidence.py --topic textiles`. Use the [moving sheet over air](../specs/material_impedance_spec.md#textile-over-a-rigid-air-gap) with a rigid wall, default air and no fitting. For each gap, Δ mean is prediction minus the reported mean. Integrate normal absorption over 100–6300 Hz on a linear 1 Hz grid by the trapezoidal rule and divide by 6200 Hz (Eq. 10). Locate the model maximum on that grid.

| Cotton | kg/m² | Pa·s/m | Δ mean 10 mm | Δ mean 20 mm | Δ mean 30 mm | 20 mm peak, model / tube (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C-1 | 0.2787 | 1986 | +0.021 | +0.120 | +0.035 | 935 / 1636 |
| C-2 | 0.2703 | 2038 | +0.073 | +0.103 | +0.064 | 937 / 1066 |
| C-3 | 0.2856 | 1681 | -0.039 | -0.017 | -0.023 | 999 / 1108 |
| C-4 | 0.2663 | 625 | -0.091 | +0.026 | -0.008 | 3872 / 2566 |
| C-5 | 0.2797 | 472 | -0.123 | +0.017 | +0.005 | 4081 / 2626 |

The [seven-zone comparison](../specs/material_impedance_spec.md#combine-several-contributions) uses [C-2 over 20 mm of air](../../configs/examples/corduroy_c2.json) for the occupant. Run `python -m cabinrir check-materials configs/examples/corduroy_c2.json --response occupant --frequencies 1066`. At the tube peak (Table 4), the model predicts 0.863 against 1.000 measured.

The model favors 20 mm for all five fabrics. The measured C-1 mean is highest at 10 mm. [Draw one specimen at a fixed gap](../specs/material_impedance_spec.md#reproduce-a-controlled-draw) for a sensitivity test. Exclude direct contact, where this sheet model has no air space to drive flow. These fixtures give no worn gap distribution, complex reflection data or occupant scattering.

### Does the sheet move in the tube?

S. Sakamoto, R. Iizuka, T. Nozawa and M. Vašina (2022), [*Effect of Sheet Vibration on the Theoretical Analysis and Experimentation of Nonwoven Fabric Sheet with Back Air Space*](https://doi.org/10.3390/ma15113840), Sections 2.1–2.2, Table 1 and Fig. 6b,f ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). These **nonwovens** are separate from both garment studies. Select the lightest and heaviest sheets. The 0.19 mm polyester 3501BD has mass 0.050 kg/m² and resistance 202.1 Pa·s/m. The 0.82 mm polypropylene RW2250 has mass 0.250 kg/m² and resistance 1350 Pa·s/m. Resistance was measured at 0.040 m/s.

The normal-incidence tube used a 100 mm rear air space and covered 50–1600 Hz. Run `python scripts/check_material_evidence.py --topic textiles` to regenerate the table. The [calculation](../../scripts/_material_checks/textiles.py) uses the same [rigid air gap and textile models](../specs/material_impedance_spec.md#textile-over-a-rigid-air-gap) as a material profile, with default air and no foam.

| Sheet | Motion | Predicted at 500 Hz | Predicted at 800 Hz |
| --- | --- | ---: | ---: |
| 3501BD | Fixed | 0.6971 | 0.8780 |
| 3501BD | Free | 0.4377 | 0.6991 |
| RW2250 | Fixed | 0.6950 | 0.7171 |
| RW2250 | Free | 0.8787 | 0.7008 |

The solid and dashed black curves give the following approximate absorption values. Allow about 0.02 for reading the plot.

| Sheet | At 500 Hz, supported / unsupported | At 800 Hz, supported / unsupported |
| --- | ---: | ---: |
| 3501BD | 0.77 / 0.50 | 0.94 / 0.71 |
| RW2250 | 0.65 / 0.92 | 0.69 / 0.80 |

At 500 Hz the model reproduces the opposite directions of change for these two sheets. At 800 Hz it misses the increase for RW2250. The support has 73% open area and its own feature near 650 Hz. Neither idealization captures support dynamics or fabric tension. A worn assembly still needs paired airflow, motion, local spacing and acoustic measurements before it can replace the illustrative occupant or define sampling bounds.

### Which channels respond to the sheet?

As a **synthetic sensitivity check**, assign the 3501BD tube fixture to the `occupant` tag in a copy of the illustrative profile. Use the [two sheet models](../specs/material_impedance_spec.md#textile-over-a-rigid-air-gap) in turn, the same 100 mm gap, the 50–1600 Hz source band and unchanged scattering. This deliberately transfers the fixture to a visible patch to check the renderer. There is no evidence for a uniform 100 mm clothing gap.

Run the [occupied hatchback](../specs/early_reflections.md#which-paths-use-a-material) with seed 19, `--max-order 2 --design-band 300 1600 --show-surfaces`. Both 16 and 48 kHz runs give 4 direct, 29 first-order and 69 second-order paths. Only S2–M1 and S2–M2 encounter the patch. For those pairs the norm of the sample difference divided by the fixed-sheet response norm is 0.0652 and 0.0686 respectively at both rates. All six other pairs match sample for sample. The comparison covers the 500–1400 Hz passband of the early response.

## What changes when passengers switch seats?

**Changing the other three seats produces much less variation in the early simulation than in a measured car.** At the back-right listener, the measured 8 kHz left-ear level spans 7.46 dB. The synthetic left probe spans 0.03 dB through three reflections. Check the paths and the receiver model before adjusting the clothing.

### A measured five-seat car

Linda Liang, Miao Ren, Linghui Liao, Ye Zhao, Wei Xiong and Liuying Ou (2024), [*Experimental Study of the Influence of Occupants on Speech Intelligibility in an Automotive Cabin*](https://doi.org/10.3390/app14177942), §§2.1 and 3.2, Tables 1–2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The table below selects the three outboard listeners in Group 1 and compares the reported ranges with new calculations.

A forward-facing artificial mouth at the driver seat (D) and microphones at the blocked ear canals of a forward-facing dummy head stayed fixed for each comparison. Zero to three additional people in thin summer T-shirts occupied the remaining seats in all eight combinations. The doors and windows were shut and air conditioning was off. Keep the front passenger (FP), back-left (BL) and back-right (BR) results separate.

Let *W* be the maximum minus minimum level across the eight states. For left and right levels *L* and *R* in dB, the range of their difference satisfies

$$
W(L-R) \geq |W(L)-W(R)|.
$$

This follows from the range of a sum being at most the sum of the ranges. The ear extrema can occur in different states. For BR at 8 kHz the reported ranges therefore require **at least 5.98 dB** of change in the left-minus-right level (5.97 dB allowing rounding to 0.01 dB). Adding one common dB offset to both ear levels in each band and state would leave that difference constant. The published ranges alone do not identify which seats caused the change.

### Repeat the seating comparison

Install `geometry` and `rendering`. Run the [offline comparison](../../scripts/archive/compare_occupancy.py) from the repository root.

```sh
for seat in FP BL BR; do
    python scripts/archive/compare_occupancy.py "$seat"
done
python scripts/archive/compare_occupancy.py BR --order 2
python scripts/archive/compare_occupancy.py BR --omni
```

Use the [sedan](../../configs/vehicles/sedan.json) with fabric seats, [illustrative profile](../../configs/materials/illustrative_cabin.json), 1.70 m occupants and seed 19. Leave the driver seat empty except for a forward cardioid at (0.73, −0.38, 0.889) m. Keep a faceted torso and head at the listener. Center two omnidirectional probes at (0.78, 0.38), (1.58, −0.44) or (1.58, 0.44) m in XY for FP, BL or BR. Offset the probes by −0.10 and +0.10 m in Y at Z = 0.942 m. Only the source and ear heights come from the experiment. The points are outside the head and omit ear-canal and pinna effects.

Sum complex direct and reflected pressures before squaring. Average squared magnitude at 512 uniformly spaced midpoints in each octave from *f*/√2 to *f*√2. Compute level ranges in dB and subtract the two levels **within each state** for the last column. A silent state leaves the affected comparison undefined. No overall gain or per-seat correction is fitted.

| Listener | kHz | Reported L / R (dB) | Simulated L / R (dB) | Simulated range of L − R (dB) |
| --- | ---: | ---: | ---: | ---: |
| FP | 2 | 0.54 / 0.74 | 0.007 / 0.010 | 0.017 |
| FP | 4 | 0.60 / 0.39 | 0.010 / 0.002 | 0.009 |
| FP | 8 | 0.91 / 0.41 | 0.002 / 0.004 | 0.005 |
| BL | 2 | 2.01 / 2.79 | 0 / 0.057 | 0.057 |
| BL | 4 | 1.65 / 1.88 | 0 / 0.163 | 0.163 |
| BL | 8 | 1.50 / 4.05 | 0 / 0.121 | 0.121 |
| BR | 2 | 1.95 / 2.00 | 0.335 / 0.013 | 0.335 |
| BR | 4 | 4.92 / 1.87 | 0.013 / 0.001 | 0.013 |
| BR | 8 | 7.46 / 1.48 | 0.031 / <0.001 | 0.031 |

At BR through two reflections the path counts stay at 14 left and 7 right, with no level changes. Through three they range from 21 to 28 left and 17 to 18 right. At 2 kHz moving just one extra passenger spans the full 0.335 dB on the left. Omitting paths that reflect off **any** body, including the listener, leaves a 0.168 dB range. This keeps blockage and covered upholstery intact. The two ranges cannot be subtracted to obtain an absorption contribution.

Changing the source to omnidirectional gives a BR left-minus-right range of 0.019 dB at 8 kHz. The car, device patterns, head geometry and band processing are unmatched. The measured responses include later energy, diffraction and scattering that the [early model](../specs/early_reflections.md#pressure-and-limitations) omits. The discrepancy cannot establish a clothing impedance or a change in speech intelligibility.
