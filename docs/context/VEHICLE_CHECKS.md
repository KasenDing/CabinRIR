# Vehicle evidence and comparison limits

These checks separate published vehicle descriptions from dimensions and air volumes produced by CabinRIR. The two reference vehicles serve different purposes. The Rogue is a geometric reference candidate. The minivan has measured impulse responses.

After installing CabinRIR, run the [comparison script](../../scripts/check_vehicle_evidence.py) from the repository root. The first command needs only the base package. The last command rebuilds every available cabin. Both work offline.

```bash
python scripts/check_vehicle_evidence.py
python -m pip install -e ".[geometry]"
python scripts/check_vehicle_evidence.py --volumes
```

## Published dimensions and channel counts

The relative difference is (preset − published) / published. The first two rows compare the synthetic width parameter with OEM shoulder room. Their measurement locations may differ, so the percentages cannot establish geometry accuracy.

| Quantity | Preset | Published | Absolute difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| SUV vs Rogue front shoulder room (m) | 1.53 | 1.43764 | 0.09236 | +6.42% |
| SUV vs Rogue second-row shoulder room (m) | 1.53 | 1.41986 | 0.11014 | +7.76% |
| MPV rows | 3 | 3 | 0 | +0.00% |
| MPV seats | 8 | 8 | 0 | +0.00% |
| MPV built-in speaker channels | 12 | 6 | 6 | +100.00% |
| MPV microphone channels | 8 | 14 | 6 | -42.86% |

### Rogue geometry candidate

George Mason University's Center for Collision Safety and Analysis (CCSA) lists the [2020 Nissan Rogue FE Model v3](https://www.ccsa.gmu.edu/models/2020-nissan-rogue/) (August 2024). [Pages 2–3 of the presentation](https://www.ccsa.gmu.edu/wp-content/uploads/2024/08/2020-nissan-rogue-documentation-v3.pdf#page=2) identify the S FWD vehicle. The [DataCite record](https://api.datacite.org/dois/10.13021/xb7g-8z06) covers the presentation and lists no license. Terms for using, adapting and redistributing the v3 model remain unverified. No model files were used here.

Nissan's [2020 Rogue specifications](https://usa.nissannews.com/en-US/releases/2020-nissan-rogue-press-kit) give front and second-row shoulder room of 56.6 and 55.9 inches. Conversion uses exactly 0.0254 m per inch. If rounded to the nearest tenth of an inch, the quoted values carry up to 0.00127 m of rounding error. Measurement uncertainty is unavailable. The [synthetic SUV](../../configs/vehicles/suv.json) uses one `cabin_width_shoulder` for both rows. Check seat reference points, height and trim boundaries before fitting it.

Once permissions are clear, verify the following before comparing air volumes.

- **Scale.** Confirm the model's length unit independently. Check wheel centers against Nissan's 106.5 in wheelbase (2.70510 m) and 62.8 in front and rear tracks (1.59512 m). These exterior dimensions serve only as scale checks.
- **Axes.** [Page 7](https://www.ccsa.gmu.edu/wp-content/uploads/2024/08/2020-nissan-rogue-documentation-v3.pdf#page=7) shows local accelerometer ZA pointing up. The [inertia diagram on p. 9](https://www.ccsa.gmu.edu/wp-content/uploads/2024/08/2020-nissan-rogue-documentation-v3.pdf#page=9) shows +Z down. Neither establishes the global mesh frame. Record the transform to [CabinRIR coordinates](../adr/0002-cabin-coordinate-frame.md), including any reflection and the floor origin below the windshield base. Verify +Z toward the roof. Check the left/right node pairs on p. 7 after transformation. The right node should have greater Y on both the rear crossmember (3881155/3881156) and the rear sills (3881120/3881127). Both midpoints should have greater X than engine-top node 3881154.
- **Closure.** Document sealed openings, cargo coupling and retained interior solids. Verify a watertight air boundary for the same configuration as the synthetic cabin.

### In-Car McVAMPIRE channel mapping

[In-Car McVAMPIRE V1.0](IN_CAR_MCVAMPIRE.md) by Kaspar Müller and Tobias Wolff (Cerence GmbH, 2024, CC BY 4.0) documents [eight seat positions with eleven mouth orientations each](https://doi.org/10.5281/zenodo.12806684). These give 88 mouth conditions in addition to the six built-in loudspeakers. The 14 microphones are overhead.

The [synthetic MPV](../../configs/vehicles/mpv_3row.json) has a 2/3/3 row layout and five occupied seats. Its mask selects seats 1, 2, 3, 5 and 8 in front-to-rear, negative-to-positive Y order. The channel presets specify counts only. The eight measured mouth locations represent alternative source positions. They carry no information about simultaneous occupancy.

K. Müller, M. Buck, S. Doclo, J. Østergaard and T. Wolff (2025), [*A Steered Response Power Method for Sound Source Localization with Generic Acoustic Models*](https://doi.org/10.1109/TASLPRO.2025.3611789), [Section V-A1 and Figure 6](https://arxiv.org/html/2509.15702v1#S5.SS1.SSS1), use six roof microphones, two per row, 0.30 m above mouth height and five frontal talker positions. This subset cannot identify all 14 channels.

The [V1.0 geometry and WAV checks](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates) now confirm a 2/3/3 seat layout, 14 microphone channels and six loudspeakers. The reader maps all 94 source conditions into cabin axes relative to microphone 1. [Arrival times](IN_CAR_MCVAMPIRE.md#measured-results) support the authors' 7 cm mouth offset. Register the measurement frame to a known floor origin and match source directivity and cabin boundaries before comparing individual paths with simulation. The generic MPV stays independent.

## Synthetic air volumes

| Synthetic preset | Empty (m³) | Fixed trim (m³) | With seats (m³) | With occupants (m³) |
| --- | ---: | ---: | ---: | ---: |
| coupe | 2.4603 | 2.0222 | 1.8691 | 1.7874 |
| hatchback | 3.3152 | 2.7839 | 2.5519 | 2.5087 |
| mpv_3row | 6.6119 | 5.8226 | 5.4041 | 5.1936 |
| pickup | 4.3332 | 3.5220 | 3.2774 | 3.1834 |
| sedan | 3.5383 | — | — | — |
| suv | 4.7153 | 3.9485 | 3.6972 | 3.5696 |

Each column includes the previous column's solids. Fixed trim comprises the dashboard and console. The seat column includes the mounts, cushions, backrests and headrests. Occupied volumes include the configured torsos and heads. The hatchback, MPV and SUV include a coupled cargo bay. The sedan has only an envelope. See the [mesh specification](../specs/parametric_cabin_spec.md) for closure assumptions.

No equivalent reference air volume or uncertainty is available from the cited descriptions for any column. Differences against a measured air volume therefore remain unavailable. In particular, the pickup's 4.3332 m³ empty volume and 3.1834 m³ occupied volume describe different boundaries. The indicative design ranges provide no independent validation.
