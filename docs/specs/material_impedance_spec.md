# Specification: Automotive Acoustic Material Impedance & Calibration

Start with the [seven-zone example](#2-seven-zone-reference-material-table), [measurement guide](../../CONTRIBUTING.md#material-measurements), [profile format](#36-material-profiles), [seeded sampling](#4-sampling-material-profiles) or [held-out calibration check](#5-in-situ-calibration).

## 1. Acoustic Absorption Balance in Passenger Cabins

Keep material volume (m³), exposed surface area (m²) and equivalent absorption area (m²) separate. The paragraph above Figure 2 in P. Shravage, [*Practical Difficulties in Simulation of Vehicle Sound Package Materials*](https://alfaacoustics.com/downloads/Practical-Difficulties-in-Simulation-of-Vehicle-Sound-Package-Materials.pdf#page=2), identifies material volume as the quantity in that breakdown. It gives no acoustic energy shares.

For [diffuse incidence](#diffuse-absorption-area), multiply each tag's exposed area by its angle-averaged absorption coefficient at the frequency of interest. Divide the resulting equivalent absorption area by the sum over all exposed tags. For example, at 1 kHz in the [unoccupied hatchback](../context/MATERIAL_CHECKS.md#how-seat-trim-changes-the-hatchback-estimate), the illustrative fabric calculation gives 4.679 / 7.091 ≈ 66% for the seats. The two [automotive cutout models](../context/MATERIAL_CHECKS.md#automotive-seat-cutouts) give 4.299 / 6.711 ≈ 64% for fabric and 3.295 / 5.707 ≈ 58% for leather.

These shares describe specific modeled boundaries and the assumed field. They cannot determine a microphone level or a measured reverberation time. Run `python scripts/check_material_evidence.py --cabin` with the `geometry` extra to reproduce the inputs to [Figure 1c](../assets/architecture.svg).

## 2. Seven-Zone Reference Material Table

**Modeled at 1 kHz.** These figures describe [one illustrative profile](../../configs/materials/illustrative_cabin.json). The seven [sampling zones](#what-stays-together) cover nine surface tags. The two glass tags share a draw, as do the two seat trims. The dashboard and doors can vary independently.

| Zone | Surface | Normal α | Diffuse α | *s* | Evidence to check before use in a vehicle |
| --- | --- | ---: | ---: | ---: | --- |
| glass | `glass_windshield` | 0.03949 | 0.07390 | 0.10 | The example uses a synthetic resistance. [Pane mass alone](../context/MATERIAL_CHECKS.md#when-does-the-heavier-pane-transmit-more-sound) misses the high-frequency reversal. |
| glass | `glass_side_rear` | 0.03949 | 0.07390 | 0.10 | [Side-window readings](../context/MATERIAL_CHECKS.md#can-the-angle-of-incidence-explain-the-in-car-absorption) admit several incident fields. Check [how one mass represents seven panes](../context/MATERIAL_CHECKS.md#can-the-side-and-rear-windows-share-one-mass). |
| seats | `seat_fabric` | 0.93798 | 0.93345 | 0.10 | The [bare foam](#31-reproduce-the-fabric-seat-example) omits the [cover](../context/MATERIAL_CHECKS.md#automotive-seat-cutouts). Check [lamination and airflow](../context/MATERIAL_CHECKS.md#can-seat-cover-airflow-supply-an-acoustic-model) before adding a facing. |
| seats | `seat_leather` | 0.04466 | 0.07618 | 0.10 | Only the [facing mass](../context/MATERIAL_CHECKS.md#automotive-synthetic-leather) comes from the PVC study. Check leakage and backing. |
| headliner | `headliner` | 0.16524 | 0.21041 | 0.10 | Check [screen placement](../context/MATERIAL_CHECKS.md#which-side-of-the-foam-holds-the-screen), adhesive and [installed gap](#what-the-example-establishes). |
| carpet | `carpet` | 0.47793 | 0.47754 | 0.30 | The [cab foam](#what-the-example-establishes) omits the [mat and backing](../context/MATERIAL_CHECKS.md#check-the-mounting-before-transferring-impedance). |
| dashboard_trim | `dashboard_trim` | 0.05358 | 0.09859 | 0.10 | Check [incident angles in the car](../context/MATERIAL_CHECKS.md#can-incidence-explain-the-dashboard-trend) separately from [chamber measurements](../context/MATERIAL_CHECKS.md#assembled-roof-doors-and-dashboard). |
| door_panel | `door_panel` | 0.06395 | 0.11631 | 0.10 | Compare [complete doors](../context/MATERIAL_CHECKS.md#assembled-roof-doors-and-dashboard) with the [trim and inner sheet](../context/MATERIAL_CHECKS.md#how-does-door-trim-spacing-affect-transmission). |
| occupant | `occupant` | 0.38424 | 0.39500 | 0.75 | The [clothing layer](../context/MATERIAL_CHECKS.md#worn-clothing-and-the-occupant-layer) is synthetic. Absorption area per person in m² cannot serve as α. |

Reproduce with the `materials` extra from the repository root.

```bash
python -m cabinrir check-materials configs/materials/illustrative_cabin.json --coefficients --frequencies 1000
```

Both α columns are dimensionless absorbed fractions **before scattering**. The [diffuse calculation](#diffuse-absorption-area) averages over directions assuming local reaction. The assumed *s* splits the remaining reflected energy. It supplies no measured scattering data. Check [air and frequency coverage](#check-a-profile-before-simulation) before comparing profiles.

The [earlier design ranges](https://github.com/KasenDing/CabinRIR/blob/d7e718cb7aa7f90cd8987e1495ee1cc282fb63a5/docs/specs/material_impedance_spec.md#2-seven-zone-reference-material-table) cited in the example scattering records were exploratory. They included *s* of 0.25–0.45 for carpet and 0.70–0.80 for occupants. The proposed roof intervals of 0.013–0.025 m and 10,500–16,800 Pa·s/m² give at most 420 Pa·s/m, below the [two-layer PET prototype](../context/MATERIAL_CHECKS.md#can-one-layer-represent-a-two-layer-pet-headliner) at 606 Pa·s/m. Installed defaults ([#4](https://github.com/KasenDing/CabinRIR/issues/4)) and population bounds ([#7](https://github.com/KasenDing/CabinRIR/issues/7)) still need verification.

The [COMSOL car cabin example](https://www.comsol.com/model/car-cabin-acoustics-frequency-domain-analysis-15013) explicitly uses generic boundary data. It illustrates complex impedance for leather and separate Qunli and Miki coefficient sets for foam and fiber. The `MikiModel` below implements only Miki's coefficients. The example's scalar absorption inputs for hard trim cannot specify reflection phase.

See the [material evidence checks](../context/MATERIAL_CHECKS.md) for a polyester panel, three headliner assemblies and a jute felt spectrum. A [second polyester specimen](../context/MATERIAL_CHECKS.md#polyester-reflection-phase-with-a-rear-cavity) shows how close absorption predictions can conceal a large phase difference with the same air gap. Production seat measurements in A. McMullan and M. Mealman (2001), [*An Investigation of Automotive Seat Fabric Sound Absorption*](https://doi.org/10.4271/2001-01-1454), compare covers on the same seat foam. The reported improvement from perforating leather limits use of the impervious sheet model below. The abstract gives no membrane mass or full foam parameters.

### Sourced default automotive profile

**Modeled at 1 kHz over the common 500–2000 Hz valid band.** [configs/materials/default_automotive_materials.json](../../configs/materials/default_automotive_materials.json) (also available via `default_automotive_profile()`) supplies primary-literature impedance models across all nine surface tags (seven sampling zones), replacing the synthetic resistances and single-layer illustrative defaults while declaring each source's verified frequency band and mounting assumptions.

| Zone | Surface | Model & primary source | Band (Hz) | Normal α (1 kHz) | Diffuse α (1 kHz) | *s* |
| --- | --- | --- | :---: | ---: | ---: | ---: |
| glass | `glass_windshield` | `mass_law_panel` (12.8075 kg/m²), [CCSA/FHWA 2012 Camry v5a](../context/MATERIAL_CHECKS.md#can-the-side-and-rear-windows-share-one-mass) | 500–4000 | 0.00011 | 0.00021 | 0.10 |
| glass | `glass_side_rear` | `mass_law_panel` (9.049228 kg/m²), CCSA/FHWA 2012 Camry v5a area-weighted 7 panes | 500–4000 | 0.00021 | 0.00042 | 0.10 |
| seats | `seat_fabric` | `permeable_facing` + 2-layer JCA stack, [Jain et al. (2013), SAE 2013-26-0105](https://doi.org/10.4271/2013-26-0105) | 500–4000 | 0.98479 | 0.85764 | 0.10 |
| seats | `seat_leather` | `limp_membrane` (0.075 kg/m²) + 40 mm JCA cushion, [Jain et al. (2013)](https://doi.org/10.4271/2013-26-0105) | 500–4000 | 0.75463 | 0.65738 | 0.10 |
| headliner | `headliner` | 4-layer JCA stack (Audi A6), [Andrä et al. (2009), NAG/DAGA](https://pub.dega-akustik.de/NAG_DAGA_2009/data/articles/000089.pdf#page=3) | 500–2000 | 0.40381 | 0.55180 | 0.10 |
| carpet | `carpet` | Rigid-backed 11.50 mm JCA polyfelt A1, [Liu (2018), Table 6.1](https://doi.org/10.25439/rmt.27599475) | 50–6400 | 0.31017 | 0.41165 | 0.30 |
| dashboard_trim | `dashboard_trim` | `mass_law_panel` (2.745 kg/m²), CCSA/FHWA 2012 Camry v5a part 2000685 (`937_dashmain`) | 500–4000 | 0.00229 | 0.00440 | 0.10 |
| door_panel | `door_panel` | `double_panel` (2.835 & 5.523 kg/m², 13.5 mm gap), [Camry v5a parts 2000902 & 2000359](../context/MATERIAL_CHECKS.md#how-does-door-trim-spacing-affect-transmission) | 125–2000 | 0.00001 | 0.00001 | 0.10 |
| occupant | `occupant` | `permeable_facing` over 20 mm rigid air gap, [Tang et al. (2018), C-2](https://doi.org/10.1177/1528083717725912) | 100–6300 | 0.88245 | 0.93539 | 0.75 |

Reproduce the summary and coefficients with the `materials` extra:

```bash
python -m cabinrir check-materials configs/materials/default_automotive_materials.json
python -m cabinrir check-materials configs/materials/default_automotive_materials.json --coefficients --frequencies 500 1000 2000
```

All nine surfaces pass PFFDTD passive boundary fitting (`fit_profile`) over 500–2000 Hz on both Cartesian and FCC 8 PPW clocks within a 0.02 complex reflection budget at both normal incidence and all oblique angles (`all_angles=True`). See the [in-car comparison](../context/MATERIAL_CHECKS.md#sourced-default-profile-versus-in-car-readings) for improvements against Pyzik (2016) and Aretz (2012). **Limits:** each zone originates from a distinct published vehicle or laboratory specimen; glass, dashboard and door panel models omit bending stiffness, coincidence and cavity damping; the rigid-frame headliner omits elastic frame motion near 800 Hz; and scattering retains the assumed 0.10 simulation value ([Pinardi et al., 2021](https://doi.org/10.1109/I3DA48870.2021.9610977)) plus illustrative 0.30 (carpet) and 0.75 (occupant) fractions because measured in-car scattering data are unavailable.

## 3. Causal Impedance Requirement

Direct inversion of scalar absorption α(*f*) into complex surface impedance *Z*<sub>n</sub>(*f*) is ill-posed because reflection phase is discarded, causing severe modal frequency errors below 500 Hz.

- **Miki Model (1990)** is preferred over classic Delany–Bazley (1970) because Miki enforces positive real impedance and causality at low frequencies. Always check the validity range (0.01 < *f* / σ < 1.00).
- **Johnson–Champoux–Allard (JCA)** five-parameter model (ϕ, σ, α<sub>∞</sub>, Λ, Λ') should be used when richer viscous/thermal dissipation data are available. Do **not** mix individual JCA parameters borrowed from incompatible papers.
- The [PFFDTD boundary fitter](pffdtd_boundary.md) converts a supported model into passive branches and checks the complex reflection on an explicit frequency interval at the solver time step.

### 3.1 Reproduce the fabric seat example

Install with `python -m pip install -e ".[dev,materials]"` and run `python -m pytest tests/test_materials.py`. The [models](../../src/cabinrir/materials/models.py) accept a nonempty one-dimensional array of finite positive frequencies in Hz. Results retain the input order.

```python
from cabinrir.materials import MikiModel

seat = MikiModel(flow_resistivity=16_000, thickness=0.08)
f_hz = [250, 1000, 4000, 15_000]
print(seat.surface_impedance(f_hz))  # Pa·s/m
print(seat.absorption(f_hz))  # energy fraction
```

The [fabric seat example](#2-seven-zone-reference-material-table) uses an illustrative 80 mm layer with flow resistivity σ = 16,000 Pa·s/m². At 1 kHz the calculation gives *Z*ₙ ≈ (610.47 − 166.34*j*) Pa·s/m and α ≈ 0.938 at normal incidence. The Miki rule uses the numerical values in the stated SI units, giving 160 < *f* < 16,000 Hz. Including 125 Hz or either endpoint raises `ValueError` for the whole call.

### 3.2 Rigid backing and phase convention

Use exp(+*jωt*) with *ω* = 2π*f*. A forward wave varies as exp(−*jkx*) with local *x* increasing into the material. Surface impedance is pressure divided by normal particle velocity **into the material**, opposite to the inward mesh normals of the air cavity. For characteristic impedance *Z*<sub>c</sub>, wavenumber *k* and layer thickness *h* in meters, zero velocity at the back gives

```text
Zₙ = −j Zc / tan(k h)
Z₀ = ρ₀ c₀
R  = (Zₙ − Z₀) / (Zₙ + Z₀)
α  = 1 − |R|² = 4 Z₀ Re(Zₙ) / |Zₙ + Z₀|²
```

Both methods accept `air=Air(...)`. The illustrative room-air assumptions are density ρ₀ = 1.204 kg/m³, sound speed c₀ = 343 m/s, dynamic viscosity η = 1.81 × 10⁻⁵ Pa·s, Prandtl number Pr = 0.71 and heat capacity ratio γ = 1.4. For a purely resistive surface, `ResistiveMaterial(resistance=...)` takes a positive real *Z*ₙ in Pa·s/m and uses the same reflection law.

#### Replay the air conditions

For `check-materials --response` or `--coefficients` and [`simulate-early`](rendering.md#render-a-configured-array), use the same `--air RHO0 C0` when the conditions match. JCA and JCAL also depend on viscosity, Pr and γ. To override them together, add `--air-transport VISCOSITY PRANDTL GAMMA`. All five values must be finite and positive with γ > 1.

For example, apply the [air assumptions from the floor comparison](../context/MATERIAL_CHECKS.md#which-foam-properties-belong-to-the-floor-model) to the **illustrative** carpet. The profile stays unchanged.

```bash
profile=configs/materials/illustrative_cabin.json
python -m cabinrir check-materials "$profile" --response carpet --frequencies 500 1000 \
    --air 1.225 343 --air-transport 1.82e-5 0.71 1.4
python -m cabinrir simulate-early configs/vehicles/hatchback.json --materials "$profile" \
    --occupants --max-order 2 --seed 19 --output air.h5 \
    --air 1.225 343 --air-transport 1.82e-5 0.71 1.4
```

The reports show the three additional values when they differ from the defaults. The [early HDF5 file](rir_tensor.md#filtered-early-responses) stores all five under `air`. For [candidate checks](#check-each-candidate-against-its-own-measurement), both options apply only to measurement comparisons. Use `MaterialBounds(..., air=...)` in Python to change the air for the sampling grid.

#### Specular pressure gain at oblique incidence

`MaterialSpec.specular_gain(f_hz, incidence_cosine=μ, air=Air())` returns one complex pressure gain per frequency for a single reflection. For an incoming unit propagation direction **d** and the unit mesh normal **n** pointing into the cabin, μ = −**d** · **n** = cos θ. Normal incidence gives μ = 1. The method requires 0 < μ ≤ 1 and rejects exact grazing. The model's frequency and passivity checks still apply.

Under **local reaction**, the surface retains its normal-incidence impedance *Z*ₙ at every angle. The incident plane wave has normal velocity μ times its pressure divided by *Z*₀. The reflected wave has the opposite normal velocity sign. Combining the pressures and velocities at the boundary gives

```text
Rθ = (μ Zₙ − Z₀) / (μ Zₙ + Z₀)
G  = sqrt(1 − s) Rθ
```

The method returns *G*, retaining reflection phase. The scattering coefficient *s* diverts a fraction of **reflected energy**. The incident energy splits into cabin loss 1 − |Rθ|², diffuse reflection *s*|Rθ|² and specular reflection |G|². For example, a resistance equal to *Z*₀ gives zero reflection at normal incidence and *R*θ = −1/3 at μ = 0.5.

This approximation omits propagation along the surface and angle-dependent wave motion inside the layer. It supplies no diffuse field, propagation delay or spreading loss. The [analytical tests](../../tests/test_specular_gain.py) check phase and energy partition on synthetic boundaries.

When the direction is uncertain, `profile.absorption_range(tag, frequencies_hz, max_angle_deg=75, air=Air())` returns one [minimum, maximum] pair per frequency in input order. It checks model and backing bands before scattering. Angles run from normal to the chosen limit in degrees (default 90°, including the grazing limit). Under local reaction, evaluate 1 − |Rθ|² at both endpoints and at μ = *Z*₀/|*Z*ₙ| if inside. A velocity node gives zero throughout. See the [dashboard example](../context/MATERIAL_CHECKS.md#can-incidence-explain-the-dashboard-trend).

#### Mass-law panel

Use `MassLawPanel(surface_mass=6.6)` as a control for an infinite, limp, impervious pane with identical air on both sides. Enter positive mass per area in kg/m². Under exp(+*jωt*), the pressure jump is *jωm′v* at the common normal velocity *v*. At normal incidence the outgoing wave contributes *Z*₀, giving the passive load *Z*ₙ = *Z*₀ + *jωm′*. The local model above holds this load fixed at every angle.

With `panel.plane_wave_reflection(f_hz, incidence_cosine=μ)`, the outgoing wave presents *Z*₀ / μ. For *x* = π*f m′* / *Z*₀, pressure reflection is *R* = *j x*μ / (1 + *j x*μ) and transmission is *T* = 1 − *R*. The cabin loss 1 − |*R*|² equals |*T*|². All of it travels into the exterior. The panel itself dissipates zero power.

Select [extended reaction](early_reflections.md#compare-local-and-extended-reaction) to use that angular response. The hemispherical mean transmission integrates 2μ / (1 + *x*²μ²) from 0 to 1, giving ln(1 + *x*²) / *x*². See the [laminate comparison](../context/MATERIAL_CHECKS.md#when-does-the-heavier-pane-transmit-more-sound) and [limits](../adr/0031-mass-law-panel.md) before using a pane mass.

#### Double panel

`DoublePanel(front_surface_mass=2.835, rear_surface_mass=5.523, air_gap=0.0135)` places two parallel limp sheets in identical air. The [door trim comparison](../context/MATERIAL_CHECKS.md#how-does-door-trim-spacing-affect-transmission) gives the inputs and an array replay.

For incidence cosine μ, scale normal velocity as *u* = *Z*₀*v*/μ. Start behind the rear sheet with (*p*, *u*) = (1, 1). Add *jωm′μu* / *Z*₀ to *p* at each sheet, rear first. Between them propagate (*p*, *u*) to (*cp* + *jsu*, *jsp* + *cu*), where *c* and *s* are the cosine and sine of *ωμd* / *c*₀ for spacing *d*.

At the front, `plane_wave_reflection` gives (*p* − *u*) / (*p* + *u*) and `plane_wave_transmission` gives 2 / (*p* + *u*). Both take `(f_hz, incidence_cosine=μ)`. The default local load uses *Z*₀*p* / *u* at μ = 1. With [extended reaction](early_reflections.md#compare-local-and-extended-reaction), diffuse loss equals `diffuse_transmission(f_hz)`, the power mean with weight 2μ dμ. Unresolved angular resonances raise a convergence error. Check the [local wave fit](pffdtd_boundary.md#check-a-double-panel) separately. See [ADR-0042](../adr/0042-double-panel.md).

#### Thin plate

Use `ThinPlate(surface_mass=10, flexural_rigidity=403.53)` for an infinite uniform pane radiating into identical air. The [single-pane comparison](../context/MATERIAL_CHECKS.md#where-does-a-single-pane-lose-insulation) derives both inputs. The plate has no damping. As for the mass-law panel, cabin loss is transmitted power.

At tangential wavenumber $k_\parallel = (\omega/c_0) \sin\theta$ the pressure jump per normal velocity is $j(\omega m' - D k_\parallel^4/\omega)$. At normal incidence the bending term vanishes. `plate.critical_frequency_hz(air=air)` returns $f_c = c_0^2 \sqrt{m'/D}/(2\pi)$. In the mass-law reflection formula replace $x$ by $x[1 - (f \sin^2\theta / f_c)^2]$. Above $f_c$, reflection vanishes at $\sin^2\theta = f_c / f$. See [Anderson et al. (2015), Eq. 1](https://doi.org/10.1121/1.4904522).

Use `plate.plane_wave_reflection(f_hz, incidence_cosine=μ)` for 0 < μ ≤ 1. Select [extended reaction](early_reflections.md#compare-local-and-extended-reaction) on the tag for early paths and diffuse areas. Local reaction retains the mass-law result. See [ADR-0038](../adr/0038-thin-plate.md) for the wave and finite impulse limits.

#### Viscous bending loss

`KelvinVoigtPlate(surface_mass=10, flexural_rigidity=403.53, bending_viscosity=0.001)` adds a positive bending viscosity $B$ (N·m·s) to the thin plate. Replace $D$ by $D + j\omega B$. This adds $B k_\parallel^4$ to the pressure jump per velocity $Z_\Delta$. The elastic critical frequency still locates the onset of coincidence, but the resistance persists there at oblique incidence. Normal incidence and local reaction are unchanged.

With $q = \mu Z_\Delta/(2 Z_0)$, pressure reflection is $R = q/(1+q)$ and transmission is $T = 1/(1+q)$. The incident power fractions transmitted and dissipated are $|T|^2$ and $2\operatorname{Re}(q)|T|^2$. Together they give $1-|R|^2$ before scattering.

`plate.diffuse_transmission(f_hz)` integrates transmitted power with weight $2\mu\,d\mu$. Use this fraction for [transmission loss](../context/MATERIAL_CHECKS.md#where-does-a-single-pane-lose-insulation). `surface.diffuse_absorption(f_hz, extended_reaction=True)` includes both terms. See [ADR-0039](../adr/0039-plate-damping.md) for the frequency limits.

### 3.3 Equivalent fluids

**Miki.** With *X* = 1000 *f* / σ, the [APMR transcription](https://apmr.matelys.com/PropagationModels/MotionlessSkeleton/DelanyBazleyMikiModel.html) of Y. Miki (1990), [Acoustical properties of porous materials – Modifications of Delany-Bazley models](https://doi.org/10.1250/ast.11.19), gives

```text
Zc = Z₀ [1 + (5.50 − 8.43j) X^(−0.632)]
k  = (ω/c₀) [1 + (7.81 − 11.41j) X^(−0.618)]
```

**Johnson–Champoux–Allard.** Use a single set of parameters for the same rigid-frame porous medium. Open porosity satisfies 0 < ϕ ≤ 1, high-frequency tortuosity α∞ ≥ 1, and σ, viscous length Λ (m), thermal length Λ′ (m) and thickness (m) must be positive. With *s* = *jω*, use principal square roots and the adiabatic air modulus γ*P*₀ = ρ₀*c*₀². The Miki band restriction applies only to Miki. JCA is approximate at low frequencies, as discussed in the [APMR model notes](https://apmr.matelys.com/PropagationModels/MotionlessSkeleton/JohnsonChampouxAllardModel.html).

```text
ρ∞ = ρ₀ α∞ / ϕ
ρ  = ρ∞ + (σ/s) sqrt(1 + 4s η/ρ₀ (ρ∞/(σΛ))²)
u  = s ρ₀ Pr Λ′² / (16 η)
K  = (γP₀/ϕ) / [γ − (γ−1)/(1 + sqrt(1+u)/(2u))]
Zc = sqrt(ρ K)
k  = ω sqrt(ρ/K)
```

- D. L. Johnson, J. Koplik and R. Dashen (1987), [Theory of dynamic permeability and tortuosity in fluid-saturated porous media](https://doi.org/10.1017/S0022112087000727).
- Y. Champoux and J.-F. Allard (1991), [Dynamic tortuosity and bulk modulus in air-saturated porous media](https://doi.org/10.1063/1.349482).

**Johnson–Champoux–Allard–Lafarge.** `JCALModel` keeps the JCA density and replaces only the thermal correction. Supply finite, positive static thermal permeability `thermal_permeability` (*k′₀*, m²) from the same specimen as the other parameters. With thermal diffusivity *D* = η/(ρ₀ Pr) and *b* = *k′₀*/ϕ,

```text
α′ = 1 + D/(s b) sqrt(1 + (s/D) (2b/Λ′)²)
K  = (γP₀/ϕ) / [γ − (γ−1)/α′]
```

Setting *k′₀* = ϕ Λ′²/8 recovers JCA. The [APMR equations](https://apmr.matelys.com/PropagationModels/MotionlessSkeleton/JohnsonChampouxAllardLafargeModel.html#Thermal) use the same convention. See D. Lafarge, P. Lemarinier, J.-F. Allard and V. Tarnow (1997), [*Dynamic compressibility of air in porous structures at audible frequencies*](https://doi.org/10.1121/1.419690). Neither model enforces an experimental frequency window. Check the specimen, fit band and frame assumptions before using a prediction.

### 3.4 Independent numerical checks

The [tests](../../tests/test_materials.py) compare complex impedance and absorption at the four frequencies above with a separate 70-decimal calculation. It sums the forward and reflected pressure waves at the surface using the round-trip factor *q* = exp(−2*jkh*) and *Z*ₙ = *Z*<sub>c</sub> (1 + *q*) / (1 − *q*). The JCA example uses the same σ and thickness, plus ϕ = 0.96, α∞ = 1.1, Λ = 100 µm and Λ′ = 200 µm. The JCAL reference adds *k′₀* = 1.9 × 10⁻⁹ m² to the same inputs. A separate test uses the JCA limit under changed air conditions. These synthetic values serve only as a numerical check. A sweep of 4,097 frequencies across the open Miki interval checks Re(*Z*ₙ) ≥ 0 and 0 ≤ α ≤ 1 without clipping.

### 3.5 Impervious limp membrane over a porous layer

`LimpMembrane(surface_mass=..., backing=...)` represents an idealized leather facing in direct contact with a porous layer, a `PorousStack` or a [fitted bare backing](#use-a-fitted-bare-backing). Supply a finite positive mass per unit area *m′* in kg/m². The backing retains its frequency limits. The sheet has no perforations, tension, bending stiffness or internal damping.

The sheet and backing share the same normal velocity *v* into the layer. Newton's second law per unit area gives the pressure difference across the sheet. Under the phase convention in Section 3.2,

```text
p_front − p_back = m′ dv/dt = jω m′ v
Zₙ = p_front / v = Z_back + jω m′
```

The sheet leaves the real part of the impedance unchanged. Its positive reactance can cancel the backing's negative reactance near resonance. All dissipation comes from the porous layer.

For an independent check, the tests use a synthetic 0.5 kg/m² sheet over the Section 3.1 layer. The reference calculation solves for reflection *R*, forward pressure *P* in the layer and sheet displacement *u* under unit incident pressure. With *s* = *jω* and the round-trip factor *q* from Section 3.4, the three equations are

```text
1 + R − (1 + q)P = m′ s² u
1 − R = Z₀ s u
(1 − q)P = Zc s u
```

At 250 Hz this gives *Z*ₙ ≈ (452.82 − 31.46*j*) Pa·s/m and α ≈ 0.997. This example checks the mass and phase convention. Actual upholstery requires construction-specific input data.

#### Permeable woven facing

For an acoustically thin textile, `PermeableFacing` adds a path for flow through the moving sheet. Supply positive, finite surface mass *m′* in kg/m² and specific airflow resistance *R*ₛ in Pa·s/m. For uniform through-thickness flow, multiply the **fabric** resistivity in Pa·s/m² by its thickness in meters. Do not use the backing resistivity for this conversion.

With *s* = *jω*, both paths see the same pressure drop. Their velocities add. The resulting sheet impedance acts in series with the backing.

```text
1 / Z_sheet = 1 / (s m′) + 1 / Rₛ
Zₙ = Z_back + Z_sheet
```

The sheet pole is at −*R*ₛ / *m′*. The real part of its impedance is nonnegative. At fixed positive frequency the sheet tends to the impervious mass as resistance grows and to a transparent layer as resistance approaches zero. The backing retains its own frequency limits. The model neglects fabric tension and bending stiffness. On foam it assumes direct contact and neglects motion of the foam frame.

```python
from cabinrir.materials import JCAModel, PermeableFacing

foam = JCAModel(0.88, 20450, 1.07, 52.1e-6, 104.2e-6, 0.020)
fabric = PermeableFacing(surface_mass=0.398, specific_resistance=408.6, backing=foam)
print(fabric.surface_impedance([1000]))  # Pa·s/m, default Air()
```

See the [tube comparison](../context/MATERIAL_CHECKS.md#woven-fabric-on-recycled-foam) for the T1 parameters, equations, air properties used for the comparison and discrepancies with the measurements.

#### Stationary resistive facing

Use `ResistiveFacing` when the textile is held still and air can flow through it. Assume a thin sheet touching the backing, negligible pore inertia and a linear pressure drop *p*₁ − *p*₂ = *R*ₛ *v* for the normal air velocity *v*. The support itself contributes no impedance in this approximation.

```python
from cabinrir.materials import MikiModel, ResistiveFacing

foam = MikiModel(flow_resistivity=16000, thickness=0.08)
fixed = ResistiveFacing(specific_resistance=400, backing=foam)
print(fixed.surface_impedance([1000]))  # Synthetic, Pa·s/m
```

The series sum *Z*ₙ = *Z*<sub>back</sub> + *R*ₛ keeps the backing reactance and adds a finite positive resistance in Pa·s/m. It is causal and passive for a passive backing. At any positive frequency this is the large-mass limit of the [moving sheet](#permeable-woven-facing). No sheet mass is needed for the fixed case. A standalone `ResistiveMaterial` describes the entire load and would discard the cushion response.

Use `check-materials --response TAG --fixed-layers 1` with a [sweep](#can-changing-the-backing-explain-the-sweep) or [band](#bound-band-absorption-before-choosing-a-backing) to keep just the stationary screen and vary the backing. For `resistive_facing`, count the screen first, then any explicit porous layer or entries in the backing stack. A fitted load, a rear air gap and a termination add no entries. See the [floor carpet check](../context/MATERIAL_CHECKS.md#can-the-whole-carpet-resistance-go-at-the-face).

Check how the facing was attached. A support can introduce its own resonances and a clamped edge can still allow motion. The [supported-sheet measurements](../context/MATERIAL_CHECKS.md#does-the-sheet-move-in-the-tube) illustrate both limits. Neither model identifies the mounting from absorption alone.

#### Textile over a rigid air gap

Use `RigidAirGap(depth=d)` when only air separates the textile from a rigid wall. Measure *d* in meters from the sheet to the wall. The load at the sheet is −*jZ*₀ cot(2π*f d* / *c*₀) for the supplied air. This local model assumes no propagation along the face. Count the space once, inside the boundary. If a porous layer lies between the sheet and the gap, use the [ordered stack](#ordered-porous-layers-and-rear-air-gap) instead.

Reproduce the [3501BD tube example](../context/MATERIAL_CHECKS.md#does-the-sheet-move-in-the-tube) with the `materials` extra.

```python
from cabinrir.materials import PermeableFacing, ResistiveFacing, RigidAirGap

gap = RigidAirGap(depth=0.100)
fixed = ResistiveFacing(specific_resistance=202.1, backing=gap)
moving = PermeableFacing(surface_mass=0.050, specific_resistance=202.1, backing=gap)
for sheet in (fixed, moving):
    print(sheet.absorption([500, 800]).round(4))
# [0.6971 0.878 ]
# [0.4377 0.6991]
```

For a JSON profile use `"backing": {"type": "rigid_air_gap", "depth": 0.100}` inside the facing. Record the fixture and usable band in the source. The tube depth applies only to that experiment.

At *f* = *n c*₀ / (2*d*) for positive integers *n*, absorption is zero and local pressure reflection is +1 before scattering. The [finite impedance check](../adr/0021-air-backed-textiles.md) rejects these frequencies in `surface_impedance` and `check-materials --response`. The first pole for 100 mm at 343 m/s is 1715 Hz, above the 50–1600 Hz tube band.

#### Ordered porous layers and rear air gap

Use `PorousStack` for ordered, rigid-frame layers. List them **from cabin to wall**. The stack ends at a rigid wall by default. A finite, nonnegative `air_gap` in meters adds lossless air between the last layer and the termination. This is a local boundary parameter. Do not also mesh that same space in the cabin. The default gap is zero.

```python
from cabinrir.materials import JCAModel, MikiModel, PorousStack

felt = MikiModel(16000, 0.008)
foam = JCAModel(0.96, 9000, 1.1, 100e-6, 200e-6, 0.015)
panel = PorousStack(layers=(felt, foam), air_gap=0.012)
print(panel.surface_impedance([1000]))  # ≈ 201.01 − 446.78j Pa·s/m
print(panel.absorption([1000]))  # ≈ 0.576
```

Reversing these synthetic layers gives α ≈ 0.523 at 1 kHz. All layers must support every requested frequency. The normal calculation assumes a common cross section and continuity of pressure and total-area normal velocity at fluid interfaces. It omits frame motion, leaks and lateral propagation.

Start at the wall with pressure 1 and velocity 0. Propagate through the gap and then through each layer in reverse order. For state `(p, Z₀ v)`, phase θ = *kh* and *z* = *Z*<sub>c</sub> / *Z*₀, the matrix from the rear to the front of each layer is

```text
[ cos θ       j z sin θ ]
[ j sin θ / z     cos θ ]
```

The gap uses *z* = 1 and *k* = ω / *c*₀. Scaling the matrix by exp(−*j*θ) keeps its entries bounded for large attenuation. Common factors cancel in the final ratio *p* / *v*. The [reference tests](../../tests/test_porous_stack.py) solve independently for the forward and backward waves at all interfaces.

See the [layer order comparison](../context/MATERIAL_CHECKS.md#layer-order-in-automotive-absorbers) for a single fitted foam, a 70 mm numerical reference and six simulated automotive constructions.

#### Place air between layers

Use `AirLayer` to keep a known separation at its measured position. With the felt and foam above, these two constructions have the same total depth.

```python
from cabinrir.materials import AirLayer

inside = PorousStack((felt, AirLayer(thickness=0.020), foam))
behind = PorousStack((felt, foam), air_gap=0.020)
print(inside.absorption([1000]), behind.absorption([1000]))  # about 0.589 and 0.709
```

In JSON insert `{"type": "air_layer", "thickness": 0.020}` between the two entries in `layers`. Use finite positive metres. A sampling limit on `headliner.model.layers.1.thickness` then applies to that space. A stack must start with a porous layer. Internal air can touch either type of sheet. Combine adjacent air spaces and use `air_gap` for any space after the last element. A separate rear gap can coexist with internal air.

Use the specified ambient air throughout. At normal incidence the matrix above has *z* = 1. For [continuous layers](#plane-waves-in-continuous-porous-layers) use *z* = 1/*u* and θ = ω*h u* / *c*₀, where *u* is the incidence cosine. A half wavelength in the normal direction repeats the load. A quarter wavelength inverts the normalized load at that interface. Moving the layer changes which load it transforms. See the [headliner comparison](../context/MATERIAL_CHECKS.md#can-an-internal-air-space-move-to-the-wall) and [model limits](../adr/0023-internal-air-layer.md).

#### Put a barrier behind the exposed layer

Use `LimpSheet` where a porous face covers a thin impervious barrier. The next material can be another porous layer or the rear air cavity. The [floor comparison](../context/MATERIAL_CHECKS.md#where-does-the-heavy-layer-go) shows how moving the barrier changes the reflection. Keep `LimpMembrane` for an **exposed** sheet on a porous backing.

```python
from cabinrir.materials import JCAModel, LimpSheet, MikiModel, PorousStack

face = MikiModel(16000, 0.0065)
pad = JCAModel(0.98, 15000, 1.2, 150e-6, 300e-6, 0.034)
floor = PorousStack((face, LimpSheet(1.7), pad))
print(floor.absorption([1000]))  # about 0.05567
```

Specify positive surface mass *m′* in kg/m². Normal velocity *v* is continuous. The pressure jump from the rear to the front of the sheet is *p*front − *p*rear = *jωm′v*. This jump applies to both normal and oblique incidence. Use the actual normal velocity at the sheet, which generally differs from that at the exposed surface. The sheet adds no thickness or dissipation. A trailing sheet needs either a positive `air_gap` or a finite load, since a rigid wall sets velocity to zero. Combine adjacent mass sheets by adding their surface masses. The model excludes clamping, tension, bending stiffness, leakage and coupling through a solid frame.

In a profile insert `{"type": "limp_sheet", "surface_mass": 1.7}` after a porous layer inside `layers`. The stack's source must cover the entire construction, including sheet placement. When sampling, a limit such as `carpet.model.layers.1.surface_mass` applies to the second layer in cabin-to-wall order.

#### Place a resistive screen inside the lining

Insert `{"type": "resistive_sheet", "specific_resistance": 1327}` at the screen's position in `layers`. Use finite positive resistance in Pa·s/m. The Python equivalent is `ResistiveSheet(1327)`. At normal and oblique incidence the pressure drop is *R*ₛ *v* using the continuous **normal air velocity at that interface**. The [headliner example](../context/MATERIAL_CHECKS.md#which-side-of-the-foam-holds-the-screen) swaps the screen and foam without changing their properties.

Use this approximation for a thin, stationary screen with negligible pore inertia. Use [`ResistiveFacing`](#stationary-resistive-facing) at the exposed face. Inside a stack, separate sheets with porous material or air. A final sheet needs a rear gap or finite load. Record the [mounting assumptions](../adr/0030-internal-resistive-sheet.md) with the stack source. A limit on `headliner.model.layers.1.specific_resistance` applies to a screen in the second position.

#### Specify the load behind a lining

Set `termination` on a `PorousStack` at the far side of the optional rear air gap. For a [passive fit](#fit-a-complex-impedance-sweep), start at the support face with the state (*Z*<sub>load</sub> / *Z*₀, 1). Propagate through the gap and then the layers. A final sheet in direct contact adds its pressure jump at the load velocity.

For example, compare a rigid wall with a freely moving sheet radiating into matched air behind the **same** lining. These are synthetic inputs. The mounting details in [the passenger-car roof study](../context/MATERIAL_CHECKS.md#check-the-mounting-before-transferring-impedance) leave the tube termination uncertain.

```python
from dataclasses import replace
import numpy as np
from cabinrir.materials import Air, LimpSheet, MassLawPanel, MikiModel, PorousStack

air = Air()
lining = PorousStack((MikiModel(16000, 0.004), LimpSheet(0.1)), air_gap=0.048)
panel = MassLawPanel(surface_mass=3.9)
for stack in (lining, replace(lining, termination=panel)):
    z = stack.surface_impedance([250, 1000], air=air)
    print(np.angle((z - air.z0) / (z + air.z0), deg=True))
# Rigid wall    −30.18°, +96.89°
# Moving sheet  −21.28°, +99.05°
```

For a [mass-law panel](#mass-law-panel) with identical air outside, set unit outgoing pressure just behind the sheet. At incidence cosine μ this gives $(p,Z_0v)=(1+j\omega m'\mu/Z_0,\mu)$ on its inner face. At the front of the lining divide the outgoing pressure by the incident pressure $(p+Z_0v/\mu)/2$, retaining every common scale factor. The result is `stack.plane_wave_transmission(f_hz, incidence_cosine=μ)`, the complex pressure ratio *T*.

`stack.diffuse_transmission(f_hz)` integrates |*T*|² with weight 2μ dμ from 0 to 1. Use this power fraction for [transmission loss](../context/MATERIAL_CHECKS.md#dashboard-transmission-and-reflection). The stack dissipates 1 − |*R*|² − |*T*|² at each angle. Both methods cover the stack itself, excluding any separate facing wrapped around it. They require the [radiating panel](../adr/0040-lined-panel.md).

For a measured support, record the load plane and the fit's band, air and mounting in the stack source. If the measurement already includes the gap, leave `air_gap` at zero. The [tube example](../context/TUBE_IMPEDANCE.md#where-does-the-rear-load-start) checks how adding a second air space affects the result.

When the support is unknown, first check whether any passive rear load can reproduce the measurement. In the [four-layer headliner](../context/MATERIAL_CHECKS.md#can-a-different-backing-recover-the-headliner-peak), the modeled front two layers limit normal-incidence absorption to 0.473 at 800 Hz even if the foams and support can all change.

A terminal fit supplies no propagation constant or incidence-angle data. Keep it out of `layers` and use local reaction for the assembly, including under a facing ([ADR-0016](../adr/0016-stack-termination.md)).

#### Plane waves in continuous porous layers

Use `PorousStack.plane_wave_reflection` to check how [local reaction](#specular-pressure-gain-at-oblique-incidence) affects the complex pressure reflection. The method models laterally infinite, parallel, isotropic layers backed by a rigid wall or mass-law panel. It returns the reflection coefficient at the exposed face **before scattering**. Wrap a single equivalent fluid in a one-layer stack. A fitted surface impedance alone cannot supply the internal wavenumber.

```python
from cabinrir.materials import Air, MikiModel, PorousStack

stack = PorousStack((MikiModel(99000, 0.00865),), air_gap=0.030)
mu = 0.5  # 60 degrees from the normal
r = stack.plane_wave_reflection([2000], incidence_cosine=mu)
z = mu * stack.surface_impedance([2000])
local = (z - Air().z0) / (z + Air().z0)
print(abs(r - local), 1 - abs(r) ** 2)  # about 0.3215 and 0.8237
```

For incident cosine μ in (0, 1], conserve the tangential wavenumber *k*ₜ = (ω / *c*₀) √(1 − μ²) at each interface. In the transfer matrix above replace *k* by the normal wavenumber *q* = √(*k*² − *k*ₜ²) and *Z*<sub>c</sub> by *Z*<sub>c</sub> *k* / *q* to match normal velocity. Choose the decaying root Im *q* ≤ 0 for exp(−*j q x*). For the air gap, use *q*₀ = μ ω / *c*₀ and *Z*₀ / μ. If *Z* is pressure divided by normal velocity at the face, return (μ *Z* − *Z*₀) / (μ *Z* + *Z*₀). At μ = 1 the calculation reduces to the normal response.

The [carpet comparison](../context/MATERIAL_CHECKS.md#does-the-incidence-angle-matter) holds mounting and material fixed. The calculation excludes finite edges, cavity partitions and frame motion. A compartmented backing may suppress lateral propagation.

For a **contact sheet**, calculate the pressure jump at the same normal velocity as the porous backing. Add the sheet impedance to the angle-dependent backing impedance, then apply μ to the sum once. The sheet law remains local. This applies to a limp membrane, a stationary resistive facing or a mobile permeable facing. It excludes tension, bending and propagation along the sheet. Internal limp sheets also keep normal velocity continuous.

To retain the scattering split, call `MaterialSpec.specular_gain(..., extended_reaction=True)`. Check `surface.supports_extended_reaction` for a [mass-law panel](#mass-law-panel), [double panel](#double-panel), [thin plate](#thin-plate) or a Miki, JCA, JCAL or porous stack body, bare or covered. A single layer uses a one-layer stack. A standalone resistor or a fitted load, even behind a facing, supplies no internal propagation model. The [early renderer](early_reflections.md#compare-local-and-extended-reaction) and [diffuse area estimate](#diffuse-absorption-area) accept selected tags. Wave boundary export retains its local model.

#### Fit a complex impedance sweep

Supply normal-incidence specific impedance in Pa·s/m at the material surface. Use pressure divided by normal velocity **into the material** and exp(+*jωt*). The Python API requires dimensional values. The CLI also reads [normalized impedance](#read-an-air-normalized-sweep), [complex pressure reflection](#read-a-complex-pressure-reflection-sweep), [paired pressure and velocity](#read-paired-pressure-and-velocity) or a [two-microphone tube transfer](#read-a-two-microphone-tube-transfer). Confirm the phase convention and reference plane from the instrument. A scalar absorption table lacks the required phase.

Install `python -m pip install -e ".[calibration]"`. This first example checks recovery of a synthetic resonator with known parameters.

```python
import numpy as np

from cabinrir.calibration.impedance import fit_impedance
from cabinrir.materials import Air

f = np.geomspace(200, 7000, 241)
z = 270 + 1j * (2 * np.pi * f * 0.1 - 1e6 / (2 * np.pi * f))
fit = fit_impedance(f, z, air=Air(), max_branches=1, max_reflection_error=1e-6)
print(fit.fit_error, fit.validation_error)
np.testing.assert_allclose(fit.model.branches[0], [0.1, 270, 1e6], rtol=1e-6)
```

For your own [three-column sweep](#compare-a-profile-with-a-local-sweep), choose a reflection error budget for the intended use. Here 0.05 is an example. Keep the synthetic assertions above out of this check.

```python
import numpy as np

from cabinrir.calibration.impedance import fit_impedance
from cabinrir.materials import Air

f, real, imag = np.loadtxt("sweep.csv", delimiter=",", unpack=True)
fit = fit_impedance(f, real + 1j * imag, air=Air(), max_reflection_error=0.05)
print(fit.fit_error, fit.validation_error)
```

Use a single contiguous measurement band with at least three strictly increasing positive frequencies and finite complex values with strictly positive real parts. Inspect uncertain or nonpassive measurements before fitting. Keep both endpoints and every even-indexed row for fitting. Reserve the odd interior indices, starting at index 1, for validation. In the example 121 points constrain the model and 120 test it.

The [fitter](../../src/cabinrir/calibration/impedance.py) uses up to eight parallel branches by default. Set `max_branches` from 1 to 12. Each branch has three parameters, so the fitter also limits the branch count to two thirds of the training count rounded down. With *s* = *j*2π*f*,

```text
Z(s) = 1 / Σᵢ [1 / (Mᵢ s + Rᵢ + Kᵢ / s)]
```

Each triple gives effective mass per area *M* (kg/m²), specific resistance *R* (Pa·s/m) and stiffness per area *K* (Pa/m). Positive resistance and nonnegative mass and stiffness ensure passive branches. A constant positive resistance needs just one branch with zero mass and stiffness. For other curves the [shared optimizer](../../src/cabinrir/materials/_fit.py) selects damped resonances with nonnegative weights and refines the complex reflection. For pressure reflection Γ = (*Z* − ρ₀*c*₀) / (*Z* + ρ₀*c*₀), both error reports give the maximum of |Γpredicted − Γinput| on their respective grids. Either exceeding the budget rejects the fit. The [tests](../../tests/test_impedance_fit.py) include a phase change invisible to absorption.

Use `fit.model` on the measured assembly only. Keep the specimen ID, mounting, source, band, air, raw file checksum and fit settings with the experiment. Preserve the evidence in the [material source](#36-material-profiles) and supply scattering separately. The fitted impedance stays in SI units when simulation air changes. This does not model environmental changes to the specimen. The model rejects frequencies outside the input interval. Withheld rows test interpolation within one sweep. They cannot verify gaps, narrow features between observations, another specimen or a different mounting.

For a worked example with six public spectra, see [complex impedance of porous layers in a tube](../context/TUBE_IMPEDANCE.md). Test for shared or derived data before counting a stack as an independent check of the constituent layers.

**Check for a constant resistance first.** Removing front air can amplify roundoff in *Z* near a highly reflecting boundary. Compare all training rows to the real part of the first impedance. Use one resistor if the relative impedance differences stay within 8ε, where ε is float64 machine epsilon. For larger differences, require agreement within both √ε in relative impedance and 64ε in absolute normal reflection. The impedance guard matters when distinct loads give reflections that round to the same value near ±1.

These are numerical checks only. The fit and validation budgets still apply to the original observations. A constant resistor cannot represent a complete `seat_leather` assembly. [Try the 75 mm front path](../../tests/test_fit_impedance_cli.py) with either paired channels or a tube transfer.

##### Check for missed resonances

For each branch with mass *M* and stiffness *K* above zero, the peak of its admittance occurs at *ω*₀ = √(*K*/*M*). The half-power interval satisfies |*ωM* − *K*/*ω*| ≤ *R*. A single sample exactly at the center measures the peak resistance but cannot resolve the width. In the [two-panel test](../../tests/test_impedance_fit.py), panels with the same resistance and center frequency differ by less than 0.02 in complex reflection at all five sweep frequencies. Just 10 Hz above the shared 1500 Hz center, they differ by more than 0.5.

For a center in the **closed fitted band**, require two distinct training frequencies in the half-power interval that bracket the center. One may equal the center, including at a band endpoint. Use the sign of *ωM* − *K*/*ω* with a rounding allowance of four times machine epsilon times (*ωM* + *K*/*ω*). Pure resistances and branches with no mass or no stiffness have no such peak.

For a center **outside the band**, its half-power interval can still reach the sweep. Require two training frequencies in the overlap, including the nearer endpoint. If the intervals are disjoint, skip this branch. These rules apply at both ends of the sweep.

If support is missing, compare total complex reflection with and without that branch where its admittance magnitude is largest within the sweep. Use the center if it is in band. Otherwise use the nearer endpoint and include the branch's reactance there. A change larger than `max_reflection_error` triggers a new fit with at most one fewer active branch, after the optional [angular retry](#check-a-fit-at-oblique-incidence). If a single remaining branch fails this check, collect more samples near the reported frequency. For a peak beyond a band edge, increase resolution just inside that edge. The first supported candidate still has to pass the two sampled error checks. A failed holdout rejects it without another search. The [second sweep](#check-a-second-measurement-before-export) also stays out of model selection.

For an example, evaluate the illustrative leather seat at 19 linearly spaced frequencies from 200 to 7000 Hz. With a budget of 0.02 the earlier fit passed both sampled checks but missed the analytic reflection by 0.209 at 236 Hz. Only 200 Hz supported a strong branch near 242 Hz. The new check rejected this sweep. Using 241 geometrically spaced frequencies gave a maximum difference of 0.000546 on an independent 1 Hz grid.

To reproduce a peak just **below** the sweep, use the same grids with a synthetic 1.2 kg/m² membrane over 60 mm of Miki foam at 16,000 Pa·s/m² in default air. The 19-point fit previously passed a 0.01 budget but missed by 0.226 at 222 Hz. A branch centered at 199.6 Hz had a half-power interval from 190.0 to 209.7 Hz. Only 200 Hz sampled it. The edge check rejected that sweep. The 241-point fit had a maximum difference of 0.000145 on the independent grid. With 80 mm of foam the 19-point fit instead succeeded after reducing the branch count, with a maximum difference of 0.00682.

This check is conservative. At the same 19 frequencies and a 0.02 budget it also rejected the fabric seat after a retry, even though the earlier fit stayed within 0.012 on the dense grid. Use actual additional measurements to resolve a peak. Interpolating the same sparse data cannot supply missing evidence. The six [published tube fits](../context/TUBE_IMPEDANCE.md#fit-each-complete-surface) retained their reported errors.

The [sparse regression test](../../tests/test_impedance_fit.py) uses 19 evenly spaced samples of the illustrative occupant layer from 200 to 7000 Hz with a 0.01 budget. On a 1 Hz reference grid the earlier six-branch fit missed the known reflection by 0.361 near 1858 Hz despite passing both sampled checks. The five-branch retry gave a peak difference of 0.00939 on that grid. Only the synthetic test has this independent reference. The support check cannot guarantee accuracy between measurements.

### 3.6 Material profiles

`load_material_profile(path)` reads a UTF-8 JSON object with two required keys. See the [complete example and bibliography](../../configs/materials/illustrative_cabin.json).

- `surfaces` maps the nine [surface tags](parametric_cabin_spec.md#4-semantic-surface-tags-mandatory-export-contract) to the seven zones in Section 2. Specify both glass tags and both trim tags separately, even if they share values. Include both seat choices so changing the upholstery preserves coverage.
- `sources` maps local IDs to records containing `kind` (`illustrative`, `literature` or `measurement`), `reference` and `conditions`. For a publication include authors, title, year, DOI or URL and the exact table or section. For measurements record the specimen, mounting, method, frequency band and a traceable record ID. The loader checks links and required text. Source verification requires reading the underlying records.

Each surface has a `model`, a dimensionless high-frequency `scattering` fraction in [0.1, 1], and two source IDs, `model_source` and `scattering_source`. Model objects use `type` and the SI parameter names below. The loader rejects duplicate keys, unknown fields and incomplete records.

Python profiles and [wave boundary fits](pffdtd_boundary.md) accept only the concrete types in the table, including every backing and stack layer. A custom subclass can change impedance while retaining the same fields. Saving it under its parent's name would change the response on reload. Use a registered model or fit an eligible complex sweep before export.

A [porous stack](#ordered-porous-layers-and-rear-air-gap) can stand alone or serve as the backing of one facing. The facing touches the first layer. Use `air_gap` behind the last layer and [`air_layer`](#place-air-between-layers) between porous layers. The stack starts with a porous layer and may contain internal mass or resistive sheets. Nested stacks and multiple facings are invalid. The source for the stack must describe all layers, order and mounting. Sampling preserves the whole assembly. See the [two seat cutouts](../context/MATERIAL_CHECKS.md#automotive-seat-cutouts) for both configurations.

A `limp_membrane`, `permeable_facing` or `resistive_facing` surface can also include `backing_source`. When present, `model_source` identifies the facing parameters and `backing_source` identifies the backing assembly. Put both IDs on the surface, outside the nested model. When omitted, `model_source` covers the entire boundary and the serialized profile keeps its original two source fields. Leave out unused fields. A backing ID on any other boundary, a null value or an unresolved ID is invalid. Sampling preserves all source records with the construction.

| Type | Required inputs |
| :--- | :--- |
| `resistive` | `resistance` (Pa·s/m) |
| [`mass_law_panel`](#mass-law-panel) | `surface_mass` (kg/m²). Radiates into identical air, alone or behind a stack. |
| [`double_panel`](#double-panel) | Positive `front_surface_mass` and `rear_surface_mass` (kg/m²) and `air_gap` (m). Standalone pair, front toward the cabin. |
| [`thin_plate`](#thin-plate) | `surface_mass` (kg/m²) and `flexural_rigidity` (N·m). Standalone elastic plate. |
| [`kelvin_voigt_plate`](#viscous-bending-loss) | Same as `thin_plate` plus `bending_viscosity` (N·m·s). |
| `passive_impedance` | [Continuous SI triples](#fit-a-complex-impedance-sweep) in `branches` and two inclusive limits in `frequency_range_hz`. Represents the whole boundary, the load behind a facing or the termination of a stack. |
| `miki` | `flow_resistivity` (Pa·s/m²), `thickness` (m) |
| `jca` | The Miki input names plus `porosity`, `tortuosity`, `viscous_length` (m) and `thermal_length` (m) |
| `jcal` | All `jca` fields plus `thermal_permeability` (m²) |
| `porous_stack` | A nonempty `layers` array of `miki`, `jca` or `jcal` fluids with optional [`air_layer`](#place-air-between-layers), [`limp_sheet`](#put-a-barrier-behind-the-exposed-layer) or [`resistive_sheet`](#place-a-resistive-screen-inside-the-lining) elements in cabin-to-wall order. Optional `air_gap` (m) defaults to zero. Set [`termination`](#specify-the-load-behind-a-lining) to a `passive_impedance` or `mass_law_panel` object. Omit it for a rigid wall. |
| `rigid_air_gap` | Finite positive `depth` (m). Only as the [entire backing of a permeable textile](#textile-over-a-rigid-air-gap). |
| `permeable_facing` | `surface_mass` (kg/m²), `specific_resistance` (Pa·s/m) and `backing`, a complete `miki`, `jca`, `jcal`, `porous_stack`, `passive_impedance` or `rigid_air_gap` model |
| `resistive_facing` | `specific_resistance` (Pa·s/m) and the same `backing` choices as `permeable_facing`. The sheet is stationary. |
| `limp_membrane` | `surface_mass` (kg/m²) and a porous or fitted `backing` (`miki`, `jca`, `jcal`, `porous_stack` or `passive_impedance`). The [leather seat](#fit-a-complete-leather-seat) can also use a complete assembly fit. |

```python
from cabinrir.materials import load_material_profile

profile = load_material_profile("configs/materials/illustrative_cabin.json")
floor = profile.surfaces["carpet"]
print(floor.model.absorption([1000])[0])  # ≈ 0.478
print(profile.sources[floor.model_source].reference)
```

Use `profile.surfaces[tag]` directly with the tags in `CabinShell.tags`. `profile.to_dict()` returns an independent, JSON-compatible copy. The illustrated layers share the open interval 160 < *f* < 12,000 Hz imposed by their Miki inputs. Each model checks its own band at evaluation time.

#### Use a fitted bare backing

Measure the uncovered assembly, including any rear cavity and rigid support, at the plane where the sheet will touch it. Use the model returned by [`fit_impedance`](#fit-a-complex-impedance-sweep) as the `backing` and keep it fixed. For example, take one synthetic branch with a resonance at 1 kHz.

```python
from math import pi
from cabinrir.materials import PassiveImpedance, ResistiveFacing

bare = PassiveImpedance(
    branches=((0.02, 300, 0.02 * (2 * pi * 1000) ** 2),),
    frequency_range_hz=(250, 2000),
)
covered = ResistiveFacing(specific_resistance=150, backing=bare)
print(covered.surface_impedance([1000]))  # Approximately 450 + 0j Pa·s/m
```

For a separately measured backing, cite its sweep and fit in `backing_source` and the added sheet in `model_source`. Evaluate only where the fit band, both source bands and any applicable scattering band overlap. The load stays dimensional when air changes. It has no through-thickness propagation model. Use local reaction only, as described in [ADR-0015](../adr/0015-fitted-backing.md).

Compare the prediction with a [separate covered sweep](../context/TUBE_IMPEDANCE.md#can-a-bare-backing-predict-a-covered-surface). Record any change in compression, support or air path. If the original measurement already includes the sheet, keep that fit at the top level. Adding the sheet again double counts its pressure drop. The [CSV fitting command](#save-a-fitted-profile-from-a-csv) always replaces the whole surface.

#### Fit a complete leather seat

Choose the `seat_leather` model from the cover and mounting. The [installed seat comparison](../context/MATERIAL_CHECKS.md#can-one-boundary-describe-an-installed-leather-seat) shows why the trim label alone is insufficient.

- For a sealed, freely moving cover use `limp_membrane` with its surface mass and a specified backing.
- For a thin, freely moving cover with a resistive flow path use [`permeable_facing`](#permeable-woven-facing) with both surface mass and specific resistance on the same specimen. The approximation neglects air inertia in the holes, bending and tension. Check the pressure drop and motion over the intended band. A perforation pattern or an airflow reading without its pressure drop cannot specify this model.
- For a [passive fit](#fit-a-complex-impedance-sweep) of the **complete mounted assembly**, set `model_source` to the assembly record and remove `backing_source`. The fit already includes the cushion. At least one fitted branch must contain mass or stiffness.

Keep scattering separate. A bare foam, a fixed resistive screen or a scalar resistance omits the moving cover in this seat model. The input checks cannot verify a physical construction.

To check the workflow without measurements, fit the example seat's complex response and substitute the fit in a copy of the profile. Install the `calibration` extra.

```python
from dataclasses import replace

import numpy as np

from cabinrir.calibration.impedance import fit_impedance
from cabinrir.materials import Air, MaterialSource, load_material_profile

base = load_material_profile("configs/materials/illustrative_cabin.json")
seat = base.surfaces["seat_leather"]
f = np.geomspace(200, 7000, 241)
z = seat.model.surface_impedance(f)
fit = fit_impedance(f, z, air=Air(), max_reflection_error=0.002)
source = MaterialSource(
    kind="illustrative",
    reference="Synthetic sweep of the example leather and cushion",
    conditions="Complete assembly, normal incidence, rigid support, default air",
    frequency_range_hz=(200, 7000),
)
whole = replace(seat, model=fit.model, model_source="assembly", backing_source=None)
profile = replace(
    base,
    surfaces={**base.surfaces, "seat_leather": whole},
    sources={**base.sources, "assembly": source},
)
print(fit.fit_error, fit.validation_error)
```

In this synthetic check the maximum error in complex pressure reflection was about 0.00055 on the 120 withheld frequencies. The [profile tests](../../tests/test_impedance_profile.py) also check a narrower source interval, a seeded draw and wave export. For an actual seat the sweep must cover the exposed face, cushion, support and mounting as a unit. The [cutout absorption plots](../context/MATERIAL_CHECKS.md#automotive-seat-cutouts) alone do not supply reflection phase.

#### Compare sweeps before fitting

Can one response stay within the chosen peak reflection error of **every** acquisition? With the `materials` extra, check the observations before selecting a model or a primary run.

```bash
python -m cabinrir compare-sweeps first.csv second.csv third.csv \
    --air 1.202 343.24 --reflection --max-reflection-error 0.10
```

Supply at least two independent [same-site acquisitions](../context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car) on one frequency grid. Use the measured air density and sound speed. All CSVs share the [format and reference plane](#compare-a-profile-with-a-local-sweep). The default is dimensional impedance. Use `--normalized` for *Z* / (ρ₀*c*₀), `--reflection` for complex pressure reflection or [`--pressure-velocity`](#read-paired-pressure-and-velocity) for simultaneous channels. Use `--front-air-m` for a known air path in front of the specimen. [`--tube-transfer-m`](#read-a-two-microphone-tube-transfer) includes this distance in the microphone geometry. Identical impedance arrays are rejected.

For each pair the command reports the peak |*Rᵢ* − *Rⱼ*| and its frequency. If a common response is within *B* of both observations at the same frequency, the triangle inequality gives |*Rᵢ* − *Rⱼ*| ≤ 2*B*. Half the largest difference is therefore a **lower bound** on the necessary budget.

**Check all runs together.** At each frequency, plot the normal reflections in the complex plane. The smallest disk containing them has the least possible peak error for a single prediction there. A diameter or three boundary points determine the disk. For an acute triangle use the circumradius. Otherwise half the longest side suffices, including for collinear or coincident points. The command checks every triple and reports the three run numbers and frequency if they raise the overall bound. This adds work proportional to the number of triples, so group only repeats of one acquisition setup.

For example, three reflections of magnitude 0.6 separated by 120° have pairwise half-distances of about 0.520. A budget of 0.55 passes each pair but the three runs require at least 0.6. The [tube check](../context/TUBE_IMPEDANCE.md#can-any-response-meet-the-limit) shows a smaller difference in measured data.

Add `--all-angles` to check the runs together at each incidence cosine under [local reaction](#check-a-fit-at-oblique-incidence). This predicts oblique reflection from the same normal measurements. The report keeps each pair's peak and identifies a supporting triple if it sets a larger bound. Read the cosine on the triple's own line. The individual pairs can peak at other angles.

Omit the budget to report the bound alone. With a budget, the command flags each incompatible pair and exits with status 2 if the overall bound exceeds the limit by more than 16 times float64 machine epsilon. The full report then goes to standard error. Even if an independent prediction exists at every frequency, a single causal model still needs verification across the band.

##### Could the probe have moved between runs?

Add `--relative-plane-m 0.001` to the complex sweep comparison to test a **relative** displacement of up to 1 mm in either direction. Use a bound from the fixture or label it as a sensitivity test. Removing the same air path from both runs leaves their normal reflection distance unchanged. This option shifts only the second sweep of each pair after any known correction. It requires normal incidence and complex data. Zero leaves the report unchanged.

For one displacement *d* across the entire sweep, multiply the second reflection by exp(+*j*4π*f d*/*c*₀). Take half the largest complex distance to the first sweep across frequencies. The [plane search](#how-much-does-the-reference-plane-matter) brackets the smallest such half-distance. The printed shift gives the upper end of the bracket. If the lower end exceeds your limit, **every** allowed shift leaves the pair incompatible. The worst half-distance shows how far the pair could move apart.

The common bound and exit status still use the reported planes. The [tube comparison](../context/TUBE_IMPEDANCE.md#does-moving-the-plane-change-the-repeat-check) shows why. Pairwise shifts may disagree across three runs. They cannot establish the actual displacement or verify a fit.

##### Compare absorption intervals before fitting

If the only observations are [normal absorption intervals](#check-normal-absorption-intervals), use `--absorption` in place of `--air`. No profile is needed. Try the [headliner comparison](../context/MATERIAL_CHECKS.md#can-three-laminates-share-one-response) or the [tube repeats](../context/TUBE_IMPEDANCE.md#which-repeat-conflict-needs-phase).

```sh
python -m cabinrir compare-sweeps first.csv second.csv third.csv \
    --absorption --max-reflection-error 0.10
```

Use the header `Hz,alpha_min,alpha_max` in each file. Supply at least two distinct interval series on the same increasing frequency grid. Use one measured value in both columns for a point estimate. The command rejects series that give identical reflection magnitude intervals after conversion to float64. Keep independent acquisition records, since rounding can hide differences. The mode excludes complex formats, front-air correction and angular extrapolation.

At each frequency, convert every absorption interval [*a*, *b*] to a reflection magnitude interval [√(1 − *b*), √(1 − *a*)]. Let *L* be the **largest lower endpoint** and *U* the **smallest upper endpoint** across files. A prediction within *B* of all complex reflections must have magnitude at least *L* − *B* and at most *U* + *B*. Therefore

$$
B \ge \frac{1}{2}\max_f\max(0,L(f)-U(f)).
$$

The report names a limiting file pair and frequency for a positive bound. Overlap or contact everywhere gives zero. A bound above the requested limit rules out a common response under these assumptions. Even a zero bound leaves the phase and the existence of a causal fit unresolved. No impedance is estimated or saved.

##### Why three runs can disagree at an oblique angle

Try three normalized impedances at 1000 Hz, 12.222222222222223 and 8.91891891891892 ± 1.560406132944935*j*. At *u* = cos θ = 0.1 the three reflections form an equilateral triangle of radius 0.10 around zero. The largest pairwise half-distance over **all** angles is only 0.086818. The joint check therefore rejects a 0.09 limit even though no pair does. See the [tube comparison](../context/TUBE_IMPEDANCE.md#can-any-response-meet-the-limit).

<details>
<summary>How the command finds the angle without sampling a grid</summary>

At each frequency use normalized admittances *y* = ρ₀*c*₀ / *Z*. Three noncollinear admittances lie on a circle of center *C* and radius *r*. The local pressure reflection (*u* − *y*) / (*u* + *y*) maps that circle to another circle of radius

$$
\frac{2ur}{\left|u^2 + 2u\,\mathrm{Re}(C) + P\right|},
\qquad P=|C|^2-r^2.
$$

Substitute the inverse map into |*y* − *C*|² = *r*² to obtain this radius. Its only possible interior stationary point is *u* = √*P* when 0 < *P* < 1. The [implementation](../../src/cabinrir/materials/_reflection.py) evaluates the actual three reflections there and takes their smallest enclosing disk. This avoids using the circumradius when the triangle is obtuse.

At a right angle or a collinear image, a pair supports the disk. Collinear input admittances map to a line or a circle whose radius is monotone or constant between line crossings. Pairwise peaks and normal incidence cover those cases. As *u* approaches zero all three reflections tend to −1. This bound still allows the predicted center to vary independently at each angle and frequency.

</details>

#### Save a fitted profile from a CSV

Install the `calibration` extra. Supply a contiguous [impedance sweep](#compare-a-profile-with-a-local-sweep) and either a complete profile or [one complete zone](#replace-selected-zones). The output keeps the same surfaces. For a single zone, try the [two-run headliner example](#read-paired-pressure-and-velocity).

For the synthetic seat above, save `f` in Hz and `z` in Pa·s/m.

```python
with open("seat.csv", "x", encoding="utf-8") as out:
    np.savetxt(out, np.column_stack((f, z.real, z.imag)), delimiter=",")
```

```sh
python -m cabinrir fit-impedance configs/materials/illustrative_cabin.json seat_leather \
    seat.csv --source-id assembly --kind illustrative --air 1.204 343 \
    --reference "Synthetic sweep of the example leather and cushion" \
    --conditions "Complete assembly, normal incidence, rigid support, default air" \
    --max-reflection-error 0.002 --output fitted.json
python -m cabinrir check-materials fitted.json --response seat_leather \
    --compare-impedance seat.csv --air 1.204 343
```

The first command fits a whole boundary using the [alternating holdout](#fit-a-complex-impedance-sweep) and the [resonance check](#check-for-missed-resonances). The example budget of 0.002 applies to both the training and withheld peak complex reflection errors. Use `--max-branches` to set the limit (default 8). The second command checks **all** 241 rows against the saved model. Only the odd interior rows were withheld during fitting.

Choose a new source ID and output path. Supply the measurement air with `--air`, the correct source kind, a traceable reference and the assembly conditions. The new source records the CSV digest, band, air, settings and both errors. Keep the original CSV separately. The selected model now includes its backing, so its separate `backing_source` is removed. Other surfaces and source records stay intact. Verify the retained scattering estimate independently before using the profile.

The [two-backing experiment](../context/TUBE_IMPEDANCE.md#check-the-backing-with-the-same-fitted-model) uses a narrower measured interval. The stored band continues to limit simulation. If the default design band is too wide, choose a [smaller interval](early_reflections.md#choose-a-smaller-design-interval) that includes both transitions.

##### Replay a fitted profile

Rerun the fit with `--verify fitted.json` in place of `--output fitted.json`. Supply the original **base** profile or zone, CSVs in order, [acquisition log](#match-sweeps-to-acquisition-records) if used, source text and settings. The command repeats the fit and all checks without writing a file. It checks every surface and source, including scattering and recorded errors. Verify a zone before composing it into a vehicle. JSON layout and file locations can change. A mismatch names the records on standard error and exits with status 2.

Use the same software and numerical environment for exact replay. Even a small coefficient change can fail. For a new measurement, [compare the saved response](#check-several-files-against-one-profile) with a physical error budget. [Two exports can predict the same reflection](../context/TUBE_IMPEDANCE.md#check-the-export-decision) while recording different repeats.

##### Check a second measurement before export

Add `--repeat second.csv` to the fit command with a fresh output path. For three runs, supply `--repeat second.csv --repeat third.csv`. Acquire all runs on the **same assembly** at the same frequencies, reference plane, air conditions, mounting and backing. Record the fixture details in `--reference` and `--conditions`. Choose a budget before inspecting the repeats. Use an [acquisition log](#match-sweeps-to-acquisition-records) to check the run IDs and files, or record them in the source description and check them manually.

For installed trim, mark the spot and keep the probe height and orientation fixed. Compare remounts, other sites and other vehicles separately. The [reference car example](../context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car) shows why the same vehicle and material name are insufficient.

The first file alone determines the branches and band. The command checks every row of each repeat, including both endpoints. For each run it reports two maxima and their frequencies, using complex pressure reflection before scattering.

- **Repeat model** compares the frozen prediction with the repeat. If any repeat exceeds `--max-reflection-error`, the command stops without writing a profile.
- **Between sweeps** compares the primary measurement with that repeat. Inspect this spread separately. Two measurements can both fit the model within budget while differing from each other by up to twice that budget.

To allow for uncertainty in the specimen face, add [`--plane-tolerance-m E`](#how-much-does-the-reference-plane-matter) to `fit-impedance`, with or without repeats. After correcting any known front air path, the command fits at the reported face and **freezes the model**. Export requires the worst normal-incidence peak over ±*E* meters to meet the same limit on every primary row (including withheld frequencies) and every repeat. The nominal errors and between-sweep differences stay unchanged. The source records each worst peak and its frequency. Omit the option or use zero for the nominal check. Run `--all-angles` separately.

For example, a [fixed-mount tube repeat](../context/TUBE_IMPEDANCE.md#can-reference-plane-error-change-the-decision) passes at ±0.5 mm and fails at ±1 mm. Choose the tolerance from the fixture before reading the results.

After a successful primary fit, the command checks all repeats in command order. If any fail, it writes the primary digest, limit and every run's result to standard error and exits with status 2. Each comparable repeat includes its path, digest and both peaks. Invalid inputs get a diagnostic instead of a score. No profile is written. On success, the source stores every file digest and each pair of peaks without local paths.

A different frequency grid or a numerically identical copy of **any** earlier sweep is rejected. For `--pressure-velocity` and `--tube-transfer-m`, the repeat fails if either the entire input ratio (*p/u* or *H*) or the entire face impedance matches a previous sweep within eight float64 epsilons relative to each repeat value. Other formats use exact equality of face impedances.

**Recheck older repeats if both channels could share a gain change.** Before [#420](https://github.com/KasenDing/CabinRIR/issues/420), removing the front air path could make [copies appear distinct](../context/TUBE_IMPEDANCE.md#does-changing-the-drive-count-as-a-repeat). Different numbers alone cannot establish independent acquisition. Compare [three runs at a fixed mounting](../context/TUBE_IMPEDANCE.md#can-one-acquisition-predict-two-repeats) with the [changed-backing control](../context/TUBE_IMPEDANCE.md#reject-a-changed-mounting-before-export).

##### Match sweeps to acquisition records

Add `--acquisition-log runs.csv` to [`compare-sweeps`](#compare-sweeps-before-fitting), `fit-impedance` or [`check-materials --response`](#check-several-files-against-one-profile). A [different tube core can pass the numerical limit](../context/TUBE_IMPEDANCE.md#can-another-core-pass-as-a-repeat). The optional log ties the selected files to one declared setup.

Use UTF-8 CSV with the exact header `run,specimen,mounting,site,setup,sha256`. List exactly the files in the command, in input order. A fit starts with the primary file. A [check of two repeats](../context/TUBE_IMPEDANCE.md#check-both-repeats-in-one-command) needs just those two records. For each row supply five case-sensitive IDs using letters, digits, dots, underscores or hyphens, then the 64 hexadecimal digits from `sha256sum` on the **input CSV**. Each run and file digest must be unique. The four middle IDs must stay fixed.

Use a specimen ID for the assembly on a particular vehicle or fixture. Change the mounting ID after removal or refitting. Mark the site and link the setup ID to the probe pose, calibration, air, reference plane, processing settings and, in a car, [excitation and door state](../context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car). Keep the record with the original sweeps. For absorption comparisons, hash the actual interval CSVs.

The commands check the bytes they read and report the declared IDs and log digest. A successful fit saves this information in the source conditions alongside the individual sweep digests. Moving a file preserves its digest. Editing or reformatting it changes the digest. The log cannot verify a physical installation, independent acquisition or the accuracy of the declarations. The numerical checks still apply.

#### Check a fit at oblique incidence

Use `fit-impedance --all-angles` or `fit_impedance(..., all_angles=True)` to check the continuous fit before using it as a **locally reacting** surface. Supply the same normal-incidence measurements as above. The default checks normal incidence alone.

At each frequency, take the measured face impedance and the fitted impedance in turn. For incidence cosine *u* and normalized admittance *Y* = ρ₀*c*₀ / *Z*, predict pressure reflection (*u* − *Y*) / (*u* + *Y*). Compare these two predictions at the **same** angle. For example, normalized resistances 100 and 25 give an absolute difference of 0.057 at normal incidence. At *u* = 0.02 the reflections are +1/3 and −1/3, a difference of 0.667.

The [angular check](../adr/0017-angular-impedance-fit.md) finds the largest difference over 0 < *u* ≤ 1. It can retry the optimizer using the training rows alone. `fit_error` and `validation_error` report maxima over the selected angles and their respective frequency sets. `ImpedanceFit.all_angles` and the CLI source conditions identify the scope. Each repeat reports the peak frequency and incidence cosine separately for the frozen model and the between-sweep comparison. Only the model error gates export.

See the [fixed-mounting tube comparison](../context/TUBE_IMPEDANCE.md#does-the-normal-fit-hold-at-other-angles). The angles are predictions from the normal sweep. Check [extended reaction](../adr/0011-extended-reaction.md) and the [discrete wave approximation](pffdtd_boundary.md#check-oblique-incidence) separately.

#### Declared source frequencies

A source record can include an inclusive `frequency_range_hz` pair. Set two finite positive endpoints in increasing order, using only a documented continuous band. Omit the field when coverage is unknown. An omitted band stays absent on export and adds no source constraint. Model limits such as the open Miki interval always apply.

For example, the following source describes the [A1 tube specimen](../context/MATERIAL_CHECKS.md#two-commercial-automotive-trims). Its upper limit excludes the 8 and 16 kHz octave centers, even though JCA can return a finite prediction there.

```json
{
  "kind": "literature",
  "reference": "Zhengqing Liu (2018), Acoustical prediction of the effect of porous materials on the noise level inside a coupled structural and acoustic system, Table 6.1 A1. https://doi.org/10.25439/rmt.27599475",
  "conditions": "Rigid-backed polyfelt, normal incidence, two impedance tubes. The fitted parameters do not verify phase or installed performance.",
  "frequency_range_hz": [50, 6400]
}
```

Use `profile.check_source_bands(tag, frequencies_hz)` to check a grid before evaluating a surface yourself. This checks the declared ranges alone. A standalone layer or `MaterialSpec` has no source registry and can still evaluate outside the recorded band.

| Consumer | Which declared limits apply |
| --- | --- |
| `MaterialBounds` | Model, backing and scattering for every candidate surface before any draw |
| `check-scattering` | Only the selected surface's scattering source, at the supplied frequencies |
| CPU ray simulation | All three for exposed tags at each native octave center |
| Early sound | All three on each reflected surface at the evaluation frequencies, including the transitions for finite synthesis |
| PFFDTD profile fit | Model and backing over the entire fit interval for exposed tags. The wave boundary does not use ray scattering. |

An error identifies the surface, source, offending frequency and supported interval. No extrapolation or clipping is applied. A band alone cannot describe mounting, measurement uncertainty or holes within a spectrum.

#### Check a profile before simulation

With the `materials` extra, inspect the sources and frequency limits first. Then test the frequencies you need.

```bash
python -m cabinrir check-materials configs/materials/illustrative_cabin.json
python -m cabinrir check-materials configs/materials/illustrative_cabin.json --frequencies 250 500 1000 2000 4000 8000
```

Without a grid, read **All surfaces** for the intersection across nine tags. The first column of limits combines strict Miki bounds (`open_band_hz`) and closed fits, including backings and terminations. The second also applies declared model, backing and scattering bands. Parentheses exclude endpoints and brackets include them. `unspecified` means no explicit limits. `none` means [no shared frequency](../context/MATERIAL_CHECKS.md#can-a-whole-headliner-supply-one-miki-input). A single shared point appears as `[f, f]`.

The example gives `(160, 12000)` Hz in both columns. All six sources have unknown bands. In the [trim comparison](#run-the-trim-comparison), the model limits are `(1320, 12000)` Hz and the declared bands narrow them to `[1500, 4000]` Hz. This inspection only checks structure and reports limits. Use an explicit grid to test the equations and read the source conditions before transferring a construction.

For `check-materials` (including `--response`) and `sample-materials`, repeating `--frequencies` appends points in order. For example, `--frequencies 1000 --frequencies 2000` checks the same points as `--frequencies 1000 2000`. Both forms reject the [comparison profile](#run-the-trim-comparison) at 1000 Hz. **Recheck older runs** that repeated this option. Before [#398](https://github.com/KasenDing/CabinRIR/issues/398) only the final group was checked, even when writing a draw.

Add `--coefficients` with either `--frequencies` or `--ray-rate` for the [per-zone table](#2-seven-zone-reference-material-table). Each tag retains the requested frequency order. The table appears only if all model, backing and scattering checks pass. Use `--air RHO0 C0` to change density and sound speed from 1.204 kg/m³ and 343 m/s. A ray grid selects center frequencies only. The [CPU adapter](cpu_ray_tracing.md#using-a-material-profile) uses normal absorption. For complex pressure or a measured sweep, use `--response TAG` separately. A front air correction, even zero, requires a complex sweep and explicit air.

To reproduce a failure, replace `--frequencies` and its list with `--ray-rate 16000` or `--ray-rate 48000`. Run each rate separately. The command uses the [native octave centers](cpu_ray_tracing.md#using-a-material-profile) and exits with status 2 on incompatibility. It reports each model failure separately from any declared source limits. A source may exclude a frequency where the equations still give a finite answer.

| CPU sample rate | At 125 Hz | At 16,000 Hz |
| --- | --- | --- |
| 16 kHz | Headliner and both seat trims fail | Outside the grid |
| 48 kHz | Headliner and both seat trims fail | Headliner, both seat trims and occupant fail |

The strict Miki interval explains both ends. For a single layer, admitting 125 Hz requires σ < 12,500 Pa·s/m² while admitting 16,000 Hz requires σ > 16,000 Pa·s/m². No choice of σ satisfies both. Use a model with appropriate supporting data for the required band. Do not clamp the input frequencies.

For a working [CPU array control](cpu_ray_tracing.md#trace-the-configured-array), repeat either rate check on `configs/materials/synthetic_jca.json`. Its band is a synthetic design choice. The command checks the entire library, including both seat trims and scattering. A particular mesh may expose fewer tags. The wave boundary fit checks its own interval and ignores scattering.

#### Replace selected zones

To contribute one [zone](#2-seven-zone-reference-material-table), supply its `surfaces` and their own `sources` for models, backing and scattering. Include both trims for `seats` and both glass tags for `glass`. Use `check-materials --response TAG`, [`check-scattering`](#check-a-scattering-fraction-against-paired-losses) or [`fit-impedance`](#save-a-fitted-profile-from-a-csv) directly on the zone. Try the [four-layer headliner at 800 Hz](../context/MATERIAL_CHECKS.md#can-a-different-backing-recover-the-headliner-peak).

To use the zone in a cabin, start with a complete base profile. The donor can be a complete profile or exactly the selected zones. With the `materials` extra, try the [dash insulator](../../configs/examples/dash_insulator.json) and [seat cutouts](../context/MATERIAL_CHECKS.md#how-seat-cutouts-change-the-early-response) separately. The dash is a [sensitivity test](../context/MATERIAL_CHECKS.md#dashboard-transmission-and-reflection).

```bash
out=$(mktemp -d)
python -m cabinrir compose-materials configs/materials/illustrative_cabin.json \
    configs/examples/dash_insulator.json --zones dashboard_trim \
    --design-band 500 4000 --output "$out/dash.json"
python -m cabinrir compose-materials configs/materials/illustrative_cabin.json \
    configs/materials/trim_comparison.json --zones seats \
    --design-band 500 4000 --output "$out/seats.json"
python -m cabinrir check-materials "$out/seats.json"
```

The command keeps base (`p0.`) and donor (`p1.`) source IDs distinct and checks all nine output tags on the chosen [grid](#save-a-draw-for-an-array) before writing. Whole-profile checks, sampling and simulation require a complete base. To change only [part of a surface](early_reflections.md#treat-part-of-a-surface), pass one zone directly to `simulate-early --patch-materials` alongside that base.

The seats give a common interval of [500, 4000] Hz. Adding `carpet` fails at 500 Hz because the C4 source starts at 1500 Hz. Use the [Python API](../context/MATERIAL_CHECKS.md#can-we-add-the-effects-of-changing-three-surfaces) for other air conditions.

##### Combine several contributions

Build a **seven-zone comparison** with the `materials` extra. Keep both [seat cutouts](#run-the-trim-comparison) and replace the floor and roof together because both original linings start at 1500 Hz. Add [glass](../context/MATERIAL_CHECKS.md#can-the-side-and-rear-windows-share-one-mass), [dash insulation](../context/MATERIAL_CHECKS.md#dashboard-transmission-and-reflection), [door trim](../context/MATERIAL_CHECKS.md#how-does-door-trim-spacing-affect-transmission) and a [cloth specimen](../context/MATERIAL_CHECKS.md#can-the-mean-hide-a-misplaced-peak).

```bash
out=$(mktemp -d)
python -m cabinrir compose-materials configs/materials/trim_comparison.json \
    configs/materials/illustrative_cabin.json --zones carpet \
    --add-donor configs/examples/layered_headliner.json headliner \
    --add-donor configs/examples/camry_glass.json glass \
    --add-donor configs/examples/dash_insulator.json dashboard_trim \
    --add-donor configs/examples/camry_door_trim.json door_panel \
    --add-donor configs/examples/corduroy_c2.json occupant \
    --design-band 500 2000 --output "$out/assembled.json"
python -m cabinrir check-materials "$out/assembled.json" --coefficients --frequencies 1000
```

Repeat `--add-donor FILE ZONE [ZONE ...]` for each additional file. In Python, pass a list of pairs to `compose_material_profile`, for example `additional_donors=[(roof_path, ["headliner"])]`. Source IDs follow input order from `p0.` (base) through `p6.` (cloth) here. Each file must supply complete zones with its own sources. Assign each zone once. Only the finished profile must cover the grid.

At 1 kHz the [roof](../context/MATERIAL_CHECKS.md#can-a-different-backing-recover-the-headliner-peak), [floor foam](#what-the-example-establishes) and cloth predict normal absorption of 0.40381, 0.47793 and 0.88245. Roof and door sources stop at 2000 Hz. The foam has no declared band to check. Scattering is assumed. These studies cover different assemblies and cannot establish an installed default.

#### Run the trim comparison

Use [trim_comparison.json](../../configs/materials/trim_comparison.json) to replace both seat options, headliner and carpet with [models from three separate studies](../context/MATERIAL_CHECKS.md#can-we-add-the-effects-of-changing-three-surfaces). The other five boundaries and all scattering values retain their illustrative assumptions. This profile is for a controlled comparison. The installed assemblies still need verification.

Check all nine tags with the `materials` extra. Then use the [array quickstart](../../README.md#simulate-the-configured-array) environment to write a pair of files in a fresh directory.

```bash
python -m cabinrir check-materials configs/materials/trim_comparison.json --frequencies 1500 2000 3000 4000
out=$(mktemp -d)
for name in illustrative_cabin trim_comparison; do
    python -m cabinrir simulate-early configs/vehicles/hatchback.json \
        --materials "configs/materials/$name.json" --output "$out/$name.h5" \
        --occupants --seed 19 --design-band 1500 4000 --max-order 2 --show-surfaces
done

python - "$out" <<'PY'
from pathlib import Path
import sys
import numpy as np
from cabinrir.solvers.rir_tensor import load_hdf5

def spectrum(name):
    t = load_hdf5(Path(sys.argv[1]) / f"{name}.h5")
    f = np.fft.rfftfreq(t.rirs.shape[-1], 1 / t.sample_rate_hz)
    lo, hi = t.metadata["passband_hz"]
    return np.fft.rfft(t.rirs.astype(float))[..., (lo <= f) & (f <= hi)]

x, y = spectrum("illustrative_cabin"), spectrum("trim_comparison")
print(f"Relative difference {np.linalg.norm(y - x) / np.linalg.norm(x):.2%}")
PY
```

Both runs retain 4 direct, 29 first-order and 69 second-order paths. The floor first contributes at second order. Across the eight channels the relative complex difference in the 1700–3800 Hz passband is **53.80%**. Include the transitions when checking source coverage. For example, adding 1499 Hz to the first command fails both the PET and C4 source checks even though their Miki equations still evaluate there. The profile cannot cover the CPU ray grid or the low-frequency branch of the hybrid example.

For a [comparison with measured microphone responses](../context/EARLY_WINDOWS.md#do-the-three-trim-changes-improve-the-microphone-response), keep the MPV preset and the same frequency limits for both profiles. The change in simulated pressure alone cannot establish an improvement.

#### Check a scattering fraction against paired losses

Use the `materials` extra. Supply one or more headerless UTF-8 CSVs for the same specimen, mounting and random-incidence protocol. Each row gives frequency in Hz, total absorption α and apparent specular absorption α_spec. The last column includes both absorption and scattering. Frequencies must be positive and strictly increasing within each file. Files can overlap or use different grids.

Try this synthetic example with the illustrative door panel.

```bash
out=$(mktemp -d)
printf '500,0.5,0.55\n1000,0.9,0.92\n' > "$out/loss.csv"
python -m cabinrir check-scattering configs/materials/illustrative_cabin.json \
    door_panel "$out/loss.csv" --max-specular-error 0.01
```

The profile's *s* = 0.10 passes. At 1 kHz the reading implies *s* = 0.20, but only 10% of incident energy is reflected. The difference costs 0.01 of **incident** energy. The allowed interval across both rows is [0.10, 0.12].

For a second synthetic measurement, run the following in the same shell. The expected exit status is 2. At 500 Hz the second file requires *s* ≥ 0.12 and the first requires *s* ≤ 0.12. Only 0.12 fits both, so the supplied 0.10 fails.

```bash
printf '500,0.75,0.79\n' > "$out/second.csv"
python -m cabinrir check-scattering configs/materials/illustrative_cabin.json \
    door_panel "$out/loss.csv" "$out/second.csv" --max-specular-error 0.01
```

For reflected energy *B* = 1 − α, scattered energy *D* = α_spec − α and a supplied error limit ε in [0, 1],

```text
measured specular energy = B − D
predicted specular energy = B (1 − s)
signed error = D − B s
allowed s for B > 0 = [(D − ε) / B, (D + ε) / B]
```

Intersect these intervals with the profile range [0.1, 1]. A positive error means the profile leaves too much energy in the specular direction. Enter the losses as decimal fractions with 0 ≤ α ≤ α_spec ≤ 1. The check preserves readings below the profile minimum and compares the decimal inputs before rounding ratios for display. A fully absorbing row contributes no constraint. If all rows absorb completely there is no evidence for *s*.

The report keeps each file's SHA-256 and checks every row without interpolation or averaging. `Best constant s` minimizes the largest |*D* − *B s*| across the files. The maximum of the lines ±(*D* − *B s*) reaches its minimum where it starts increasing or at the profile limit. Displayed ratios can be rounded. Only the supplied profile determines pass or fail. A miss exits with status 2 and reports the limiting rows on stderr.

Invalid losses and frequencies outside the scattering source band stop the check. Unknown bands stay unchecked. The comparison uses measured total absorption throughout. Impedance and backing bands play no role. The command leaves the profile unchanged.

Use α as the absorption input when checking the [energy split](#specular-pressure-gain-at-oblique-incidence). Supplying α_spec and then applying scattering again would remove the scattered share twice. This comparison gives no reflection phase or directional distribution. See the [separate rough-surface control](../context/MATERIAL_CHECKS.md#can-one-scattering-fraction-cover-the-band) before using chamber data.

#### Inspect one surface at normal incidence

For a pressure calculation, select a tag and supply explicit frequencies in Hz.

```bash
python -m cabinrir check-materials configs/materials/illustrative_cabin.json --response seat_leather --frequencies 500 1000 2000
```

The report lists air properties, model and backing references, mounting conditions and declared bands. The leather example combines a published facing mass with an illustrative backing. At 1 kHz the result in default air is

```text
Hz | Re Z (Pa·s/m) | Im Z (Pa·s/m) | Re R | Im R | α
1000 | 610.473815 | 4640.29847 | 0.962563508 | 0.169736879 | 0.0446608857
```

Here $Z$ is the dimensional surface impedance, $R=(Z-Z_0)/(Z+Z_0)$ is the pressure ratio and $\alpha=1-|R|^2$ is the absorbed energy fraction for the modeled termination. The sign convention is $e^{+j\omega t}$. The query preserves frequency order and checks the profile schema, the selected model and its declared model and backing bands. An unknown band stays unchecked. Ray scattering and the other tags' frequency limits are outside this query. Run the complete check above for a solver grid.

Try `--response dashboard_trim` on the same grid. The [dashboard measurement](../context/MATERIAL_CHECKS.md#dashboard-transmission-and-reflection) illustrates why a transmission loss curve alone cannot calibrate this result.

#### Check an octave or third octave

Use `--absorption-band WIDTH INCIDENCE` when a study reports a band or leaves the frequency weighting uncertain. Supply the centers in Hz. For example, reproduce the [in-car carpet comparison](../context/MATERIAL_CHECKS.md#check-the-octave-bands) and the [door chamber comparison](../context/MATERIAL_CHECKS.md#assembled-roof-doors-and-dashboard).

```bash
profile=configs/materials/illustrative_cabin.json
python -m cabinrir check-materials "$profile" --response carpet \
    --frequencies 500 1000 2000 4000 --absorption-band octave normal
python -m cabinrir check-materials "$profile" --response door_panel \
    --frequencies 500 1000 2000 --absorption-band third-octave diffuse
```

Choose `normal` for a tube, `diffuse` for isotropic incidence with local reaction or `extended-diffuse` for [supported oblique models](#diffuse-absorption-area). Each row gives α before scattering at the center and its sampled minimum and maximum. At 2 kHz the example door gives 0.116 across the third octave. The carpet varies from 0.667 to 0.956 across the octave.

In Python, `f, alpha = profile.sample_absorption_band("carpet", 2000, width="octave", incidence="normal")` returns all samples. The ideal base-two bands use 257 log-spaced points per octave or 129 per third octave, including the center and both edges at *f* × 2^(±1/2) or *f* × 2^(±1/6). [Air overrides](#replay-the-air-conditions) apply. An unsupported model or backing frequency rejects the report.

For measured bands, replace `--frequencies` with `--compare-absorption CSV` and keep `--absorption-band`. Use the [interval format](#check-normal-absorption-intervals) `Hz,alpha_min,alpha_max` with increasing band centers and dimensionless α in [0, 1]. Repeat the option for separate files. **Saved gap** gives the distance in α from the measured interval to the sampled range, positive when the model lies above it, negative below and zero for overlap or contact. With `--fixed-layers N`, **Passive gap** compares the same interval to the limits below.

For an unknown incident field, use `local-range` with the saved surface and omit `--fixed-layers`. The center column stays at normal incidence. The extrema and gap cover all angles from normal through the grazing limit under [local reaction](#specular-pressure-gain-at-oblique-incidence). With a CSV, **Minimum angle limit** gives the smallest θ in 0.01° steps for which the range over 0–θ and all sampled frequencies overlaps the interval. Zero allows normal incidence alone. `unreachable` means even 90° falls short. This assumes arbitrary nonnegative incident power weights in each band. See the [installed roof comparison](../context/MATERIAL_CHECKS.md#how-oblique-must-the-sound-reaching-the-roof-be).

Narrow resonances can fall between samples. A measured average also depends on the filter and incident spectrum. Overlap alone cannot establish a match. The pointwise options `--max-reflection-error` and `--gap-range-m` do not apply to bands. See [two nonwoven mats](../context/MATERIAL_CHECKS.md#do-the-same-mats-match-both-tube-and-chamber-readings) for an example.

##### How much of the assembly could use one material?

For `diffuse` and `extended-diffuse` measurements, **Saved area fraction** gives an upper bound across all bands in one CSV. **Fixed-layer area fraction** allows any passive load behind the specified layers. Each reports its tightest band. A limit of one leaves the area unconstrained.

Assume [independent patches with equal incident power per m²](#does-mean-thickness-preserve-absorption). If the candidate spans [*L*, *U*] over the sampled band and covers fraction *p*, allow any α in [0, 1] on the rest, independently per band. The assembly then spans [*pL*, 1 − *p*(1 − *U*)]. For a reading [*a*, *b*], require *p* ≤ *b* / *L* when *L* > *b*, or *p* ≤ (1 − *a*) / (1 − *U*) when *U* < *a*. Otherwise the band imposes no restriction. Take the smallest limit in the file.

The [dashboard and roof checks](../context/MATERIAL_CHECKS.md#how-much-lining-can-the-chamber-readings-allow) illustrate why this cannot determine the actual coverage. Check exposed areas, mounting, edge effects and field uniformity before assigning patches.

##### Bound band absorption before choosing a backing

Combine `--absorption-band` with `--fixed-layers N` to test whether a change behind the first N layers could explain a band reading. Try the [two roof cover states](../context/MATERIAL_CHECKS.md#can-a-different-backing-explain-both-roof-cover-states). Count from the [stationary resistive facing](#stationary-resistive-facing) if present, otherwise from the first porous layer. Include internal sheets and air layers.

**Sampled min** and **Sampled max** still describe the saved construction. **Passive min** and **Passive max** span the [absorption limits](../adr/0032-band-absorption-bounds.md) over the same samples, allowing a different passive load at each frequency and angle. For either diffuse mode, integrate the lower and upper limits separately with projected flux weighting. Two successive refinements of both angular integrals must agree within 10⁻⁸ at each frequency. If either limit fails to settle by 256 panels of 32 nodes, the command reports the frequency and stops.

A reading outside these limits challenges the fixed layers under the assumed field and frequency grid. Overlap does not verify any particular backing. To test [one cavity depth](#can-one-rear-gap-explain-the-whole-sweep), use a pointwise sweep and `--gap-range-m`. No phase is inferred from a band coefficient.

#### Check normal absorption intervals

**Use absorption to rule out a model when phase is missing.** For example, compare the saved C4 carpet to the [direct mounting in Figure 7e](../context/MATERIAL_CHECKS.md#compressed-carpets-with-and-without-a-rear-cavity). These intervals allow ±0.02 for reading the plot. The example uses illustrative air. Install the `materials` extra and run from the repository root.

```sh
data=$(mktemp -d)
python scripts/check_material_evidence.py --export-carpets "$data/carpets"
sample="$data/carpets/flush/C4"
python -m cabinrir check-materials "$sample.json" \
    --response carpet --compare-absorption "$sample.csv" --air 1.204 343 --fixed-layers 1
```

Keep the exact header `Hz,alpha_min,alpha_max`. It prevents accidental use of this file in the headerless impedance reader. Supply at least one **point frequency** in Hz, strictly increasing, and two finite fractions with 0 ≤ *a* ≤ *b* ≤ 1. Repeat a value in both columns for an exact reading. Use normal-incidence measurements on the same exposed face and mounting. Exclude octave averages, diffuse-field measurements and transmission losses. The report includes the file SHA-256 and checks the model and backing bands before scattering.

For absorption in [*a*, *b*], the pressure reflection magnitude lies in [√(1 − *b*), √(1 − *a*)]. The distance of the predicted magnitude to that interval is the smallest complex reflection error over all possible measured phases. Take the largest such distance across frequencies. At 4 kHz C4 predicts 0.46586 against an upper magnitude of 0.4, so even the most favorable phase leaves an error of at least 0.06586.

With `--fixed-layers N`, also check [any passive rear load](#can-changing-the-backing-explain-the-sweep). For a disk of possible front reflections with center *C* and radius *r*, the allowed magnitudes range from max(0, |*C*| − *r*) to |*C*| + *r*. Report the gap between the two intervals, treating gaps up to 10⁻¹² as zero. A different load may be needed at each frequency. To test one cavity across the band, [specify the range of rear gaps](#can-one-rear-gap-explain-the-whole-sweep).

Add `--max-reflection-error 0.05` to reject the **saved model** in this example, even though the free backing gives a zero lower bound. A bound above the limit by more than 16 times float64 machine epsilon sends the report to standard error and exits with status 2. Otherwise the limit remains possible. [One tube repeat](../context/TUBE_IMPEDANCE.md#what-can-absorption-alone-rule-out) shows why a complex measurement can still reject the model. Only complex sweeps support phase corrections and angular checks. The command never fits or exports impedance from absorption.

#### Compare a profile with a local sweep

Use one set of conditions and limits per command. **Recheck older runs** that repeated a setting such as `--air`, `--front-air-m`, `--plane-tolerance-m` or `--max-reflection-error`. Before [#432](https://github.com/KasenDing/CabinRIR/issues/432) only the last value took effect. This could [change the decision for a measured assembly](../context/TUBE_IMPEDANCE.md#does-moving-the-plane-change-the-repeat-check). Run each alternative separately. You can still supply multiple files using `--compare-impedance`, `--compare-absorption` or the fitter's `--repeat`.

To test an existing model **without fitting**, use the `materials` extra. Supply one UTF-8 CSV row per measured point, with no header or blank rows. The default columns are frequency in Hz, resistance and reactance in Pa·s/m. For example, save these three synthetic resistor readings as `sweep.csv`.

```text
500,375,0
1000,375,0
2000,375,0
```

```bash
python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
    --response dashboard_trim --compare-impedance sweep.csv --air 1.204 343
```

The example compares a constant 375 Pa·s/m with the illustrative dashboard resistance of 30,000 Pa·s/m. The peak impedance difference is 29,625 Pa·s/m. The first tied frequency is 500 Hz. Supply at least one point, positive and strictly increasing frequencies, finite values and strictly positive resistance. A [passive fit](#fit-a-complex-impedance-sweep) requires at least three points.

Use the measured air density and sound speed for `--air` (kg/m³ and m/s). They set the reference impedance for both curves and the air supplied to the model. Other [air properties](#replay-the-air-conditions) retain their defaults unless you add `--air-transport`. Check the [input units](#read-an-air-normalized-sweep), phase convention and reference plane [above](#fit-a-complex-impedance-sweep). Check that the measured specimen, exposed face and backing match the selected model. Keep the measurement notes with the original file.

The [report](../../src/cabinrir/materials/_report.py) fingerprints the exact input bytes with SHA-256 and evaluates every supplied frequency without interpolation. The source and backing checks still apply. Each row has equal weight even on an irregular grid. Read the RMS, peak and first peak frequency of three pointwise absolute differences.

- **Impedance** measures the complex difference in Pa·s/m.
- **Pressure reflection** retains both phase and magnitude. Reversing the sign of reactance conjugates the reflection and can leave a large error.
- **Unreflected fraction** compares $1-|R|^2$. Conjugation leaves this unchanged. In a transmitting assembly this fraction can include transmitted power as well as dissipated power.

By default the command reports differences without a pass criterion. The [tube comparison](../context/TUBE_IMPEDANCE.md#check-the-backing-with-the-same-fitted-model) demonstrates the effect of changing just the backing while retaining the fitted model.

##### Check a saved model against a reflection limit

Choose the limit before inspecting the sweep. Add `--max-reflection-error B` to the comparison above to require a peak $|\Delta R| \le B$ at normal incidence. Use a finite positive number. The limit applies to the complete saved model before scattering, even when the report also analyzes a facing or an alternative backing.

**Supply `--air RHO0 C0` whenever using a limit**, including for dimensional impedance. For scripts that previously relied on the default, add `--air 1.204 343` to reproduce that assumption. Inspecting dimensional data without a limit still uses those defaults when omitted. Use all air properties printed in the report to replay a decision near the threshold.

Add `--all-angles` to check the peak over $0 < \cos\theta \le 1$ at every measured frequency. Both predictions use [local reaction](#check-a-fit-at-oblique-incidence) with the normal impedance at the specimen face. The three error rows remain at normal incidence. The extra line reports the angular peak, frequency and incidence cosine. Omit the limit to inspect this peak without rejecting the model.

If the peak exceeds the limit, the command sends the full report to standard error and exits with status 2. Neither file changes. [Try the same saved profile on a repeat sweep](../context/TUBE_IMPEDANCE.md#check-a-saved-profile-on-a-repeat) before deciding whether to fit a new one.

##### Check several files against one profile

Repeat `--compare-impedance CSV` for each [complex sweep](../context/TUBE_IMPEDANCE.md#check-both-repeats-in-one-command), or repeat `--compare-absorption CSV` for [absorption intervals](#check-normal-absorption-intervals). Use only one input format and one set of air, plane and limit options per command. Each file uses its own frequency grid within the model and source bands.

Use an [acquisition log](#match-sweeps-to-acquisition-records) to verify the comparison inputs. The log can cover new measurements. Check their setup against the model source separately. A malformed log or incorrect row count stops the batch before scoring. A mismatched file gets a diagnostic and no score. Other files still run.

The command checks every file in order against the same saved surface. Each scored file has its own path, digest and result. If any file is missing, invalid, mismatched or over the limit, the whole batch report goes to standard error with exit status 2. Otherwise the report goes to standard output. With absorption alone, a small lower bound still leaves the phase unknown.

**Recheck older results** if a command before [#393](https://github.com/KasenDing/CabinRIR/issues/393) repeated either option. It checked only the last file. Single-file checks are unaffected. To compare the observations with each other on a common grid and reject identical copies, use [`compare-sweeps`](#compare-sweeps-before-fitting).

##### How much does the reference plane matter?

For a normal plane wave in lossless air, add `--plane-tolerance-m E --air RHO0 C0` to `check-materials --response TAG --compare-impedance CSV`. Use a finite nonnegative bound *E* in meters on the **residual** error in the reported reference plane. First remove any [known front air path](#move-a-known-upstream-reference-plane-to-the-face). If the instrument already reports the specimen face, leave `--front-air-m` at zero. Use a tolerance supported by the measurement setup, or label it as a sensitivity test.

With a positive tolerance, **the worst peak** over −*E* to +*E* determines whether `--max-reflection-error` passes. A failure means at least one allowed shift exceeds the limit. The nominal errors, facing and rigid gap checks stay at the reported plane. [Fixed layers](#can-changing-the-backing-explain-the-sweep) also give a separate bound for passive backings. Zero leaves the original result unchanged. Run `--all-angles` separately.

Could **one shift** bring the entire sweep within the limit? The last diagnostic bounds the smallest possible peak. A lower bound above the limit rules out every shift. A tested peak within the limit shows one possible shift. Otherwise the result is inconclusive. Each CSV gets its own check. The tested shift does not establish the actual probe position or change the profile.

At frequency *f*, a positive shift *d* multiplies the measured pressure reflection by $\exp(+j4\pi f d/c_0)$, as when removing a front air path. Let $a,b$ be the measured and predicted magnitudes and $\phi$ their smaller phase separation in radians. The largest reachable separation is $\theta = \min(\pi, \phi + 4\pi f E/c_0)$. The [maximum absolute error](../../src/cabinrir/materials/_reflection.py) is

$$
\sqrt{(a-b)^2 + 4ab\sin^2(\theta/2)}.
$$

Opposite phases can occur **inside** the interval. Taking the largest error over frequencies gives the exact worst peak. For the best peak, each frequency may prefer a different shift. On an interval of half-width *w*, take $\phi$ at its center and use $\theta = \max(0, \phi - 4\pi f w/c_0)$ above. The largest of these minima is a lower bound. The search bisects the most promising interval first and tests common shifts at endpoints and centers. It targets a bound width of $10^{-7}$ in absolute reflection error. Long sweeps or many phase wraps can leave wider bounds. [Try it on a repeat](../context/TUBE_IMPEDANCE.md#can-reference-plane-error-change-the-decision).

##### Can changing the backing explain the sweep?

Before choosing an air gap or fitting a support, add `--fixed-layers N` to the [sweep comparison](#compare-a-profile-with-a-local-sweep). It asks how closely **any passive load** could match the measurement behind the first N layers. The original model and its three error rows stay unchanged.

Use the `materials` extra to compare the [four-layer roof](../context/MATERIAL_CHECKS.md#can-a-different-backing-recover-the-headliner-peak) with [two in-car readings from Aretz, Fig. 9.11](../context/MATERIAL_CHECKS.md#can-one-moving-sheet-explain-both-roof-readings). Keep the blanket and screen fixed. Put both approximate normalized impedances in **one CSV** so both frequencies share one reference plane.

```sh
d=$(mktemp -d)
printf '1000,3.4,-4.4\n2000,0.6,-2.4\n' > "$d/roof.csv"
python -m cabinrir check-materials configs/examples/layered_headliner.json \
    --response headliner --compare-impedance "$d/roof.csv" --normalized \
    --air 1.204 343 --fixed-layers 2 --plane-tolerance-m 0.001
```

At the nominal plane, independent passive loads can match both magnitudes. The minimum complex reflection error at 2 kHz is about 0.172. Read **Passive load | Shared shift** for the best peak error across both frequencies. Allowing ±1 mm gives 0.112. With ±2 mm it falls to 0.052. These are sensitivity tests across different assemblies. The actual offset and measurement uncertainty are unknown.

With a positive [plane tolerance](#how-much-does-the-reference-plane-matter), the search above measures distance to each disk center, subtracts that disk's radius and clips at zero before taking the largest error. Each frequency can use its own passive load. Even zero error cannot establish one causal backing. Only the **worst** peak of the saved model controls acceptance.

- **Count from the cabin.** A single Miki, JCA or JCAL layer takes `1`. For a `porous_stack`, count every entry in `layers`, including air and sheets. The unknown load replaces everything after entry N, including any rear gap and termination. A final mass sheet shifts reactance and lossless air rotates reflection. Both preserve the set of passive loads at each frequency. A final resistive screen raises the minimum load resistance by *R*ₛ. For a [stationary screen](#stationary-resistive-facing) count the facing first. To hold the backing fixed instead, [check the required facing](#can-changing-the-facing-alone-explain-a-measurement).
- **Read the first two rows in pressure units relative to the incident wave.** For each frequency, the [allowed reflections form a disk](../context/MATERIAL_CHECKS.md#can-a-different-backing-recover-the-headliner-peak) with center C and radius r. The complex error floor is max(0, |R − C| − r). Discarding phase gives max(0, ||R| − |C|| − r).
- **Check the third row before adjusting a rear gap.** For lossless air of depth *h* against a rigid wall, the normalized load −*j* cot(2π*f h* / *c*₀) covers the imaginary axis and the rigid limit over half a wavelength. The front reflection traces the disk boundary. The shortest distance is ||R − C| − r|, positive even for a target strictly inside the disk. Try the [installed roof and floor readings](../context/MATERIAL_CHECKS.md#can-a-rear-air-gap-explain-the-installed-readings). Each frequency can choose a different depth. Zero error leaves open whether a single depth works across the band.
- **Keep the original sweep conventions.** All three rows use normal incidence at the nominal corrected face, including with `--all-angles` or `--plane-tolerance-m`. A rear cavity changes the load behind the layer. A front air correction changes the reference plane. The count, RMS and first peak use distances above 10⁻¹², with smaller distances and ties at that threshold set to zero. A dash means no point exceeds this numerical threshold. The [shared rear gap](#can-one-rear-gap-explain-the-whole-sweep) also uses the nominal plane.

The [tube check on stack 41](../context/TUBE_IMPEDANCE.md#can-a-passive-backing-rescue-the-reversed-order) tests two front layers against the same target. The [in-car roof check](../context/MATERIAL_CHECKS.md#can-one-moving-sheet-explain-both-roof-readings) uses two frequencies to test one sheet and cavity even when the sheet mass is unknown.

**Check where the phase came from.** For an installed roof, keep the original pressure and normal particle velocity at each marked site. In the Škoda Octavia study by C. Huszty, G. Firtha and F. Izsák (2023), [*Symplectic time-domain finite element method (STD-FEM) extended with wave propagation in porous materials for automotive interior acoustic modeling*](https://doi.org/10.1088/1742-6596/2677/1/012010), the authors measured both quantities. They then averaged diffuse absorption across sites and reconstructed phase for a representative admittance ([§3.2.3, Fig. 3 and Eqs. 10–13](https://real.mtak.hu/225385/1/Huszty_2023_J._Phys.__Conf._Ser._2677_012010.pdf#page=8)). That reconstruction cannot independently verify the complex reflection at one site.

##### Can one rear gap explain the whole sweep?

Add `--gap-range-m MIN MAX` to a comparison with `--fixed-layers N`. Keep the first N layers fixed and replace everything behind them with lossless air against a rigid wall. Give nonnegative depths in metres. Use equal endpoints to check one known depth. If the last retained layer is air, the requested depth adds to it. A retained sheet stays in front of the new gap.

Deliberately compare the **flush** C4 model with [C4 over 30 mm of air](../context/MATERIAL_CHECKS.md#can-one-cavity-match-the-four-carpet-readings). Can changing just the gap explain the difference? Keep the illustrative air, thickness and resistivity fixed. Allow ±0.02 on each absorption reading.

```sh
data=$(mktemp -d)
python scripts/check_material_evidence.py --export-carpets "$data/carpets"
python -m cabinrir check-materials "$data/carpets/flush/C4.json" \
    --response carpet --compare-absorption "$data/carpets/gap-30mm/C4.csv" --air 1.204 343 \
    --fixed-layers 1 --gap-range-m 0 0.343
```

The saved flush model misses by about 0.54627 in reflection magnitude. An independent load can match each frequency. The new line gives a lower bound of about 0.02663088 on the best shared peak error. A trial depth near 0.026029 m gives a peak distance to the magnitude intervals of 0.02663089. With `--gap-range-m 0.03 0.03` the reported mounting gives 0.11623. These figures compare a forward model to intervals with unknown phase. A smaller discrepancy cannot establish the depth of a real cavity.

For [complex measurements](../context/TUBE_IMPEDANCE.md#does-one-cavity-explain-the-measured-complex-reflection), use the same options with `--compare-impedance`. The error is then |*R*(*h*) − *R*measured|. In both modes the [depth search](../adr/0027-shared-rear-gap.md#numerical-check) checks normal incidence at the nominal corrected face. Each file uses one depth for all its frequencies. The bracket width is at most 10⁻⁷ in pressure ratio. Measurement uncertainty is separate. As with the per-frequency checks, `--max-reflection-error` still tests the **saved model**. No layer, air gap or fitted parameter is written to the profile.

##### Can changing the facing alone explain a measurement?

For a `limp_membrane`, `permeable_facing` or `resistive_facing`, the comparison also reports the impedance that the sheet would need at the same normal velocity. Subtract the **bare backing** from the measured assembly at each frequency. The two rows show the minimum real and imaginary parts separately, with the first frequency attaining each minimum. A whole-assembly fit has no separate backing to subtract.

Try this synthetic sweep with the illustrative leather seat.

```bash
d=$(mktemp -d)
printf '500,600,-650\n1000,400,0\n' > "$d/covered.csv"
python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
    --response seat_leather --compare-impedance "$d/covered.csv" --air 1.204 343
```

- **Resistance** reaches −210.47 Pa·s/m at 1 kHz. A passive sheet in series cannot subtract resistance from the specified backing.
- **Reactance** reaches −302.44 Pa·s/m at 500 Hz. All three sheet laws add zero or positive reactance under exp(+*jωt*). Other passive loads, including a compliance, can have negative reactance.

Both measured resistances are positive. The contradiction concerns the assumed assembly. Check the reference plane, air and backing, including changes in compression when fitting the cover. Compare small differences with measurement uncertainty and numerical precision. Positive minima alone cannot establish that one sheet model explains the whole sweep. The report neither fits a sheet nor changes the command's success criteria.

##### Read an air-normalized sweep

**Check the instrument's export setting.** Both commands read dimensional *Z* in Pa·s/m by default. If the file contains *Z* / *Z*₀, supply `--normalized --air RHO0 C0`. The reader multiplies both real and imaginary columns by *Z*₀ = ρ₀*c*₀ exactly once. Confirm that the instrument used this same reference impedance. Convert admittance separately. Use the same units for the primary and `--repeat` files. Omit the flag if you already converted the data to SI. The option leaves the exp(+*jωt*) sign and the reference plane unchanged.

For example, with ρ₀ = 1.25 kg/m³ and *c*₀ = 300 m/s, a synthetic row `1000,1,-0.5` represents (375 − 187.5*j*) Pa·s/m. To check it without fitting, run

```sh
printf '1000,1,-0.5\n' > normalized.csv
python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
    --response dashboard_trim --compare-impedance normalized.csv --normalized --air 1.25 300
```

For a complete sweep, add the same flag to [`fit-impedance`](#save-a-fitted-profile-from-a-csv) and to any later comparison using the normalized file. The fitted source records the input units, scale and original CSV digests. The model and impedance differences remain in SI units.

A small fitting error cannot verify the units. Sample the [synthetic fabric seat](#31-reproduce-the-fabric-seat-example) every 100 Hz from 200 through 3500 Hz in default air. With an error budget of 0.05, fitting its correctly scaled sweep gives α ≈ 0.938 at 1 kHz. Treating the normalized columns as Pa·s/m also passes the sampled checks but gives α ≈ 0.014. No magnitude threshold can reliably choose the scale.

##### Read a complex pressure reflection sweep

Use `--reflection --air RHO0 C0` for headerless `Hz, Re R, Im R` rows. Here *R* is reflected pressure divided by incident pressure at normal incidence, with exp(+*jωt*). Supply both signed components. Absorption, power reflection and magnitude alone lack the phase.

```sh
printf '1000,0.2,0.4\n' > reflection.csv
python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
    --response dashboard_trim --compare-impedance reflection.csv --reflection --air 1.25 300
```

The reader converts *Z* = ρ₀*c*₀ (1 + *R*) / (1 − *R*) at the CSV plane before any [front air correction](#move-a-known-upstream-reference-plane-to-the-face). The example gives (375 + 375*j*) Pa·s/m. *R* = 0 is a matched load. Negative real parts are valid. The input must satisfy |*R*| < 1 because the fitter requires finite, strictly positive resistance. Investigate rejected rows and the instrument's usable band before fitting. The reader never clips them.

For `fit-impedance`, the same flag applies to the primary file and any [repeat](#check-a-second-measurement-before-export). Choose only one input format per command. The report and fitted source record the pressure convention, reference impedance and digests of the original CSV bytes.

##### Read paired pressure and velocity

Use `--pressure-velocity --air RHO0 C0` for headerless `Hz, Re p, Im p, Re u, Im u` rows. Supply calibrated complex pressure *p* (Pa) and normal particle velocity *u* (m/s) at the same point with a common clock and phase reference. Velocity is positive **into the material**. Use exp(+*jωt*). The reader computes *Z* = *p* / *u* before any [front air correction](#move-a-known-upstream-reference-plane-to-the-face). It rejects nonfinite channels, zero velocity and nonfinite impedance or nonpositive resistance. The report and fitted source identify the original CSV bytes.

The reader also checks for positive active intensity into the material, Re(*p* conj(*u*)) > 0. Division alone can round the real part of a purely reactive impedance above zero. Check channel alignment, probe orientation and signal quality near velocity nodes. In a car, nearby reflections or oblique incidence can change the ratio. Establish that it represents a normal-incidence boundary before fitting. A [reference sample in the footwell](../context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car) can help detect a setup problem.

**Synthetic timing check.** In Bash with `calibration` installed, fit the first run with a [free-field reference](#check-a-free-field-reference) and check the second. Log only the two [material runs](#match-sweeps-to-acquisition-records). The [headliner file](../../configs/examples/layered_headliner.json) supplies the tag and assumed scattering. The synthetic load replaces the entire stack.

```bash
d=$(mktemp -d)
python - "$d" <<'PY'
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
f = np.arange(500, 4001, 500)
p = np.exp(-2j * np.pi * f * 0.0003)
kd = 2 * np.pi * f * 0.26 / 340
u = p * (1 + 1 / (1j * kd)) / 408
rows = np.column_stack((f, p.real, p.imag, u.real, u.imag))
np.savetxt(folder / "free.csv", rows, delimiter=",")
for name, resistance, lag in [("first", 408, 0), ("second", 410, 0), ("late", 408, 1/48000)]:
    u = p / resistance * np.exp(-2j * np.pi * f * lag)
    rows = np.column_stack((f, p.real, p.imag, u.real, u.imag))
    np.savetxt(folder / f"{name}.csv", rows, delimiter=",")
with (folder / "runs.csv").open("x", encoding="utf-8") as log:
    print("run,specimen,mounting,site,setup,sha256", file=log)
    for name in ("first", "second"):
        digest = sha256((folder / f"{name}.csv").read_bytes()).hexdigest()
        print(f"{name},control,fixed,center,probe1,{digest}", file=log)
PY
pair=(--pressure-velocity --air 1.2 340 --max-reflection-error 0.10)
python -m cabinrir compare-sweeps "$d/first.csv" "$d/second.csv" \
    "${pair[@]}" --acquisition-log "$d/runs.csv"
fit=(configs/examples/layered_headliner.json headliner "$d/first.csv" --repeat "$d/second.csv"
    "${pair[@]}" --acquisition-log "$d/runs.csv" --probe-reference "$d/free.csv" 0.26 0.10
    --source-id control --kind illustrative --reference "Synthetic paired channels"
    --conditions "Matched load at the face, normal incidence")
python -m cabinrir fit-impedance "${fit[@]}" --output "$d/control.json"
python -m cabinrir fit-impedance "${fit[@]}" --verify "$d/control.json"
python -m cabinrir check-materials "$d/control.json" --response headliner \
    --compare-impedance "$d/first.csv" --compare-impedance "$d/second.csv" \
    "${pair[@]}" --acquisition-log "$d/runs.csv"
```

Expect `Fit replay matched` and two comparisons. The JSON contains only the headliner zone. The second resistance differs by 2 Pa·s/m, giving a peak reflection error of 2/818 ≈ 0.002445. Two different failures give exit status 2.

- **File mismatch.** Rerun only `compare-sweeps` with `late.csv` in place of `second.csv`. Expect `does not match acquisition second` before scoring. Keep the log intact.
- **Timing error.** Compare these synthetic files separately in the same shell. Expect `No common response can meet the limit`.

```bash
python -m cabinrir compare-sweeps "$d/first.csv" "$d/late.csv" "${pair[@]}"
```

Only velocity is delayed, by one sample at 48 kHz. The apparent reflection is *j* tan(π*f*/48000). At 4 kHz its magnitude reaches 0.26795. The lower bound of 0.13397 rules out a shared response within 0.10. Check timing before changing the material.

Changing the common drive can alter both channels without changing their ratio. The [repeat check](#check-a-second-measurement-before-export) compares that ratio before any front air correction. A shared timing error can pass this check. Give both `first` and `second` a velocity lag of `1/48000` in the example and run just the comparison. The lower bound is only 0.00131 even though the matched load still gives |*R*| = 0.26795 at 4 kHz.

##### Check a free-field reference

Before measuring trim, record the [same five columns](#read-paired-pressure-and-velocity) on axis in free air with the same channels and timing. Take velocity **positive away from the source**. Give the distance *d* from the acoustic center to the probe in meters. A source 0.270 m above a plane and a probe 0.010 m above it on the same normal are 0.260 m apart. Remove the reflecting plane for the reference.

With the `materials` extra, try this synthetic outgoing monopole with a one-sample velocity lag at 48 kHz.

```bash
d=$(mktemp -d)
python - "$d/reference.csv" <<'PY'
import sys
import numpy as np

f = np.arange(500, 4001, 500)
kd = 2 * np.pi * f * 0.26 / 340
p = np.exp(-1j * kd) / 0.26
u = p * (1 + 1 / (1j * kd)) / 408 * np.exp(-2j * np.pi * f / 48000)
np.savetxt(sys.argv[1], np.column_stack((f, p.real, p.imag, u.real, u.imag)), delimiter=",")
PY
python -m cabinrir check-probe "$d/reference.csv" --distance-m 0.26 --air 1.2 340
```

For exp(+*jωt*) and *k* = 2π*f*/*c*, [Meng and Fernandez, Eq. 3](https://www.microflown.com/assets/uploads/Publications/Euronoise_2021_Round-robin-study-of-a-reference-sample-pu-insitu-absorption.pdf#page=2) give the reference ratio `C = (p/u) (1 + 1/(jkd)) / (ρc)`. Ideal channels give 1. The report shows the input SHA-256, complex *C*, gain 20 log₁₀|*C*|, phase and deviation |*C* − 1|. At 4 kHz the lag gives 0 dB, +30° and a deviation of 0.517638. Reversed polarity gives a deviation of 2 for otherwise ideal channels.

Add `--max-deviation 0.10` to reject this example. Above the supplied limit the report goes to standard error and the command exits with status 2. Choose a limit for your setup. Reflections, alignment and spacing errors can also shift *C*. The check leaves the channels and fits unchanged. Test the [same reference sample near the site](../context/MATERIAL_CHECKS.md#what-varies-between-measurements-in-a-car) separately.

**Check the reference during export.** In the [paired-channel example](#read-paired-pressure-and-velocity), `--probe-reference CSV DISTANCE_M MAX_DEVIATION` runs the same test before fitting. The reference must include every sweep frequency exactly. All its rows must pass, including any extra frequencies. Use the same air and probe settings. The source-to-probe distance is independent of `--front-air-m`. This option never rescales the measurements.

List only material runs in the [acquisition log](#match-sweeps-to-acquisition-records). The reader rejects a sweep that reproduces the reference *p/u* at every point within the [repeat tolerance](#check-a-second-measurement-before-export), even after a common drive change. The fitted source stores the reference digest, distance, limit and peak with its frequency. Supply the same option and file for [replay](#replay-a-fitted-profile).

To see why the two limits differ, halve *u* in both the free-field and material files. The apparent loads become 816 and 820 Pa·s/m. The repeat still fits within 0.0022 in reflection, but the reference gives |*C* − 1| = 1 and blocks export at 0.10. These example limits do not establish instrument accuracy.

##### Check a nearby source before fitting

A point source on the surface normal still illuminates the plane at many angles. [Try two probe heights on the same material](../context/MATERIAL_CHECKS.md#how-do-source-and-probe-heights-affect-reflection) before treating a change in *p/u* as a change in the trim. The [offline script](../../scripts/archive/check_surface_probe.py) predicts both channels from a known profile. It leaves the CSV reader and fits unchanged.

<details>
<summary>How the forward calculation and the two reflection estimates differ</summary>

Use a monopole at height *H* and a probe at *h* on the same normal above an infinite locally reacting plane. Measure both distances from the face into the air, including for a roof. Let *k* = 2π*f*/*c*₀, *y* = *Z*₀/*Z* and *q* = *Z*₀*u*, with velocity positive toward the face. For exp(+*jωt*), *q* = (∂*p*/∂*h*)/(*jk*). Take unit source strength and define

```text
s = H − h                  L = H + h
G(d) = exp(−jkd)/(4πd)     a(d) = 1 + 1/(jkd)
(p, q) = G(s) (1, a(s)) + (pᵣ, qᵣ)
```

In the angular spectrum let *w* be the outward vertical wavenumber divided by *k* for a reflected mode. The condition *q* = *yp* at the face gives *R(w)* = (*w* − *y*)/(*w* + *y*). On axis the reflected field integrates the evanescent (−*j*∞ to 0) and propagating (0 to 1) parts of the monopole spectrum.

```text
(pᵣ, qᵣ) = −jk/(4π) ∫[−j∞,0,1] exp(−jkLw) (1, −w) R(w) dw
         = G(L) ∫[0,∞] exp(−t) (1, −w) R(w) dt,   w = 1 − jt/(kL)
```

The pole at −*y* lies to the left of the contour for positive conductance. The exponential decays below the real axis, so we can move the vertical leg to end at 1. The rigid limit has *R(w)* = 1. Integrate to *t* = 64, subdividing near the pole and where the exponential decays rapidly. Reject either estimate if 16 and 32 Gauss–Legendre nodes per panel disagree by more than 10⁻¹⁰ in absolute value.

Compare two interpretations of the **same total field** with the normal plane-wave target *R*(1).

```text
Plane    exp(2jkh) (p − q)/(p + q)
Image    G(s)/G(L) · (a(s)p − q)/(a(L)p + q)
```

The first removes a plane-wave air path. The second solves for the ratio of a single image strength to the source strength, allowing spherical spreading and near-field velocity on both paths. See [Tijs (2013), Eqs. 2-19 to 2-22](https://ris.utwente.nl/ws/portalfiles/portal/6033048/thesis_E_Tijs.pdf#page=40). The image is exact for a rigid plane. Even a normal match (*y* = 1) reflects other modes at finite range. See also the [time-domain resistive reference](wave_grid.md#finite-distance-reference).

The [tests](../../tests/test_surface_probe.py) integrate the original two legs separately, pass the synthesized channels through the paired CSV reader and solve the two-source system independently.

</details>

##### Read a two-microphone tube transfer

Use `--tube-transfer-m S D --air RHO0 C0` for headerless `Hz, Re H, Im H` rows. Supply the **calibrated complex pressure ratio H = p_near / p_far** with exp(+*jωt*). Measure both distances along the tube toward the source, in metres. The near microphone is *D* from the specimen face and the far microphone is *D + S* from it. A valid |*H*| can exceed one.

```sh
# Synthetic matched load at 1500 Hz. The microphones are a quarter wavelength apart.
printf '1500,0,-1\n' > transfer.csv
python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
    --response dashboard_trim --compare-impedance transfer.csv \
    --tube-transfer-m 0.05 0.075 --air 1.25 300
```

The example gives *Z* = 375 Pa·s/m. Use the same option for `compare-sweeps` or `fit-impedance`, including repeats. The geometry applies to every input file. The reader already removes *D* using the [front air correction](#move-a-known-upstream-reference-plane-to-the-face). Combining this format with `--front-air-m` would move the reference plane twice. If the instrument already reports *R* at the face, use [`--reflection`](#read-a-complex-pressure-reflection-sweep) instead.

For a plane wave in uniform lossless air with no mean flow, set θ = 2π*f S* / *c*₀. With axial velocity positive toward the sample, pressure propagation gives

```text
p_far = p_near cos θ + j Z₀ u_near sin θ
Z_near / Z₀ = j H sin θ / (1 − H cos θ)
```

See [Chung and Blaser (1980)](https://doi.org/10.1121/1.384778) for the transfer method and [Bodén and Åbom (1986)](https://doi.org/10.1121/1.393542) for error sensitivity. CabinRIR accepts **0.05 < f S / c₀ < 0.4** to stay away from coincident and half-wavelength phases. It excludes values within four relative machine epsilons of each endpoint to account for rounding. Check the tube's own usable band, higher modes, losses, microphone calibration and coherence separately. An [open tube pressed against a seat](https://github.com/KasenDing/CabinRIR/issues/4#issuecomment-8266232283) can also leak. Ordinary cabin microphone pairs do not establish a plane wave.

In this band the sign of resistance is the sign of −Im *H*. The reader requires −Im *H* > 16 ε (1 + |*H*|²), with ε the float64 machine epsilon. This numerical check rejects unresolved power near pressure nodes. A reversed passive ratio also fails. Check the channel order and time convention before processing. As with paired pressure and velocity, changing the common drive alone cannot establish an independent repeat.

See the [90 tube records](../context/TUBE_IMPEDANCE.md#which-microphone-is-closest-to-the-sample) for the effect of choosing the wrong reference distance and the [offline recovery tests](../../tests/test_tube_transfer.py) for an independent wave construction.

##### Move a known upstream reference plane to the face

Check the instrument export first. **If it already reports impedance at the specimen face, omit this option.** If the CSV instead gives pressure divided by axial velocity at a plane a known distance *d* upstream of the face, supply `--front-air-m D` and the measurement `--air`. Measure *d* in metres toward the source, leaving velocity positive into the specimen. The distance describes the **output reference plane**. It can differ from the physical microphone position.

```sh
python -m cabinrir check-materials configs/materials/illustrative_cabin.json \
    --response headliner --compare-impedance upstream.csv \
    --front-air-m 0.005 --air 1.204 343
```

Use only for a plane wave at normal incidence in uniform lossless air. With exp(+jωt), the pressure reflection at the face is *R*ₚ exp(+2j*kd*), where *R*ₚ is the reflection at the upstream plane and *k* = 2π*f* / *c*₀. The code transfers pressure and velocity together. With *z* = *Z*ₚ / *Z*₀, the normalized face impedance is

```text
(z cos(kd) − j sin(kd)) / (cos(kd) − j z sin(kd)).
```

The same option works with `fit-impedance`, including `--normalized` and a repeat taken at the same plane. Both input files retain their original digests. The report and saved source record any nonzero correction. The backing and any cavity **behind** the specimen stay in the assembly. Do not infer *d* from the fit, apply a second correction, or use this transfer for a diffuse field, lossy guide or unknown installation.

**Phase check.** Take the 305 rigid-backed specimen 4 rows from the [tube comparison](../context/TUBE_IMPEDANCE.md#specimens-and-conventions) as a reference with its assumed air. Introduce a **synthetic** 5 mm upstream path by multiplying each pressure reflection by exp(−2j*kd*), then convert back to impedance. This leaves absorption unchanged to 10⁻¹² but changes complex reflection by up to 0.206326. With up to eight branches and a 0.15 budget, fitting the displaced data directly gives a withheld peak of 0.040897 at that plane. Compared with the original held-out face values the peak rises to 0.224299 at 1943.372 Hz. Removing the 5 mm before fitting restores the original face error of 0.058174. The original measurement plane remains unconfirmed.

#### What the example establishes

The [passenger-car measurements](../context/MATERIAL_CHECKS.md#passenger-car-floor-and-roof-measurements) show why the floor and roof still need installation data. Near 1 kHz the illustrative floor absorbs more and the roof less than the reported in-car octave readings. In a separate car the headliner reactance changes sign between the probe and the tube. Keep the measured mounting and phase with each surface.

The [A1 and B1 automotive trim fits](../context/MATERIAL_CHECKS.md#two-commercial-automotive-trims) provide two additional rigid-backed JCA checks. A separate chamber measurement tests the A1 diffuse-field estimate. Doubling A1 thickness raises the reported tube absorption near 4 kHz while the frozen fit predicts a decrease. In a separate [two-layer test](../context/TUBE_IMPEDANCE.md#can-the-fitted-layers-predict-a-stack), the layer order affects the reflection prediction far more than the discrete approximation. Keep the mounting and frequency limits with each specimen.

The example combines published layer inputs and facing mass with synthetic trim. All absorption values below are **new rigid-backed calculations** at normal incidence using the air in Section 3.2.

| Input | Evidence and assumptions |
| :--- | :--- |
| Headliner | [Yang et al., Table 1, sample 12](https://pmc.ncbi.nlm.nih.gov/articles/PMC7569921/#polymers-12-02098-t001) measured a 14.27 mm polyester panel with σ = 14,989 ± 285 Pa·s/m². The example uses the central value. Its 1 kHz prediction is α ≈ 0.165. The study used an anechoic termination for its tube experiment. The headliner placement here is illustrative. The [9 mm PET roof](../context/MATERIAL_CHECKS.md#a-pet-board-under-a-double-roof) uses a different board and six controlled rear gaps. Its 120 mm effective cavity estimate applies to a tractor with HVAC equipment in the roof. |
| Floor | [Cai et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC13514224/#materials-19-03490-t001) gives a consistent set of five JCA inputs for a 30 mm polyurethane layer in a commercial cab study. The standalone foam predicts α ≈ 0.478 at 1 kHz. The study's composite experiment also included a resonator. Its damping loss factor is a separate quantity from scattering. |
| Seat facing | [Li et al., Table 2](../context/MATERIAL_CHECKS.md#automotive-synthetic-leather) measured 0.765 kg/m² for a complete PVC synthetic leather. The illustrative membrane and cushion give α ≈ 0.045 at 1 kHz. Only the mass comes from this study. |
| Scattering | [Pinardi et al., Section VI.A](https://doi.org/10.1109/I3DA48870.2021.9610977) assumed *s* = 0.10 in a car simulation. We apply that assumption to seats, glass, roof, dashboard and doors. It supplies no measured scattering data or distinction between seat coverings. Floor and occupant values are illustrative. |
| Occupant | The synthetic 25 mm layer has about 5.3 times the specific airflow resistance of [one measured scarf](../context/MATERIAL_CHECKS.md#scarf-airflow-and-the-occupant-layer). [25 knits, driving posture and two nonwovens](../context/MATERIAL_CHECKS.md#worn-clothing-and-the-occupant-layer) constrain different inputs. Flow resistance at one pressure, air space and sheet motion need separate checks on the same assembly. |
| Other inputs | Seat foam and hard surface resistances are synthetic. Both require independent evidence before calibration or use as automotive defaults. |

The [in-car angle comparison](../context/MATERIAL_CHECKS.md#can-the-angle-of-incidence-explain-the-in-car-absorption) checks how far incidence can change the predictions. On the sampled bands the example seat and roof fall short of several in-car absorption estimates. The side-window readings are compatible with more than one incident field. The 41,000 Pa·s/m glass resistance remains illustrative.

### 3.7 CPU solver band coverage

The [CPU adapter](cpu_ray_tracing.md#using-a-material-profile) can evaluate
a profile for the surfaces on one mesh. It retains the air properties and
model sources in the output. A valid profile can still lack coverage at
one or more solver frequencies. [Tests](../../tests/test_energy_bands.py)
exercise both seat coverings, the strict Miki endpoints and both sample rates.

### Diffuse absorption area

To identify influential surfaces, pass the exposed areas from a verified cabin and a frequency vector in Hz. The [hatchback comparison](../context/MATERIAL_CHECKS.md#how-seat-trim-changes-the-hatchback-estimate) rebuilds each seat and driver state.

```python
areas = profile.absorption_areas(cabin.report.area_by_tag_m2, [500, 1000, 2000])
total_m2 = sum(areas.values())
f_hz, band_m2 = profile.sample_absorption_area_band(
    cabin.report.area_by_tag_m2, 2000, width="third-octave"
)
```

The band call returns frequencies and total m² on the [same grid](#check-an-octave-or-third-octave) as a single surface. It accepts the same air and extended reaction settings as `absorption_areas`. Use `band_m2.min()` and `band_m2.max()` for the sampled range. Adding separate peaks can overstate the total because different surfaces peak at different frequencies. Divide by total exposed area for the [sedan decay comparison](../context/MATERIAL_CHECKS.md#can-cabin-size-explain-the-decay).

For each locally reacting surface, let *z* = *Z*ₙ / (ρ₀ *c*₀) and *u* = cos θ. The model's `diffuse_absorption` integrates 2*u* (1 − |(*uz* − 1) / (*uz* + 1)|²) from grazing to normal incidence. The factor 2*u* accounts for projected flux and solid angle. Substitute *u* = *t*² for finer resolution near grazing and use 64-point Gauss–Legendre quadrature on [0, 1]. Multiplication by exposed area gives equivalent absorption area in m² at each input frequency, in order.

Only model and backing source bands constrain this estimate. Scattering redistributes reflected energy and must stay out of the absorption sum. The estimate assumes isotropic incidence and ignores shadowing and modal structure. The [CPU energy inputs](#37-cpu-solver-band-coverage) still use normal incidence.

For a fixed geometry, changing a single surface shifts the cabin mean by its fraction of exposed area times the change in diffuse absorption. [Compare two sedan trims](../context/MATERIAL_CHECKS.md#can-seat-area-explain-the-sedan-trim-difference) to see how matching the difference can hide errors in both means. The measurements describe whole cars and cannot supply individual seat impedances.

For an individual `MaterialSpec`, call `surface.diffuse_absorption([1000, 2000], extended_reaction=True)` to recompute *z* at each angle using [continuous layers](#plane-waves-in-continuous-porous-layers). Only a profile has the source records to check declared bands. Use `profile.absorption_areas(..., extended_reaction_tags=...)` to select each exposed tag at most once. Select a porous body with a rigid or mass-law termination (optional gap and facing), a standalone [mass-law panel](#mass-law-panel), [double panel](#double-panel) or [thin plate](#thin-plate). Both methods accept `air=Air(...)` and default to local reaction. See [ADR 0024](../adr/0024-diffuse-extended-reaction.md) and the [automotive pad comparison](../context/MATERIAL_CHECKS.md#diffuse-absorption-of-automotive-pads).

**Numerical limit.** For extended reaction in porous layers, integrate with 32 Gauss–Legendre points per equal interval of *t*. Double the number of intervals from 1 to 64. At each frequency require two consecutive refinements with absolute changes at most 10⁻⁸. This tests stability between refinements and cannot guarantee accuracy for an arbitrarily narrow peak. If any frequency remains unresolved, the call raises `ValueError` with the first such frequency. The [tests](../../tests/test_absorption_areas.py) cover a 200 mm rear gap and two sheet resonances that reach this limit.

#### Does mean thickness preserve absorption?

For a tag with exposed area *S*, use `partitioned_absorption_area` to compute *S* ∑ᵢ *pᵢ αᵢ* assuming equal diffuse flux and independent patches. Pass positive area fractions *pᵢ* summing to one (absolute tolerance 10⁻¹² for roundoff). Each profile supplies that tag's model, backing and source limits. Set `extended_reaction=True` only if every patch supports it. The result gives an energy loss in equivalent m². For coherent early reflections, [select a profile at each hit](early_reflections.md#change-the-carpet-in-one-footwell). Both comparisons omit edge coupling.

For the [footwell example](early_reflections.md#change-the-carpet-in-one-footwell), read *S* = `patch_surface_area_m2` and *p* = `patch_area_m2` / *S* from the [array metadata](rir_tensor.md#filtered-early-responses). For partial coverage use `partitioned_absorption_area("carpet", S, [2000], patches=[(1 - p, base), (p, patch.profile)])` with the two saved profiles. For zero or full coverage use the applicable profile alone. An absent surface has zero area and no defined fraction.

Run from the repository root with the `materials` extra. Use the [four design depths and area shares](../context/MATERIAL_CHECKS.md#how-much-of-a-floor-has-each-carpet-thickness) on 1 m² of **synthetic foam**. Hold the foam properties and volume fixed. This control omits the PET/EVA/PUF layering.

```python
from dataclasses import replace
from cabinrir.materials import load_material_profile, partitioned_absorption_area

base = load_material_profile("configs/materials/illustrative_cabin.json")
floor = base.surfaces["carpet"]
source = replace(
    base.sources["floor_foam"],
    kind="illustrative",
    conditions="Same JCA foam at synthetic depths on a rigid wall.",
)


def at_depth(m):
    patch = replace(floor, model=replace(floor.model, thickness=m))
    return replace(
        base,
        sources={**base.sources, "floor_foam": source},
        surfaces={**base.surfaces, "carpet": patch},
    )


grid = [500, 1000, 2000, 4000]
depths = [(0.48, 0.010), (0.08, 0.020), (0.15, 0.030), (0.29, 0.040)]
patches = [(share, at_depth(m)) for share, m in depths]
split = partitioned_absorption_area("carpet", 1.0, grid, patches=patches)
uniform = at_depth(0.0225).absorption_areas({"carpet": 1.0}, grid)["carpet"]
print(split, uniform)
```

With local reaction, splitting the surface raises the estimate at 500 Hz (0.208 to 0.226 m²) and lowers it at 4 kHz (0.754 to 0.588 m²). For a cabin total, replace the tag's contribution with the split result for its actual exposed area. Count that area once.

#### Does extended reaction always increase the total?

Run from the repository root with the `geometry` and `materials` extras. Keep the occupied hatchback and its illustrative materials fixed.

```python
from dataclasses import replace
from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import load_material_profile

base = load_cabin_spec("configs/vehicles/hatchback.json")
spec = replace(base, interior=replace(base.interior, seat_trim_type="leather"))
cabin = build_cabin(spec, seats=True, occupants=True, seed=37)
areas = cabin.report.area_by_tag_m2
profile = load_material_profile("configs/materials/trim_comparison.json")
tags = ("carpet", "headliner", "seat_leather")
grid = [1500, 2000, 3000, 4000]
local = profile.absorption_areas(areas, grid)
extended = profile.absorption_areas(areas, grid, extended_reaction_tags=tags)
print(sum(local.values()), sum(extended.values()))
for tag in tags:
    print(tag, extended[tag] - local[tag])
```

| Equivalent area (m²) | 1500 Hz | 2000 Hz | 3000 Hz | 4000 Hz |
| --- | ---: | ---: | ---: | ---: |
| Total, local | 4.6655 | 5.0581 | 6.3855 | 5.2702 |
| Total, three tags extended | 5.0844 | 5.2523 | 6.3541 | 6.0237 |
| Change from carpet | +0.1146 | +0.1275 | +0.1194 | +0.0970 |
| Change from headliner | +0.0980 | +0.1252 | +0.1539 | +0.1604 |
| Change from covered seats | +0.2062 | −0.0585 | −0.3047 | +0.4961 |

At 3 kHz the seat loss outweighs both gains, reducing the total by 0.0314 m². At 4 kHz all three contributions rise and the total increases by 0.7535 m². This comparison isolates the angle assumption. It cannot establish a vehicle's decay time or received pressure.

## 4. Sampling material profiles

Use [`MaterialBounds`](../../src/cabinrir/materials/randomizer.py) to define a finite set of allowed constructions for each zone. Supply an ordered sequence of complete profiles, the frequencies required by the experiment in Hz and optionally `air=Air(...)`.

For multi-vehicle RIR dataset generation over the shared **500–2000 Hz** band, [`automotive_material_bounds()`](../../src/cabinrir/materials/candidates.py) provides a literature-sourced seven-zone candidate population built on `default_automotive_materials.json` (3 glass, 3 seat, 4 headliner, 3 carpet, 3 dashboard, 2 door and 5 occupant constructions — 3,240 combinations) with explicit SI bounds (`AUTOMOTIVE_SI_LIMITS`) and per-specimen combination tables (`AUTOMOTIVE_ALLOWED_COMBINATIONS`) enforced at construction time so incompatible parameters are never mixed across papers:

```python
from cabinrir.materials import automotive_material_bounds, sample_material_profile

bounds = automotive_material_bounds(frequencies_hz=(500.0, 1000.0, 2000.0))
profile = sample_material_profile(seed=19, bounds=bounds)
```

| Zone | Candidates & sources | Mounting & band | Enforced SI limits |
| --- | --- | --- | --- |
| `glass` | Camry v5a laminate/side-rear; Lu (2017) C-LG5/C-LG7 + Camry front/rear door panes | Infinite limp panes, 500–4000 Hz | Windshield 6.6–12.8075 kg/m²; side/rear 7.719–10.65222 kg/m² |
| `seats` | Jain et al. (2013) cutouts; Atiénzar-Navarro et al. (2020) T1/T2 + Li et al. (2024) PVC & CF/PVC on Jain cushion | Rigid backing, 500–3150 Hz | Fabric 0.006–0.478 kg/m², 30–408.6 Pa·s/m; leather 0.075–0.773 kg/m² on 0.04 m cushion |
| `headliner` | Andrä et al. (2009) 4-layer; Xu & Lin (2021) jute felt; Egab et al. (2012) SM200L & SM300L | Rigid backing, 0 m gap, 500–2000 Hz | Exposed layer 4–21 mm, σ 12,742–36,000 Pa·s/m², φ 0.96–0.99 |
| `carpet` | Liu (2018) A1 & B1; Cai et al. (2026) 30 mm PU floor foam | Rigid backing, 200–4000 Hz | 11.5–30.0 mm, σ 15,000–120,207 Pa·s/m², φ 0.97–0.98 |
| `dashboard_trim` | Camry v5a parts 2000685, 2000719, 2000718 (3.00, 2.52, 3.70 mm PP) | Infinite limp panel, 500–4000 Hz | 2.3058–3.3855 kg/m² |
| `door_panel` | Camry v5a parts 2000902 & 2000359 at X = −1.85 m and −2.35 m | Double panel, 125–2000 Hz | Front 2.835 kg/m², rear 5.523 kg/m², gap 0.0135–0.0841 m |
| `occupant` | Tang et al. (2018) cotton corduroys C-1 through C-5 | Fixed 0.020 m rigid air gap, 100–6300 Hz | 0.2663–0.2856 kg/m², 472–2038 Pa·s/m |

Uniform draws across these finite literature candidates provide reproducible physical variation rather than measured fleet prevalence; all [tests](../../tests/test_default_automotive_materials.py) verify SI limits, specimen combinations, passivity and deterministic replay across 200 seeds.

### Check limits for one experiment

An absorption check can accept 80 m where a seat description meant 80 mm. To guard against unit errors or mixed mountings, give `MaterialBounds` a `limits` mapping or repeat `--limit FIELD LOW HIGH` on `sample-materials`. For a test requiring exactly 80 mm of foam, use `limits={"seat_fabric.model.thickness": (0.08, 0.08)}`.

- Start at the surface tag under `surfaces` in the [profile format](#36-material-profiles). Use dots for nested objects and zero-based indices for arrays. Examples include `seat_leather.model.backing.thickness` in m, `carpet.model.layers.0.flow_resistivity` in Pa·s/m² and dimensionless `occupant.scattering`.
- Supply a pair of finite, nonnegative numbers in the field's units. Endpoints are inclusive. Equal endpoints require an exact value. Declare each field once.
- Every [eligible candidate](#reproduce-a-controlled-draw) must have a numeric value at that path within the interval. A missing layer, a different model without the field or an out-of-range value stops the draw. The error identifies the zero-based profile index and field.

Limits leave the ordered candidate list, sampling weights and saved profile unchanged. Keep them with the experimental settings. Unlisted fields retain their usual model checks. To exclude untested values between the limits, supply exact combinations as in the [carpet example](#save-a-draw-for-an-array).

### Check parameters from the same specimen

The [illustrative headliner](../../configs/materials/illustrative_cabin.json) uses sample 12 from [Yang et al. (2020), Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7569921/#polymers-12-02098-t001). Its thickness and flow resistivity each fall within the ranges of 16 polyester panels. So do [240 other combinations](https://github.com/KasenDing/CabinRIR/issues/7#issuecomment-8270254155) that never occur together in the table.

With the `materials` extra, check the example against the central values for samples 12 and 13 in m and Pa·s/m². Use a fresh directory for each run.

```bash
d=$(mktemp -d)
cat > "$d/panels.csv" <<'CSV'
headliner.model.thickness,headliner.model.flow_resistivity
0.01427,14989
0.01415,15414
CSV
python -m cabinrir sample-materials configs/materials/illustrative_cabin.json \
    --allowed-combinations "$d/panels.csv" --frequencies 1000 2000 3150 \
    --seed 19 --output "$d/draw.json"
```

Swap just the resistivities in the CSV and try again with a new output path. Both individual ranges stay the same. The command rejects `profiles[0]` before writing because no row contains `(0.01427, 14989)`.

In Python, pass `allowed_combinations={("headliner.model.thickness", "headliner.model.flow_resistivity"): [(0.01427, 14989), (0.01415, 15414)]}` to `MaterialBounds`.

- Use a UTF-8 CSV with at least two distinct [field paths](#check-limits-for-one-experiment) in the header and one or more complete rows of finite nonnegative numbers. Each candidate must match one whole row exactly after conversion to floats. Convert units once for both inputs. For example, use `float(Decimal("14.15") / 1000)` from Python's `decimal` module to avoid rounding twice.
- Repeat the option for different field sets. Every table and every `--limit` must pass. Fields in a table must share a draw, either within one zone or across [explicitly linked zones](#keep-matched-trim-together). A field set can appear only once, even with reordered columns.
- Keep the table with the experiment. Extra or duplicate rows have no effect on sampling weights. Matching numbers alone cannot verify the source, model, mounting or how common a panel is in vehicles.

### Save a draw for an array

With the `materials` extra, run `python -m cabinrir sample-materials` with one or more ordered JSON profiles, a nonnegative `--seed`, a new `--output` file and one grid option. The grid check uses default `Air()`. Use Python for other simulation air conditions.

| Grid option | Frequencies checked on every candidate |
| --- | --- |
| `--frequencies 500 1000 4000` | All requested points across [every supplied list](#check-a-profile-before-simulation) |
| `--ray-rate 16000` or `48000` | All [native octave centers](cpu_ray_tracing.md#using-a-material-profile) for that rate |
| `--design-band 1500 4000` | Every integer Hz including both transitions, on the [same grid](../../src/cabinrir/solvers/early_frequencies.py) as the early renderer |

Supply `--ray-rate` or `--design-band` only once per command. This applies to `check-materials` for the rate and to `simulate-early` and `simulate-hybrid` for the band as well. Before [#428](https://github.com/KasenDing/CabinRIR/issues/428), repeating either option silently selected its last value. Recheck those runs. For example, appending `--design-band 1500 4000` to a 500–4000 Hz draw could hide the [headliner source limit](#run-the-trim-comparison) at 500 Hz.

**Example.** Export the [three carpet prototypes](../context/MATERIAL_CHECKS.md#compressed-carpets-with-and-without-a-rear-cavity) from the repository root to a new directory. Each mounting has three full profiles with the same [seat cutouts](../context/MATERIAL_CHECKS.md#automotive-seat-cutouts), matching [tube intervals](#check-normal-absorption-intervals) and a table of allowed gap, thickness and resistivity combinations.

```bash
d=$(mktemp -d)
python scripts/check_material_evidence.py --export-carpets "$d/carpets"
chosen="$d/carpets/flush"
```

Use the [array environment](../../README.md#simulate-the-configured-array) for the rendering step. Pass the same design limits to both commands. The 1500–4000 Hz design interval gives a 1700–3800 Hz passband.

```bash
for seed in 19 1 37; do
    python -m cabinrir sample-materials "$chosen/C3.json" "$chosen/C4.json" "$chosen/C5.json" \
        --allowed-combinations "$chosen/allowed.csv" \
        --design-band 1500 4000 --seed "$seed" --output "$d/draw-$seed.json"
    python -m cabinrir simulate-early configs/vehicles/hatchback.json \
        --materials "$d/draw-$seed.json" --design-band 1500 4000 \
        --seed 19 --occupants --max-order 2 --output "$d/array-$seed.h5"
done
```

For this input order, the carpet draws are C3, C4 and C5 respectively. The geometry seed stays 19. The HDF5 `material_spec` stores the full draw, including source prefixes such as `p1.lupescu` for C4. The tensor's `seed` records the simulation seed. Keep the sampling command and input files separately to repeat the draw. Use a fresh directory for another run.

**What to expect.** The occupied hatchback has 4 direct, 29 first-order and 69 second-order paths at these settings. None of the first-order reflections hit carpet, so stopping at order one gives identical waveforms. Five second-order paths involve carpet, three before the dashboard and two after the headliner. Only those five channel pairs change.

Following the [seat comparison](../context/MATERIAL_CHECKS.md#how-seat-cutouts-change-the-early-response), take the complex DFT of each 80 ms record and compute ‖*Y* − *X*‖₂ / ‖*X*‖₂ over all eight channels from 1700 through 3800 Hz inclusive. Use C3 at the same gap as *X*. Repeat with `chosen="$d/carpets/gap-30mm"`. Mixing one of those profiles into the flush draw fails before sampling, even if the seed would skip it.

#### Check each candidate against its own measurement

**Seed 19 selects C3, but C5 rules out the full set at a 0.10 reflection error limit.** [Export the carpets](#save-a-draw-for-an-array) to get a `pairs.csv` for each mounting. Expect exit status 2 and no output file.

```bash
chosen="$d/carpets/flush"
python -m cabinrir sample-materials "$chosen/C3.json" "$chosen/C4.json" "$chosen/C5.json" \
    --allowed-combinations "$chosen/allowed.csv" --design-band 1500 4000 \
    --candidate-pairs "$chosen/pairs.csv" \
    --response carpet --air 1.204 343 --max-reflection-error 0.10 \
    --compare-absorption "$chosen/C3.csv" --compare-absorption "$chosen/C4.csv" \
    --compare-absorption "$chosen/C5.csv" --seed 19 --output "$d/checked.json"
```

All three pass the SI table. The [absorption intervals](#check-normal-absorption-intervals) give peak lower bounds on |ΔR| of 0.0344, 0.0659 and 0.1110 respectively. All peak at the 4 kHz design edge, outside the flat passband. The first two leave the limit possible. Their reflection phase remains unknown. With `chosen="$d/carpets/gap-30mm"`, all three exceed the limit.

For one surface, supply one CSV **per eligible profile in original input order**. With [zone restrictions](#reproduce-a-controlled-draw), `bounds.profile_indices("carpet")` lists the floor indices. Use either absorption intervals or [complex sweeps](#compare-a-profile-with-a-local-sweep) with repeated `--compare-impedance`. Use one input convention and one positive error limit. The explicit `--air` applies to the measurements only. Each file uses its own frequency grid. Check the printed pairs and digests against your specimen and mounting records.

Checking only the selected carpet would miss the flush C5 failure in **62 of 100 draws** (seeds 0–99). Any failed comparison blocks the entire draw and sends all results to standard error. A passing set preserves the candidate order, weights and seeded output. Keep [repeat sweeps](#check-a-second-measurement-before-export) with the same specimen and test them separately.

**Why record the pairs?** Try the flush command with `C4.csv` in the last slot as well. The check rejects the third sweep. Without `--candidate-pairs`, the CLI trusts the supplied order. Comparing C5 against C4's readings lowers its bound from 0.1110 to 0.0427 and allows the draw. Even three distinct files can give a false pass. With the 30 mm gap, exchanging C4 and C5 readings lowers the largest bound from 0.1292 to 0.1273. A limit of 0.128 separates the two results.

For your own data, save a UTF-8 CSV with header `tag,profile_sha256,sweep_sha256`. Use one row per eligible profile in input order, including intentional repetitions. Enter the `--response` tag and the two 64-digit hexadecimal SHA-256 digests of the complete JSON and measurement CSV. Renaming files is safe. Reformatting or changing line endings changes the digest.

Review the pairs against the original records before sampling. Keep the table and its printed digest with the command. This checks file identity only. Verify air, measurement convention, specimen and mounting separately.

#### Separate the backing from the carpet

Run the [archived comparison](../../scripts/archive/compare_carpet_mountings.py) with the [array quickstart](../../README.md#simulate-the-configured-array) dependencies. All six cases share one occupied hatchback and the [seat cutouts](../../configs/materials/trim_comparison.json). Only the carpet and rear gap vary. Both rates agree to the precision shown.

```sh
python scripts/archive/compare_carpet_mountings.py --rate 16000
python scripts/archive/compare_carpet_mountings.py --rate 48000
```

| Reference X | Variant Y | ‖Y − X‖₂ / ‖X‖₂ |
| --- | --- | ---: |
| C3 0.000 m | C3 0.030 m | 0.19207 |
| C4 0.000 m | C4 0.030 m | 0.15603 |
| C5 0.000 m | C5 0.030 m | 0.13059 |
| C3 0.000 m | C4 0.000 m | 0.01436 |
| C3 0.000 m | C5 0.000 m | 0.02613 |
| C3 0.030 m | C4 0.030 m | 0.03014 |
| C3 0.030 m | C5 0.030 m | 0.05107 |

Only S1M2, S2M1, S2M2, S3M2 and S4M1 change (one-based source and microphone indices). In this array the backing change for each carpet exceeds every same-gap change relative to C3. The exposed floor stays at *z* = 0 m. The wall moves behind the porous layer in the impedance model. Raising the floor over a fixed wall would also change path geometry and timing.

Use the same C4 files to [compare two saved profiles against the measured minivan array](../context/EARLY_WINDOWS.md#compare-two-saved-material-profiles). Check which paths reach the carpet before interpreting the spatial loss.

The [tube comparison](../context/MATERIAL_CHECKS.md#how-much-does-a-rear-cavity-change-absorption) checks only normal absorption. It cannot validate these complex array differences. The three prototypes and two mountings do not define a distribution of installed carpets. In a [paired vehicle experiment](../context/MATERIAL_CHECKS.md#how-much-does-installing-carpet-change-the-level), the effect of fitting the same carpet set at the driver’s outer ear depended on the other trim. Keep such level differences separate from surface parameters.

### Reproduce a controlled draw

Use three [carpets](#save-a-draw-for-an-array) and five [cotton corduroys](../context/MATERIAL_CHECKS.md#can-the-mean-hide-a-misplaced-peak) without repeating any specimen. Each carpet profile still contains the illustrative occupant, and each clothing profile the illustrative floor. Restrict both zones to exclude those placeholders. Run from the repository root.

```python
import json

from cabinrir.materials import MaterialBounds, load_material_profile, sample_material_profile
from scripts.check_material_evidence import EXAMPLE, carpet_bounds, corduroy_bounds

base = load_material_profile(EXAMPLE)
floor = carpet_bounds(base, gap_m=0.0)
clothes = corduroy_bounds(base, gap_m=0.020, frequencies_hz=floor.frequencies_hz)
bounds = MaterialBounds(
    profiles=(*floor.profiles, *clothes.profiles),
    frequencies_hz=floor.frequencies_hz,
    zone_candidates={"carpet": range(3), "occupant": range(3, 8)},
    limits={**floor.limits, **clothes.limits},
    allowed_combinations=clothes.allowed_combinations,
)
sample = sample_material_profile(seed=19, bounds=bounds)
payload = json.dumps(sample.to_dict(), allow_nan=False)
```

For the same eight files in this order use `--zone-candidates carpet 0 1 2 --zone-candidates occupant 3 4 5 6 7` on `sample-materials`. Seed 19 gives carpet C4 (`p1.lupescu`) and cloth C-2 (`p4.corduroy`, 0.2703 kg/m² and 2038 Pa·s/m). Seeds 0–99 cover all 15 combinations. To vary only the clothing, use `bounds=clothes` with a 0.010, 0.020 or 0.030 m gap. The tube tests and equal draws cannot establish what passengers wear.

Each zone accepts distinct zero-based indices in the original profile list. Restricting one member of a [linked group](#keep-matched-trim-together) restricts the whole group. Conflicting lists fail. Limits, parameter rows and CSV checks apply to every eligible construction even if the seed skips it. All nine surfaces of **every input** must still pass the grid checks.

### What stays together

For a [carpet example with published inputs](../context/MATERIAL_CHECKS.md#compressed-carpets-with-and-without-a-rear-cavity), the [carpet check](../../scripts/_material_checks/carpets.py) builds three candidates at a fixed rear gap of 0 or 0.030 m. `carpet_bounds(base, gap_m)` varies only the carpet model and its source. The illustrative scattering and other zones stay fixed. Use 1500, 2000, 3000 and 4000 Hz for this experiment. Equal draws over these specimens have no implied market prevalence.

For each zone a local `random.Random(seed)` draws one uniform profile index with replacement. The order is glass (windshield and other glass together), seats (both trim options together), headliner, carpet, dashboard, doors and occupant. Each selected surface keeps the model, all its parameters, any membrane and backing, scattering and both source records. Prefixes such as `p1.` identify the zero-based candidate and prevent collisions between local source IDs. The result uses the existing [JSON format](#36-material-profiles). The geometry's `interior.seat_trim_type` selects which seat surface is exposed.

Only supplied values can appear. The [sampler counts each list entry](../../tests/test_material_randomizer.py), including duplicates. For example, listing C3, C3, C4 and C5 gives C3 a probability of 1/2 instead of 1/3. Keep [repeat sweeps](#check-a-second-measurement-before-export) with the construction they check. Adding a candidate per sweep would give frequently measured assemblies more weight.

By default different zones are sampled independently. After the seven draws, each excluded index is redrawn uniformly from that zone's eligible rows using a separate stream per zone. Restricting one zone leaves unrelated choices unchanged for the same seed and inputs. Keep the ordered inputs, restrictions, grouping, nonnegative integer seed, air, frequencies and software versions with the experiment.

### Keep matched trim together

If the seats, roof and floor belong to one experimental condition, use `--link-zones seats headliner carpet`. In Python, add `linked_zones=(("seats", "headliner", "carpet"),)` to `MaterialBounds`. The other zones, including clothing, keep their independent choices for that seed.

The zone names in draw order are `glass`, `seats`, `headliner`, `carpet`, `dashboard_trim`, `door_panel` and `occupant`. The first two include both glass surfaces and both seat trims respectively. All seven draws still take place. Each group uses the index of its earliest zone in this fixed order, regardless of argument order. Repeat the option for another disjoint group of at least two zones. Each zone may appear only once.

Try the two inputs from the [trim comparison](#run-the-trim-comparison). These profiles define two test conditions. The three studies in the second profile do not establish which materials occur together in a vehicle.

```sh
out=$(mktemp -d)
python -m cabinrir sample-materials configs/materials/illustrative_cabin.json \
    configs/materials/trim_comparison.json --design-band 1500 4000 \
    --link-zones seats headliner carpet --seed 4 --output "$out/draw.json"
python -m cabinrir simulate-early configs/vehicles/hatchback.json \
    --materials "$out/draw.json" --occupants --seed 19 --max-order 2 \
    --design-band 1500 4000 --output "$out/draw.h5"
```

Inspect the `model_source` prefixes in the JSON or HDF5 `material_spec`. Sampling seed 4 gives `p1.` for both seat trims, the headliner and the carpet. Without the link, the headliner comes from `p0.`. Keep the simulation seed at 19. The linked draw reproduces all eight early responses of `trim_comparison.json` sample for sample at 16 and 48 kHz. Removing the link changes the [relative complex response](#run-the-trim-comparison) by 28.40% using that profile as the reference.

Over sampling seeds 0–99 the independent draws mixed the two trim sets 82 times. Linking gave 49 complete selections of the first set and 51 of the second. These counts describe this ordered list and seed range. The [source and parameter checks](#what-is-checked) still apply to every candidate.

### What is checked

Constructing the bounds evaluates all nine surfaces of every candidate, including unused seat coverings. The layer models check passivity and frequency limits. The sampler checks finite absorption in [0, 1] and keeps each profile's validated scattering in [0.1, 1]. A single invalid candidate stops construction before any draw. These checks cover the requested grid. They cannot establish that the fit band, mounting or source data apply to another specimen.

For CPU simulation pass `frequencies_hz=octave_centers(sample_rate_hz)` from `cabinrir.solvers.energy_bands` and use the solver's `Air(c0=...)`. The narrow-band illustration above will fail at some of those centers, as [documented](cpu_ray_tracing.md#using-a-material-profile). The [offline tests](../../tests/test_material_randomizer.py) exercise 100 seeds, both seat trims, native frequency checks, source collisions and JSON replay.

## 5. In-situ calibration

The [roof experiment](../context/HEADLINER_FIT.md) fits one effective Miki thickness to four measured seats. It reserves the other four for evaluation. The grid minimum reaches the upper bound. [Omitting paths that hit the headliner](../context/HEADLINER_FIT.md#does-adding-roof-paths-improve-the-array-prediction) lowers mean loss at all three placements. Visible direct sound alone scores best on every held-out seat. The [arrival check](../context/HEADLINER_FIT.md#check-roof-arrivals-before-fitting) compares relative delays across mouth angles. Peak matches were also common with mismatched angles. The installed roof construction and placement remain unknown.

For each seat and frequency let *a* and *m* be the simulated and measured complex pressure vectors across the same ordered microphones. The [spatial loss](../../src/cabinrir/calibration/spatial.py) averages the following error over frequencies.

```text
error = 1 − |aᴴ m|² / (‖a‖₂² ‖m‖₂²)
```

Parallel vectors give zero error and orthogonal vectors give one. A common nonzero complex factor across microphones cancels at each frequency, including a common measurement delay. This retains relative channel phase and level. It cannot assess absolute gain, latency or decay. Silent bins across the entire array are undefined.

For [fixed microphone polarities](../context/EARLY_WINDOWS.md#can-fixed-microphone-polarities-explain-the-gap), `polarity_losses` accepts signs ±1 of shape `[assignment, microphone]` and returns losses of shape `[assignment, seat]`. Let *q* be the elementwise product of the conjugated unit prediction and the unit measurement at each frequency. Signs preserve both norms. For each seat average the real part of *q qᴴ* over frequency to obtain *G*. A sign vector *s* then gives the same mean loss as direct scoring via `1 − sᵀ G s`.

```python
import numpy as np

from cabinrir.calibration.spatial import fit_candidate, spatial_loss


# Each trial and the measurement have shape [seat, microphone, frequency].
def select(trials, measurement):
    losses = np.stack([spatial_loss(trial, measurement) for trial in trials])
    return fit_candidate(losses, training_seats=[0, 2, 4, 6])
```

Supply a nonempty proper subset of distinct zero-based seats. The first candidate with the lowest mean training loss wins. Check the whole grid on training seats for ties, flat regions and boundary minima. In the [offline recovery test](../../tests/test_headliner_fit.py) a known 19 mm synthetic layer is recovered with different gains and delays per source.

### Further measurements

Fit a small set of physical parameters to matched source and microphone paths. Compare octave-band decays, clarity, direct energy and modal transfer functions under equivalent measurement conditions. The [measured reference](../context/IN_CAR_MCVAMPIRE.md#measured-results) shows how short captures bias the subset with usable decay estimates. Keep separate paths or specimens for validation.
