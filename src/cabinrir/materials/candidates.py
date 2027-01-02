"""Literature-sourced seven-zone candidate population with explicit SI bounds.

All constructions come from primary sources audited in docs/context/MATERIAL_CHECKS.md
and share the inclusive 500–2000 Hz common valid frequency band. Uniform draws over
these finite candidates provide controlled multi-vehicle variation for dataset
generation; they do not represent measured market prevalence.
"""

from types import MappingProxyType

from numpy.typing import ArrayLike

from .library import MaterialProfile, MaterialSource, MaterialSpec
from .models import (
    Air,
    DoublePanel,
    JCAModel,
    LimpMembrane,
    MassLawPanel,
    PermeableFacing,
    PorousStack,
    RigidAirGap,
)
from .randomizer import MaterialBounds

# Common valid frequency band across all sourced candidates in all seven zones (Hz).
AUTOMOTIVE_COMMON_BAND_HZ: tuple[float, float] = (500.0, 2000.0)

# Documented inclusive SI parameter bounds across the sourced candidate population.
AUTOMOTIVE_SI_LIMITS: MappingProxyType[str, tuple[float, float]] = MappingProxyType(
    {
        # Glass (kg/m², dimensionless scattering)
        "glass_windshield.model.surface_mass": (6.6, 12.8075),
        "glass_side_rear.model.surface_mass": (7.719, 10.65222),
        "glass_windshield.scattering": (0.1, 0.1),
        "glass_side_rear.scattering": (0.1, 0.1),
        # Seats (kg/m², Pa·s/m, m, dimensionless, Pa·s/m²)
        "seat_fabric.model.surface_mass": (0.006, 0.478),
        "seat_fabric.model.specific_resistance": (30.0, 408.6),
        "seat_fabric.scattering": (0.1, 0.1),
        "seat_leather.model.surface_mass": (0.075, 0.773),
        "seat_leather.model.backing.thickness": (0.04, 0.04),
        "seat_leather.model.backing.porosity": (0.95, 0.95),
        "seat_leather.model.backing.flow_resistivity": (8510.0, 8510.0),
        "seat_leather.scattering": (0.1, 0.1),
        # Headliner exposed layer and rigid-wall air gap (m, Pa·s/m², dimensionless)
        "headliner.model.air_gap": (0.0, 0.0),
        "headliner.model.layers.0.thickness": (0.004, 0.021),
        "headliner.model.layers.0.porosity": (0.96, 0.99),
        "headliner.model.layers.0.flow_resistivity": (12742.0, 36000.0),
        "headliner.model.layers.0.tortuosity": (1.0, 1.5),
        "headliner.model.layers.0.viscous_length": (0.00006, 0.000267),
        "headliner.model.layers.0.thermal_length": (0.000087, 0.000267),
        "headliner.scattering": (0.1, 0.1),
        # Carpet (m, Pa·s/m², dimensionless)
        "carpet.model.thickness": (0.0115, 0.03),
        "carpet.model.porosity": (0.97, 0.98),
        "carpet.model.flow_resistivity": (15000.0, 120207.0),
        "carpet.model.tortuosity": (1.0, 2.54),
        "carpet.model.viscous_length": (0.0000157, 0.00015),
        "carpet.model.thermal_length": (0.0001462, 0.0003),
        "carpet.scattering": (0.3, 0.3),
        # Dashboard trim (kg/m²)
        "dashboard_trim.model.surface_mass": (2.3058, 3.3855),
        "dashboard_trim.scattering": (0.1, 0.1),
        # Door panel (kg/m², m)
        "door_panel.model.front_surface_mass": (2.835, 2.835),
        "door_panel.model.rear_surface_mass": (5.523, 5.523),
        "door_panel.model.air_gap": (0.0135, 0.0841),
        "door_panel.scattering": (0.1, 0.1),
        # Seated occupant clothing over fixed 20 mm rigid-backed air gap (kg/m², Pa·s/m, m)
        "occupant.model.surface_mass": (0.2663, 0.2856),
        "occupant.model.specific_resistance": (472.0, 2038.0),
        "occupant.model.backing.depth": (0.02, 0.02),
        "occupant.scattering": (0.75, 0.75),
    }
)

# Exact per-specimen parameter tuples that prevent cross-paper mixing within any zone.
AUTOMOTIVE_ALLOWED_COMBINATIONS: MappingProxyType[tuple[str, ...], frozenset[tuple[float, ...]]] = (
    MappingProxyType(
        {
            (
                "glass_windshield.model.surface_mass",
                "glass_side_rear.model.surface_mass",
            ): frozenset(
                {
                    (12.8075, 9.049228),
                    (6.6, 7.719),
                    (10.1, 10.65222),
                }
            ),
            (
                "seat_fabric.model.surface_mass",
                "seat_fabric.model.specific_resistance",
                "seat_leather.model.surface_mass",
            ): frozenset(
                {
                    (0.006, 30.0, 0.075),
                    (0.398, 408.6, 0.765),
                    (0.478, 380.8, 0.773),
                }
            ),
            (
                "headliner.model.layers.0.thickness",
                "headliner.model.layers.0.porosity",
                "headliner.model.layers.0.flow_resistivity",
                "headliner.model.layers.0.tortuosity",
                "headliner.model.layers.0.viscous_length",
                "headliner.model.layers.0.thermal_length",
            ): frozenset(
                {
                    (0.004, 0.98, 34000.0, 1.18, 0.00006, 0.000087),
                    (0.01879, 0.96, 12742.0, 1.0, 0.000267, 0.000267),
                    (0.013, 0.99, 36000.0, 1.1, 0.000109, 0.000218),
                    (0.021, 0.99, 31288.0, 1.5, 0.000109, 0.000218),
                }
            ),
            (
                "carpet.model.thickness",
                "carpet.model.porosity",
                "carpet.model.flow_resistivity",
                "carpet.model.tortuosity",
                "carpet.model.viscous_length",
                "carpet.model.thermal_length",
            ): frozenset(
                {
                    (0.0115, 0.97, 120207.0, 2.54, 0.0001475, 0.0001475),
                    (0.01187, 0.98, 65795.0, 1.0, 0.0000157, 0.0001462),
                    (0.03, 0.98, 15000.0, 1.2, 0.00015, 0.0003),
                }
            ),
            ("occupant.model.surface_mass", "occupant.model.specific_resistance"): frozenset(
                {
                    (0.2703, 2038.0),
                    (0.2787, 1986.0),
                    (0.2856, 1681.0),
                    (0.2663, 625.0),
                    (0.2797, 472.0),
                }
            ),
        }
    )
)

_SCATTER_PINARDI = MaterialSource(
    kind="literature",
    reference=(
        "Daniel Pinardi, Kseniia Riabova, Marco Binelli, Angelo Farina and Jong-Suh Park (2021). "
        "Geometrical Acoustics Simulations for Ambisonics Auralization of a Car Sound System at "
        "High Frequency. Section VI.A. https://doi.org/10.1109/I3DA48870.2021.9610977"
    ),
    conditions=(
        "Uniform scattering of 0.10 assumed in a geometrical simulation, including seats, "
        "windows, roof, dashboard and doors. No measured or trim-specific scattering data."
    ),
)

_SCATTER_ASSUMED = MaterialSource(
    kind="illustrative",
    reference="CabinRIR material specification, Section 2 design ranges",
    conditions=(
        "Assumed high-frequency scattering fractions for textured floor carpet (0.30) and "
        "clothed occupants (0.75). No measured in-car scattering data were used."
    ),
)

_JAIN_CUSHION = JCAModel(0.95, 8510, 1.54, 0.000105, 0.000105, 0.04)

_JAIN_SOURCE = MaterialSource(
    kind="literature",
    reference=(
        "S. K. Jain et al. (2013). Evaluation of Acoustic Performance of Automotive Seats by "
        "Experimental and Simulation Techniques. SAE 2013-26-0105, Fig. 7 and Tables 2–3. "
        "https://doi.org/10.4271/2013-26-0105"
    ),
    conditions=(
        "Automotive seat cutouts in cabin-to-wall order on a rigid backing (ASTM E1050 "
        "comparison, Figs. 8–9). Fabric uses a moving permeable scrim (0.006 kg/m², 30 Pa·s/m) "
        "over 6 mm PU foam and 40 mm cushion JCA layers; leather uses an assumed sealed limp "
        "sheet (0.075 kg/m²) directly over the 40 mm cushion. Assumes connected cushion porosity. "
        "No installed-seat, perforation or reflection-phase validation."
    ),
    frequency_range_hz=(500, 4000),
)


def default_automotive_profile() -> MaterialProfile:
    """Return the canonical literature-sourced seven-zone profile (500–2000 Hz common band)."""
    sources = {
        "camry_glass": MaterialSource(
            kind="literature",
            reference=(
                "CCSA at George Mason University and FHWA (2016). 2012 Toyota Camry Detailed "
                "Finite Element Model v5a. camry-detailed-v5a.key, shell thicknesses and material "
                "densities for windshield parts 2000290, 2000647, 2000648, rear window 2000291, "
                "2000977, 2000978 and door glass 2000364, 2000365, 2000369, 2000546, 2000547, "
                "2000554. https://www.ccsa.gmu.edu/models/2012-toyota-camry/"
            ),
            conditions=(
                "Structural mass-law pane control over 500–4000 Hz. Sum plies for each laminate "
                "(windshield 12.8075 kg/m²); weight the six side panes and rear window by "
                "undeformed shell area without clipping to openings (9.049228 kg/m²). Infinite "
                "limp panels with identical air on both sides. Omits bending stiffness, "
                "coincidence, seals and installed reflection phase."
            ),
            frequency_range_hz=(500, 4000),
        ),
        "jain_seat_cutouts": _JAIN_SOURCE,
        "andra_headliner": MaterialSource(
            kind="literature",
            reference=(
                "H. Andrä, M. Kabel, M. Spies and H. Rieder (2009). Optimization of multilayered "
                "porous acoustic absorbers. NAG/DAGA 2009, pp. 1681–1682, Table 2 and Fig. 6. "
                "https://pub.dega-akustik.de/NAG_DAGA_2009/data/articles/000089.pdf#page=3"
            ),
            conditions=(
                "Audi A6 four-layer headliner in cabin-to-wall order (4 mm blanket, 0.8 mm "
                "screen, 5 mm polyurethane foam, 16 mm polycarbodiimide foam) on a rigid wall "
                "per Fraunhofer ITWM, Jahresbericht 2008, p. 29 "
                "(https://publica-rest.fraunhofer.de/server/api/core/bitstreams/"
                "d993d2a5-1f3c-42e8-b365-28830ae73613/content#page=29). Rigid-frame JCA stack "
                "over the plotted 500–2000 Hz interval; omits elastic frame motion near 800 Hz, "
                "roof cavity and installed reflection phase."
            ),
            frequency_range_hz=(500, 2000),
        ),
        "liu_polyfelt_a1": MaterialSource(
            kind="literature",
            reference=(
                "Zhengqing Liu (2018). Acoustical prediction of the effect of porous materials on "
                "the noise level inside a coupled structural and acoustic system. RMIT University "
                "PhD thesis, Sections 3.2–3.3, 6.2.2 and Table 6.1, specimen A1. "
                "https://doi.org/10.25439/rmt.27599475"
            ),
            conditions=(
                "Commercial automotive recycled polyfelt (11.50 mm) modeled as a rigid-backed JCA "
                "layer from two impedance tubes (50–1600 and 500–6400 Hz) with separate Alpha "
                "Cabin random-incidence check (Fig. 3.8a). Omits removable floor mats, non-uniform "
                "floor cavities, backing barriers and installed reflection phase."
            ),
            frequency_range_hz=(50, 6400),
        ),
        "camry_dashboard": MaterialSource(
            kind="literature",
            reference=(
                "CCSA at George Mason University and FHWA (2016). 2012 Toyota Camry Detailed "
                "Finite Element Model v5a. camry-detailed-v5a.key, main dashboard shell part "
                "2000685 (937_dashmain, 3.000 mm uniform thickness, 915 kg/m³). "
                "https://www.ccsa.gmu.edu/models/2012-toyota-camry/"
            ),
            conditions=(
                "Structural mass-law shell control (2.745 kg/m²) over 500–4000 Hz assuming an "
                "infinite limp polymer panel with identical air on both sides. Omits bending "
                "stiffness, soft-touch foam skin, under-dash cavity, HVAC openings and installed "
                "cabin-side reflection phase."
            ),
            frequency_range_hz=(500, 4000),
        ),
        "camry_door_trim": MaterialSource(
            kind="literature",
            reference=(
                "CCSA at George Mason University and FHWA (2016). 2012 Toyota Camry Detailed "
                "Finite Element Model v5a. camry-detailed-v5a.key, lower trim 2000902 (2.70 mm, "
                "1050 kg/m³) and front door inner sheet 2000359 (0.70 mm, 7890 kg/m³). "
                "https://www.ccsa.gmu.edu/models/2012-toyota-camry/"
            ),
            conditions=(
                "Structural double-panel control using undeformed shell separation along +Y "
                "(0.0135 m) at native (X, Z) = (-1.85, 0.55) m for parallel limp sheets (2.835 "
                "and 5.523 kg/m²) with identical air on both sides over 125–2000 Hz. Excludes "
                "outer skin, hardware, openings, bending, damping and installed reflection phase."
            ),
            frequency_range_hz=(125, 2000),
        ),
        "tang_corduroy_c2": MaterialSource(
            kind="literature",
            reference=(
                "X. Tang et al. (2018). Acoustical analysis of corduroy fabric for sound "
                "absorption: Experiments and simulations. Tables 1–2, specimen C-2. "
                "https://doi.org/10.1177/1528083717725912"
            ),
            conditions=(
                "Cotton corduroy C-2 (0.2703 kg/m², indirectly estimated specific airflow "
                "resistance 2038 Pa·s/m) over a 0.020 m rigid-backed air gap (ASTM E1050 tube "
                "range 100–6300 Hz). Moving permeable sheet model for normal-incidence comparison; "
                "omits worn posture-dependent gap variation, body tissue impedance and installed "
                "reflection phase."
            ),
            frequency_range_hz=(100, 6300),
        ),
        "car_simulation": _SCATTER_PINARDI,
        "scattering_assumed": _SCATTER_ASSUMED,
    }
    surfaces = {
        "glass_windshield": MaterialSpec(
            model=MassLawPanel(12.8075),
            scattering=0.1,
            model_source="camry_glass",
            scattering_source="car_simulation",
        ),
        "glass_side_rear": MaterialSpec(
            model=MassLawPanel(9.049228),
            scattering=0.1,
            model_source="camry_glass",
            scattering_source="car_simulation",
        ),
        "seat_fabric": MaterialSpec(
            model=PermeableFacing(
                surface_mass=0.006,
                specific_resistance=30,
                backing=PorousStack(
                    layers=(
                        JCAModel(0.99, 17280, 2.79, 0.000186, 0.000187, 0.006),
                        _JAIN_CUSHION,
                    ),
                    air_gap=0,
                ),
            ),
            scattering=0.1,
            model_source="jain_seat_cutouts",
            scattering_source="car_simulation",
        ),
        "seat_leather": MaterialSpec(
            model=LimpMembrane(surface_mass=0.075, backing=_JAIN_CUSHION),
            scattering=0.1,
            model_source="jain_seat_cutouts",
            scattering_source="car_simulation",
        ),
        "headliner": MaterialSpec(
            model=PorousStack(
                layers=(
                    JCAModel(0.98, 34000, 1.18, 0.00006, 0.000087, 0.004),
                    JCAModel(0.8, 3200000, 2.56, 0.000006, 0.000024, 0.0008),
                    JCAModel(0.97, 87000, 2.52, 0.000037, 0.000119, 0.005),
                    JCAModel(0.99, 65000, 1.98, 0.000037, 0.000121, 0.016),
                ),
                air_gap=0,
            ),
            scattering=0.1,
            model_source="andra_headliner",
            scattering_source="car_simulation",
        ),
        "carpet": MaterialSpec(
            model=JCAModel(0.97, 120207, 2.54, 0.0001475, 0.0001475, 0.0115),
            scattering=0.3,
            model_source="liu_polyfelt_a1",
            scattering_source="scattering_assumed",
        ),
        "dashboard_trim": MaterialSpec(
            model=MassLawPanel(2.745),
            scattering=0.1,
            model_source="camry_dashboard",
            scattering_source="car_simulation",
        ),
        "door_panel": MaterialSpec(
            model=DoublePanel(2.835, 5.523, 0.0135),
            scattering=0.1,
            model_source="camry_door_trim",
            scattering_source="car_simulation",
        ),
        "occupant": MaterialSpec(
            model=PermeableFacing(
                surface_mass=0.2703,
                specific_resistance=2038,
                backing=RigidAirGap(0.02),
            ),
            scattering=0.75,
            model_source="tang_corduroy_c2",
            scattering_source="scattering_assumed",
        ),
    }
    return MaterialProfile(sources=sources, surfaces=surfaces)


def _corduroy_spec(
    label: str, mass: float, resistance: float
) -> tuple[MaterialSource, MaterialSpec]:
    source = MaterialSource(
        kind="literature",
        reference=(
            "X. Tang et al. (2018). Acoustical analysis of corduroy fabric for sound "
            f"absorption: Experiments and simulations. Tables 1–2, specimen {label}. "
            "https://doi.org/10.1177/1528083717725912"
        ),
        conditions=(
            f"Cotton corduroy {label} ({mass:.4f} kg/m², indirectly estimated specific airflow "
            f"resistance {resistance:g} Pa·s/m) over a 0.020 m rigid-backed air gap (ASTM E1050 "
            "tube range 100–6300 Hz). Moving permeable sheet model for normal-incidence comparison."
        ),
        frequency_range_hz=(100, 6300),
    )
    spec = MaterialSpec(
        model=PermeableFacing(
            surface_mass=mass, specific_resistance=resistance, backing=RigidAirGap(0.02)
        ),
        scattering=0.75,
        model_source=f"tang_corduroy_{label.lower().replace('-', '')}",
        scattering_source="scattering_assumed",
    )
    return source, spec


def _candidate_profiles() -> tuple[MaterialProfile, ...]:
    """Build five complete profiles whose per-zone subsets cover every sourced construction."""
    p0 = default_automotive_profile()

    # Profile 1: Lu C-LG5 + Camry front door glass; Atiénzar-Navarro T1 + Li PVC leather;
    # Xu & Lin jute felt headliner; Liu B1 carpet; Camry 938_dashtopmidcover;
    # Camry door station X=-2.35 m; Tang corduroy C-1.
    c1_src, c1_spec = _corduroy_spec("C-1", 0.2787, 1986.0)
    p1 = MaterialProfile(
        sources={
            "lu_clg5": MaterialSource(
                kind="literature",
                reference=(
                    "J. Lu (2017). Sound insulation panels having high interlayer thickness "
                    "factors. US 9,812,111 B1, Example 1 and Table 2, C-LG5. "
                    "https://patentimages.storage.googleapis.com/3a/a8/d8/dc8d3faf7ac88f/US9812111.pdf#page=20"
                ),
                conditions=(
                    "Laminated glass C-LG5 (1.6 + 0.7 mm glass + 0.84 mm PVB, 6.6 kg/m²) "
                    "modeled as an infinite limp panel over 500–4000 Hz (ASTM E90 200–10000 Hz). "
                    "Omits bending stiffness and coincidence reversal above 3 kHz."
                ),
                frequency_range_hz=(500, 4000),
            ),
            "camry_front_door_glass": MaterialSource(
                kind="literature",
                reference=(
                    "CCSA at George Mason University and FHWA (2016). 2012 Toyota Camry Detailed "
                    "Finite Element Model v5a. camry-detailed-v5a.key, front door panes 2000369 "
                    "and 2000554 (3.00 mm, 2573 kg/m³). "
                    "https://www.ccsa.gmu.edu/models/2012-toyota-camry/"
                ),
                conditions=(
                    "Structural mass-law control (7.719 kg/m²) for tempered side glass over "
                    "500–4000 Hz. Omits bending stiffness, seals and installed reflection phase."
                ),
                frequency_range_hz=(500, 4000),
            ),
            "atienzar_t1": MaterialSource(
                kind="literature",
                reference=(
                    "R. Atiénzar-Navarro, R. del Rey, J. Alba, V. J. Sánchez-Morcillo and R. Picó "
                    "(2020). Sound Absorption Properties of Perforated Recycled Polyurethane Foams "
                    "Reinforced with Woven Fabric. Tables 2–3 and Fig. 12, fabric T1 on "
                    "unperforated recycled PU foam. https://doi.org/10.3390/polym12020401"
                ),
                conditions=(
                    "Woven fabric T1 (0.398 kg/m², midpoint resistance 408.6 Pa·s/m) over 20 mm "
                    "unperforated recycled PU foam JCA on a rigid backing (ISO 10534-2 tube "
                    "comparison, 500–3150 Hz). Omits installed seat tension and reflection phase."
                ),
                frequency_range_hz=(500, 3150),
            ),
            "li_pvc_facing": MaterialSource(
                kind="literature",
                reference=(
                    "Hongfu Li, Ying Wu, Lingyan Wu, Changwei Cui and Kangmin Niu (2024). "
                    "Innovative CF/PVC Foam Applicated for Automotive Synthetic Leather with "
                    "High-Performance and Reduced VOC Emissions. Section 2.4 and Table 2, PVC "
                    "foam column. https://doi.org/10.3390/ma17051076"
                ),
                conditions=(
                    "Complete synthetic PVC leather facing mass (0.765 kg/m²) modeled as an "
                    "impervious limp sheet over the Jain et al. 40 mm seat cushion. Installed "
                    "acoustic impedance and leakage were not measured."
                ),
            ),
            "jain_cushion": _JAIN_SOURCE,
            "xu_lin_jute": MaterialSource(
                kind="literature",
                reference=(
                    "X. Xu and P. Lin (2021). Parameter identification of sound absorption model "
                    "of porous materials based on modified particle swarm optimization algorithm. "
                    "Sections 5.1–5.3, Tables 2–3, jute felt MPSO fit. "
                    "https://doi.org/10.1371/journal.pone.0250950"
                ),
                conditions=(
                    "Rigid-backed 18.79 mm jute felt (ISO 10534-2 tubes, 250–6000 Hz; automotive "
                    "ceiling/trim application). No installed roof cavity or phase validation."
                ),
                frequency_range_hz=(250, 6000),
            ),
            "liu_b1": MaterialSource(
                kind="literature",
                reference=(
                    "Zhengqing Liu (2018). Acoustical prediction of the effect of porous "
                    "materials on the noise level inside a coupled structural and acoustic "
                    "system. RMIT University PhD thesis, Table 6.1, specimen B1. "
                    "https://doi.org/10.25439/rmt.27599475"
                ),
                conditions=(
                    "Commercial automotive polyester/polypropylene trim with double scrim "
                    "(11.87 mm) modeled as a rigid-backed JCA layer (two impedance tubes, "
                    "50–6400 Hz). No installed floor mounting or reflection-phase validation."
                ),
                frequency_range_hz=(50, 6400),
            ),
            "camry_dash_mid": MaterialSource(
                kind="literature",
                reference=(
                    "CCSA at George Mason University and FHWA (2016). 2012 Toyota Camry Detailed "
                    "Finite Element Model v5a. camry-detailed-v5a.key, part 2000719 "
                    "(938_dashtopmidcover, 2.520 mm uniform thickness, 915 kg/m³). "
                    "https://www.ccsa.gmu.edu/models/2012-toyota-camry/"
                ),
                conditions=(
                    "Structural mass-law shell control (2.3058 kg/m²) over 500–4000 Hz. Omits "
                    "bending stiffness, cavity, vents and installed reflection phase."
                ),
                frequency_range_hz=(500, 4000),
            ),
            "camry_door_rear_station": MaterialSource(
                kind="literature",
                reference=(
                    "CCSA at George Mason University and FHWA (2016). 2012 Toyota Camry Detailed "
                    "Finite Element Model v5a. camry-detailed-v5a.key, lower trim 2000902 and "
                    "front door inner sheet 2000359 at native (X, Z) = (-2.35, 0.55) m. "
                    "https://www.ccsa.gmu.edu/models/2012-toyota-camry/"
                ),
                conditions=(
                    "Structural double-panel control using undeformed shell separation along +Y "
                    "(0.0841 m) for parallel limp sheets (2.835 and 5.523 kg/m²) over 125–2000 Hz. "
                    "Excludes outer skin, hardware, openings, bending and installed phase."
                ),
                frequency_range_hz=(125, 2000),
            ),
            c1_spec.model_source: c1_src,
            "car_simulation": _SCATTER_PINARDI,
            "scattering_assumed": _SCATTER_ASSUMED,
        },
        surfaces={
            "glass_windshield": MaterialSpec(
                model=MassLawPanel(6.6),
                scattering=0.1,
                model_source="lu_clg5",
                scattering_source="car_simulation",
            ),
            "glass_side_rear": MaterialSpec(
                model=MassLawPanel(7.719),
                scattering=0.1,
                model_source="camry_front_door_glass",
                scattering_source="car_simulation",
            ),
            "seat_fabric": MaterialSpec(
                model=PermeableFacing(
                    surface_mass=0.398,
                    specific_resistance=408.6,
                    backing=JCAModel(0.88, 20450, 1.07, 52.1e-6, 104.2e-6, 0.02),
                ),
                scattering=0.1,
                model_source="atienzar_t1",
                scattering_source="car_simulation",
            ),
            "seat_leather": MaterialSpec(
                model=LimpMembrane(surface_mass=0.765, backing=_JAIN_CUSHION),
                scattering=0.1,
                model_source="li_pvc_facing",
                backing_source="jain_cushion",
                scattering_source="car_simulation",
            ),
            "headliner": MaterialSpec(
                model=PorousStack(
                    layers=(JCAModel(0.96, 12742, 1.0, 267e-6, 267e-6, 0.01879),), air_gap=0
                ),
                scattering=0.1,
                model_source="xu_lin_jute",
                scattering_source="car_simulation",
            ),
            "carpet": MaterialSpec(
                model=JCAModel(0.98, 65795, 1.0, 15.7e-6, 146.2e-6, 0.01187),
                scattering=0.3,
                model_source="liu_b1",
                scattering_source="scattering_assumed",
            ),
            "dashboard_trim": MaterialSpec(
                model=MassLawPanel(2.3058),
                scattering=0.1,
                model_source="camry_dash_mid",
                scattering_source="car_simulation",
            ),
            "door_panel": MaterialSpec(
                model=DoublePanel(2.835, 5.523, 0.0841),
                scattering=0.1,
                model_source="camry_door_rear_station",
                scattering_source="car_simulation",
            ),
            "occupant": c1_spec,
        },
    )

    # Profile 2: Lu C-LG7 + Camry rear door main glass; Atiénzar-Navarro T2 + Li CF/PVC leather;
    # Egab SM200L headliner; Cai PU floor foam; Camry 939_dashpasscover; Tang corduroy C-3.
    c3_src, c3_spec = _corduroy_spec("C-3", 0.2856, 1681.0)
    p2 = MaterialProfile(
        sources={
            "lu_clg7": MaterialSource(
                kind="literature",
                reference=(
                    "J. Lu (2017). Sound insulation panels having high interlayer thickness "
                    "factors. US 9,812,111 B1, Example 1 and Table 2, C-LG7. "
                    "https://patentimages.storage.googleapis.com/3a/a8/d8/dc8d3faf7ac88f/US9812111.pdf#page=20"
                ),
                conditions=(
                    "Laminated glass C-LG7 (3.0 + 0.7 mm glass + 0.84 mm PVB, 10.1 kg/m²) "
                    "modeled as an infinite limp panel over 500–4000 Hz (ASTM E90 200–10000 Hz). "
                    "Omits bending stiffness and coincidence reversal above 3 kHz."
                ),
                frequency_range_hz=(500, 4000),
            ),
            "camry_rear_door_glass": MaterialSource(
                kind="literature",
                reference=(
                    "CCSA at George Mason University and FHWA (2016). 2012 Toyota Camry Detailed "
                    "Finite Element Model v5a. camry-detailed-v5a.key, rear door main panes "
                    "2000365 and 2000547 (4.14 mm, 2573 kg/m³). "
                    "https://www.ccsa.gmu.edu/models/2012-toyota-camry/"
                ),
                conditions=(
                    "Structural mass-law control (10.65222 kg/m²) for thicker side glass over "
                    "500–4000 Hz. Omits bending stiffness, seals and installed reflection phase."
                ),
                frequency_range_hz=(500, 4000),
            ),
            "atienzar_t2": MaterialSource(
                kind="literature",
                reference=(
                    "R. Atiénzar-Navarro, R. del Rey, J. Alba, V. J. Sánchez-Morcillo and R. Picó "
                    "(2020). Sound Absorption Properties of Perforated Recycled Polyurethane Foams "
                    "Reinforced with Woven Fabric. Tables 2–3 and Fig. 12, fabric T2 on "
                    "unperforated recycled PU foam. https://doi.org/10.3390/polym12020401"
                ),
                conditions=(
                    "Woven fabric T2 (0.478 kg/m², midpoint resistance 380.8 Pa·s/m) over 20 mm "
                    "unperforated recycled PU foam JCA on a rigid backing (ISO 10534-2 tube "
                    "comparison, 500–3150 Hz). Omits installed seat tension and reflection phase."
                ),
                frequency_range_hz=(500, 3150),
            ),
            "li_cf_pvc_facing": MaterialSource(
                kind="literature",
                reference=(
                    "Hongfu Li, Ying Wu, Lingyan Wu, Changwei Cui and Kangmin Niu (2024). "
                    "Innovative CF/PVC Foam Applicated for Automotive Synthetic Leather with "
                    "High-Performance and Reduced VOC Emissions. Section 2.4 and Table 2, CF/PVC "
                    "foam column. https://doi.org/10.3390/ma17051076"
                ),
                conditions=(
                    "Complete carbon-fiber/PVC synthetic leather facing mass (0.773 kg/m²) "
                    "modeled as an impervious limp sheet over the Jain et al. 40 mm seat cushion. "
                    "Installed acoustic impedance and leakage were not measured."
                ),
            ),
            "jain_cushion": _JAIN_SOURCE,
            "egab_sm200l": MaterialSource(
                kind="literature",
                reference=(
                    "L. Egab, X. Wang, M. Fard and R. Jazar (2012). Prediction and measurement "
                    "of the acoustic properties of automotive sound absorbing materials. ISMA "
                    "2012, Table 1 and Figs. 5–6, nonwoven trim SM200L. "
                    "https://past.isma-isaac.be/downloads/isma2012/papers/isma2012_0102.pdf#page=3"
                ),
                conditions=(
                    "Automotive nonwoven trim SM200L (13 mm) modeled as a rigid-backed JCA layer "
                    "over 500–4000 Hz (tube and Alpha Cabin checks). Omits roof cavity and phase."
                ),
                frequency_range_hz=(500, 4000),
            ),
            "cai_floor_foam": MaterialSource(
                kind="literature",
                reference=(
                    "Chi Cai, Yasi Duan, Tianjin Wang, An Wang, Xiao Wang, Yuanyuan Shi, Xikang "
                    "Xiao and Yizhe Huang (2026). Design and Validation of a PU–Six-Cavity "
                    "Helmholtz Metamaterial Composite Acoustic Package for Broadband Noise "
                    "Reduction in Commercial Vehicle Cabs. Table 1 and Section 2.3. "
                    "https://doi.org/10.3390/ma19163490"
                ),
                conditions=(
                    "Commercial cab 30 mm PU acoustic package foam modeled alone as a rigid-backed "
                    "JCA layer over 200–4000 Hz, without resonator or separate carpet facing."
                ),
                frequency_range_hz=(200, 4000),
            ),
            "camry_dash_pass": MaterialSource(
                kind="literature",
                reference=(
                    "CCSA at George Mason University and FHWA (2016). 2012 Toyota Camry Detailed "
                    "Finite Element Model v5a. camry-detailed-v5a.key, part 2000718 "
                    "(939_dashpasscover, 3.700 mm uniform thickness, 915 kg/m³). "
                    "https://www.ccsa.gmu.edu/models/2012-toyota-camry/"
                ),
                conditions=(
                    "Structural mass-law shell control (3.3855 kg/m²) over 500–4000 Hz. Omits "
                    "bending stiffness, cavity, vents and installed reflection phase."
                ),
                frequency_range_hz=(500, 4000),
            ),
            "camry_door_trim": p0.sources["camry_door_trim"],
            c3_spec.model_source: c3_src,
            "car_simulation": _SCATTER_PINARDI,
            "scattering_assumed": _SCATTER_ASSUMED,
        },
        surfaces={
            "glass_windshield": MaterialSpec(
                model=MassLawPanel(10.1),
                scattering=0.1,
                model_source="lu_clg7",
                scattering_source="car_simulation",
            ),
            "glass_side_rear": MaterialSpec(
                model=MassLawPanel(10.65222),
                scattering=0.1,
                model_source="camry_rear_door_glass",
                scattering_source="car_simulation",
            ),
            "seat_fabric": MaterialSpec(
                model=PermeableFacing(
                    surface_mass=0.478,
                    specific_resistance=380.8,
                    backing=JCAModel(0.88, 20450, 1.07, 52.1e-6, 104.2e-6, 0.02),
                ),
                scattering=0.1,
                model_source="atienzar_t2",
                scattering_source="car_simulation",
            ),
            "seat_leather": MaterialSpec(
                model=LimpMembrane(surface_mass=0.773, backing=_JAIN_CUSHION),
                scattering=0.1,
                model_source="li_cf_pvc_facing",
                backing_source="jain_cushion",
                scattering_source="car_simulation",
            ),
            "headliner": MaterialSpec(
                model=PorousStack(
                    layers=(JCAModel(0.99, 36000, 1.1, 109e-6, 218e-6, 0.013),), air_gap=0
                ),
                scattering=0.1,
                model_source="egab_sm200l",
                scattering_source="car_simulation",
            ),
            "carpet": MaterialSpec(
                model=JCAModel(0.98, 15000, 1.2, 150e-6, 300e-6, 0.03),
                scattering=0.3,
                model_source="cai_floor_foam",
                scattering_source="scattering_assumed",
            ),
            "dashboard_trim": MaterialSpec(
                model=MassLawPanel(3.3855),
                scattering=0.1,
                model_source="camry_dash_pass",
                scattering_source="car_simulation",
            ),
            "door_panel": p0.surfaces["door_panel"],
            "occupant": c3_spec,
        },
    )

    # Profile 3: Egab SM300L headliner + Tang corduroy C-4 (other zones excluded by zone_candidates).
    c4_src, c4_spec = _corduroy_spec("C-4", 0.2663, 625.0)
    p3 = MaterialProfile(
        sources={
            **p0.sources,
            "egab_sm300l": MaterialSource(
                kind="literature",
                reference=(
                    "L. Egab, X. Wang, M. Fard and R. Jazar (2012). Prediction and measurement "
                    "of the acoustic properties of automotive sound absorbing materials. ISMA "
                    "2012, Table 1 and Figs. 5–6, nonwoven trim SM300L. "
                    "https://past.isma-isaac.be/downloads/isma2012/papers/isma2012_0102.pdf#page=3"
                ),
                conditions=(
                    "Automotive nonwoven trim SM300L (21 mm) modeled as a rigid-backed JCA layer "
                    "over 500–4000 Hz (tube and Alpha Cabin checks). Omits roof cavity and phase."
                ),
                frequency_range_hz=(500, 4000),
            ),
            c4_spec.model_source: c4_src,
        },
        surfaces={
            **p0.surfaces,
            "headliner": MaterialSpec(
                model=PorousStack(
                    layers=(JCAModel(0.99, 31288, 1.5, 109e-6, 218e-6, 0.021),), air_gap=0
                ),
                scattering=0.1,
                model_source="egab_sm300l",
                scattering_source="car_simulation",
            ),
            "occupant": c4_spec,
        },
    )

    # Profile 4: Tang corduroy C-5 (other zones excluded by zone_candidates).
    c5_src, c5_spec = _corduroy_spec("C-5", 0.2797, 472.0)
    p4 = MaterialProfile(
        sources={**p0.sources, c5_spec.model_source: c5_src},
        surfaces={**p0.surfaces, "occupant": c5_spec},
    )

    return (p0, p1, p2, p3, p4)


def automotive_material_bounds(
    *,
    frequencies_hz: ArrayLike = (500.0, 1000.0, 2000.0),
    air: Air = Air(),
) -> MaterialBounds:
    """Return bounded, literature-sourced seven-zone candidates for seeded sampling.

    Each zone draws uniformly from its own verified primary-literature candidates
    (3 glass, 3 seat, 4 headliner, 3 carpet, 3 dashboard, 2 door, 5 occupant;
    3,240 combinations total) within the shared 500–2000 Hz band, with explicit SI
    limits and per-specimen allowed combinations enforced at construction time.
    """
    return MaterialBounds(
        profiles=_candidate_profiles(),
        frequencies_hz=frequencies_hz,
        air=air,
        limits=AUTOMOTIVE_SI_LIMITS,
        allowed_combinations=AUTOMOTIVE_ALLOWED_COMBINATIONS,
        zone_candidates={
            "glass": (0, 1, 2),
            "seats": (0, 1, 2),
            "headliner": (0, 1, 2, 3),
            "carpet": (0, 1, 2),
            "dashboard_trim": (0, 1, 2),
            "door_panel": (0, 1),
            "occupant": (0, 1, 2, 3, 4),
        },
    )
