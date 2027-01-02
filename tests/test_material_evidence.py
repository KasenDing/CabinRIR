"""Published layer calculations and a synthetic four-column spectrum."""

import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.materials import (
    Air,
    JCAModel,
    LimpSheet,
    MaterialBounds,
    MikiModel,
    PermeableFacing,
    PorousStack,
    compose_material_profile,
    load_material_profile,
    sample_material_profile,
)

pytestmark = pytest.mark.geometry

ROOT = Path(__file__).resolve().parents[1]
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(ROOT / "scripts"))
    import check_material_evidence as report
    from _material_checks import EXAMPLE, carpets, installed, pads, roof, seats, textiles


def test_topics_cover_the_full_report_in_order(capsys: pytest.CaptureFixture[str]) -> None:
    reports = []
    for topic in ("installed", "roof", "seats", "pads", "carpets", "textiles"):
        report.main(["--topic", topic])
        reports.append(capsys.readouterr().out)
    report.main([])
    assert capsys.readouterr().out == "\n".join(reports)


def test_selected_topics_run_once_in_report_order(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected() -> None:
        pytest.fail("ran an unselected group")

    monkeypatch.setitem(report.TOPICS, "installed", unexpected)
    report.main(["--topic", "textiles", "--topic", "seats", "--topic", "seats"])
    assert capsys.readouterr().out == "\n\n".join((*seats.tables(), *textiles.tables())) + "\n"
    with pytest.raises(SystemExit) as exc:
        report.main(["--topic", "unknown"])
    assert exc.value.code == 2 and not capsys.readouterr().out


def test_installed_report_from_another_directory(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_material_evidence.py"), "--topic", "installed"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == "\n\n".join(installed.tables()) + "\n"


def test_cabin_trim_octaves_use_normal_incidence_and_full_bands() -> None:
    profile = load_material_profile(EXAMPLE)
    table = installed.cabin_trim_bands(profile)
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    for tag in ("carpet", "headliner"):
        surface = profile.surfaces[tag]
        for center in (500, 1000, 2000, 4000):
            # Denser, linear frequency grid and independent pressure-to-power conversion.
            f = np.linspace(center / np.sqrt(2), center * np.sqrt(2), 4097)
            z = surface.model.surface_impedance(np.r_[center, f]) / Air().z0
            alpha = 4 * z.real / np.abs(z + 1) ** 2
            assert (
                f"| {tag} | {center} | {alpha[0]:.3f} | {alpha.min():.3f} | {alpha.max():.3f} |"
                in table
            )

    # All centers are supported, but part of the first octave is outside the source band.
    key = profile.surfaces["headliner"].model_source
    sources = dict(profile.sources)
    sources[key] = replace(sources[key], frequency_range_hz=(400, 6000))
    with pytest.raises(ValueError, match="headliner source"):
        installed.cabin_trim_bands(replace(profile, sources=sources))


def test_gap_bounds_match_a_direct_sweep_of_rigid_wall_depths() -> None:
    profile = load_material_profile(EXAMPLE)
    table = installed.installed_gap_comparison(profile)
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # Propagate pressure and normalized velocity from a rigid wall through
    # half a wavelength of gap depths and then the fixed front layer.
    air = Air()
    phase = np.linspace(0, np.pi, 16385)
    p, u = np.cos(phase), 1j * np.sin(phase)
    for tag, z in (("headliner", 3.4 - 4.4j), ("carpet", 1.7 - 3.3j)):
        layer = profile.surfaces[tag].model
        zc, k = layer._waves(np.array([1000.0]), air)
        c, s = np.cos(k * layer.thickness), 1j * np.sin(k * layer.thickness)
        front_p = c * p + s * (zc / air.z0) * u
        front_u = c * u + s * (air.z0 / zc) * p
        errors = abs((front_p - front_u) / (front_p + front_u) - (z - 1) / (z + 1))
        row = next(line for line in table.splitlines() if line.startswith(f"| {tag} | Car |"))
        assert float(row.split("|")[3]) == pytest.approx(errors[0], abs=5e-5)
        assert float(row.split("|")[6]) == pytest.approx(errors.min(), abs=5e-5)


def test_carpet_changes_sum_band_powers_before_subtracting_totals() -> None:
    change = installed._carpet_level_change
    # Only band three rises. Power changes from 10 + 10 + 10 to 10 + 10 + 100.
    off = (10, 10, 10, 14.8)
    on = (10, 10, 20, 20.8)
    expected = np.array([0, 0, 10, 6, 10 * np.log10(4)])
    np.testing.assert_allclose(change(off, on), expected)
    np.testing.assert_allclose(change(on, off), -expected)
    for offset in (-50, 4000):
        np.testing.assert_allclose(
            change(tuple(x + offset for x in off), tuple(x + offset for x in on)), expected
        )
    with pytest.raises(ValueError, match="printed total"):
        change(off, (10, 10, 20, 21.0))
    with pytest.raises(ValueError, match="finite band"):
        change(off, (10, 10, np.nan, 20.8))


def test_installed_carpet_pairing_and_rounding() -> None:
    table = installed.installed_carpet_comparison()
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # On minus off in the upper band, from the four matched Actual columns.
    effects = np.array([97.4 - 100.1, 89.7 - 94.4, 93.8 - 100.2, 89.8 - 93.6])
    np.testing.assert_allclose(
        [float(row.split("|")[4]) for row in table.splitlines()[2:6]], effects
    )
    interaction = effects @ [1, -1, -1, 1]
    endpoints = [interaction + sum(errors) for errors in product((-0.05, 0.05), repeat=8)]
    assert f"[{min(endpoints):+.1f}, {max(endpoints):+.1f}]" in table


def test_assemblies_use_diffuse_absorption_over_third_octaves() -> None:
    profile = load_material_profile(EXAMPLE)
    table = installed.assembly_comparison(profile)
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # Midpoint integration over incidence cosine, weighted by projected area.
    u = (np.arange(8192) + 0.5) / 8192
    for tag in ("headliner", "door_panel", "dashboard_trim"):
        surface = profile.surfaces[tag]
        for center in (500, 1000, 2000):
            f = center * np.array([2 ** (-1 / 6), 1, 2 ** (1 / 6)])
            z = surface.model.surface_impedance(f)[:, None] / Air().z0
            alpha = (8 * u**2 * z.real / np.abs(1 + z * u) ** 2).mean(axis=1)
            assert (
                f"| {tag} | {center} | {alpha[1]:.3f} | {alpha.min():.3f} | {alpha.max():.3f} |"
                in table
            )

    key = profile.surfaces["door_panel"].model_source
    sources = dict(profile.sources)
    sources[key] = replace(sources[key], frequency_range_hz=(500, 3000))
    with pytest.raises(ValueError, match="door_panel source"):
        installed.assembly_comparison(replace(profile, sources=sources))


def test_in_car_angle_envelope_matches_independent_pressure_sweep() -> None:
    profile = load_material_profile(EXAMPLE)
    table = installed.cabin_angle_comparison(profile)
    guide = (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # Sweep angle directly, resolving the narrow glass peak near grazing.
    u = np.cos(np.linspace(0, np.pi / 2, 4097))
    for label, model_tag, candidate in (
        ("Headliner", "headliner", profile),
        ("Leather seat", "seat_leather", profile),
        ("Side glass", "glass_side_rear", profile),
        ("Leather cutout", "seat_leather", seats.seat_cutouts(profile)),
    ):
        model = candidate.surfaces[model_tag].model
        maxima = []
        for center in (500, 630, 1000, 2000):
            if label == "Leather cutout" and center == 500:
                assert f"| {label} | 500 |" not in table
                maxima.append("—")
                continue
            f = np.geomspace(center / 2 ** (1 / 6), center * 2 ** (1 / 6), 129)
            z = model.surface_impedance(f)[:, None] / Air().z0
            absorption = 1 - abs((z * u - 1) / (z * u + 1)) ** 2
            assert (
                f"| {label} | {center} | {absorption[64, 0]:.3f} | "
                f"{model.diffuse_absorption([center])[0]:.3f} | {absorption.max():.3f} |" in table
            )
            maxima.append(f"{absorption.max():.3f}")
        assert f"| {label}, maximum | {' | '.join(maxima)} |" in guide

    key = profile.surfaces["headliner"].model_source
    sources = dict(profile.sources)
    sources[key] = replace(sources[key], frequency_range_hz=(500, 3000))
    with pytest.raises(ValueError, match="headliner source"):
        installed.cabin_angle_comparison(replace(profile, sources=sources))


def test_front_trim_ranges_and_constant_resistance_limit() -> None:
    profile = load_material_profile(EXAMPLE)
    report = installed.front_trim_comparison(profile)
    assert report in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    u = np.cos(np.deg2rad(np.linspace(0, 75, 2049)))
    for tag in ("dashboard_trim", "seat_fabric", "seat_leather"):
        row = f"| {tag} |"
        for center in (500, 1000, 2000):
            f = np.geomspace(center / 2 ** (1 / 6), center * 2 ** (1 / 6), 129)
            z = profile.surfaces[tag].model.surface_impedance(f)[:, None] / Air().z0
            alpha = 1 - abs((z * u - 1) / (z * u + 1)) ** 2
            row += f" {alpha.min():.3f}–{alpha.max():.3f} |"
        assert row in report

    # Solve α(1+x)² = 4x for both sides of the perfect match, x = R cos(θ)/Z0.
    roots = [np.roots([a, 2 * a - 4, a]) for a in (0.18, 0.60)]
    best = max(min(x, y) / max(x, y) for x, y in product(*roots))
    angle = np.degrees(np.arccos(best))
    assert angle > 75 and f"{angle:.2f}°" in report


def test_sheet_motion_over_an_air_space() -> None:
    table = textiles.sheet_comparison()
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    air = Air()
    f = np.array([500, 800])
    foam = MikiModel(16_000, 0.08)
    # Propagate pressure and velocity from a rigid wall with unit pressure.
    phase = 2 * np.pi * f * 0.100 / air.c0
    p, u = np.cos(phase), 1j * np.sin(phase) / air.z0
    for name, mass, resistance in (("3501BD", 0.050, 202.1), ("RW2250", 0.250, 1350)):
        textile = PermeableFacing(mass, resistance, foam)
        sheet = textile.surface_impedance(f) - foam.surface_impedance(f)
        for label, z in (("Fixed", resistance), ("Free", sheet)):
            # Sheet dissipation divided by forward power. The air space is lossless.
            forward = (p + (z + air.z0) * u) / 2
            energy = np.real(z) * air.z0 * abs(u / forward) ** 2
            assert f"| {name} | {label} | {energy[0]:.4f} | {energy[1]:.4f} |" in table


def test_corduroy_mean_and_peak_use_different_checks() -> None:
    table = textiles.corduroy_comparison(load_material_profile(EXAMPLE))
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # C-5, Eqs. 6–10. Use the sheet admittance and a finer midpoint grid.
    air = Air()
    hz = np.arange(100.25, 6300, 0.5)
    omega = 2 * np.pi * hz
    sheet = 1 / (1 / 472 + 1 / (1j * omega * 0.2797))
    row = table.splitlines()[-1].strip("| ").split(" | ")
    for gap, measured, delta in zip(
        (0.010, 0.020, 0.030), (0.718, 0.773, 0.639), row[3:6], strict=True
    ):
        z = sheet / air.z0 - 1j / np.tan(omega * gap / air.c0)
        alpha = 4 * z.real / abs(1 + z) ** 2
        assert float(delta) == pytest.approx(alpha.mean() - measured, abs=0.0005)
        if gap == 0.020:
            assert abs(hz[alpha.argmax()] - 4081) < 0.5
            assert row[-1] == "4081 / 2626"


def test_corduroy_zone_matches_the_c2_tube_comparison() -> None:
    base = load_material_profile(ROOT / "configs/materials/trim_comparison.json")
    example = compose_material_profile(
        base,
        ROOT / "configs/examples/corduroy_c2.json",
        zones=["occupant"],
        frequencies_hz=[1500, 2000],
    )
    # Select by specimen, independently of the order used for random draws.
    (control,) = (
        profile
        for profile in report.corduroy_bounds(base, 0.020, frequencies_hz=[1500, 2000]).profiles
        if "C-2" in profile.sources["corduroy"].reference
    )
    cloth = example.surfaces["occupant"]
    assert cloth.model == control.surfaces["occupant"].model
    assert example.sources[cloth.model_source] == control.sources["corduroy"]
    assert cloth.scattering == control.surfaces["occupant"].scattering
    # Tang et al., Table 4 reports a maximum of 1.000 at 1066 Hz for this gap.
    hz = np.arange(100, 6301)
    alpha = cloth.model.absorption(hz)
    assert hz[alpha.argmax()] == 937
    assert alpha[hz == 1066].item() == pytest.approx(0.863, abs=0.0005)


@pytest.mark.parametrize("gap_m", [0.010, 0.020, 0.030])
def test_corduroy_draws_keep_mass_resistance_and_mounting(gap_m: float) -> None:
    base = load_material_profile(EXAMPLE)
    base = replace(base, sources={**base.sources, "corduroy": base.sources["trim"]})
    bounds = report.corduroy_bounds(base, gap_m)
    pairs = [(0.2787, 1986), (0.2703, 2038), (0.2856, 1681), (0.2663, 625), (0.2797, 472)]
    for i, (profile, pair) in enumerate(zip(bounds.profiles, pairs, strict=True), start=1):
        assert profile.sources["corduroy"] == base.sources["trim"]
        assert all(profile.surfaces[k] == v for k, v in base.surfaces.items() if k != "occupant")
        spec = profile.surfaces["occupant"]
        assert (spec.model.surface_mass, spec.model.specific_resistance) == pair
        assert spec.model.backing.depth == gap_m
        source = profile.sources[spec.model_source]
        assert f"C-{i}" in source.reference and "10.1177/1528083717725912" in source.reference
        assert f"{gap_m:.3f} m" in source.conditions
        assert source.frequency_range_hz == (100, 6300)
    seen = set()
    for seed in range(100):
        draw = sample_material_profile(seed, bounds=bounds)
        assert draw.to_dict() == sample_material_profile(seed, bounds=bounds).to_dict()
        spec = draw.surfaces["occupant"]
        assert spec.scattering == base.surfaces["occupant"].scattering
        i = pairs.index((spec.model.surface_mass, spec.model.specific_resistance))
        assert f"C-{i + 1}" in draw.sources[spec.model_source].reference
        seen.add(i)
    assert len(seen) == len(pairs)


def test_carpet_and_clothing_draws_exclude_the_other_sets_base_materials() -> None:
    base = load_material_profile(EXAMPLE)
    floor = report.carpet_bounds(base, 0.0)
    clothes = report.corduroy_bounds(base, 0.020, frequencies_hz=floor.frequencies_hz)
    bounds = MaterialBounds(
        profiles=(*floor.profiles, *clothes.profiles),
        frequencies_hz=floor.frequencies_hz,
        zone_candidates={"carpet": range(3), "occupant": range(3, 8)},
        limits={**floor.limits, **clothes.limits},
        allowed_combinations=clothes.allowed_combinations,
    )
    seen = set()
    for seed in range(100):
        sample = sample_material_profile(seed, bounds=bounds)
        carpet = sample.surfaces["carpet"].model
        sheet = sample.surfaces["occupant"].model
        assert carpet.air_gap == 0.0 and sheet.backing.depth == 0.020
        seen.add((carpet.layers[0].flow_resistivity, sheet.surface_mass, sheet.specific_resistance))
    pairs = next(iter(clothes.allowed_combinations.values()))
    assert seen == {(sigma, *pair) for sigma in (75_000, 99_000, 121_000) for pair in pairs}


def test_corduroy_rejects_untested_inputs() -> None:
    base = load_material_profile(EXAMPLE)
    for gap in (0.0, 0.015, 20, True):
        with pytest.raises(ValueError, match="gap_m"):
            report.corduroy_bounds(base, gap)
    with pytest.raises(ValueError, match="occupant.*6301 Hz"):
        report.corduroy_bounds(base, 0.020, frequencies_hz=[6301])
    bounds = report.corduroy_bounds(base, 0.020)
    a, b = bounds.profiles[:2]
    spec = a.surfaces["occupant"]
    mixed = replace(
        spec.model, specific_resistance=b.surfaces["occupant"].model.specific_resistance
    )
    bad = replace(a, surfaces={**a.surfaces, "occupant": replace(spec, model=mixed)})
    with pytest.raises(ValueError, match="not an allowed combination"):
        replace(bounds, profiles=[a, bad])


def test_panel_predictions() -> None:
    table = roof.panel_comparison()
    assert "0.2210 | 0.3804 | 0.6795" in table
    assert "0.1974 | 0.3662 | 0.6700" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_roof_reactance_difference_is_independent_of_sheet_mass() -> None:
    air = Air()
    f = np.array([1000.0, 2000.0])
    layer = load_material_profile(EXAMPLE).surfaces["headliner"].model
    bound = installed._roof_reactance_bound
    for depth in (0.01, 0.05, air.c0 / 6000, 0.08):
        gap = -1 / np.tan(2 * np.pi * f * depth / air.c0)
        expected = gap[1] - 2 * gap[0]
        assert expected >= np.sqrt(3) - 1e-12
        for mass in (0.03, 0.3):
            stack = PorousStack((layer, LimpSheet(mass)), air_gap=depth)
            z = stack.surface_impedance(f) / air.z0
            assert bound(layer, z, 0, 0) == pytest.approx(expected, abs=1e-11)
    with pytest.raises(ValueError, match="rigid-load pole"):
        bound(layer, layer.surface_impedance(f) / air.z0, 0.01, 0)


def test_roof_support_bounds_cover_plot_and_common_plane_changes() -> None:
    profile = load_material_profile(EXAMPLE)
    table = installed.roof_support_comparison(profile)
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # Move pressure and velocity through air and the porous layer directly.
    air = Air()
    f = np.array([1000.0, 2000.0])
    phase = 2 * np.pi * f * np.linspace(-0.001, 0.001, 21)[:, None, None] / air.c0
    dz = np.array([a + 1j * b for a, b in product((-1, 0, 1), repeat=2)])[:, None]
    for layer in roof._panel_models(profile).values():
        zc, k = layer._waves(f, air)
        t = 1j * np.tan(k * layer.thickness)
        for error, plane in ((0, 0), (0.3, 0), (0.5, 0), (0.3, 0.001), (0.5, 0.001)):
            z = np.array([3.4 - 4.4j, 0.6 - 2.4j]) + error * dz
            angle = phase if plane else 0
            p = z * np.cos(angle) - 1j * np.sin(angle)
            u = np.cos(angle) - 1j * z * np.sin(angle)
            x = ((p - t * zc / air.z0 * u) / (u - t * air.z0 / zc * p)).imag
            peak = (x[..., 1].max(axis=-1) - 2 * x[..., 0].min(axis=-1)).max()
            upper = installed._roof_reactance_bound(layer, installed.ROOF_Z, error, plane)
            assert peak <= upper + 1e-12
            assert (upper < np.sqrt(3)) == (error < 0.5 or not plane)


def test_damped_sheet_can_match_the_wider_roof_allowance() -> None:
    # Synthetic forward example. Allow a 1 mm overcorrection at the front.
    air = Air()
    f = np.array([1000.0, 2000.0])
    omega = 2 * np.pi * f
    layer = roof._panel_models(load_material_profile(EXAMPLE))["JCAL direct"]
    zc, k = layer._waves(f, air)
    rear = 1100 + 1j * (omega * 0.39 - air.z0 / np.tan(omega * 0.05 / air.c0))
    t = 1j * np.tan(k * layer.thickness)
    front = (rear + t * zc) / (1 + t * rear / zc) / air.z0
    r = (front - 1) / (front + 1) * np.exp(2j * omega * 0.001 / air.c0)
    z = (1 + r) / (1 - r)
    np.testing.assert_allclose(z, [3.82 - 3.97j, 0.61 - 1.97j], atol=0.005)
    error = z - installed.ROOF_Z
    assert 0.3 < max(abs(error.real).max(), abs(error.imag).max()) < 0.5


def test_pet_headliner_keeps_the_order_and_checks_the_band() -> None:
    decoration, base = roof.PET_HEADLINER
    assert decoration == MikiModel(48_000, 0.003)
    assert base == MikiModel(132_000, 0.0035)
    for f in (1000, 1320, 48_000):
        with pytest.raises(ValueError, match="Miki"):
            PorousStack((decoration, base)).absorption([f])

    table = roof.pet_headliner_comparison(load_material_profile(EXAMPLE))
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # Independent 4 kHz check from pressure waves reflected at each interface.
    assert "| Decoration first | 4000 | 0.4675 | 0.3170-0.6573j | 0.0000 |" in table
    assert "| Base first | 4000 | 0.5871 | 0.3349-0.5484j | 0.1104 |" in table
    assert "| Single layer | 4000 | 0.5474 | 0.3146-0.5946j | 0.0627 |" in table
    assert "| Example | 4000 | 0.7524 | -0.3466-0.3571j | 0.7283 |" in table


@pytest.mark.parametrize("gap_m", [0, 0.015, 0.030, 0.045])
def test_polyester_reflection_with_rigid_backing(gap_m: float) -> None:
    jca, song = roof._polyester_reflections(gap_m)
    # Sum round trips in the cavity and layer independently of the transfer matrix.
    k0 = 2 * np.pi * 1000 / Air().c0
    gap = np.exp(-2j * k0 * gap_m)
    reflections = []
    for x, y, a, b in [(0, 0, 0, 0), *product((-0.1, 0.1), repeat=4)]:
        z = complex(2.8 + x, -1.55 + y)
        k = k0 * complex(2.1 + a, -1.35 + b)
        front = (z - 1) / (z + 1)
        back = (gap - front) / (1 - gap * front)
        echo = back * np.exp(-2j * k * 0.015)
        reflections.append((front + echo) / (1 + front * echo))
    np.testing.assert_allclose(song, reflections, rtol=1e-12)
    assert abs(jca) < 1 and np.all(abs(song) < 1)


def test_polyester_predictions_and_plot_sensitivity() -> None:
    table = roof.polyester_comparison()
    assert "| 45 | 0.930 | 0.916 | 0.198 | +41.4 | [0.159, 0.244] | [+31.9, +51.7] |" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_automotive_trim_predictions() -> None:
    table = pads.trim_comparison()
    assert "A1 normal | 0.1210 | 0.3093 | 0.6113" in table
    assert "B1 normal | 0.0992 | 0.2711 | 0.6058" in table
    assert "A1 diffuse | 0.1886 | 0.4108 | 0.6823" in table
    assert "A1 diffuse, extended | 0.1974 | 0.4274 | 0.6998" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_a1_pair_matches_one_continuous_layer_of_double_thickness() -> None:
    table = pads.trim_comparison()
    air = Air(rho0=1.20, c0=343.9)
    single = JCAModel(0.97, 120207, 2.54, 147.5e-6, 147.5e-6, 0.01150)
    double = replace(single, thickness=0.023)
    for center in (500, 1000, 2000, 3150, 4000, 5000):
        # Check the extrema on a denser linear grid, with the center in slot zero.
        f = np.r_[center, np.linspace(center * 2 ** (-1 / 6), center * 2 ** (1 / 6), 4097)]
        alpha = double.absorption(f, air=air)
        delta = alpha - single.absorption(f, air=air)
        assert (
            f"| {center} | {alpha[0]:.4f} | {delta[0]:+.4f} | "
            f"{delta.min():+.4f} | {delta.max():+.4f} |" in table
        )


def test_stack_predictions() -> None:
    table = pads.stack_comparison()
    assert "PU18 (10.14 mm) | 0.0498 | 0.0751 | 0.1302 | 0.2136 | 0.2877" in table
    assert "2 / 3 / 1 (70 mm) | 0.7881 | 0.9866 | 0.9636 | 0.9666 | 0.9574" in table
    assert "C5 P/A/Y | 0.2543 | 0.5359 | 0.8812 | 0.9679 | 0.9787" in table
    assert "C6 P/Y/A | 0.3397 | 0.6302 | 0.8016 | 0.7907 | 0.8114" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_position_of_the_floor_barrier() -> None:
    table = carpets.floor_barrier_comparison()
    assert "| None | 1000 | 0.74393 | -82.48 |" in table
    assert "| Exposed | 1000 | 0.00423 | +4.58 |" in table
    assert "| Internal | 1000 | 0.05567 | -11.61 |" in table


def test_carpet_predictions_and_resistivity_sensitivity() -> None:
    table = carpets.carpet_comparison()
    assert "C3 | 0.000 | 0.2251 | 0.3403 | 0.5607 | 0.7358 | 0.00282" in table
    assert "C5 | 0.030 | 0.8511 | 0.8688 | 0.8096 | 0.6677 | 0.00237" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_carpet_angles_keep_the_same_normal_incidence_reference() -> None:
    table = carpets.carpet_angle_comparison()
    assert len(table.splitlines()) == 2 + 3 * 2 * 4
    assert table.count("| 0 | 0.000000 | 1500 | 0.000000 | 1500 |") == 6
    assert "| C4 | 0 | 60 | 0.084932 | 3800 | 0.077225 | 2250 |" in table
    assert "| C4 | 30 | 60 | 0.401219 | 4000 | 0.241251 | 1500 |" in table
    assert "| C3 | 30 | 75 | 0.581779 | 1500 | 0.348239 | 3825 |" in table


def test_carpet_cavity_change_uses_matched_layers() -> None:
    table = carpets.carpet_gap_comparison()
    doc = (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    assert table in doc
    for label, sigma in carpets.CARPETS:
        sd, direct, cavity = carpets.CARPET_TUBE[label]
        for gap, row in ((0.0, direct), (0.030, cavity)):
            readings = " | ".join(f"{x:.2f}" for x in row)
            assert f"| {label} | {gap:.3f} | {readings} |" in doc
        # Independent flush reference. Subtract before taking extrema, since
        # different thicknesses can maximize absorption at the two mountings.
        changes = []
        for thickness in (0.00865, 0.00865 + sd, 0.00865 - sd):
            for flow in (sigma, sigma - 1000, sigma + 1000):
                layer = MikiModel(flow, thickness)
                stack = PorousStack((layer,), air_gap=0.030)
                grid = [1500, 2000, 3000, 4000]
                changes.append(stack.absorption(grid) - layer.absorption(grid))
        for i, (lo, hi) in enumerate(
            zip(np.min(changes, axis=0), np.max(changes, axis=0), strict=True)
        ):
            assert f"[{lo:+.4f}, {hi:+.4f}]" in table
            assert f"{changes[0][i]:+.4f}" in table
    assert "| C5 | Tube | +0.53 | +0.35 | +0.07 | -0.09 |" in table


@pytest.mark.parametrize("gap_m", [0.0, 0.030])
def test_carpet_sampling_keeps_mounting_and_sources(gap_m: float) -> None:
    base = load_material_profile(EXAMPLE)
    floor = base.surfaces["carpet"]
    bounds = carpets.carpet_bounds(base, gap_m)
    assert bounds.frequencies_hz == (1500, 2000, 3000, 4000)
    expected = {75_000: "C3", 99_000: "C4", 121_000: "C5"}
    assert len(bounds.profiles) == len(expected)
    seen = set()
    for seed in range(100):
        draw = sample_material_profile(seed, bounds=bounds)
        assert draw.to_dict() == sample_material_profile(seed, bounds=bounds).to_dict()
        carpet = draw.surfaces["carpet"]
        model = carpet.model
        assert isinstance(model, PorousStack) and model.air_gap == gap_m
        (layer,) = model.layers
        assert isinstance(layer, MikiModel) and layer.thickness == 0.00865
        label = expected[layer.flow_resistivity]
        seen.add(label)
        source = draw.sources[carpet.model_source]
        assert label in source.reference and "10.3390/fib13010004" in source.reference
        assert f"{gap_m:.3f} m" in source.conditions
        assert source.frequency_range_hz == (1500, 4000)
        assert carpet.scattering == floor.scattering
        assert draw.sources[carpet.scattering_source] == base.sources[floor.scattering_source]
        alpha = model.absorption(bounds.frequencies_hz)
        assert np.all((0 <= alpha) & (alpha <= 1))
    assert seen == set(expected.values())
    for outside in (1499, 4001):
        with pytest.raises(ValueError, match=f"carpet.*{outside} Hz"):
            MaterialBounds(profiles=bounds.profiles, frequencies_hz=[outside])


def test_carpet_export_pairs_each_profile_with_its_tube_readings(tmp_path: Path) -> None:
    root = tmp_path / "carpets"
    report.main(["--export-carpets", str(root)])
    credit = (root / "README.txt").read_text(encoding="utf-8")
    assert "10.3390/fib13010004" in credit and "CC BY 4.0" in credit
    base = seats.seat_cutouts(load_material_profile(EXAMPLE))
    for name, gap, column in (("flush", 0.0, 1), ("gap-30mm", 0.030, 2)):
        folder = root / name
        expected = carpets.carpet_bounds(base, gap)
        for label, profile in zip(("C3", "C4", "C5"), expected.profiles, strict=True):
            assert load_material_profile(folder / f"{label}.json") == profile
            path = folder / f"{label}.csv"
            assert path.read_bytes().startswith(b"Hz,alpha_min,alpha_max\n")
            hz, low, high = np.loadtxt(path, delimiter=",", skiprows=1).T
            alpha = np.array(carpets.CARPET_TUBE[label][column])
            np.testing.assert_array_equal(hz, expected.frequencies_hz)
            np.testing.assert_allclose(low, alpha - 0.02)
            np.testing.assert_allclose(high, alpha + 0.02)


@pytest.mark.parametrize("name,other", [("flush", "gap-30mm"), ("gap-30mm", "flush")])
def test_carpet_export_guards_even_an_unselected_mounting(
    name: str,
    other: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "carpets"
    carpets.export_carpets(root)
    folder = root / name

    def draw(c3: Path, output: Path) -> None:
        files = [c3, folder / "C4.json", folder / "C5.json"]
        args = ["cabinrir", "sample-materials", *map(str, files)]
        args += ["--allowed-combinations", str(folder / "allowed.csv")]
        args += ["--design-band", "1500", "4000", "--seed", "1", "--output", str(output)]
        monkeypatch.setattr(sys, "argv", args)
        main()

    output = tmp_path / "draw.json"
    draw(folder / "C3.json", output)
    expected = load_material_profile(folder / "C4.json").surfaces["carpet"]
    assert load_material_profile(output).surfaces["carpet"].model == expected.model
    mixed = tmp_path / "mixed.json"
    with pytest.raises(SystemExit) as exc:
        draw(root / other / "C3.json", mixed)
    assert exc.value.code == 2 and "not an allowed combination" in capsys.readouterr().err
    assert not mixed.exists()


@pytest.mark.parametrize(
    "mount,limit,order", [("flush", "0.10", "344"), ("gap-30mm", "0.128", "354")]
)
def test_carpet_pairs_block_a_false_pass(
    mount: str,
    limit: str,
    order: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "carpets"
    carpets.export_carpets(root)
    folder, out = root / mount, tmp_path / "draw.json"
    flags = ["--candidate-pairs", str(folder / "pairs.csv")]

    def draw(sequence: str, budget: str, output: Path, *extra: str) -> None:
        args = ["cabinrir", "sample-materials", *(str(folder / f"C{i}.json") for i in "345")]
        args += ["--allowed-combinations", str(folder / "allowed.csv"), *extra]
        args += "--design-band 1500 4000 --response carpet --air 1.204 343 --seed 19".split()
        for i in sequence:
            args += ["--compare-absorption", str(folder / f"C{i}.csv")]
        args += ["--max-reflection-error", budget, "--output", str(output)]
        monkeypatch.setattr(sys, "argv", args)
        main()

    draw(order, limit, tmp_path / "positional.json")
    draw("345", "0.13", tmp_path / "valid.json", *flags)
    capsys.readouterr()
    for sequence, error in ((order, "sweep SHA-256"), ("345", "exceeds the limit")):
        with pytest.raises(SystemExit, match="2"):
            draw(sequence, limit, out, *flags)
        captured = capsys.readouterr()
        assert error in captured.err and not captured.out and not out.exists()


def test_carpet_export_requires_one_fresh_directory_and_no_report_options(tmp_path: Path) -> None:
    output = tmp_path / "new"
    args = ["--export-carpets", str(output)]
    for extra in (["--topic", "carpets"], ["--cabin"], ["--jute-csv", "s1.csv"], args):
        with pytest.raises(SystemExit) as exc:
            report.main([*args, *extra])
        assert exc.value.code == 2 and not output.exists()
    with pytest.raises(SystemExit) as exc:
        report.main(["--export-carpets", str(tmp_path)])
    assert exc.value.code == 2 and not list(tmp_path.iterdir())


def test_carpet_rejects_other_mountings() -> None:
    base = load_material_profile(EXAMPLE)
    for gap in (False, -0.03, 0.015, 30, np.nan, "0.030"):
        with pytest.raises(ValueError, match="gap_m"):
            carpets.carpet_bounds(base, gap)


def test_seat_and_carpet_sources_preserve_existing_citations() -> None:
    base = load_material_profile(EXAMPLE)
    glass = base.surfaces["glass_windshield"]
    occupied = {
        "cutouts": base.sources[glass.model_source],
        "cutouts_": base.sources[glass.scattering_source],
        "lupescu": base.sources[glass.scattering_source],
        "lupescu_": base.sources[glass.model_source],
    }
    windshield = replace(glass, model_source="cutouts", scattering_source="lupescu")
    fabric = replace(base.surfaces["seat_fabric"], scattering=0.45, scattering_source="scattering")
    custom = replace(
        base,
        sources={**base.sources, **occupied},
        surfaces={**base.surfaces, "glass_windshield": windshield, "seat_fabric": fabric},
    )
    bounds = carpets.carpet_bounds(seats.seat_cutouts(custom), 0.030)
    for profile in bounds.profiles:
        assert all(profile.sources[key] == source for key, source in occupied.items())
        seat = profile.surfaces["seat_fabric"]
        assert seat.scattering == 0.45 and seat.scattering_source == "scattering"
    draw = sample_material_profile(37, bounds=bounds)
    glass = draw.surfaces["glass_windshield"]
    assert draw.sources[glass.model_source] == occupied["cutouts"]
    assert draw.sources[glass.scattering_source] == occupied["lupescu"]
    for tag in ("seat_fabric", "seat_leather"):
        assert "10.4271/2013-26-0105" in draw.sources[draw.surfaces[tag].model_source].reference
    assert "10.3390/fib13010004" in draw.sources[draw.surfaces["carpet"].model_source].reference


def test_jute_columns_and_frequency_grid(tmp_path: Path) -> None:
    frequencies = np.arange(250, 6001, 2)
    alpha = JCAModel(0.96, 12742, 1, 267e-6, 267e-6, 0.01879).absorption(frequencies)
    data = np.column_stack((frequencies, alpha, np.zeros_like(alpha), alpha))
    data[10, 1] += 0.1
    data[-1, 3] -= 0.2
    path = tmp_path / "synthetic.csv"
    np.savetxt(path, data, delimiter=",")
    table = pads.jute_comparison(path)
    assert f"Experimental | {0.1 / np.sqrt(len(alpha)):.6f} | 0.100000 | 270" in table
    assert f"JCA-MPSO | {0.2 / np.sqrt(len(alpha)):.6f} | 0.200000 | 6000" in table
    for invalid in [data[:-1], data[::-1], data[:, :3]]:
        np.savetxt(path, invalid, delimiter=",")
        with pytest.raises(ValueError, match="frequencies"):
            pads.jute_comparison(path)
    for value in [np.nan, -0.01, 1.01]:
        data[1, 1] = value
        np.savetxt(path, data, delimiter=",")
        with pytest.raises(ValueError, match="absorption"):
            pads.jute_comparison(path)


def test_facing_mass_sensitivity() -> None:
    table = textiles.facing_comparison()
    assert "0.500 | 0.9966 | 0.3498 | 0.1019" in table
    assert "0.765 | 0.8333 | 0.1604 | 0.0447" in table
    assert "0.773 | 0.8243 | 0.1571 | 0.0438" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_unperforated_foam_and_fabric_predictions() -> None:
    table = textiles.textile_comparison()
    assert "Bare foam | 0.1082 | 0.3479 | 0.7852 | 0.9824" in table
    assert "T1 on foam | 0.2601 | 0.6148 | 0.8926 | 0.9260" in table
    assert "T2 on foam | 0.2502 | 0.5996 | 0.8942 | 0.9354" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_scarf_airflow_resistance_and_occupant_layer() -> None:
    table = textiles.scarf_comparison()
    assert "Scarf at 0.09 m/s | 0.00514 | 56.9 | 11,071 (apparent)" in table
    assert "Synthetic occupant | 0.025 | 300 | 12,000 (input)" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_automotive_pad_means_match_independent_angle_integration() -> None:
    table = pads.pad_comparison()
    # Adaptive angle integration of the rigid-backed Miki input impedance.
    assert "A3 | 34600 | 0.008 | 0.482 | 0.3205 | 0.4211" in table
    assert "C17 | 35000 | 0.027 | 0.897 | 0.7526 | 0.7792" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_hatchback_absorption_areas() -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("trimesh")
    table = seats.cabin_comparison()
    assert "fabric | yes | 18.533 | 4.460 | 0.261 | 7.133" in table
    assert "leather | no | 18.107 | 0.382 | 0.000 | 2.794" in table
    assert "Cutouts | fabric | yes | 18.533 | 4.098 | 0.261 | 6.770" in table
    assert "Cutouts | leather | no | 18.107 | 3.295 | 0.000 | 5.707" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_sedan_trim_contrast_comes_only_from_the_exposed_seats() -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("trimesh")
    table, decay = seats.sedan_trim_comparison().split("\n\n", 1)
    assert decay in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    assert "0.14765 m" in decay
    assert "| Example | Fabric | 0.29259 | 3150 | 0.28730 | 1250 |" in decay
    assert "| Cutouts | Leather | 0.20872 | 2500 | 0.21036 | 1600 |" in decay
    assert "| Example | 1000 | 0.3741 | 0.1479 |" in table
    assert "| Cutouts | 1000 | 0.3541 | 0.3013 |" in table

    # Integrate reflected power independently. All non-seat terms cancel at fixed area.
    seat_fraction = 4.91584509 / 18.62752599
    u = (np.arange(8192) + 0.5) / 8192
    frequencies = (1000, 1250, 1600, 2000, 2500, 3150, 4000)
    example = load_material_profile(EXAMPLE)
    for name, profile in (("Example", example), ("Cutouts", seats.seat_cutouts(example))):
        reflected = {}
        for tag in ("seat_fabric", "seat_leather"):
            z = profile.surfaces[tag].model.surface_impedance(frequencies)[:, None] / Air().z0
            power = np.abs((u * z - 1) / (u * z + 1)) ** 2
            reflected[tag] = (2 * u * power).mean(axis=1)
        contrast = seat_fraction * (reflected["seat_leather"] - reflected["seat_fabric"])
        for hz, delta in zip(frequencies, contrast, strict=True):
            row = next(line for line in table.splitlines() if line.startswith(f"| {name} | {hz} |"))
            assert row.endswith(f"| {delta:.4f} |")


def test_cover_airflow_keeps_bulk_and_fixed_sheet_assumptions_separate() -> None:
    table = seats.cover_airflow_comparison()
    assert table in seats.tables()
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # M4 has the highest speed. Read the published mm/s and mm directly.
    resistance = 100 / (18 / 1000)
    low = 0.01 * resistance / (4.83 / 1000)
    foam = load_material_profile(EXAMPLE).surfaces["seat_fabric"].model
    z0 = Air().z0
    load = foam.surface_impedance([1000])[0] + resistance
    fixed = 1 - abs((load - z0) / (load + z0)) ** 2
    fast = 100 / ((18 + 1.3) / 1000)
    ceiling = 1 - ((fast - z0) / (fast + z0)) ** 2
    assert (
        f"| M4 | 0.00483 | 0.018 ± 0.0013 | {resistance:.1f} | {low:.1f} | "
        f"{fixed:.4f} | {ceiling:.4f} |"
    ) in table
    # Equal mean speeds give equal sheet predictions despite different depths.
    assert "| M2 | 0.00485 | 0.007 ± 0.0015 | 14285.7 | 29455.1 | 0.1050 |" in table
    assert "| M5 | 0.00545 | 0.007 ± 0.0008 | 14285.7 | 26212.3 | 0.1050 |" in table


def test_installed_seat_uses_complex_pressure_and_separate_backings() -> None:
    table = seats.installed_seat_comparison()
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # At 2 kHz the backrests set the largest separation. Use the impedance difference
    # identity directly, independently of the script's reflection calculation.
    front, rear = 0.83 + 0.54j, 1.60 + 0.89j
    lower = abs(front - rear) / (abs(front + 1) * abs(rear + 1))
    assert f"| 2000 | {lower:.3f} | 0.113 | -0.38+1.01j | -0.55-0.14j |" in table
    assert "| 500 | 0.118 | 0.099 | 0.69-1.98j | 1.44-1.06j |" in table


def test_trim_comparison_matches_the_separate_specimens() -> None:
    base = load_material_profile(EXAMPLE)
    profile = load_material_profile(ROOT / "configs/materials/trim_comparison.json")
    # Jain et al. (2013), Tables 2–3. Independent of the trim file used by the replay.
    cushion = JCAModel(0.95, 8510, 1.54, 105e-6, 105e-6, 0.040)
    foam = JCAModel(0.99, 17280, 2.79, 186e-6, 187e-6, 0.006)
    assert profile.surfaces["seat_fabric"].model.backing == PorousStack((foam, cushion))
    assert profile.surfaces["seat_leather"].model.backing == cushion
    carpet = carpets.carpet_bounds(base, 0).profiles[1]
    assert profile.surfaces["carpet"] == carpet.surfaces["carpet"]
    assert profile.sources["lupescu"] == carpet.sources["lupescu"]
    assert "C4" in profile.sources["lupescu"].reference
    headliner = profile.surfaces["headliner"]
    assert headliner.model == PorousStack(roof.PET_HEADLINER)
    pet = profile.sources[headliner.model_source]
    assert "001467.pdf" in pet.reference and pet.frequency_range_hz == (1500, 4000)

    assert set(profile.sources) == {
        key for s in profile.surfaces.values() for key in s.source_ids()
    }
    for tag, surface in profile.surfaces.items():
        original = base.surfaces[tag]
        assert surface.scattering == original.scattering
        assert (
            profile.sources[surface.scattering_source] == base.sources[original.scattering_source]
        )
        if tag not in {"seat_fabric", "seat_leather", "headliner", "carpet"}:
            assert surface.model == original.model
            assert profile.sources[surface.model_source].kind == "illustrative"


def test_trim_comparison_checks_the_whole_design_interval() -> None:
    profile = load_material_profile(ROOT / "configs/materials/trim_comparison.json")
    MaterialBounds(profiles=[profile], frequencies_hz=np.arange(1500, 4001))
    for tag in ("headliner", "carpet"):
        for outside in (1499, 4001):
            # The layer equations alone would allow both frequencies.
            assert np.isfinite(profile.surfaces[tag].model.surface_impedance([outside])).all()
            with pytest.raises(ValueError, match=f"{tag} source"):
                profile.check_source_bands(tag, [outside])


def test_seat_cutout_order_provenance_and_limits() -> None:
    table = seats.seat_comparison()
    assert "seat_fabric | 0.5434 | 0.9848 | 0.9118" in table
    assert "seat_leather | 0.4970 | 0.7546 | 0.4508" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    base = load_material_profile(EXAMPLE)
    profile = seats.seat_cutouts(base)
    bounds = MaterialBounds(profiles=[profile], frequencies_hz=np.geomspace(500, 4000, 257))
    draw = sample_material_profile(37, bounds=bounds)
    fabric = draw.surfaces["seat_fabric"]
    leather = draw.surfaces["seat_leather"]
    assert fabric.model_source == leather.model_source
    assert draw.sources[fabric.model_source].frequency_range_hz == (500, 4000)
    assert leather.backing_source is None
    assert fabric.model.backing.layers[1] == leather.model.backing
    assert [layer.thickness for layer in fabric.model.backing.layers] == [0.006, 0.040]
    assert fabric.model.specific_resistance == pytest.approx(30)
    assert fabric.model.surface_mass == pytest.approx(0.006)
    assert leather.model.surface_mass == pytest.approx(0.075)
    with pytest.raises(ValueError, match="cutouts"):
        MaterialBounds(profiles=[profile], frequencies_hz=[250, 500])
