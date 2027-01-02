"""Keep the offline reference calculation and published table in sync."""

import runpy
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from cabinrir.geometry import load_cabin_spec

pytestmark = pytest.mark.geometry

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(str(ROOT / "scripts/check_vehicle_evidence.py"))
REPORT = (ROOT / "docs/context/VEHICLE_CHECKS.md").read_text(encoding="utf-8")


def test_reference_difference() -> None:
    compare = SCRIPT["compare"]
    assert compare("width", 1.5, 2.0) == "| width | 1.5 | 2 | 0.5 | -25.00% |"
    assert compare("volume", 2.5, None) == "| volume | 2.5 | unavailable | — | — |"
    with pytest.raises(ValueError, match="positive"):
        compare("width", 1.5, 0)


def test_headrest_comparison_uses_both_widths_and_ignores_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from _camry import FoamVolume

    table = SCRIPT["headrest_table"]
    foam = (FoamVolume(0.004, 0.00001), FoamVolume(0.006, 0.00002))
    result = table(((-0.625, -0.375), (0.25, 0.625)), foam)
    assert table(((0.375, 0.625), (1.25, 1.625)), foam) == result
    assert "Left width (m) | 0.18 | 0.25 | 0.07 | -28.00%" in result
    assert "Right width (m) | 0.18 | 0.375 | 0.195 | -52.00%" in result
    assert "Midpoint spacing (m) | 0.76 | 0.9375 | 0.1775 | -18.93%" in result
    assert "Inner gap (m) | 0.58 | 0.625 | 0.045 | -7.20%" in result
    assert "Left preset | 0.00432 | 0.004 | 0.00032 | +8.00%" in result
    assert "Left at foam width | 0.006 | 0.004 | 0.002 | +50.00%" in result
    assert "Right preset | 0.00432 | 0.006 | 0.00168 | -28.00%" in result
    assert "Right at foam width | 0.009 | 0.006 | 0.003 | +50.00%" in result
    assert "Exterior diagonal half-range (m³) | Left 1e-05 | Right 2e-05" in result


def test_foam_contacts_use_the_exterior_and_both_diagonals(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from _camry import _foam_volume

    # One raised corner puts the top at z = 1.5 or 1 at the center.
    # Centering the bounding box at (0, 0, 0) makes the two heights 0.5 and 0.
    square = [(8, -4), (9, -4), (9, -3), (8, -3)]
    nodes = {i + 4 * k: (x, y, k + 1) for k in (0, 1) for i, (x, y) in enumerate(square)}
    nodes[6] = (9, -3, 3)
    foam = _foam_volume([tuple(range(8))], nodes)
    hits = SCRIPT["_headrest_contacts"]
    # The first segment cuts across the raised diagonal. The second stops
    # short of the box even though its infinite extension intersects it.
    sources = [(-1, 1, 0.25)]
    receivers = [(1, -1, 0.25), (-0.6, 0.6, 0.25)]
    for split, expected in ((0, {(1, 1)}), (1, set())):
        mesh = SCRIPT["_foam_mesh"](foam, split)
        assert hits(mesh, (0, 0, 0), sources, receivers) == expected
        assert hits(mesh, (0, 0, 0), receivers, sources) == expected
        assert not hits(mesh, (0, 0, -2), sources, receivers)


def test_headrest_contacts_match_the_sedan_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from _camry import FoamVolume, _foam_volume

    # Two synthetic 0.253 m boxes placed far from the target. The table
    # must recenter the foams and leave the six speakers and four mics fixed.
    def block(y: float) -> FoamVolume:
        ring = [(0, y), (0.12, y), (0.12, y + 0.253), (0, y + 0.253)]
        nodes = {
            i + 4 * k: (x + 4, b, 2 + 0.2 * k) for k in range(2) for i, (x, b) in enumerate(ring)
        }
        return _foam_volume([tuple(range(8))], nodes)

    table = SCRIPT["headrest_paths"]((block(-0.4), block(0.4)))
    assert "Front headrests only" in table
    for spacing in ("0.760000", "0.800000"):
        assert f"| {spacing} | Sedan boxes | S1-M3 S2-M4 S3-M1 S4-M2 |" in table
        for label in ("Wider boxes", "Foam 1–3", "Foam 2–4"):
            assert (
                f"| {spacing} | {label} | S1-M3 S1-M4 S2-M3 S2-M4 S3-M1 S3-M2 S4-M1 S4-M2 |"
                in table
            )


def test_windshield_chord_uses_rake_from_horizontal() -> None:
    table = SCRIPT["windshield_table"](0.8, 0.4)
    assert "Rearward run (m) | 0.737595 | 0.8 |" in table
    assert "Rise (m) | 0.479 | 0.4 |" in table
    assert "Rake from horizontal (°) | 33 | 26.5651 |" in table


def test_published_table() -> None:
    table = SCRIPT["published_dimensions"]()
    assert "1.43764" in table and "1.41986" in table
    assert "H-point spacing (m) | 0.86 | 0.894 | 0.034 | -3.80%" in table
    assert "front outboard span (m) | 0.85 | 0.91 | 0.06 | -6.59%" in table
    assert "rear outboard span (m) | 0.88 | 0.91 | 0.03 | -3.30%" in table
    assert "windshield Y span (m) | 1.6 | 1.539 | 0.061 | +3.96%" in table
    assert "windshield Z span (m) | 0.569 | 0.4495 | 0.1195 | +26.59%" in table
    assert "rear glass Y span (m) | 1.6 | 1.4366 | 0.1634 | +11.37%" in table
    assert "rear glass Z span (m) | 0.569 | 0.516 | 0.053 | +10.27%" in table
    assert "8 | 14 | 6 | -42.86%" in table
    assert table in REPORT


def test_occupied_glass_projections_and_pillar_limits() -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("trimesh")
    result = SCRIPT["check_glazing"]()
    assert "0.0305 m falls below the 0.0603873 m minimum" in result
    assert "0.0817 m gives rear glass 1.4366 × 0.569 m" in result
    assert result in REPORT

    # Exercise the actual CAD gate as well as the analytical depth check.
    spec = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json")
    assert spec.interior is not None
    front = replace(spec.interior, a_pillar_depth=(1.6 - 1.539) / 2)
    with pytest.raises(ValueError, match="A-pillar.*minimum feature size"):
        SCRIPT["_mesh_glass"](replace(spec, interior=front))


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("cadquery")
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import _row_spacing

    return _row_spacing


def test_row_spacing_changes_only_the_seat_slides(rows: ModuleType) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json")
    assert spec.interior is not None
    cases = rows._cases(spec)
    assert cases["Preset"] == spec
    expected = {
        "CK10706": (25, 9),
        "CK10906": (25, 59),
        "Row 2 +24 mm": (24, 0),
        "Row 2 +25 mm": (25, 0),
    }
    assert cases.keys() == {"Preset", *expected}
    for name in expected:
        case = cases[name]
        second, third = expected[name]
        offsets = case.interior.seat_fore_aft_offset
        assert offsets == pytest.approx((0, 0) + (second / 1000,) * 3 + (third / 1000,) * 3)
        assert replace(spec, interior=replace(spec.interior, seat_fore_aft_offset=offsets)) == case
        assert rows.resolve_transducers(case) == rows.resolve_transducers(spec)

    for invalid in (load_cabin_spec(ROOT / "configs/vehicles/pickup.json"), cases["CK10906"]):
        with pytest.raises(ValueError, match="2/3/3 MPV"):
            rows._cases(invalid)


def test_row_spacing_channel_changes(rows: ModuleType) -> None:
    import numpy as np

    before = np.array([[0, 2, 1], [0, 0, 0]])
    after = np.array([[1, 0, 3], [0, 0, 2]])
    assert rows._changes(before, after) == ("S1→M1, S2→M3", "S1→M2")
    assert rows._changes(after, after) == ("—", "—")


def test_row_spacing_rejects_wrong_archive(rows: ModuleType, tmp_path: Path) -> None:
    archive = tmp_path / "bad.zip"
    archive.write_bytes(b"bad")
    with pytest.raises(ValueError, match="wrong size"):
        rows.row_spacing_report(archive)


def test_cavity_table_reports_differences_uncertainties_and_unavailable_occupants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from _camry_cavity import (
        CamryCavityReport,
        CavityEstimate,
        ClosureAudit,
        SolidPartVolume,
        SurfaceExtent,
    )

    report = CamryCavityReport(
        origin_m=(1.15, 0.0, 0.26),
        voxel_size_m=0.010,
        coarse_voxel_size_m=0.015,
        surfaces=(
            SurfaceExtent(
                "Roof outer sheet (2000222)", 1, 25004, (0.81, 2.36), (-0.58, 0.58), (1.07, 1.18)
            ),
        ),
        solids=(
            SolidPartVolume(2005052, "1130_headrest", "front_seat", 2856, 0.004),
            SolidPartVolume(2001015, "1195_seatrearfoam", "rear_seat", 13411, 0.041),
            SolidPartVolume(2000898, "1093_doorfronttrimhipfoam", "door_trim", 8642, 0.001),
        ),
        closure=ClosureAudit(
            floor_patch_voxels=200,
            shelf_patch_voxels=250,
            firewall_patch_voxels=100,
            bulkhead_x_m=2.557,
            bulkhead_patch_voxels=500,
            blocked_openings=(("floor_left", True), ("shelf_right", True)),
            added_mass_kg=(("Roof outer (missing headliner)", 2000222, 15.0),),
            dummy_mass_kg=(("Driver dummy HIII 50th (lumped mass)", 78.5),),
        ),
        estimates=(
            CavityEstimate(
                "Empty",
                "empty",
                0.010,
                0.030,
                3.54,
                3.60,
                0.06,
                True,
                (0, 3),
                (-0.7, 0.7),
                (0, 1.2),
            ),
            CavityEstimate(
                "Fixed",
                "fixed_trim",
                0.010,
                0.030,
                3.14,
                3.20,
                0.06,
                True,
                (0, 3),
                (-0.7, 0.7),
                (0, 1.2),
            ),
            CavityEstimate(
                "FixedNF",
                "fixed_trim_no_footwells",
                0.010,
                0.030,
                2.94,
                3.00,
                0.06,
                True,
                (0, 3),
                (-0.7, 0.7),
                (0, 1.2),
            ),
            CavityEstimate(
                "Seats",
                "seats",
                0.010,
                0.030,
                2.74,
                2.80,
                0.06,
                True,
                (0, 3),
                (-0.7, 0.7),
                (0, 1.2),
            ),
            CavityEstimate(
                "SeatsNF",
                "seats_no_footwells",
                0.010,
                0.030,
                2.54,
                2.60,
                0.06,
                True,
                (0, 3),
                (-0.7, 0.7),
                (0, 1.2),
            ),
        ),
        coarse_estimates=(
            CavityEstimate(
                "Empty",
                "empty",
                0.015,
                0.030,
                3.49,
                3.59,
                0.10,
                True,
                (0, 3),
                (-0.7, 0.7),
                (0, 1.2),
            ),
        ),
        sensitivity_estimates=(
            CavityEstimate(
                "Empty steel",
                None,
                0.010,
                0.030,
                3.83,
                3.90,
                0.07,
                True,
                (0, 3),
                (-0.8, 0.8),
                (0, 1.2),
            ),
        ),
    )
    table = SCRIPT["cavity_table"](
        report, {"empty": 3.5383, "fixed_trim": 2.9782, "seats": 2.7504, "occupants": 2.6645}
    )
    assert "| Roof outer sheet (2000222) | 1 | 25,004 |" in table
    assert "Total seat foams (13 parts): 0.045000 m³" in table
    assert "floor_left=blocked, shelf_right=blocked" in table
    assert (
        "| Empty shell (with door/pillar trims) | 3.5383 | 3.6000 | 0.0600 | +0.0100 | 0.0617 | -1.71% |"
        in table
    )
    assert (
        "| Fixed trim (open footwells) | 2.9782 | 3.2000 | 0.0600 | — | 0.2218 | -6.93% |" in table
    )
    assert (
        "| With seats (open footwells) | 2.7504 | 2.8000 | 0.0600 | — | 0.0496 | -1.77% |" in table
    )
    assert "| With occupants | 2.6645 | unavailable | — | — | — | — |" in table
    assert "| Empty steel | 3.8300 | 3.9000 | 0.0700 |" in table


def test_second_row_headrest_clearance(rows: ModuleType) -> None:
    import numpy as np

    cases = rows._cases(load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json"))
    # A synthetic ray crosses the top plane 24.5 mm behind the original front edge.
    x = 1.81 - 0.02 + 0.34 * 1.42 * np.tan(np.deg2rad(24)) + 0.0245
    z = 0.56 * 1.42 + 0.22
    for mm, expected in ((24, 0), (25, 1)):
        volume, counts = rows._counts(
            cases[f"Row 2 +{mm} mm"],
            np.array([[x - 0.05, 0.0, z - 0.03]]),
            np.array([[x + 0.05, 0.0, z + 0.03]]),
            occupants=False,
            direct_only=True,
        )
        assert volume == pytest.approx(5.404096, abs=1e-6)
        assert counts.tolist() == [[[expected]]]
