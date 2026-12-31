"""Keep the offline reference calculation and published table in sync."""

import runpy
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from cabinrir.geometry import load_cabin_spec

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
