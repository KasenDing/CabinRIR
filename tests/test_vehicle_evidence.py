"""Keep the offline reference calculation and published table in sync."""

import runpy
from dataclasses import replace
from pathlib import Path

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
