"""Keep the offline reference calculation and published table in sync."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(str(ROOT / "scripts/check_vehicle_evidence.py"))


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
    assert "8 | 14 | 6 | -42.86%" in table
    assert table in (ROOT / "docs/context/VEHICLE_CHECKS.md").read_text(encoding="utf-8")
