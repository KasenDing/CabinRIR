"""Check finite-pressure apparel measurements independently of acoustic fitting."""

import runpy
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
from cabinrir.materials import MikiModel, ResistiveMaterial, load_material_profile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(str(ROOT / "scripts/_material_checks/apparel.py"))
PROFILE = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")


def test_knit_areas_and_units() -> None:
    knits = SCRIPT["_KNITS"]
    assert len(knits) == 5
    assert all(len(samples) == 5 for _, samples in knits.values())
    table = SCRIPT["knit_comparison"](PROFILE)
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    # At 50 Pa, 1 m/s corresponds to 120 L/min on Y1–Y4 and 30 L/min on Y5.
    assert "| Y1 cotton | 20 | 0.26038–0.43340 | 1.23–1.92 | 0.643–1.718 | 29.11–77.78 |" in table
    assert "| Y5 PA | 5 | 0.09268–0.23154 | 0.58–1.70 | 3.034–4.876 | 10.25–16.48 |" in table
    assert "| Synthetic occupant (input) | — | — | 25 | — | 300 | 12,000 |" in table


def test_wool_extrema_keep_thickness_and_flow_paired() -> None:
    # The single tuck (ST) gives the minimum R/h and the single plain (SP)
    # the maximum. Double Milano (DM) gives the highest R alone.
    table = SCRIPT["knit_comparison"](PROFILE)
    row = next(line for line in table.splitlines() if line.startswith("| Y2 wool"))
    low = 6000 / 193.30 / 0.00185
    high = 6000 / 100.40 / 0.00098
    assert row.endswith(f"| 31.04–90.63 | {low:,.0f}–{high:,.0f} |")


def test_occupant_uses_profile_inputs_and_requires_one_porous_layer() -> None:
    layer = replace(PROFILE.surfaces["occupant"], model=MikiModel(15_000, 0.0125))
    profile = replace(PROFILE, surfaces={**PROFILE.surfaces, "occupant": layer})
    assert SCRIPT["knit_comparison"](profile).endswith("| 12.5 | — | 187.5 | 15,000 |")
    wall = replace(layer, model=ResistiveMaterial(300))
    with pytest.raises(ValueError, match="single porous occupant layer"):
        SCRIPT["knit_comparison"](replace(profile, surfaces={**profile.surfaces, "occupant": wall}))
