"""Published layer calculations and a synthetic four-column spectrum."""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    JCAModel,
    MaterialBounds,
    load_material_profile,
    sample_material_profile,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(str(ROOT / "scripts/check_material_evidence.py"))


def test_panel_predictions() -> None:
    table = SCRIPT["panel_comparison"]()
    assert "0.2210 | 0.3804 | 0.6795" in table
    assert "0.1974 | 0.3662 | 0.6700" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_automotive_trim_predictions() -> None:
    table = SCRIPT["trim_comparison"]()
    assert "A1 normal | 0.1210 | 0.3093 | 0.6113" in table
    assert "B1 normal | 0.0992 | 0.2711 | 0.6058" in table
    assert "A1 diffuse | 0.1886 | 0.4108 | 0.6823" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_stack_predictions() -> None:
    table = SCRIPT["stack_comparison"]()
    assert "PU18 (10.14 mm) | 0.0498 | 0.0751 | 0.1302 | 0.2136 | 0.2877" in table
    assert "2 / 3 / 1 (70 mm) | 0.7881 | 0.9866 | 0.9636 | 0.9666 | 0.9574" in table
    assert "C5 P/A/Y | 0.2543 | 0.5359 | 0.8812 | 0.9679 | 0.9787" in table
    assert "C6 P/Y/A | 0.3397 | 0.6302 | 0.8016 | 0.7907 | 0.8114" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_jute_columns_and_frequency_grid(tmp_path: Path) -> None:
    frequencies = np.arange(250, 6001, 2)
    alpha = JCAModel(0.96, 12742, 1, 267e-6, 267e-6, 0.01879).absorption(frequencies)
    data = np.column_stack((frequencies, alpha, np.zeros_like(alpha), alpha))
    data[10, 1] += 0.1
    data[-1, 3] -= 0.2
    path = tmp_path / "synthetic.csv"
    np.savetxt(path, data, delimiter=",")
    table = SCRIPT["jute_comparison"](path)
    assert f"Experimental | {0.1 / np.sqrt(len(alpha)):.6f} | 0.100000 | 270" in table
    assert f"JCA-MPSO | {0.2 / np.sqrt(len(alpha)):.6f} | 0.200000 | 6000" in table
    for invalid in [data[:-1], data[::-1], data[:, :3]]:
        np.savetxt(path, invalid, delimiter=",")
        with pytest.raises(ValueError, match="frequencies"):
            SCRIPT["jute_comparison"](path)
    for value in [np.nan, -0.01, 1.01]:
        data[1, 1] = value
        np.savetxt(path, data, delimiter=",")
        with pytest.raises(ValueError, match="absorption"):
            SCRIPT["jute_comparison"](path)


def test_facing_mass_sensitivity() -> None:
    table = SCRIPT["facing_comparison"]()
    assert "0.500 | 0.9966 | 0.3498 | 0.1019" in table
    assert "0.765 | 0.8333 | 0.1604 | 0.0447" in table
    assert "0.773 | 0.8243 | 0.1571 | 0.0438" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_unperforated_foam_and_fabric_predictions() -> None:
    table = SCRIPT["textile_comparison"]()
    assert "Bare foam | 0.1082 | 0.3479 | 0.7852 | 0.9824" in table
    assert "T1 on foam | 0.2601 | 0.6148 | 0.8926 | 0.9260" in table
    assert "T2 on foam | 0.2502 | 0.5996 | 0.8942 | 0.9354" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_scarf_airflow_resistance_and_occupant_layer() -> None:
    table = SCRIPT["scarf_comparison"]()
    assert "Scarf at 0.09 m/s | 0.00514 | 56.9 | 11,071 (apparent)" in table
    assert "Synthetic occupant | 0.025 | 300 | 12,000 (input)" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_hatchback_absorption_areas() -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("trimesh")
    table = SCRIPT["cabin_comparison"]()
    assert "fabric | yes | 18.533 | 4.460 | 0.261 | 7.133" in table
    assert "leather | no | 18.107 | 0.382 | 0.000 | 2.794" in table
    assert "Cutouts | fabric | yes | 18.533 | 4.098 | 0.261 | 6.770" in table
    assert "Cutouts | leather | no | 18.107 | 3.295 | 0.000 | 5.707" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_seat_cutout_order_provenance_and_limits() -> None:
    table = SCRIPT["seat_comparison"]()
    assert "seat_fabric | 0.5434 | 0.9848 | 0.9118" in table
    assert "seat_leather | 0.4970 | 0.7546 | 0.4508" in table
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
    base = load_material_profile(SCRIPT["EXAMPLE"])
    profile = SCRIPT["seat_cutouts"](base)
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
