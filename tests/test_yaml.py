"""The optional YAML front end feeds exactly the JSON validation path."""

from pathlib import Path

import pytest

from cabinrir.geometry import load_cabin_spec

yaml = pytest.importorskip("yaml")
VEHICLES = Path(__file__).resolve().parents[1] / "configs" / "vehicles"


@pytest.mark.parametrize(
    "path",
    [*sorted(VEHICLES.glob("*.json")), VEHICLES.parent / "examples/sedan_envelope.json"],
    ids=lambda p: p.stem,
)
def test_yaml_matches_json(tmp_path: Path, path: Path) -> None:
    spec = load_cabin_spec(path)
    for suffix in (".yaml", ".yml"):
        out = tmp_path / path.with_suffix(suffix).name
        out.write_text(yaml.safe_dump(spec.to_dict()), encoding="utf-8")
        assert load_cabin_spec(out) == spec


def test_optional_interior_dimensions(tmp_path: Path) -> None:
    data = load_cabin_spec(VEHICLES / "pickup.json").to_dict()
    data["interior"]["seat_center_y"] = [-0.455, 0.455, -0.455, 0, 0.455]
    data["interior"]["headrest_width"] = [0.20, 0.19, 0.18, 0.17, 0.16]
    data["interior"]["a_pillar_depth"] = 0.10
    data["interior"]["b_pillar_depth"] = 0.09
    data["interior"]["rear_pillar_depth"] = 0.11
    path = tmp_path / "crew.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert load_cabin_spec(path).to_dict() == data


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("body_class: sedan\nbody_class: hatchback", "duplicate field.*body_class"),
        ("interior:\n  num_rows: 2\n  num_rows: 3", "duplicate field.*num_rows"),
        ("{123: 2}", "field names must be strings"),
        ("body_class: [", "invalid YAML"),
        ("!unknown hello", "invalid YAML"),
    ],
)
def test_invalid_yaml(tmp_path: Path, source: str, problem: str) -> None:
    path = tmp_path / "invalid.yml"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        load_cabin_spec(path)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -1])
def test_invalid_yaml_numbers(tmp_path: Path, value: float) -> None:
    data = load_cabin_spec(VEHICLES / "mpv_3row.json").to_dict()
    data["interior"]["row3_x"] = value
    path = tmp_path / "mpv.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="row3_x"):
        load_cabin_spec(path)
