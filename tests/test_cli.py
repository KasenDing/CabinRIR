import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

SEDAN = Path(__file__).resolve().parents[1] / "configs/vehicles/sedan.json"


def validate(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cabinrir", "validate", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_validate_sedan() -> None:
    result = validate(SEDAN)
    assert result.returncode == 0, result.stderr
    assert "Valid sedan envelope" in result.stdout
    assert "0.06039 m" in result.stdout


@pytest.mark.skipif(find_spec("cadquery") is not None, reason="needs the base installation")
def test_optional_geometry_install_hint() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cabinrir", "build-shell", str(SEDAN)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert ".[geometry]" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.skipif(find_spec("yaml") is not None, reason="needs the base installation")
def test_optional_yaml_install_hint(tmp_path: Path) -> None:
    path = tmp_path / "sedan.yml"
    path.write_text("body_class: sedan", encoding="utf-8")
    result = validate(path)
    assert result.returncode != 0
    assert ".[yaml]" in result.stderr
    assert "Traceback" not in result.stderr


def test_length_in_millimetres(tmp_path: Path) -> None:
    data = json.loads(SEDAN.read_text(encoding="utf-8"))
    data["envelope"]["cabin_length"] = 2450
    path = tmp_path / "millimetres.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = validate(path)
    assert result.returncode != 0
    assert "envelope.cabin_length" in result.stderr
    assert " m, got 2450" in result.stderr


@pytest.mark.parametrize("content", [None, "{", '{"length": 2450}'])
def test_cli_reports_bad_files(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    result = validate(path)
    assert result.returncode != 0
    assert "bad.json" in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout
