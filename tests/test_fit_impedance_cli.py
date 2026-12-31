"""Fit a synthetic complete seat without changing the other profile data."""

import hashlib
import sys
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.materials import PassiveImpedance, load_material_profile

BASE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
TAG = "seat_leather"
F = np.arange(200, 2201, 100)
OMEGA = 2 * np.pi * F
Z = 320 + 1j * (0.04 * OMEGA - 2e6 / OMEGA)


def _fit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    source: str = "myid",
    reference: str = "Synthetic sweep",
    conditions: str = "Rigid support",
    conjugate: bool = False,
) -> None:
    sweep = tmp_path / "seat.csv"
    z = Z.copy()
    if conjugate:
        z[1] = z[1].conjugate()  # Only the held-out 300 Hz phase changes.
    with sweep.open("wb") as stream:
        np.savetxt(stream, np.column_stack((F, z.real, z.imag)), delimiter=",", newline="\r\n")
    command = ["cabinrir", "fit-impedance", str(BASE), TAG, str(sweep)]
    command += ["--source-id", source, "--kind", "illustrative", "--reference", reference]
    command += ["--conditions", conditions, "--air", "1.17", "346", "--max-branches", "3"]
    command += ["--max-reflection-error", "0.002", "--output", str(tmp_path / "new.json")]
    monkeypatch.setattr(sys, "argv", command)
    main()


def test_fit_complete_seat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fit(monkeypatch, tmp_path)
    report = capsys.readouterr().out
    assert "Fit error" in report and "Validation error" in report
    original = load_material_profile(BASE)
    profile = load_material_profile(tmp_path / "new.json")
    source = profile.sources["myid"]
    assert source.kind == "illustrative" and source.reference == "Synthetic sweep"
    digest = hashlib.sha256((tmp_path / "seat.csv").read_bytes()).hexdigest()
    assert digest in report and source.conditions.startswith("Rigid support\n")
    for detail in (digest, "1.17", "346", "max_reflection_error=0.002", "max_branches=3"):
        assert detail in source.conditions
    seat = profile.surfaces[TAG]
    expected = replace(
        original.surfaces[TAG], model=seat.model, model_source="myid", backing_source=None
    )
    assert profile.surfaces == {**original.surfaces, TAG: expected}
    assert profile.sources == {**original.sources, "myid": source}
    assert isinstance(seat.model, PassiveImpedance)
    assert seat.model.frequency_range_hz == source.frequency_range_hz == (200, 2200)
    np.testing.assert_allclose(seat.model.surface_impedance(F), Z, rtol=1e-6)
    with pytest.raises(ValueError):
        seat.model.surface_impedance([2201])


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(conjugate=True), "validation reflection error"),
        (dict(source="trim"), "trim"),
        (dict(reference=" "), "reference"),
        (dict(conditions=" "), "conditions"),
    ],
)
def test_rejection_leaves_no_output(
    options: dict,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path, **options)
    captured = capsys.readouterr()
    assert error.value.code == 2 and message in captured.err and not captured.out
    assert not (tmp_path / "new.json").exists()


def test_existing_output_is_untouched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "new.json"
    path.write_bytes(b"keep")
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path)
    assert error.value.code == 2 and path.read_bytes() == b"keep"
