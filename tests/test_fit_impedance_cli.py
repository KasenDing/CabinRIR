"""Fit a synthetic complete seat without changing the other profile data."""

import hashlib
import re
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


def _sweep(path: Path, f: np.ndarray, z: np.ndarray, newline: str = "\n") -> None:
    with path.open("wb") as stream:
        np.savetxt(stream, np.column_stack((f, z.real, z.imag)), delimiter=",", newline=newline)


def _fit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    source: str = "myid",
    reference: str = "Synthetic sweep",
    conditions: str = "Rigid support",
    primary: np.ndarray = Z,
    repeat: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    sweep = tmp_path / "seat.csv"
    _sweep(sweep, F, primary, "\r\n")
    command = ["cabinrir", "fit-impedance", str(BASE), TAG, str(sweep)]
    command += ["--source-id", source, "--kind", "illustrative", "--reference", reference]
    command += ["--conditions", conditions, "--air", "1.17", "346", "--max-branches", "3"]
    command += ["--max-reflection-error", "0.002", "--output", str(tmp_path / "new.json")]
    if repeat is not None:
        path = tmp_path / "repeat.csv"
        _sweep(path, *repeat)
        command += ["--repeat", str(path)]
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


def test_repeat_checks_the_one_sweep_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Opposite deviations on a held-out row exceed the budget only between sweeps.
    first, second = Z.copy(), Z.copy()
    first[9] += 1j
    second[9] -= 0.8j
    second[10] += 1.1j
    single = tmp_path / "single"
    single.mkdir()
    _fit(monkeypatch, single, primary=first)
    capsys.readouterr()
    _fit(monkeypatch, tmp_path, primary=first, repeat=(F, second))
    fitted = load_material_profile(tmp_path / "new.json")
    assert fitted.surfaces == load_material_profile(single / "new.json").surfaces
    report = capsys.readouterr().out
    for name in ("seat.csv", "repeat.csv"):
        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        assert digest in report and digest in fitted.sources["myid"].conditions

    z0 = 1.17 * 346
    for label, other in (("Repeat model", Z), ("Between sweeps", first)):
        delta = np.abs(2 * z0 * (other - second) / ((other + z0) * (second + z0)))
        i = np.argmax(delta)
        match = re.search(rf"{label} peak \|ΔR\| (\S+) at {F[i]} Hz", report)
        assert match and match[0] in fitted.sources["myid"].conditions
        assert float(match[1]) == pytest.approx(delta[i], rel=1e-5)


@pytest.mark.parametrize("frequency", [200, 300, 2200])
def test_repeat_rejects_phase_only_error(
    frequency: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    second = np.where(F == frequency, Z.conj(), Z)
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path, repeat=(F, second))
    captured = capsys.readouterr()
    assert error.value.code == 2 and not captured.out
    assert re.search(rf"repeat reflection error \S+ at {frequency} Hz", captured.err)
    assert not (tmp_path / "new.json").exists()


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(primary=np.where(F == 300, Z.conj(), Z)), "validation reflection error"),
        (dict(repeat=(F, Z)), "identical"),  # Different line endings, same numbers.
        (dict(repeat=(F + (F == 700), Z)), "same frequencies"),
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
