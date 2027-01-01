"""Read synthetic screen measurements without downloading the dataset."""

import hashlib
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("yaml")
import numpy as np


@pytest.fixture
def screens(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "archive"))
    import check_screen_backings

    return check_screen_backings


def test_check_entire_archive(
    screens: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "dataset.zip"
    content = bytes(1 << 20) + b"a"
    monkeypatch.setattr(screens, "SHA256", hashlib.sha256(content).hexdigest())
    path.write_bytes(content)
    screens.check_digest(path)
    path.write_bytes(content[:-1] + b"b")
    with pytest.raises(ValueError, match="SHA-256"):
        screens.check_digest(path)


def test_sheet_uses_individual_thickness(screens: ModuleType, tmp_path: Path) -> None:
    with ZipFile(tmp_path / "films.zip", "w") as archive:
        archive.writestr(
            "dataset/characterisations/nonwoven/film_7.yaml",
            "{rho_1: 300, sigma: 1500000, thickness: 0.0005}",
        )
        assert screens.read_sheet(archive, "nonwoven", 7) == pytest.approx((0.15, 750))


def _sweep() -> np.ndarray:
    f = np.arange(4, 4521, 4)
    r = 0.1 + 1j * f / 10000
    r[f < 200] = -1.1  # Outside the comparison band.
    z = (1 + r) / (1 - r)
    return np.column_stack((f, 1 - abs(r) ** 2, r.real, r.imag, z.real, z.imag))


def _write(archive: ZipFile, rows: np.ndarray) -> None:
    stem = "dataset/measurements/woven_on_melamine/3"
    metadata = "2019-01-01\n3\n0.02\n0\n0.08\n0.03\n16384\n0.022\n16\n2\n20\n96000\n40\n"
    archive.writestr(f"{stem}.irk", metadata.encode("utf-8-sig"))
    with archive.open(f"{stem}.rok", "w") as stream:
        np.savetxt(stream, rows, delimiter="\t", header="Freq alpha R(Re) R(Im) Z(Re) Z(Im)")


def test_sweep_uses_paired_air_and_both_endpoints(screens: ModuleType, tmp_path: Path) -> None:
    with ZipFile(tmp_path / "sweeps.zip", "w") as archive:
        _write(archive, _sweep())
        air, r = screens.read_sweep(archive, "woven_on_melamine/3")
    assert air.rho0 == pytest.approx(96000 / (287.05 * 293.15))
    assert air.c0 == pytest.approx((1.4 * 287.05 * 293.15) ** 0.5)
    np.testing.assert_array_equal(screens.F, np.arange(200, 4001, 4))
    np.testing.assert_allclose(r, 0.1 + 1j * screens.F / 10000, rtol=0, atol=1e-14)


@pytest.mark.parametrize("error", ["frequency grid", "comparison band", "inconsistent complex"])
def test_reject_invalid_sweep(screens: ModuleType, tmp_path: Path, error: str) -> None:
    rows = _sweep()
    edge = rows[:, 0] == 4000
    if error == "frequency grid":
        rows[edge, 0] = 4001
    elif error == "comparison band":
        rows[edge, 1:] = (0, 0, -1, 0, -1)  # Consistent R = Z = -j, but |R| = 1.
    else:
        rows[edge, 5] = 0
    with ZipFile(tmp_path / "sweeps.zip", "w") as archive:
        _write(archive, rows)
        with pytest.raises(ValueError, match=error):
            screens.read_sweep(archive, "woven_on_melamine/3")


def test_pressure_errors_use_the_same_uncovered_fit(screens: ModuleType) -> None:
    from cabinrir.materials import Air, PassiveImpedance

    bare = PassiveImpedance(branches=((0, 300, 0),), frequency_range_hz=(200, 4000))
    air = Air(rho0=1.25, c0=320)
    f = screens.F
    # Independent pressure drop for a 0.2 kg/m² moving sheet with resistance 100.
    x = 2 * np.pi * f * 0.2
    z = 300 + 100 * x**2 / (100**2 + x**2) + 1j * 100**2 * x / (100**2 + x**2)
    moving = (z - 400) / (z + 400)
    fixed = np.zeros_like(moving)  # Stationary sheet plus the same load matches air.
    cuts = [(air, observed, 0.2, 100) for observed in (fixed, moving)]
    scores, other, wins = screens.compare(bare, cuts)
    expected = np.linalg.norm(moving) / np.sqrt(2 * len(f))
    assert wins[0] == 1
    np.testing.assert_allclose(scores[1:], [expected, expected], rtol=1e-12)
    assert scores[0] == pytest.approx(
        np.linalg.norm(np.array([fixed, moving]) + 1 / 7) / np.sqrt(2 * len(f))
    )
    # Both cuts have the same input parameters, so exchanging them has no effect.
    np.testing.assert_allclose(other, scores[1:])


def test_wrong_cut_keeps_the_mass_and_resistance_together(screens: ModuleType) -> None:
    from cabinrir.materials import Air, PassiveImpedance

    load = PassiveImpedance(branches=((0, 300, 0),), frequency_range_hz=(200, 4000))
    air = Air()
    cuts = []
    for mass, resistance in ((0.1, 400), (0.2, 300), (0.3, 600)):
        moving = screens.predictions(load, air, mass, resistance)[2]
        cuts.append((air, moving, mass, resistance))
    rms, other, wins = screens.compare(load, cuts)
    assert rms[2] == 0 and wins[0] == 0
    pairs = [abs(x[1] - y[1]) ** 2 for i, x in enumerate(cuts) for y in cuts[i + 1 :]]
    assert other[1] == pytest.approx(np.sqrt(np.mean(pairs)))
    with pytest.raises(ValueError, match="same air"):
        screens.compare(load, [cuts[0], (Air(c0=344), *cuts[1][1:])])


def test_report_never_fits_a_covered_curve(
    screens: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cabinrir.materials import Air

    path = tmp_path / "synthetic.zip"
    with ZipFile(path, "w"):
        pass
    monkeypatch.setattr(screens, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    air = Air(rho0=1.25, c0=320)

    def sweep(archive: ZipFile, name: str) -> tuple[Air, np.ndarray]:
        # Uncovered Z = 1200. Adding a stationary layer of 400 gives R = 0.6.
        r = 0.5 if name.startswith("backings/") else 0.6
        return air, np.full(screens.F.size, r, dtype=complex)

    monkeypatch.setattr(screens, "read_sweep", sweep)
    monkeypatch.setattr(screens, "read_sheet", lambda archive, fabric, i: (0.1, 400))
    rows = screens.report(path).splitlines()[1:]
    assert len(rows) == 20
    assert all(" | 0.10000 | 0.00000 | " in row and "20 / " in row for row in rows)
