"""Offline energy bounds for signed direct and reflected pressure paths."""

from itertools import product
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def limit(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _arrivals import scattering

    return scattering


def test_fixed_direct_path_in_both_windows(limit: ModuleType) -> None:
    first = np.array([[3.0, -4.0]])
    later = np.array([[10.0]])
    assert limit.upper_db(first, later) == pytest.approx(10 * np.log10(4))
    assert limit.upper_db(first, later * 0) == -np.inf
    assert limit.upper_db(first * 0, later) == np.inf


def test_signed_paths_bound_all_corners_and_interior_weights(limit: ModuleType) -> None:
    first = np.array([[2.0, 0], [-1, 0], [2, 2], [0, 4]])
    later = np.array([[0.0, 2, 0], [1, 1, 0], [-2, 0, 0], [0, 0, 1]])
    # The direct projection cannot fall below 1. Late diagonal energies sum to 11.
    # The positive cross term adds 4. The negative one can vanish at zero weight.
    bound = limit.upper_db(first, later)
    assert bound == pytest.approx(10 * np.log10(15))
    for gains in product((0.0, 0.25, 0.75, 1.0), repeat=3):
        weights = np.array([1.0, *gains])
        ratio = np.sum((weights @ later) ** 2) / np.sum((weights @ first) ** 2)
        assert 10 * np.log10(ratio) <= bound + 1e-12


@pytest.mark.parametrize("gain", [1.0, 1.0 - np.finfo(float).eps, 2.0])
def test_unresolved_or_cancelled_direct_projection(limit: ModuleType, gain: float) -> None:
    first = np.array([[1.0, 1.0], [-gain, -gain]])
    assert limit.upper_db(first, np.ones((2, 1))) == np.inf


def test_reject_invalid_windows(limit: ModuleType) -> None:
    x = np.ones((2, 3))
    for bad in (x[0], x[:1], x[:0], x[:, :0], x * np.nan, x * np.inf):
        with pytest.raises(ValueError):
            limit.upper_db(x, bad)
        with pytest.raises(ValueError):
            limit.upper_db(bad, x)


def test_repeated_hits_split_edges_and_third_order(
    limit: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    # Zero flight time puts the 2.5 ms split at sample 280. Include the
    # first sample of each half-open window and exclude the sample at 10 ms.
    direct, second, third = np.zeros((3, 480))
    direct[[232, 320, 400]] = [1, 1, 100]
    second[280] = 2
    third[280] = -1
    monkeypatch.setattr(limit, "synthesize", lambda taps, *args: taps)
    hit = SimpleNamespace(tag="carpet")
    paths = tuple(
        SimpleNamespace(transfer=taps, delay_s=0, distance_m=1, reflections=(hit,) * n)
        for taps, n in ((direct, 0), (second, 2), (third, 3))
    )
    profile = SimpleNamespace(surfaces={"carpet": SimpleNamespace(scattering=0.775)})
    scores = limit._scores(paths, profile, 0)
    # Each carpet hit halves pressure. A negative third-order cross term
    # can disappear in the bound but stays in the coherent baseline.
    two, three = scores[limit.SPLITS_MS.index(2.5)]
    np.testing.assert_allclose(two, 10 * np.log10([1 + 0.5**2, 5]))
    np.testing.assert_allclose(three, 10 * np.log10([1 + (0.5 - 0.125) ** 2, 6]))


def test_common_pairs_include_inconclusive_limits(
    limit: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from zipfile import ZipFile

    from archive import compare_measured_early as cli

    archive = tmp_path / "invented.zip"
    with ZipFile(archive, "w"):
        pass
    monkeypatch.setattr(cli, "verify_archive", lambda _: None)
    mics = np.arange(4)[:, None] * [0.1, 0, 0]
    measured = np.zeros((4, 480))
    measured[:, [240, 320]] = 1
    mouth = SimpleNamespace(
        microphones_m=mics, mouth_angle_deg=0, source_m=np.zeros(3), rirs=measured
    )
    monkeypatch.setattr(cli, "iter_responses", lambda _: [mouth])
    monkeypatch.setattr(cli.early, "build_cabin", lambda *a, **kw: None)
    monkeypatch.setattr(limit, "_translation", lambda *_: np.array([0.0, 0.0, 1.27]))
    monkeypatch.setattr(limit, "filtered_recordings", lambda x, t: (x, np.zeros_like(t)))

    def render(shell, *, receiver, profile, **kwargs):
        assert all(surface.scattering == 0.1 for surface in profile.surfaces.values())
        x, _, z = receiver.position_m
        i = round(10 * x)
        path = SimpleNamespace(reflections=(), i=i, z=z)
        return SimpleNamespace(paths=() if i == 3 and z < 1.22 else (path,))

    def scores(paths, profile, flight):
        path = paths[0]
        high = np.inf if path.i == 0 else -1.0
        if path.i == 1 and path.z < 1.22:
            high = 1.0
        return np.broadcast_to([-2, high], (3, 2, 2))

    monkeypatch.setattr(limit, "early_response", render)
    monkeypatch.setattr(limit, "_scores", scores)
    cli.main([str(archive), "--scattering-limit"])
    report = capsys.readouterr().out
    assert "3 of 4 pairs" in report
    assert "| 1.27 | 2.5 | 2 | -2.000 | -1.000 | 2 | 1 |" in report
    assert "| 1.21 | 2.5 | 3 | -2.000 | +1.000 | 1 | 1 |" in report
    assert "Through order 3, 1 of 3 pairs remain below at all heights and splits" in report
    assert report.splitlines()[-1] == "Seat/microphone pairs (one-based) S1/M3"
