"""Synthetic checks for the isolated CPU spherical-wave diagnostic."""

import runpy
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu

SCRIPT = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/archive/check_free_field.py")
)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("upper", [True, False])
def test_support_uses_every_corner_and_each_exterior_face(axis: int, upper: bool) -> None:
    shape = np.array([30, 32, 34])
    corners = np.tile(shape // 2, (4, 1))
    corners[:, axis] = [7, 5, 9, 8]
    if upper:
        corners[:, axis] = shape[axis] - 1 - corners[:, axis]
    ids = np.ravel_multi_index(corners.T, shape)
    check = SCRIPT["check_support"]
    # Nearest source and receiver corners are 4 and 7 links from the same face.
    check(shape, ids[:2], ids[2:], 11)
    with pytest.raises(ValueError, match="face"):
        check(shape, ids[:2], ids[2:], 12)
    corners[1, axis] = shape[axis] - 2 if upper else 1
    face_id = np.ravel_multi_index(corners[1], shape)
    with pytest.raises(ValueError, match="face"):
        check(shape, np.array([face_id]), ids[2:], 2)


def test_time_and_level_reference_on_two_exact_delays() -> None:
    time = np.arange(140) / 40_000
    x = SCRIPT["pulse"](time)
    assert x.sum() == pytest.approx(1)
    # At 343.2 m/s these delays are exactly 20 and 40 samples.
    r = np.array([0.1716, 0.3432])
    y = np.stack([np.roll(x, d) for d in (20, 40)]) / (4 * np.pi * r[:, None])
    compare = SCRIPT["compare"]
    ratio, change = compare(time, x, y, r)
    assert ratio.shape == (2, 113)
    np.testing.assert_allclose(ratio, 1, rtol=0, atol=1e-13)
    assert change == 0
    for corrupted in (y * 2, np.roll(y, 1, axis=1), y[::-1], -y):
        with pytest.raises(ValueError, match="level or phase"):
            compare(time, x, corrupted, r)
    with pytest.raises(ValueError, match="drive"):
        compare(time, np.zeros_like(x), y, r)
    with pytest.raises(ValueError, match="record"):
        compare(time, x, y[:1], r)
    with pytest.raises(ValueError, match="support"):
        compare(time[:120], x[:120], y[:, :120], r)
    y[0, -1] = 1e-4
    with pytest.raises(ValueError, match="window"):
        compare(time, x, y, r)
    with pytest.raises(ValueError, match="distances"):
        compare(time, x, y, -r)


def test_subcell_corner_pressure_for_shared_offsets() -> None:
    ratio = SCRIPT["corner_ratio"]
    h = 0.01716
    vectors = np.array([[0.3432, 0, 0], [0.1716] * 3, [0.1716, -0.0858, 0.03432]])
    for fraction in (0, 1):
        np.testing.assert_allclose(ratio(vectors, h, fraction), 1, rtol=0, atol=1e-13)

    # Along each axis the difference of two independently weighted corners
    # has weights (p, 1−2p, p) at offsets (−h, 0, h). This leaves 27 distances.
    offsets = np.array(list(product((-1, 0, 1), repeat=3)))
    k = 2 * np.pi * np.linspace(400, 1800, 113) / 343.2
    for fraction in (0.25, 0.5):
        p = fraction * (1 - fraction)
        weights = np.prod(np.where(offsets == 0, 1 - 2 * p, p), axis=1)
        actual = ratio(vectors, h, fraction)
        assert actual.shape == (3, 113) and np.iscomplexobj(actual)
        for vector, curve in zip(vectors, actual, strict=True):
            r = np.linalg.norm(vector)
            distances = np.linalg.norm(vector + offsets * h, axis=1)
            expected = (weights * r / distances) @ np.exp(-1j * np.outer(distances - r, k))
            np.testing.assert_allclose(curve, expected, rtol=0, atol=1e-13)
    reversed_paths = ratio(vectors[::-1], h, 0.75)
    np.testing.assert_allclose(reversed_paths[::-1], ratio(vectors, h, 0.25), rtol=0, atol=1e-13)


def test_subcell_rejects_invalid_offsets_and_noninteger_components() -> None:
    ratio = SCRIPT["corner_ratio"]
    h = 0.01716
    for fraction in (-0.01, 1.01, np.nan):
        with pytest.raises(ValueError):
            ratio(np.array([[0.3432, 0, 0]]), h, fraction)
    # Even an integer path length in cells need not join matching subcell offsets.
    with pytest.raises(ValueError):
        ratio(h * np.array([[20, 0, 0], [8.4, 11.2, 0]]), h, 0.5)
    with pytest.raises(ValueError):
        ratio(np.array([[h, 0, 0]]), h, 0.5)  # Coincident corners make 1/r singular.


def test_subcell_errors_compare_complex_pressures_only_in_overlap() -> None:
    measured = np.ones((2, 113), dtype=complex)
    reference = measured.copy()
    measured[0, 63], reference[0, 63] = 10, -10  # 1187.5 Hz is excluded.
    measured[0, 64], reference[0, 64] = 1 + 0.08j, 1 - 0.02j  # 1200 Hz
    measured[1, -1], reference[1, -1] = 1.03, 1.06  # 1800 Hz
    errors = SCRIPT["subcell_errors"](measured, reference)
    assert errors.shape == (3,)
    np.testing.assert_allclose(errors, [0.08, 0.06, 0.10], rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        SCRIPT["subcell_errors"](measured, reference[:1])


def test_subcell_probe_translates_both_ends_and_reports_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = SCRIPT["subcell_probe"]
    h = 0.01716
    offsets = np.array([[0.3432, 0, 0], [0.1716] * 3])
    fractions = []

    def prepare(grid, air, source, monitors, *, fcc):
        assert not fcc and grid.h == h
        np.testing.assert_allclose(monitors - source, offsets, rtol=0, atol=1e-14)
        fraction = source[0] / h
        np.testing.assert_allclose(source, h * fraction)
        fractions.append(fraction)
        return fraction

    def measured(t, x, fraction, distances):
        np.testing.assert_allclose(distances, np.linalg.norm(offsets, axis=1))
        # All shifts are relative to the on-node value, including its nonzero phase.
        q = np.ones((2, 113), dtype=complex) * np.exp(0.05j)
        q[0, 63] *= np.exp(0.1j * fraction)
        q[1, 64] *= np.exp(-0.04j * fraction)
        return q, 0

    setup = SimpleNamespace(h=h), None, None, None, None
    monkeypatch.setitem(probe.__globals__, "air_setup", lambda ppw, fcc: setup)
    monkeypatch.setattr(cpu, "prepare_points", prepare)
    monkeypatch.setitem(probe.__globals__, "record", lambda grid, com, *args: com)
    monkeypatch.setitem(probe.__globals__, "compare", measured)
    rows = probe(10).splitlines()
    np.testing.assert_allclose(fractions, [0, 0.25, 0.5, 0.75])
    for row, fraction in zip(rows, fractions, strict=True):
        data = [float(item) for item in row.strip("|").split("|")]
        assert data[0] == 10 and data[1] == pytest.approx(fraction)
        assert data[5] == pytest.approx(abs(np.exp(-0.04j * fraction) - 1), abs=5e-7)
        assert data[6] == pytest.approx(0.04 * fraction)


def test_lossless_plateau_is_only_valid_in_free_space() -> None:
    work = np.array([0, 1, 3, 3, 3, 3])
    energy = work[:-1]
    loss = np.zeros_like(work)
    cpu.check_balance(energy, loss, work, 2)
    with pytest.raises(ValueError, match="decay"):
        cpu.check_energy(energy, loss, work, 2)
    with pytest.raises(ValueError, match="energy"):
        cpu.check_balance(energy + 1, loss, work, 2)


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("dt", [0.999 / 16000, 0.999 / (24000 * np.sqrt(3))])
def test_direct_crossover_on_exact_delays(
    rate: int, dt: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("h5py")
    pytest.importorskip("scipy")
    from cabinrir.solvers import crossover

    t = dt * np.arange(int(np.ceil(SCRIPT["DURATION"] / dt)))
    x = SCRIPT["pulse"](t)
    delays = np.array([[10, 11], [12, 13]])
    distances = delays * cpu.C0 * dt
    pressure = np.array([[np.roll(x, n) for n in row] for row in delays])
    pressure /= 4 * np.pi * distances[..., None]
    native = np.ones((4, 113), dtype=complex)
    check = SCRIPT["output_check"]
    row = check(t, pressure, pressure, distances, native, rate)
    values = [float(v) for v in row.split("|")[:-1]]
    assert values[0:2] == [rate, 128 if rate == 16000 else 384]
    assert values[2] < 1e-4 and values[3] == 0 and values[4] < 1e-4
    assert values[5] < 0.00003 and values[6] < 0.00001
    assert values[7] < 0.001 and values[8] < 0.0001 and values[9] == 0

    with pytest.raises(ValueError, match="clock"):
        check(t, pressure, pressure, distances, native * 0.95, rate)
    with pytest.raises(ValueError, match="crossover"):
        check(t, pressure, pressure[:, ::-1], distances, native, rate)

    original = crossover.combine_bands

    def ripple(*args, **kwargs):
        samples, latency = original(*args, **kwargs)
        # A small echo changes sign every 12.5 Hz and stays inside the peak error limit.
        lag = round(0.04 * rate)
        samples[..., lag:] += 0.02 * samples[..., :-lag]
        return samples, latency

    monkeypatch.setattr(crossover, "combine_bands", ripple)
    with pytest.raises(ValueError, match="step"):
        check(t, pressure, pressure, distances, native, rate)

    def wrong_latency(*args, **kwargs):
        samples, latency = original(*args, **kwargs)
        return samples, latency + 1

    monkeypatch.setattr(crossover, "combine_bands", wrong_latency)
    with pytest.raises(ValueError, match="clock"):
        check(t, pressure, pressure, distances, native, rate)
