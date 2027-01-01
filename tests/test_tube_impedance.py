"""Check the local tube experiment with synthetic data only."""

import hashlib
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.materials import Air, MikiModel, PorousStack


@pytest.fixture
def tube(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "archive"))
    import check_tube_impedance

    return check_tube_impedance


def test_recover_stack_by_independent_transfer_matrices(tube: ModuleType) -> None:
    air = Air()
    f = np.linspace(320, 1900, 61)
    layers = (MikiModel(12000, 0.025), MikiModel(27000, 0.050))
    for first, second in (layers, layers[::-1]):
        rigid = first.surface_impedance(f)
        gap = PorousStack((first,), air_gap=0.020).surface_impedance(f)
        back = second.surface_impedance(f)
        expected = PorousStack((first, second)).surface_impedance(f)
        actual, sigma = tube.predict(f, rigid, gap, back, 0.020)
        np.testing.assert_allclose(
            actual, (expected - air.z0) / (expected + air.z0), rtol=0, atol=1e-13
        )
        assert np.all(sigma < 1)
        rho = tube.implied_density(f, rigid, gap, back, expected, 0.020)
        np.testing.assert_allclose(rho, air.rho0, rtol=0, atol=1e-12)
        changed = tube.implied_density(f, rigid, gap, back, expected + 10, 0.020)
        assert abs(changed - air.rho0).max() > 0.01
        with pytest.raises(ValueError, match="indistinguishable"):
            tube.predict(f, rigid, gap, back, 0.0)


def test_report_flags_dependent_targets(
    tube: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = np.linspace(320, 1900, 61)
    layers = {"1": MikiModel(12000, 0.025), "4": MikiModel(27000, 0.050)}
    sweeps = {}
    for name, layer in layers.items():
        sweeps[name] = layer.surface_impedance(f)
        sweeps[f"{name} gap"] = PorousStack((layer,), air_gap=0.020).surface_impedance(f)
    for name in ("14", "41"):
        sweeps[name] = PorousStack(tuple(layers[n] for n in name)).surface_impedance(f)
    monkeypatch.setattr(tube, "read_sweeps", lambda path: (f, sweeps))
    assert tube.report(tmp_path).count("Algebraically redundant") == 2


def test_largest_singular_value_can_exceed_one(tube: ModuleType) -> None:
    f = np.array([340.0, 560.0, 780.0])
    r, t = 0.5j, -0.6j
    air = Air()

    def impedance(load: np.ndarray) -> np.ndarray:
        reflected = r + t**2 * load / (1 - r * load)
        assert np.all(abs(reflected) < 1)
        return air.z0 * (1 + reflected) / (1 - reflected)

    rigid = impedance(np.ones_like(f))
    gap = impedance(np.exp(-4j * np.pi * f * 0.020 / air.c0))
    matched = np.full_like(f, air.z0)
    predicted, sigma = tube.predict(f, rigid, gap, matched, 0.020)
    expected = np.linalg.svd([[r, t], [t, r]], compute_uv=False)[0]
    np.testing.assert_allclose(predicted, r, rtol=0, atol=1e-13)
    np.testing.assert_allclose(sigma, expected, rtol=0, atol=1e-13)
    assert np.all(sigma > 1)


def test_local_files_and_full_report(
    tube: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Constant resistances give exact one-branch fits. Different load measurements
    # need not be consistent with one passive two-port.
    z0 = Air().z0
    f = np.array([400, 600, 800, 1000, 1200])
    files = {}
    for sample, multipliers in {"1": [2, 0.5], "4": [1, 1], "14": [1], "41": [3]}.items():
        kind = "sample" if len(sample) == 1 else "samples"
        path = tmp_path / f"surface_impedance_{kind}_{sample}.csv"
        values = ",".join(f"{v * z0}+0i" for v in multipliers)
        path.write_text("Hz,Z\n" + "".join(f"{hz},{values}\n" for hz in f), encoding="ascii")
        monkeypatch.setitem(tube.SHA256, sample, hashlib.sha256(path.read_bytes()).hexdigest())
        files[sample] = path

    report = tube.report(tmp_path)
    assert report.count("| 1 | 0.000000 | 0.000000 |") == 6
    # In units of Z0 the front transfer matrix has A/C=2 and B/C=1−1.5g
    # with rigid-backed air gap impedance g. The rear sample is matched.
    g = -1j / np.tan(2 * np.pi * f * 0.020 / Air().c0)
    z = (2 + 1 - 1.5 * g) / 3
    error = abs((z - 1) / (z + 1))
    rms = np.sqrt(np.mean(error**2))
    assert f"| Raw | 20 | 14 | 14 | {rms:.6f} | {error.max():.6f} | 400.000 |" in report
    assert "| Raw | 20 | 14 | 41 |" in report and "| Raw | 25 | 41 | 41 |" in report
    assert f"| Fit | 20 | 14 | 14 | {rms:.6f} |" in report
    assert "Raw, 20 mm, front 1, 400.000 Hz" in report

    assert "41 has indistinguishable front impedances" in report
    assert "Algebraically redundant" not in report

    modified = files["41"]
    modified.write_bytes(modified.read_bytes().replace(b"400,", b"401,"))
    with pytest.raises(ValueError, match="SHA-256"):
        tube.read_sweeps(tmp_path)
    monkeypatch.setitem(tube.SHA256, "41", hashlib.sha256(modified.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="identical frequencies"):
        tube.read_sweeps(tmp_path)


@pytest.mark.parametrize("gap", [0.0, 0.020])
def test_layer_selection_and_gap_transfer(tube: ModuleType, gap: float) -> None:
    f = np.linspace(350, 1900, 61)
    layer = MikiModel(12000, 0.032)
    z = PorousStack((layer,), air_gap=gap).surface_impedance(f)
    selected, location = tube.fit_layer(f, z, layer.thickness, gap)
    assert (selected, location) == (layer, "interior")
    # Even a different complex curve on all withheld rows must leave selection unchanged.
    z[1::2] = 350 - 100j
    assert tube.fit_layer(f, z, layer.thickness, gap) == (layer, "interior")


def test_layer_search_obeys_both_strict_miki_limits(tube: ModuleType) -> None:
    f = np.linspace(300, 2000, 21)
    for sigma, expected in [(2050, "lower"), (29950, "upper")]:
        layer = MikiModel(sigma, 0.045)
        assert tube.fit_layer(f, layer.surface_impedance(f), 0.045, 0.0) == (layer, expected)
    with pytest.raises(ValueError, match="Miki interval"):
        tube.fit_layer(np.array([20, 800, 2000]), np.full(3, 300j), 0.045, 0.0)


def test_backing_comparison_scores_the_other_load_on_odd_rows(tube: ModuleType) -> None:
    f = np.linspace(400, 1800, 29)
    sweeps = {}
    for name, h in (("1", 0.032), ("4", 0.045)):
        layer = MikiModel(12000, h)
        sweeps[name] = layer.surface_impedance(f)
        sweeps[f"{name} gap"] = PorousStack((layer,), air_gap=0.020).surface_impedance(f)

    def reflection(z: np.ndarray) -> np.ndarray:
        return (z - Air().z0) / (z + Air().z0)

    # Change only the opposite mounting's withheld points. Same-load RMS must stay zero.
    rigid = reflection(sweeps["1"][1::2])
    spaced = reflection(sweeps["1 gap"][1::2])
    sweeps["1 gap"][1::2] = Air().z0
    sweeps["41"] = np.full(f.shape, Air().z0)
    rows = tube.backing_rows(f, sweeps)
    rms_spaced = np.sqrt(np.mean(abs(spaced) ** 2))
    rms_rigid = np.sqrt(np.mean(abs(rigid) ** 2))
    assert (
        f"| 1800.000 | 14 | 1 | 0 | 12000 | interior | 0.000000 | {rms_spaced:.6f} | {rms_rigid:.6f} |"
        in rows
    )
    assert any(
        "| 1500.000 | 11 | 4 | 20 | 12000 | interior | 0.000000 | 0.000000 |" in row for row in rows
    )


def test_frozen_stack_keeps_target_and_mounting_out_of_selection(tube: ModuleType) -> None:
    f = np.linspace(400, 1800, 29)
    front, back = MikiModel(4000, 0.045), MikiModel(21000, 0.032)
    measured = {}
    for name, layer in (("4", front), ("1", back)):
        for suffix, gap in (("", 0.0), (" gap", 0.020)):
            z = PorousStack((layer,), air_gap=gap).surface_impedance(f)
            z[1::2] = 450 + 200j  # The single-layer test values cannot affect either fit.
            measured[name + suffix] = z

    truth = PorousStack((front, back)).surface_impedance(f)
    reverse = PorousStack((back, front)).surface_impedance(f)
    expected = abs(tube.reflection(truth) - tube.reflection(reverse))
    measured["41"] = truth.copy()
    measured["41"][::2] = 250 - 350j  # Even stack rows never enter the check.
    # No "14" sweep. Reversing the prediction must keep exactly the same target.
    rows = tube.backing_rows(f, measured)
    # Front 4 admits the actual rear layer. With 1 in front, phase rules out
    # even those points that a magnitude check alone would accept.
    for gap in (0, 20):
        assert f"| 1800.000 | {gap} | 4 | 0/14 | 0/14 | 0.000000 | 0.000000 | — |" in rows
        assert f"| 1800.000 | {gap} | 1 | 7/14 | 14/14 | 0.201117 | 0.280497 | 650.000 |" in rows
        assert f"| 1500.000 | {gap} | 4 | 0/11 | 0/11 | 0.000000 | 0.000000 | — |" in rows
        assert f"| 1500.000 | {gap} | 1 | 6/11 | 11/11 | 0.225936 | 0.280497 | 650.000 |" in rows
    scores = rows[-4:]
    for row, stop, gap in zip(scores, (29, 29, 23, 23), (0, 20, 0, 20), strict=True):
        swapped = np.sqrt(np.mean(expected[1:stop:2] ** 2))
        assert row.startswith(
            f"| {f[stop - 1]:.3f} | {stop // 2} | {gap} | 0.000000 | {swapped:.6f} |"
        )
        discrete, realization, peak = map(float, row.strip("|").split("|")[-3:])
        assert discrete == realization and 0 < discrete <= peak <= 0.02
    # Both fitting mounts recover the same stack without the training cavity.
    assert scores[0].split("|")[4:] == scores[1].split("|")[4:]


def test_stack_phase_error_survives_matched_absorption(tube: ModuleType) -> None:
    f = np.linspace(400, 1800, 29)
    layers = MikiModel(4000, 0.045), MikiModel(21000, 0.032)
    z = PorousStack(layers).surface_impedance(f)
    row = tube.stack_row(f, layers, 0.0, z.conj())
    rms = np.sqrt(np.mean((2 * tube.reflection(z[1::2]).imag) ** 2))
    assert rms > 0.1
    assert f"| 0 | {rms:.6f} |" in row
