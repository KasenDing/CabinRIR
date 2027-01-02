"""Offline checks with invented responses and geometry only."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from zipfile import ZipFile

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np
import trimesh

from cabinrir.calibration.mcvampire import MeasuredResponse
from cabinrir.geometry.clearance import OverheadGap, PointGap
from cabinrir.rendering import EarlyBandResponse
from cabinrir.solvers.pffdtd_adapter import PointClearance, required_clearance_m

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import compare_measured_early

    return compare_measured_early


def test_common_offset_per_sweep_retains_microphone_delays(cli: ModuleType) -> None:
    flight = np.array([[12, 30, 48], [15, 42, 63]])
    expected = flight + np.array([[4], [8]])
    samples = np.zeros((2, 3, 120))
    # A late outlier at one microphone should leave the sweep offset unchanged.
    onset = (expected + [0, 0, 10])[..., None]
    np.put_along_axis(samples, onset, -0.1, axis=-1)
    np.put_along_axis(samples, onset + 5, 1.0, axis=-1)
    actual = cli.early.measured_arrivals(samples, flight / 24000)
    np.testing.assert_allclose(actual * 24000, expected)
    samples[1, 0] = 0
    with pytest.raises(ValueError, match="non-silent"):
        cli.early.measured_arrivals(samples, flight / 24000)


def test_half_open_windows_and_latency(cli: ModuleType) -> None:
    samples = np.zeros((1, 480))
    # The 15 ms latency puts the windows at [232, 280) and [280, 400).
    samples[0, [231, 232, 279, 280, 399, 400]] = [100, 3, -4, 6, -8, 100]
    arrival = np.zeros(1)
    assert cli.early.window_db(samples, arrival, 2.5)[0] == pytest.approx(10 * np.log10(4))
    with pytest.raises(ValueError, match="cover"):
        cli.early.window_db(samples[:, :399], arrival, 2.5)
    with pytest.raises(ValueError, match="positive"):
        cli.early.window_db(samples * 0, arrival, 2.5)


def test_common_visibility_coherent_sum_and_paired_medians(cli: ModuleType) -> None:
    measured = np.zeros((1, 5, 480))
    by_order = np.zeros((1, 5, 3, 480))
    measured[0, :3, 240] = by_order[0, :3, 0, 240] = 1
    measured[0, :3, 336] = [1, 2, 100]
    by_order[0, :3, 1, 336] = [2, 100, 2]
    by_order[0, :3, 2, 336] = [-1, -50, -1]
    times = np.zeros((1, 5))
    runs = []
    for z, blocked in [(1.3, 3), (1.2, 4)]:
        counts = np.ones((1, 5, 3), dtype=np.int64)
        counts[0, blocked, 0] = 0
        runs.append((z, 0.03, EarlyBandResponse(by_order, counts, 16000)))
    report = cli.early.summarize(measured, times, times, runs)
    assert "3 of 5 pairs" in report
    # The one-bounce paired median is +6.02 even though the group medians match.
    assert report.count("| +6.02 | +6.02 | +6.02 | +0.00 | +0.00 |") == 6
    # The third pair moves farther from the measurement despite the smaller median.
    assert report.count("| +0.00 | +0.00 | 2 |") == 6
    counts[..., 0] = 0
    with pytest.raises(ValueError, match="no common"):
        cli.early.summarize(measured, times, times, runs)


def test_third_order_uses_signed_pressure_and_common_pairs(cli: ModuleType) -> None:
    # Two equal visible channels per seat. Only the actual sign matches the reference.
    weights = np.zeros((2, 3, 4, 1280))
    weights[:, :2, 0, 240] = 1
    weights[:, :2, 1:3, 336] = 0.25
    weights[:, :2, 3, 336] = 0.25
    measured = weights.sum(axis=2)
    # Include this blocked microphone only in the full-array spatial score.
    measured[:, 2] = measured[:, 0]
    weights[:, 2, 3] = -measured[:, 0]
    counts = np.any(weights, axis=-1).astype(np.int64)
    runs = [(1.27, 0.03, EarlyBandResponse(weights, counts, 16000))]
    times = np.zeros((2, 3))
    report = cli.early.summarize(measured, times, times, runs)
    assert "4 of 6 pairs" in report
    assert "| 1.27 | 2.5 | -3.522 | +0.000 | +3.522 | 4 | -6.021 |" in report
    assert "1.27 m, +3.522, +3.522" in report
    # For all three microphones the steering vectors are proportional to
    # [1,1,0] and [1,1,-1]. Against [1,1,1] the losses are 1/3 and 8/9.
    assert "| 1.27 | 6 | Common | 0.000000 | 0.000000 |" in report
    assert "| 1.27 | 6 | All | 0.333333 | 0.888889 | 0 |" in report
    counts[0, 1, 0] = 0
    with pytest.raises(ValueError, match="two common"):
        cli.early.summarize(measured, times, times, runs)


@pytest.mark.parametrize(
    ("design", "first", "last"),
    [
        ((1500, 4000), 1700, 3800),
        ((500, 2000), 700, 1800),
        ((501, 1999), 710, 1790),
        ((200, 2700), 400, 2500),  # Same bin count as the default, different phases.
        ((200, 7000), 400, 6000),
    ],
)
def test_trim_uses_signed_orders_and_omits_whole_sites(
    cli: ModuleType, design: tuple[int, int], first: int, last: int
) -> None:
    from _arrivals import trim

    # The measurement has the same relative delays on a different common clock.
    mics = np.arange(14)
    hz = np.arange(first, last + 1, 10)
    measured = np.tile(np.exp(-2j * np.pi * mics[:, None] * hz / 16000), (2, 1, 1))
    measured[1, -2:] *= -1
    weights = np.zeros((2, 14, 4, 1280))
    weights[:, mics, 0, 240 + mics] = 1
    counts = np.zeros((2, 14, 4), dtype=np.int64)
    counts[..., 0] = 1
    counts[0, :2, 1:] = 1

    def pair(z: float) -> tuple[float, EarlyBandResponse, EarlyBandResponse]:
        original = weights.copy()
        trim = weights.copy()
        # Through order two the original flips M1 and M2. Order three swaps the roles.
        for m in (0, 1):
            original[0, m, 1:, 240 + m] = [-1, -1, 2]
            trim[0, m, 1:, 240 + m] = [-1, 1, -2]
        return (
            z,
            EarlyBandResponse(original, counts.copy(), 16000, design),
            EarlyBandResponse(trim, counts.copy(), 16000, design),
        )

    high = pair(1.27)
    weights[1, -2:] = 0
    counts[1, -2:] = 0
    report = trim.summarize(measured, [high, pair(1.24)], design_band_hz=design)
    assert f"at {first}–{last} Hz" in report
    # Seat 2 loses M13 and M14 in both common sets. In the full array its loss
    # is 1 − (10/14)² at the upper placement and 1 − 12/14 at the lower one.
    assert "| 1.27 | All | 2 | 0.244898 | 0.489796 | 0.244898 | 1 |" in report
    assert "| 1.24 | All | 2 | 0.071429 | 0.316327 | 0.071429 | 1 |" in report
    # Omitting the first pair eliminates the difference. Dropping a different
    # pair gives the largest change in mean loss, (1 − (8/12)²) / 2.
    second = "| Common | 2 | 0.000000 | 0.244898 | 0.000000 | 1 | -0.277778 | +0.000000 | 0 |"
    third = "| Common | 3 | 0.000000 | 0.000000 | 0.244898 | 0 | +0.000000 | +0.277778 | 0 |"
    assert report.count(second) == report.count(third) == 2
    z, original, _ = high
    same = trim.summarize(measured, [(z, original, original)], design_band_hz=design)
    assert same.count("| +0.000000 | +0.000000 | 1 |") == 2

    def track(response: EarlyBandResponse) -> EarlyBandResponse:
        roof = response.by_order.copy()
        roof[..., 0, :] = 0
        return replace(response, surface_by_order={"headliner": roof})

    reduced = trim.summarize(
        measured, [(z, track(original), track(high[2]))], design_band_hz=design
    )
    # Removing all reflections restores Direct. The loss changes swap between orders.
    assert "| headliner | 1.27 | Common | 2 | -0.244898 | +0.000000 | 0 |" in reduced
    assert "| headliner | 1.27 | All | 3 | +0.000000 | -0.244898 | 0 |" in reduced


def test_trim_polarity_selection_uses_only_common_odd_seats(cli: ModuleType) -> None:
    from _arrivals import trim

    direct = np.ones((8, 14, 2), dtype=complex)
    measured = direct.copy()
    measured[::2, 1] = -1
    measured[::2, 13] = -1
    measured[1::2, 12] = -1
    common = np.ones((8, 14), dtype=bool)
    common[::2, 13] = False  # Training cannot determine M14. Keep the first tied choice.
    candidate = direct.copy()
    candidate[:, 1] = -1
    fields = [(1.27, "Direct", direct), (1.24, "Candidate", candidate)]
    report = trim._polarity_report(measured, common, fields)
    assert "Reverse M2. Training loss 0.000000 (2 within 1e-12 of best)" in report
    # On even seats a single wrong sign costs 1 - (12/14)², two cost 1 - (10/14)².
    assert "| 1.27 | All | Direct | 0.265306 | 0.000000 | 0.489796 | 0.000000 |" in report
    assert "| 1.24 | Common | Candidate | 0.489796 | 0.265306 | 0.265306 | 0.000000 |" in report

    # Two evaluation seats now disagree with the other two. Optimizing a
    # separate polarity per seat would incorrectly give a zero minimum.
    measured[1:4:2, 12] = 1
    other = trim._polarity_report(measured, common, fields)
    assert other.splitlines()[0] == report.splitlines()[0]
    assert "| Direct | 0.132653 | 0.132653 | 0.377551 | 0.132653 |" in other
    with pytest.raises(ValueError, match="eight seats"):
        trim._polarity_report(measured[:-1], common, fields)


def test_trim_requires_matching_direct_paths_and_enough_mics(cli: ModuleType) -> None:
    from _arrivals import trim

    measured = np.ones((1, 14, 211), dtype=complex)
    weights = np.zeros((1, 14, 4, 1280))
    weights[0, :3, 0, 240] = 1
    counts = np.any(weights, axis=-1).astype(np.int64)
    response = EarlyBandResponse(weights, counts, 16000, (1500, 4000))
    other = replace(response, design_band_hz=(500, 3000))
    with pytest.raises(ValueError, match="same design band"):
        trim.summarize(measured, [(1.27, response, other)])
    other = replace(response, surface_by_order={"headliner": np.zeros_like(weights)})
    with pytest.raises(ValueError, match="matching pressure tags"):
        trim.summarize(measured, [(1.27, response, response), (1.24, other, other)])
    with pytest.raises(ValueError, match="removing a site"):
        trim.summarize(measured, [(1.27, response, response)])
    with pytest.raises(ValueError, match="direct sound"):
        trim.summarize(measured, [(1.27, response, replace(response, by_order=-weights))])


def test_spatial_bins_keep_the_filtered_tail(cli: ModuleType) -> None:
    taps = np.zeros(1840)
    taps[-1] = 0.5
    target = 0.5 * np.exp(-2j * np.pi * np.arange(500, 4001, 10) * 1839 / 16000)
    np.testing.assert_allclose(cli.early._spectra(taps), target, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="200 ms"):
        cli.early._spectra(np.zeros(3201))


def test_rigid_placement_and_filtering(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = np.repeat([0.91, 1.81, 2.66], [2, 3, 3])
    mics = np.zeros((14, 3))
    mics[:, 0] = np.arange(14) * 0.1
    mics[1:, 1] = 0.2
    mouths = []
    for i, x in enumerate(rows):
        center = np.array([x - 0.75, 0.2, -0.25])
        source = center - [0.07, 0, 0]
        flight = np.linalg.norm(mics - source, axis=1) / 343
        samples = np.zeros((14, 2040))
        onset = np.round(flight * 24000).astype(int) + 24
        samples[np.arange(14), onset] = 1
        samples[np.arange(14), onset + 144] = 0.5
        mouths.append(
            MeasuredResponse(str(i), center, np.array([-1.0, 0.0, 0.0]), mics, 0, samples)
        )

    heights = []

    def render(shell, *, source_positions, receiver_positions, **kwargs):
        z = receiver_positions[0, 2]
        heights.append(z)
        np.testing.assert_allclose(receiver_positions, mics + [0.75, -0.2, z])
        np.testing.assert_allclose(
            source_positions, np.stack([m.source_m for m in mouths]) + [0.75, -0.2, z]
        )
        weights = np.zeros((8, 14, 3, 1280))
        flight = np.linalg.norm(source_positions[:, None] - receiver_positions, axis=-1) / 343
        direct = np.round(flight * 16000).astype(int)[..., None] + 240
        np.put_along_axis(weights[:, :, 0], direct, 1, axis=-1)
        np.put_along_axis(weights[:, :, 1], direct + 96, 0.5, axis=-1)
        return EarlyBandResponse(weights, np.ones((8, 14, 3), dtype=np.int64), 16000)

    box = trimesh.creation.box(extents=(3.4, 1.6, 1.6)).apply_translation([1.7, 0, 0.8])
    monkeypatch.setattr(cli.early, "build_cabin", lambda spec, **kwargs: SimpleNamespace(mesh=box))
    monkeypatch.setattr(cli.early, "early_impulses", render)
    summarize = cli.early.summarize

    def check_taps(measured: np.ndarray, *args: Any) -> str:
        # At 1 kHz the echo 6 ms later adds in phase, as does the 15 ms filter delay.
        delay = np.stack([m.rirs.argmax(axis=-1) for m in mouths])
        expected = 1.5 * np.exp(-2j * np.pi * delay / 24)
        np.testing.assert_allclose(np.fft.rfft(measured, n=3200)[..., 200], expected, rtol=0.0025)
        return summarize(measured, *args)

    monkeypatch.setattr(cli.early, "summarize", check_taps)
    report = cli.early.compare(mouths)
    np.testing.assert_allclose(heights, [1.27, 1.24, 1.21])
    assert "112 of 112 pairs" in report
    row = next(line for line in report.splitlines() if line.startswith("| 2.5 | 1.27 |"))
    # Filtering spreads some energy outside the first window. The mock has ideal impulses.
    measured, model = map(float, row.split("|")[3:5])
    assert model == -6.02
    assert 0 < measured - model < 0.15


@pytest.fixture
def trim_scene(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Path, list[str]]:
    # Matching relative delays of 1/8000 s per microphone at the two sample rates.
    mics = np.arange(14)
    raw = np.zeros((14, 2040))
    raw[mics, 1900 + 3 * mics] = 1
    records = [replace(r, rirs=raw) if r.mouth_angle_deg == 0 else r for r in _mouth_sweeps()]
    calls: list[str] = []

    def render(shell: Any, **kwargs: Any) -> EarlyBandResponse:
        assert kwargs["max_order"] == 3
        assert kwargs["source_positions"].shape == (8, 3)
        calls.append(kwargs["profile"].surfaces["headliner"].model_source)
        taps = np.zeros((8, 14, 4, 1280))
        taps[:, mics, 0, 240 + 2 * mics] = 1
        counts = np.any(taps, axis=-1).astype(np.int64)
        paths = {tag: np.zeros_like(counts) for tag in kwargs["profile"].surfaces}
        paths["headliner"][0, 0, 1:] = [1, 3, 1]
        paths["headliner"][0, 1, 3] = 2
        return EarlyBandResponse(
            taps,
            counts + paths["headliner"],
            16000,
            kwargs["design_band_hz"],
            paths,
            surface_by_order={tag: np.zeros_like(taps) for tag in kwargs["surface_pressure_tags"]},
        )

    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w"):
        pass
    box = trimesh.creation.box()
    monkeypatch.setattr(cli, "verify_archive", lambda path: None)
    monkeypatch.setattr(cli, "iter_responses", lambda archive: iter(records))
    monkeypatch.setattr(cli.early, "build_cabin", lambda spec, **kwargs: SimpleNamespace(mesh=box))
    monkeypatch.setattr(cli.early, "early_impulses", render)
    return archive, calls


def test_trim_cli_compares_native_records_on_the_shared_band(
    cli: ModuleType, trim_scene: tuple[Path, list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    archive, calls = trim_scene
    cli.main([str(archive), "--compare-trim"])
    report = capsys.readouterr().out
    assert calls == ["nonwoven"] * 3 + ["pet"] * 3
    assert cli.CREDIT in report and "1700–3800 Hz" in report
    assert "| Direct | Illustrative | Trim |" in report
    assert report.count("| 0.000000 | 0.000000 | 0.000000 | 0 |") == 12
    assert "Omitted" not in report
    assert "Frozen" not in report
    cli.main([str(archive), "--compare-trim", "--polarity"])
    checked = capsys.readouterr().out
    assert checked.startswith(report)
    assert "Reverse none" in checked
    assert "| 1.27 | All | Trim ≤3 | 0.000000 | 0.265306 | 0.000000 | 0.000000 |" in checked


@pytest.mark.parametrize(
    ("edges", "bins", "span"),
    [((500, 2000), 111, "700–1800"), ((1501, 1911), 1, "1710")],
)
def test_trim_cli_selects_the_same_bins_on_both_clocks(
    cli: ModuleType,
    trim_scene: tuple[Path, list[str]],
    capsys: pytest.CaptureFixture[str],
    edges: tuple[int, int],
    bins: int,
    span: str,
) -> None:
    archive, calls = trim_scene
    if bins == 1:
        mode = ["--compare-trim"]
    else:
        profile = str(cli.early.CONFIGS / "materials/illustrative_cabin.json")
        mode = ["--compare-profiles", profile, profile]
    omit = ["--omit-surface", "occupant", "--omit-surface", "headliner"]
    cli.main([str(archive), *mode, "--design-band", *map(str, edges), "--polarity", *omit])
    report = capsys.readouterr().out
    assert len(calls) == 6
    assert f"Design band {edges[0]}–{edges[1]} Hz. Scored {bins} bin" in report
    assert f"Mean spatial loss at {span} Hz" in report
    for tag in ("headliner", "occupant"):
        assert report.count(f"| {tag} | 1.") == 12
        assert f"| {tag} | 1.27 | All | 3 | +0.000000 | +0.000000 | 0 |" in report
    assert report.count("| 0.000000 | 0.000000 | 0.000000 | 0 |") == 12
    assert "| 1.27 | All | Direct | 0.000000 | 0.265306 | 0.000000 | 0.000000 |" in report


def test_trim_cli_counts_pairs_once_per_changed_surface(
    cli: ModuleType,
    trim_scene: tuple[Path, list[str]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    archive, calls = trim_scene
    first = cli.early.CONFIGS / "materials/illustrative_cabin.json"
    second = tmp_path / "candidate.json"
    data = json.loads(first.read_text(encoding="utf-8"))
    data["sources"]["other"] = data["sources"]["nonwoven"]
    surfaces = data["surfaces"]
    surfaces["headliner"]["model_source"] = "other"
    surfaces["headliner"]["model"]["thickness"] = 0.02
    surfaces["headliner"]["scattering"] = 0.25
    surfaces["occupant"]["scattering"] = 0.35
    surfaces["door_panel"]["scattering_source"] = "scattering"
    second.write_text(json.dumps(data))
    cli.main([str(archive), "--compare-profiles", str(first), str(second), "--polarity"])
    report = capsys.readouterr().out
    assert calls == ["nonwoven"] * 3 + ["other"] * 3
    assert f"Reference | {first} | Profile SHA-256" in report
    assert f"Candidate | {second} | Profile SHA-256" in report
    assert "| Direct | Reference | Candidate |" in report
    assert "| 1.21 | Common | Candidate ≤2 |" in report
    assert "door_panel" not in report
    for z in ("1.27", "1.24", "1.21"):
        assert f"| headliner | model, scattering | {z} | 1 | 2 |" in report
        assert f"| occupant | scattering | {z} | 0 | 0 |" in report


def test_trim_cli_rejects_ambiguous_or_invalid_inputs(
    cli: ModuleType,
    tmp_path: Path,
    trim_scene: tuple[Path, list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    archive, calls = trim_scene
    bad = tmp_path / "invalid.json"
    bad.write_text("{}")
    pair = [
        "--compare-profiles",
        str(cli.early.CONFIGS / "materials/trim_comparison.json"),
        str(bad),
    ]
    for args, error in [
        (["--omit-surface", "carpet", "--third-order"], "requires --compare-trim"),
        (["--compare-trim", "--omit-surface", "roof"], "invalid choice"),
        (pair + ["--omit-surface", "carpet"] * 2, "only once"),
        (["--polarity"], "requires --compare-trim"),
        (["--polarity", "--third-order"], "requires --compare-trim"),
        (["--design-band", "500", "2000"], "requires --compare-trim"),
        (["--third-order", "--design-band", "500", "2000"], "requires --compare-trim"),
        (["--compare-trim", "--design-band", "199", "2000"], "200–7000 Hz"),
        (["--compare-trim", "--design-band", "500", "900"], "no passband"),
        (["--compare-trim", "--design-band", "501", "909"], "no 10 Hz bins"),
        (pair + ["--design-band", "500", "2000"] * 2, "only once"),
        (pair, f"Candidate {bad}"),
        (pair * 2, "only once"),
        (pair + ["--compare-trim"], "not allowed"),
    ]:
        with pytest.raises(SystemExit) as exc:
            cli.main([str(archive), *args])
        output = capsys.readouterr()
        assert exc.value.code == 2 and error in output.err and not output.out
    assert not calls


def test_pool_window_energies_before_taking_ratios(cli: ModuleType) -> None:
    from _arrivals import rays

    # Opposite signs can cancel in pressure. Initial energies also differ across seeds.
    a, b = np.zeros((2, 2, 480))
    a[0, [240, 280, 368]] = [1, 3, 2]
    b[0, [240, 280, 368]] = [-3, -3, -2]
    a[1, [256, 296, 384]] = [4, 2, 1]
    b[1, [256, 296, 384]] = [-2, 2, 3]
    times = np.array([0.0, 0.001])
    splits = (2.5, 3.0)
    # The middle pulse moves into the first window at the later split.
    expected = 10 * np.log10([[26 / 10, 18 / 20], [8 / 28, 10 / 28]])
    np.testing.assert_allclose(rays._pooled_levels(iter([a, b]), times, splits), expected)
    np.testing.assert_allclose(rays._pooled_levels([b, a], times, splits), expected)
    with pytest.raises(ValueError, match="finite positive"):
        rays._pooled_levels([a, b * 0], times, splits)


@pytest.mark.parametrize("pool", [False, True])
def test_ray_cli_pairs_the_same_paths_across_seeds_and_heights(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    pool: bool,
) -> None:
    pytest.importorskip("pyroomacoustics")
    from cabinrir.solvers import pra_adapter as pra

    # A 2 ms flight, a 6 ms echo and a common 10 ms recording delay.
    mics = np.tile([0.686, 0, 0], (5, 1))
    raw = np.zeros((1, 5, 2040))
    raw[..., 288] = 1
    raw[..., 432] = [1, 2, 0.5, 1, 1]
    runs = []
    for z, blocked in [(1.27, 3), (1.21, 4)]:
        taps = np.zeros((1, 5, 3, 1280))
        taps[..., 0, 272] = 1
        taps[..., 1, 368] = 3
        taps[..., 2, 368] = [-1, -2, -2, -2, -2]
        counts = np.ones((1, 5, 3), dtype=int)
        counts[0, blocked, 0] = 0
        runs.append((np.array([0.635, -0.42, z]), 0.006, EarlyBandResponse(taps, counts, 16000)))
    data = cli.early.Experiment(np.zeros((1, 3)), mics, raw, np.ones(3), runs)
    calls = []

    def trace(vertices, faces, tags, profile, sources, receivers, **kwargs):
        assert profile.surfaces["seat_fabric"].model_source == "control"
        shift = runs[len(calls) // (4 if pool else 2)][0]
        np.testing.assert_allclose(sources, data.sources + shift)
        np.testing.assert_allclose(receivers, mics + shift)
        assert kwargs["source_normalization"] == "green" and kwargs["sample_rate_hz"] == 16000
        assert kwargs["receiver_radius_m"] == 0.005
        seed, count = kwargs["seed"], kwargs["n_rays"]
        calls.append((seed, count))
        rays = np.zeros((1, 5, 1920), dtype=np.float32)
        rays[..., 32] = 1
        rays[..., 128] = [1 if seed == 2 else 0.25, 2 if count == 8192 else 1, 2, 0, 0]
        return SimpleNamespace(rirs=rays)

    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w"):
        pass
    monkeypatch.setattr(cli, "verify_archive", lambda path: None)
    monkeypatch.setattr(cli, "iter_responses", lambda archive: iter(()))
    shell = SimpleNamespace(mesh=trimesh.creation.box(), tags=["carpet"] * 12)
    monkeypatch.setattr(cli.early, "build_cabin", lambda spec, **kwargs: shell)
    monkeypatch.setattr(cli.early, "experiment", lambda responses, *, mpv: data)
    monkeypatch.setattr(pra, "simulate_rir", trace)
    option = "--pool-rays" if pool else "--cpu-rays"
    cli.main([str(archive), option, "2", option, "7"])
    report = capsys.readouterr().out
    assert cli.CREDIT in report and "3 of 5 pairs" in report
    if pool:
        assert calls == [(2, 8192), (7, 8192), (2, 16384), (7, 16384)] * 2
        # A seed-dependent change, a worse single trace and an exact tie.
        assert report.count("| 0 to 1 | 0 | 1 |") == 6
        assert "reduce median absolute error in 0 of 12 comparisons" in report
        assert "always closer for 0 of 3 pairs and always farther for 1." in report
        row = next(line for line in report.splitlines() if line.startswith("| 1.27 | 2.5 |"))
        assert float(row.split("|")[5]) == pytest.approx(-10 * np.log10(17 / 32), abs=0.1)
        return
    assert calls == [(2, 8192), (7, 8192)] * 2
    # One pair always improves, one always worsens, one depends on seed.
    assert report.count("| 1 to 2 | 1 | 1 |") == 6
    assert "reduce median absolute error in 6 of 12 comparisons" in report
    assert "always closer for 1 of 3 pairs and always farther for 1." in report
    row = next(line for line in report.splitlines() if line.startswith("| 1.27 | 2.5 |"))
    measured, signed, absolute, ray_signed, ray_abs = row.split("|")[3:8]
    np.testing.assert_allclose(
        [float(measured), float(signed), float(absolute)], [0, 6, 6], atol=0.1
    )
    np.testing.assert_allclose(np.fromstring(ray_signed, sep=" to "), [0, 0], atol=0.1)
    np.testing.assert_allclose(np.fromstring(ray_abs, sep=" to "), [0, 12], atol=0.1)


@pytest.mark.parametrize("seeds", [[], [-1], [1, 2, 1]])
def test_cpu_ray_seeds_must_be_distinct(cli: ModuleType, seeds: list[int]) -> None:
    from _arrivals import rays

    with pytest.raises(ValueError, match="distinct nonnegative"):
        rays.compare_rays([], seeds=seeds)
    with pytest.raises(ValueError, match="distinct nonnegative"):
        rays.compare_rays([], seeds=seeds, pool=True)


def test_ray_pool_requires_multiple_seeds(cli: ModuleType) -> None:
    from _arrivals import rays

    with pytest.raises(ValueError, match="at least two"):
        rays.compare_rays([], seeds=[19], pool=True)


def test_cpu_ray_extra_hint(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    from _arrivals import rays

    monkeypatch.setitem(sys.modules, "cabinrir.solvers.pra_adapter", None)
    with pytest.raises(ValueError, match="solvers-cpu"):
        rays.compare_rays([], seeds=[0])


def test_reject_unverified_file(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "fake.zip"
    archive.write_bytes(b"invalid")
    with pytest.raises(SystemExit):
        cli.main([str(archive)])
    assert "wrong size" in capsys.readouterr().err


def _mouth_sweeps() -> list[MeasuredResponse]:
    mics = np.arange(14)[:, None] * [0.10, 0.035, -0.003]
    mouths = []
    for seat, x in enumerate(np.repeat([0.91, 1.81, 2.66], [2, 3, 3])):
        center = np.array([x - 0.635, 0.13 * seat, -0.25])
        for angle in np.roll([0, 90, -90, 15, -15, 30, -30, 45, -45, 60, -60], seat):
            radians = np.deg2rad(angle)
            direction = np.array([-np.cos(radians), -np.sin(radians), 0])
            name = f"ir/ir_mouth_pos{seat + 1}_{angle}.wav"
            mouths.append(
                MeasuredResponse(name, center, direction, mics, int(angle), np.empty((14, 0)))
            )
    return mouths


def test_clearance_keeps_signed_mouth_motion(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    mouths = _mouth_sweeps()
    speaker = replace(mouths[0], member="ir/ir_ls1.wav", mouth_angle_deg=None)
    expected = np.stack([m.center_m + 0.07 * m.direction for m in mouths])
    heights = []

    def build(spec, *, seats, occupants, c0):
        assert seats and not occupants and c0 == 343.2
        return spec

    def check(shell, *, spec, source_positions, receiver_positions):
        assert shell is spec
        z = receiver_positions[0, 2]
        heights.append(z)
        shift = np.array([0.635, -0.420, z])
        np.testing.assert_allclose(source_positions, expected + shift, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            receiver_positions, mouths[0].microphones_m + shift, atol=1e-12, rtol=0
        )
        gaps = [PointClearance("source", i, 0.2) for i in range(88)]
        gaps += [PointClearance("receiver", i, 0.2) for i in range(14)]
        # Equality fails. S1 at −90° fails FCC 8 only, M1 fails FCC 8 and 10.
        gaps[2] = PointClearance("source", 2, required_clearance_m(8, fcc=True))
        gaps[88] = PointClearance("receiver", 0, required_clearance_m(10, fcc=True))
        return tuple(gaps)

    monkeypatch.setattr(cli.early, "build_cabin", build)
    monkeypatch.setattr(cli.early, "wave_clearance", check)
    monkeypatch.setattr(
        cli.early, "early_impulses", lambda *a, **kw: pytest.fail("unexpected rendering")
    )
    report = cli.early.clearance(iter([speaker, *mouths]))
    np.testing.assert_allclose(heights, [1.27, 1.24, 1.21])
    assert "| 8 PPW | 10 PPW | 12 PPW |" in report
    rows = report.splitlines()
    assert sum("| FCC |" in r and r.endswith("| S1@-90°, M1 | M1 | — |") for r in rows) == 3
    assert sum("| Cartesian |" in r and r.endswith("| — | — | — |") for r in rows) == 3


def test_clearance_checks_every_sweep(cli: ModuleType) -> None:
    mouths = _mouth_sweeps()
    last = mouths[-1]
    with pytest.raises(ValueError, match="angles"):
        cli.early.clearance(mouths[:-1])
    for bad, error in [
        (replace(last, mouth_angle_deg=mouths[-2].mouth_angle_deg), "angles"),
        (replace(last, center_m=last.center_m + [0.01, 0, 0]), "center"),
        (replace(last, microphones_m=last.microphones_m + [0, 0, 0.01]), "microphones"),
    ]:
        with pytest.raises(ValueError, match=error):
            cli.early.clearance([*mouths[:-1], bad])


def _speaker_sweeps() -> list[MeasuredResponse]:
    mouths = _mouth_sweeps()
    speakers = [
        replace(
            mouths[0],
            member=f"ir/ir_ls{i}.wav",
            center_m=np.array([0.1 * i, -0.3, -0.6]),
            mouth_angle_deg=None,
        )
        for i in range(1, 7)
    ]
    return speakers + mouths


def test_speaker_gaps_in_archive_order(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    responses = _speaker_sweeps()
    positions = np.vstack([[r.center_m for r in responses[:6]], responses[0].microphones_m])
    calls = []
    up_calls = []

    def build(spec, *, seats, occupants, c0):
        assert seats and not occupants and c0 == 343.2
        return spec

    def inspect(shell, *, spec, positions, c0):
        assert shell is spec and c0 == 343.2
        calls.append(positions)
        sign, tag = (-1, "door_panel") if len(calls) == 1 else (1, "headliner")
        return tuple(PointGap(sign * i / 1000, (0, 0, 0), tag) for i in range(1, 21))

    def overhead(shell, *, spec, positions, c0):
        assert shell is spec and c0 == 343.2
        up_calls.append(positions)
        hit = OverheadGap(0.01 * len(up_calls), ("glass_windshield", "headliner"))
        return (None,) + (hit,) * 13

    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w"):
        pass
    monkeypatch.setattr(cli, "verify_archive", lambda path: None)
    monkeypatch.setattr(cli, "iter_responses", lambda archive: iter(responses))
    monkeypatch.setattr(cli.early, "build_cabin", build)
    monkeypatch.setattr(cli.early, "inspect_points", inspect)
    monkeypatch.setattr(cli.early, "inspect_overhead", overhead)
    cli.main([str(archive), "--speaker-gaps"])
    report = capsys.readouterr().out
    assert cli.CREDIT in report and "resampled" not in report
    first, second = calls
    np.testing.assert_allclose(first, positions + [0.635, -0.420, 1.27], atol=1e-12)
    np.testing.assert_allclose(second, first - [0, 0, 0.06], atol=1e-12)
    labels = [f"LS{i}" for i in range(1, 7)] + [f"M{i}" for i in range(1, 15)]
    for placed, up in zip(calls, up_calls, strict=True):
        np.testing.assert_allclose(up, placed[6:])
    signed, vertical = report.split("\n\nFirst contact")
    assert signed.splitlines()[-20:] == [
        f"| {label} | -{i}.00 | door_panel | +{i}.00 | headliner |"
        for i, label in enumerate(labels, 1)
    ]
    tags = "glass_windshield, headliner"
    assert vertical.splitlines()[-14:] == [
        "| M1 | — | — | — | — |",
        *(f"| M{i} | 10.00 | {tags} | 20.00 | {tags} |" for i in range(2, 15)),
    ]
    with pytest.raises(SystemExit):
        cli.main(["--clearance", "--speaker-gaps"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_speaker_gaps_requires_complete_ordered_geometry(cli: ModuleType) -> None:
    records = [r for r in _speaker_sweeps() if r.mouth_angle_deg in (None, 0)]
    for bad, error in [
        (records[1:], "LS1"),
        ([records[1], records[0], *records[2:]], "LS1"),
        (records[:-1], "mouths"),
        ([*records[:6], *reversed(records[6:])], "mouths"),
    ]:
        with pytest.raises(ValueError, match=error):
            cli.early.speaker_gaps(bad)
    for i in (5, 13):
        bad = records.copy()
        bad[i] = replace(records[i], microphones_m=records[i].microphones_m + [0, 0, 0.01])
        with pytest.raises(ValueError, match="microphones"):
            cli.early.speaker_gaps(bad)


def test_spatial_levels_use_only_common_mics_and_cancel_gains(cli: ModuleType) -> None:
    from _arrivals import rays

    common = np.array([[True, False, True], [False, True, True]])
    times = np.zeros(common.shape)
    samples = np.zeros((*common.shape, 480))
    samples[..., [231, 280]] = 100
    samples[..., 232] = [[2, 0, 1], [0, 1, 2]]
    samples[..., 279] = samples[..., 232]
    baseline = np.zeros_like(samples)
    baseline[..., 240] = 1

    def contrast(gain: np.ndarray) -> np.ndarray:
        plus = rays._spatial_levels(samples * gain * np.array([2, 7])[:, None, None], times, common)
        minus = rays._spatial_levels(baseline * gain, times, common)
        return plus - minus

    expected = 10 * np.log10([2, 0.5, 0.5, 2])
    np.testing.assert_allclose(contrast(np.ones((3, 1))), expected)
    np.testing.assert_allclose(contrast(np.array([[0.01], [3], [20]])), expected)
    samples[0, 0, 232:280] = 0
    with pytest.raises(ValueError, match="positive"):
        contrast(np.ones((3, 1)))


def test_crossed_cardioid_effects_average_both_controls(cli: ModuleType) -> None:
    from _arrivals import rays

    motion, rotation, joint = rays._effects(*np.array([[8, 1], [4, 5], [2, 0], [0, 2]]))
    np.testing.assert_array_equal(motion, [5, 2])
    np.testing.assert_array_equal(rotation, [3, -3])
    np.testing.assert_array_equal(joint, [8, -1])
    np.testing.assert_array_equal(motion + rotation, joint)


def test_turn_cli_crosses_points_and_axes_before_scoring(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("pyroomacoustics")
    from _arrivals import rays

    from cabinrir.solvers import pra_adapter as pra

    # Use equal flights within each sweep and a different recording delay for each turn.
    sign = np.repeat([1, -1], 6)
    records = []
    for record in _mouth_sweeps():
        r = replace(record, microphones_m=np.zeros((14, 3)))
        raw = np.zeros((14, 2040))
        plus = r.mouth_angle_deg == 90
        onset = round(np.linalg.norm(r.source_m) * 24000 / 343) + (120 if plus else 240)
        raw[:12, onset] = 2.0 ** (3 * sign if plus else 0)
        raw[12:, onset] = 100 if plus else 1
        records.append(replace(r, rirs=raw))

    points = {
        angle: np.stack([r.source_m for r in records if r.mouth_angle_deg == angle])
        for angle in (90, -90)
    }
    views = []

    def visibility(shell: Any, **kwargs: Any) -> SimpleNamespace:
        shift = kwargs["receiver_positions"][0]
        views.append(shift)
        np.testing.assert_allclose(
            kwargs["source_positions"], np.vstack(list(points.values())) + shift
        )
        visible = np.ones((16, 14), dtype=bool)
        if len(views) == 1:
            visible[:8, 12] = False
        if len(views) == 3:
            visible[8:, 13] = False
        return SimpleNamespace(visible=visible)

    calls = []

    def trace(vertices, faces, tags, profile, sources, receivers, **kwargs):
        shift = receivers[0]
        point = 90 if np.allclose(sources, points[90] + shift) else -90
        np.testing.assert_allclose(sources, points[point] + shift)
        assert kwargs["n_rays"] == 8192 and kwargs["receiver_radius_m"] == 0.005
        assert kwargs["source_normalization"] == "green" and kwargs["sample_rate_hz"] == 16000
        poses = kwargs["source_orientations_deg"]
        if poses is None:
            assert kwargs["source_alpha"] is None
            yaw = 0
            exponent = -int(point == 90)
        else:
            yaw = poses[0][2]
            assert poses == [(0, 0, yaw)] * 8 and kwargs["source_alpha"] == [0.5] * 8
            exponent = int(point == 90) + 2 * int(yaw == -90)
        calls.append((round(shift[2], 2), kwargs["seed"], point, yaw))
        taps = np.zeros((8, 14, 1920))
        delay = np.rint(np.linalg.norm(points[point], axis=1) * 16000 / 343).astype(int)
        taps[np.arange(8), :12, delay] = 2.0 ** (exponent * sign)
        return SimpleNamespace(rirs=taps)

    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w"):
        pass
    monkeypatch.setattr(cli, "verify_archive", lambda path: None)
    monkeypatch.setattr(cli, "iter_responses", lambda archive: iter(records))
    shell = SimpleNamespace(mesh=trimesh.creation.box(), tags=["carpet"] * 12)
    monkeypatch.setattr(cli.early, "build_cabin", lambda spec, **kwargs: shell)
    monkeypatch.setattr(rays, "direct_visibility", visibility)
    monkeypatch.setattr(pra, "simulate_rir", trace)
    cli.main([str(archive), "--ray-turns", "0", "7"])
    report = capsys.readouterr().out
    assert cli.CREDIT in report and "96 of 112 pairs" in report
    assert report.count("| 18.06 | 24.08 | 12.04 | 6.02 | 0.00 | 96 | 0 |") == 6
    assert sorted(calls) == [
        (z, seed, point, yaw)
        for z in (1.21, 1.24, 1.27)
        for seed in (0, 7)
        for point in (-90, 90)
        for yaw in (-90, 0, 90)
    ]
