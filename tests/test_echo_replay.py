"""Reproduce channel mapping, clocks and adaptation with invented data only."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("pyroomacoustics", minversion="0.11.1")
pytest.importorskip("h5py")
import numpy as np
from scipy.io import wavfile

from cabinrir.calibration.mcvampire import MeasuredResponse
from cabinrir.geometry import DeviceSpec
from cabinrir.materials import Air
from cabinrir.rendering import EarlyBandResponse
from cabinrir.solvers.crossover import crossover_filters

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import compare_echo

    return compare_echo


@pytest.mark.parametrize(("dataset", "rate"), [("SPEECH", 22050), ("LIBRITTS", 24000)])
def test_verified_speech_clock_and_level(
    cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str, rate: int
) -> None:
    path = tmp_path / "sample.wav"
    wavfile.write(path, rate, np.full(rate // 10, 8192, dtype=np.int16))
    monkeypatch.setattr(cli, dataset, {"sample": sha256(path.read_bytes()).hexdigest()})
    samples = cli.read_speech(tmp_path, "sample")
    assert samples.shape == (1600,)
    np.testing.assert_allclose(samples[64:-64], 0.25, atol=0.001)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        cli.read_speech(tmp_path, "sample")
    wavfile.write(path, 16000, np.ones(1600, dtype=np.int16))
    monkeypatch.setattr(cli, dataset, {"sample": sha256(path.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match=f"{rate} Hz"):
        cli.read_speech(tmp_path, "sample")


def _responses() -> tuple[list[MeasuredResponse], list[MeasuredResponse]]:
    mics = np.arange(14)[:, None] * [0.10, 0.03, 0.0]
    # Synthetic translation (0.70, -0.36, 1.27) m. Four speakers outside,
    # two beside the rear seats, all with distinct measured impulse delays.
    rows = np.repeat([0.91, 1.81, 2.66], [2, 3, 3])
    mouths = [
        MeasuredResponse(
            str(i), np.array([x - 0.70, 0, 0]), np.array([-1.0, 0, 0]), mics, 0, np.empty((14, 0))
        )
        for i, x in enumerate(rows)
    ]
    speakers = []
    for i in range(6):
        rirs = np.zeros((14, 2040))
        rirs[np.arange(14), 3 * (i * 14 + np.arange(14))] = 1
        p = np.array([1.7, 0.36 + (-1) ** i * (1.1 if i < 4 else 0.7), -0.8])
        speakers.append(MeasuredResponse(f"ir/ir_ls{i + 1}.wav", p, np.zeros(3), mics, None, rirs))

    return speakers, mouths


def test_channel_order_and_common_filter_delay(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    mpv = cli.seated_mpv()
    monkeypatch.setattr(cli, "seated_mpv", lambda: mpv)
    speakers, mouths = _responses()
    mics = mouths[0].microphones_m

    def models(sources, receivers):
        np.testing.assert_allclose(sources, [[2.4, 0.7, 0.47], [2.4, -0.7, 0.47]])
        np.testing.assert_allclose(receivers, mics + [0.70, -0.36, 1.27], atol=1e-12)
        taps = np.zeros((28, 1280))
        taps[np.arange(28), 300 + np.arange(28)] = 1
        return taps.reshape(2, 14, -1)

    def simulate(shell, *, source_positions, receiver_positions, **kwargs):
        assert kwargs["sample_rate_hz"] == 16000 and kwargs["max_order"] == 2
        taps = models(source_positions, receiver_positions)
        taps[1, 0] = 0
        return SimpleNamespace(samples=taps)

    monkeypatch.setattr(cli, "early_impulses", simulate)
    monkeypatch.setattr(cli, "impulses", lambda lengths, s, r, c0: (models(s, r), models(s, r)))
    plant, priors = cli.prepare(speakers + mouths)
    assert plant.shape == (28, 1840)
    np.testing.assert_array_equal(plant.argmax(axis=1), 240 + 2 * np.arange(56, 84))
    # The band filter has unit gain at 1 kHz. Check all paths before NLMS cancels common gain.
    transfer = np.fft.rfft(plant, n=3200)[:, 200]
    phase = -2j * np.pi * (240 + 2 * np.arange(56, 84)) / 16
    np.testing.assert_allclose(transfer, np.exp(phase), rtol=0.001)
    np.testing.assert_array_equal(priors["Box"].argmax(axis=1), 300 + np.arange(28))
    np.testing.assert_array_equal(priors["MPV"][14], np.ones(1840))
    with pytest.raises(ValueError, match="LS1"):
        cli.prepare(speakers[::-1] + mouths)
    speakers[4] = replace(speakers[4], center_m=speakers[0].center_m)
    with pytest.raises(ValueError, match="inside"):
        cli.prepare(speakers + mouths)


def test_hybrid_keeps_physical_order_and_one_common_latency(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    speakers, mouths = _responses()
    mpv = cli.seated_mpv(Air(c0=343.2))
    monkeypatch.setattr(cli, "seated_mpv", lambda air: replace(mpv, air=air))
    sources = np.array([[2.4, 0.7, 0.41], [2.4, -0.7, 0.41]])
    mics = mouths[0].microphones_m + [0.70, -0.36, 1.21]
    paths = np.arange(28)
    counts = np.zeros((2, 14, 3), dtype=int)
    counts[..., 1] = 1
    counts[1, 0] = 0  # LS6/M1 has no early path, but wave pressure reaches it.

    def taps(start: int, n: int = 1280) -> np.ndarray:
        samples = np.zeros((28, n))
        samples[paths, start + paths] = 1
        return samples.reshape(2, 14, n)

    def box(lengths: np.ndarray, s: np.ndarray, r: np.ndarray, c0: float) -> tuple:
        np.testing.assert_allclose(s, sources)
        np.testing.assert_allclose(r, mics, atol=1e-12)
        assert c0 == 343.2
        return taps(300), taps(310)

    def early(shell: Any, **kw: Any) -> SimpleNamespace:
        assert shell is mpv.shell and kw["air"].c0 == 343.2 and kw["max_order"] == 2
        np.testing.assert_allclose(kw["source_positions"], sources)
        np.testing.assert_allclose(kw["receiver_positions"], mics, atol=1e-12)
        samples = taps(320)
        samples[1, 0] = 0
        return SimpleNamespace(samples=samples, path_counts=counts, latency_s=0.015)

    changes: dict[str, Any] = {}

    def hybrid(spec: Any, **kw: Any) -> SimpleNamespace:
        assert spec is mpv.spec and kw["profile"] is mpv.profile
        assert kw["seats"] and kw["seed"] == 0 and kw["ppw"] == 10 and kw["sample_rate_hz"] == 16000
        assert kw["python_executable"] == tmp_path / "env/bin/python"
        assert kw["pffdtd_root"] == tmp_path / "pffdtd"
        assert all(isinstance(d, DeviceSpec) for d in [*kw["sources"], *kw["receivers"]])
        src = [list(d.position_m) for d in kw["sources"]]
        rec = [list(d.position_m) for d in kw["receivers"]]
        np.testing.assert_allclose(src, sources)
        np.testing.assert_allclose(rec, mics, atol=1e-12)
        metadata = dict(
            source_positions=src,
            receiver_positions=rec,
            time_origin="digital_drive_start",
            latency_samples=368,
            direction="forward",
            c0=343.2,
            path_counts=counts.tolist(),
        )
        return SimpleNamespace(
            rirs=taps(490, 1536).astype(np.float32),
            sample_rate_hz=16000,
            metadata=metadata | changes,
        )

    monkeypatch.setattr(cli, "impulses", box)
    monkeypatch.setattr(cli, "early_impulses", early)
    monkeypatch.setattr(cli, "hybrid_rir_tensor", hybrid)
    plant, priors = cli.prepare(speakers + mouths, hybrid=(tmp_path, 10))
    assert plant.shape == (28, 1968) and not plant[:, :128].any()
    assert all(w.shape == plant.shape for w in priors.values())
    np.testing.assert_array_equal(plant.argmax(axis=1), 368 + 2 * np.arange(56, 84))
    for name, start in (("Free", 428), ("Box", 438), ("MPV", 448), ("Hybrid", 490)):
        peaks = start + paths
        if name == "MPV":
            peaks[14] = 0
        np.testing.assert_array_equal(priors[name].argmax(axis=1), peaks)
    np.testing.assert_array_equal(priors["MPV"][14], np.ones(1968))
    for changes in (
        {"source_positions": sources[::-1].tolist()},
        {"receiver_positions": mics[::-1].tolist()},
        {"latency_samples": 240},
        {"path_counts": counts[::-1].tolist()},
        {"time_origin": "first_peak"},
        {"direction": "reciprocal"},
        {"c0": 343.0},
    ):
        with pytest.raises(ValueError, match="hybrid clock"):
            cli._hybrid_prior(mpv, sources, mics, counts, tmp_path, 10)


def test_compare_orders_shares_one_wave_and_keeps_second_order_controls(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    speakers, mouths = _responses()
    mpv = cli.seated_mpv(Air(c0=343.2))
    monkeypatch.setattr(cli, "seated_mpv", lambda air: mpv)
    low = np.zeros((2, 14, 1280))
    paths = np.arange(28)
    low.reshape(28, -1)[paths, 300 + paths] = 0.3
    box = np.roll(low, 10, axis=-1)
    monkeypatch.setattr(cli, "impulses", Mock(return_value=(low, box)))

    # Third order cancels the second return, adds a late tail on LS5/M1
    # and opens LS6/M1, which had only wave pressure through order two.
    orders = np.zeros((2, 14, 4, 1280))
    orders[:, :, 0] = low
    orders[:, :, 2, 420] = -0.7
    orders[:, :, 3, 420] = 0.7
    orders[0, 0, 3, -1] = -0.31
    orders[1, 0, :3] = 0
    early = EarlyBandResponse(orders, np.count_nonzero(orders, axis=-1), 16000)
    trace = Mock(return_value=early)
    wave = SimpleNamespace(
        direction="forward",
        latency_s=0.015,
        passband_hz=(400, 1800),
        at_rate=Mock(return_value=low),
    )
    solve = Mock(return_value=wave)
    monkeypatch.setattr(cli, "early_impulses", trace)
    monkeypatch.setattr(cli, "simulate_wave_band", solve)

    def prepare() -> tuple[np.ndarray, dict[str, np.ndarray]]:
        return cli.prepare(speakers + mouths, hybrid=(tmp_path, 12), compare_orders=True)

    plant, priors = prepare()
    trace.assert_called_once()
    solve.assert_called_once()
    wave.at_rate.assert_called_once_with(16000)
    assert trace.call_args.kwargs["max_order"] == 3
    kw = solve.call_args.kwargs
    assert kw["direction"] == "forward" and kw["ppw"] == 12
    assert kw["python_executable"] == tmp_path / "env/bin/python"
    assert kw["pffdtd_root"] == tmp_path / "pffdtd"
    sources = [[2.4, 0.7, 0.41], [2.4, -0.7, 0.41]]
    mics = mouths[0].microphones_m + [0.70, -0.36, 1.21]
    for call in (trace.call_args, solve.call_args):
        assert call.args[0] is mpv.shell
        np.testing.assert_allclose(call.kwargs["source_positions"], sources)
        np.testing.assert_allclose(call.kwargs["receiver_positions"], mics, atol=1e-12)
    assert plant.shape == (28, 1968) and not plant[:, :128].any()
    np.testing.assert_array_equal(plant.argmax(axis=1), 368 + 2 * np.arange(56, 84))
    assert set(priors) == {"Uniform", "Free", "Box", "MPV", "Hybrid", "Hybrid 3"}
    np.testing.assert_array_equal(priors["Uniform"], np.ones_like(plant))
    second = orders[:, :, :3].sum(axis=2)
    for name, model in (("Free", low), ("Box", box), ("MPV", second)):
        padded = np.pad(model.reshape(28, -1), ((0, 0), (128, 0)))
        np.testing.assert_array_equal(priors[name], cli.tap_weights(padded, 1968))

    # Quantize only after adding the two signed, full-length convolutions.
    lo, hi = crossover_filters(sample_rate_hz=16000, crossover_hz=1500)
    for name, high in (("Hybrid", second), ("Hybrid 3", early.samples)):
        mixed = np.stack(
            [np.convolve(low[i, j], lo) + np.convolve(high[i, j], hi) for i, j in np.ndindex(2, 14)]
        )
        expected = cli.tap_weights(mixed.astype(np.float32).astype(np.float64), 1968)
        np.testing.assert_array_equal(priors[name], expected)

    for invalid in (
        replace(early, sample_rate_hz=48000),
        replace(early, by_order=orders[:, :, :3]),
    ):
        trace.return_value = invalid
        with pytest.raises(ValueError, match="early clock"):
            prepare()
    solve.assert_called_once()
    trace.return_value = early
    for change in (
        {"direction": "reciprocal"},
        {"latency_s": 0.016},
        {"passband_hz": (400, 1799)},
        {"at_rate": Mock(return_value=low.swapaxes(0, 1))},
    ):
        solve.return_value = SimpleNamespace(**(vars(wave) | change))
        with pytest.raises(ValueError):
            prepare()
    with pytest.raises(ValueError, match="requires a hybrid"):
        cli.prepare(speakers + mouths, compare_orders=True)


def test_hybrid_requires_supported_grid_and_trial(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CABINRIR_PFFDTD_TRIAL", raising=False)
    for ppw, reason in (("8", "invalid choice"), ("12", "CABINRIR_PFFDTD_TRIAL")):
        with pytest.raises(SystemExit):
            cli.main(["--hybrid-ppw", ppw])
        assert reason in capsys.readouterr().err


def test_cannot_mix_speech_sets(cli: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--libritts-dir", "clips", "--speech-dir", "lj"])
    assert "--libritts-dir" in capsys.readouterr().err


def test_long_pilot_requires_fixed_tests(
    cli: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--pilot-ms", "1000"])
    assert "requires --libritts-dir" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["--libritts-dir", "clips", "--pilot-ms", "500"])
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize(("pilot_ms", "samples"), [(250, 4000), (1000, 16000)])
def test_frozen_replay_stops_at_pilot_boundary(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, pilot_ms: int, samples: int
) -> None:
    # An impulse at the last pilot sample gives exactly one update to the first
    # coefficient. The next sample and filter tail must never enter adaptation.
    train = np.zeros(samples + 2)
    train[samples - 1 :] = [1, -10, 15]
    h = np.array([[1.0, -0.25]])
    tests = {"A": np.array([1.0, 2.0]), "B": np.array([-1.0, 3.0, 2.0])}
    prior = {"Uniform": np.ones_like(h)}
    monkeypatch.setattr(cli, "adapt", Mock(wraps=cli.adapt))
    scores = cli.replay(h, prior, train, tests, pilot_ms=pilot_ms)
    cli.adapt.assert_called_once()
    pilot, echoes, _ = cli.adapt.call_args.args
    np.testing.assert_array_equal(pilot, train[:samples])
    np.testing.assert_allclose(echoes, pilot[None], atol=1e-12)
    for name, test in tests.items():
        expected = np.convolve(test, h[0])
        cancelled = np.convolve(test, [0.5 / (1 + 1e-8), 0.0])
        ratio = np.sum(expected**2) / np.sum((expected - cancelled) ** 2)
        np.testing.assert_allclose(scores[name]["Uniform"], 10 * np.log10(ratio), atol=1e-12)
    with pytest.raises(ValueError, match="adaptation"):
        cli.replay(h, prior, train[: samples - 1], tests, pilot_ms=pilot_ms)


@pytest.mark.parametrize("hybrid", [False, True])
def test_report_reverses_split_and_pairs_before_taking_median(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, hybrid: bool
) -> None:
    names = list(cli.SPEECH)
    tracks = {names[0]: np.array([1]), names[1]: np.array([2])}
    splits = []

    def scores(plant, priors, train, tests, *, pilot_ms):
        assert pilot_ms == 250
        ((key, test),) = tests.items()
        splits.append((train[0], test[0]))
        box = np.repeat([0.0, 1.0, 10.0], [10, 9, 9])
        mpv = np.repeat([-1.0, 4.0, 2.0], [10, 9, 9])
        return {key: {"Box": box, "MPV": mpv, **({"Hybrid": box} if hybrid else {})}}

    monkeypatch.setattr(cli, "replay", scores)
    weights = np.zeros((28, 2))
    weights[15] = 1
    report = cli.compare(np.zeros_like(weights), {"MPV": weights}, tracks)
    assert splits == [(1, 2), (2, 1)]
    assert "fallback on LS6/M2" in report
    assert (
        report.count("| MPV | 2.000 | 10 | -1.000 | 9/28 | -8.000 LS6/M6 | +3.000 LS5/M11 |") == 2
    )
    assert ("Hybrid minus MPV" in report) == hybrid
    if hybrid:
        assert report.count("| +1.000 | 19/28 | -3.000 LS5/M11 | +8.000 LS6/M6 |") == 2


@pytest.mark.parametrize("candidate", ["Hybrid", "MPV"])
@pytest.mark.parametrize("duration", [250, 1000])
def test_fixed_split_counts_strict_path_reversals_on_both_axes(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, candidate: str, duration: int
) -> None:
    # [pilot, test, path], all other paths tied. Values exactly at ±1e-10 are ties.
    t = 1e-10
    changes = np.array(
        [
            [[1, -t, 1], [-1, t, 1]],
            [[0, 1, t], [1, 0, -t]],
            [[-1, 1, 1], [1, -1, -1]],
        ]
    )
    speech = {f"gt{i}_orig": np.array([i]) for i in range(1, 6)}
    pilots = []

    def replay(plant, priors, train, tests, *, pilot_ms):
        assert pilot_ms == duration
        pilots.append(train[0])
        assert list(tests) == ["gt4_orig", "gt5_orig"]
        return {
            name: {
                "Box": np.zeros(28),
                "MPV": np.full(28, 2.0),
                candidate: np.pad(changes[train[0] - 1, test[0] - 4], (0, 25)),
            }
            for name, test in tests.items()
        }

    monkeypatch.setattr(cli, "replay", replay)
    plant = np.ones((28, 2))
    priors = {"MPV": plant, candidate: plant}
    with pytest.raises(ValueError, match="complete"):
        cli.compare(plant, priors, {"gt1_orig": speech["gt1_orig"]})
    report = cli.compare(plant, priors, speech, pilot_ms=duration)
    assert pilots == [1, 2, 3]
    assert report.count(f"| {candidate} |") == 6
    assert ("Hybrid minus MPV" in report) == (candidate == "Hybrid")
    assert f"{candidate} minus Box sign flips" in report
    for i, count in enumerate((1, 0, 3, 1, 2), start=1):
        fixed = "Pilot" if i <= 3 else "Test"
        assert f"| {fixed} | gt{i}_orig | {count}/28 |" in report


@pytest.mark.parametrize(
    ("fallbacks", "expected"),
    [
        (0, "+2.000 | 26/28 | — | 0/0"),
        (3, "+2.000 | 25/25 | -1.000 | 1/3"),
        (28, "— | 0/0 | +2.000 | 26/28"),
    ],
)
def test_report_groups_existing_scores_by_mpv_prior(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, fallbacks: int, expected: str
) -> None:
    speech = {name: np.ones(1) for name in cli.LIBRITTS}
    plant = np.ones((28, 2))
    weights = np.tile([0.5, 1.5], (28, 1))
    weights[:fallbacks] = 1
    priors = {"Box": plant, "MPV": weights}
    box, mpv = np.zeros(28), np.full(28, 2.0)
    # On the first three paths the difference of medians is +1, paired median -1.
    box[:3], mpv[:3] = [0, 1, 10], [-1, 4, 2]
    scores = {"Box": box, "MPV": mpv}
    if fallbacks == 3:
        priors["Hybrid"] = plant  # Its own uniform weights must not change the split.
        scores["Hybrid"] = box - 2
        scores["Hybrid"][:3] = [1e-10, 2, 12]  # One tie and two wins.
    replay = Mock(return_value={name: scores for name in cli.LIBRITTS_TESTS})
    monkeypatch.setattr(cli, "replay", replay)
    base = cli.compare(plant, priors, speech)
    replay.reset_mock()
    report = cli.compare(plant, priors, speech, show_fallbacks=True)
    assert replay.call_count == 3
    assert report.startswith(base + "\n\n")
    added = report[len(base) :]
    assert added.count(f"| MPV | {expected} |") == 6
    if fallbacks == 3:
        assert added.count("| Hybrid | -2.000 | 0/25 | +1.000 | 2/3 |") == 6
    else:
        assert "Hybrid" not in added


def test_order_comparison_pairs_before_median_and_checks_every_split(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    speech = {name: np.array([i]) for i, name in enumerate(cli.LIBRITTS, 1)}
    second = np.repeat([0.0, 1.0, 10.0], [10, 9, 9])
    third = np.repeat([-1.0, 4.0, 2.0], [10, 9, 9])
    pilots = []

    def replay(plant, priors, train, tests, *, pilot_ms):
        pilots.append(train[0])
        assert pilot_ms == 1000 and tuple(tests) == cli.LIBRITTS_TESTS
        scores = {}
        for name, track in tests.items():
            candidate = third.copy()
            if (train[0], track[0]) == (3, 5):
                # Only LS6/M14 loses on all six splits. Both boundary values are ties.
                candidate[:-1] = second[:-1]
                candidate[:2] = [-cli.TIE_DB, cli.TIE_DB]
            scores[name] = {
                "Box": np.zeros(28),
                "MPV": np.ones(28),
                "Hybrid": second,
                "Hybrid 3": candidate,
            }
        return scores

    monkeypatch.setattr(cli, "replay", replay)
    plant = np.ones((28, 2))
    priors = {"MPV": plant, "Hybrid": plant, "Hybrid 3": plant}
    report = cli.compare(plant, priors, speech, pilot_ms=1000)
    assert pilots == [1, 2, 3]
    section = report.split("Hybrid 3 minus Hybrid (dB)")[1]
    # Subtracting overall medians instead of pairing first would give +1.
    assert section.count("| -1.000 | 9/28 | -8.000 LS6/M6 | +3.000 LS5/M11 |") == 5
    assert "| gt3_orig | gt5_orig | +0.000 | 0/28 | -8.000 LS6/M14 |" in section
    assert "Hybrid 3 below Hybrid on every split | LS6/M14\n" in section


def test_cli_reuses_priors_for_both_pilots(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--compare-orders"])
    assert "--compare-orders requires --hybrid-ppw" in capsys.readouterr().err

    archive = tmp_path / "fixture.zip"
    with cli.ZipFile(archive, "w"):
        pass
    monkeypatch.setenv("CABINRIR_PFFDTD_TRIAL", str(tmp_path))
    monkeypatch.setattr(cli, "verify_archive", Mock())
    monkeypatch.setattr(cli, "iter_responses", Mock(return_value=[]))
    monkeypatch.setattr(cli, "read_speech", Mock(return_value=np.ones(1)))
    plant, priors = np.zeros((28, 1968)), {}
    prepare = Mock(return_value=(plant, priors))
    compare = Mock(side_effect=["short replay", "long replay"])
    monkeypatch.setattr(cli, "prepare", prepare)
    monkeypatch.setattr(cli, "compare", compare)
    cli.main(
        [
            str(archive),
            "--libritts-dir",
            "clips",
            "--hybrid-ppw",
            "12",
            "--compare-orders",
            "--pilot-ms",
            "250",
            "--pilot-ms",
            "1000",
        ]
    )
    prepare.assert_called_once_with([], hybrid=(tmp_path, 12), compare_orders=True)
    assert [call.kwargs["pilot_ms"] for call in compare.call_args_list] == [250, 1000]
    assert all(call.args[1] is priors for call in compare.call_args_list)
    report = capsys.readouterr().out
    assert "Adaptation for 250 ms\n\nshort replay" in report
    assert "Adaptation for 1000 ms\n\nlong replay" in report


def test_beam_replay_pairs_before_pooling(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    import compare_beam_echo as beam

    # Eight selected microphones per speaker. MPV has the higher median,
    # though five of the eight matched changes are losses.
    plant = np.ones((28, 1))
    box = [0, 0, 0, 3, 3, 3, 10, 10]
    mpv = [9, 9, 9, 2, 2, 2, 9, 9]
    taps = {"Uniform": np.zeros_like(plant), "Free": np.zeros_like(plant)}
    for name, levels in (("Box", box), ("MPV", mpv)):
        gains = np.array((levels + [0] * 6) * 2)
        taps[name] = 1 - 10 ** (-gains[:, None] / 20)
    # A third pilot wins by 2 dB everywhere. The pooled median is +2 dB,
    # while taking the median of the split medians would give -1 dB.
    third = {**taps, "MPV": 1 - (1 - taps["Box"]) * 10 ** (-2 / 20)}
    freeze = Mock(side_effect=[taps, taps, third])
    monkeypatch.setattr(cli, "freeze", freeze)
    speech = {key: np.array([i + 1.0]) for i, key in enumerate(cli.LIBRITTS)}
    nearest = np.eye(14)[:8]
    steering = np.vstack([nearest, nearest, nearest, nearest[::-1]])
    weights = np.broadcast_to(steering[..., None], (32, 14, 351))
    report = beam.replay_table(plant, {}, speech, weights)
    assert freeze.call_count == 3
    for call, key in zip(freeze.call_args_list, cli.LIBRITTS_PILOTS, strict=True):
        assert call.args[2] is speech[key] and call.kwargs == {"pilot_ms": 1000}
    assert report.count(" | -1.000 | 6/10 | -1.0000 to +9.0000 |") == 16
    assert report.count(" | +2.000 | 56/40 | -1.0000 to +9.0000 |") == 4
    assert "| 1 → 4 | Mics |" in report and "| 3 → 5 | MPV |" in report
