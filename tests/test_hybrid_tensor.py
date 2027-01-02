"""Clock, channel order and pressure diagnostics without an external solver."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytest.importorskip("h5py")
pytest.importorskip("scipy")
import h5py
import numpy as np

from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.materials import (
    Air,
    MaterialProfile,
    MaterialSource,
    PassiveImpedance,
    load_material_profile,
)
from cabinrir.rendering import EarlyBandResponse, hybrid_rir_tensor, render_microphones
from cabinrir.rendering import hybrid_tensor as hybrid
from cabinrir.solvers import pffdtd_adapter
from cabinrir.solvers.crossover import crossover_filters
from cabinrir.solvers.pffdtd_boundary import BoundaryFit
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

pytestmark = pytest.mark.solvers_cpu

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SPEC = load_cabin_spec(CONFIGS / "vehicles/hatchback.json")
DEVICES = resolve_transducers(SPEC)
PROFILE = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")


@pytest.mark.parametrize("rate", [16000, 48000])
def test_overlap_sign_missing_path_and_delay(rate: int) -> None:
    wave = np.zeros((1, 4, round(0.08 * rate)))
    wave[..., 41] = 1
    early = wave.copy()
    early[0, 1] *= -1
    early[0, 2] = 0
    early[0, 3] = np.roll(early[0, 3], 1)
    equal, opposite, absent, delayed = hybrid._overlap(wave, early, rate)[0]
    # The complementary filters sum exactly, but one has negative sidelobes.
    assert 0.999 < equal["minimum_ratio"] < 1
    assert opposite["minimum_ratio"] < 1e-4 and opposite["frequency_hz"] == 1500
    assert absent is None

    # Independent direct Fourier sum of each full linear convolution.
    lo, hi = crossover_filters(sample_rate_hz=rate, crossover_hz=1500)
    a, b = np.convolve(wave[0, 3], lo), np.convolve(early[0, 3], hi)
    f = np.arange(1200, 1801)
    kernel = np.exp(-2j * np.pi * np.outer(f, np.arange(a.size)) / rate)
    ratios = abs(kernel @ (a + b)) / (abs(kernel @ a) + abs(kernel @ b))
    assert delayed["minimum_ratio"] == pytest.approx(ratios.min(), abs=1e-12)
    assert delayed["frequency_hz"] == f[ratios.argmin()]


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    pytest.importorskip("cadquery")
    from cabinrir.geometry import interior

    def build(spec: object, **kwargs: Any) -> object:
        assert spec is SPEC
        assert kwargs == dict(seed=19, seats=False, occupants=True, c0=343.2)
        return object()

    monkeypatch.setattr(interior, "build_cabin", build)
    (tmp_path / "python").mkdir()
    (tmp_path / "python" / "engine.py").write_text("# test engine\n")
    return dict(
        spec=SPEC,
        profile=PROFILE,
        sources=DEVICES.speaker_layout[:3],
        receivers=DEVICES.mic_array_layout,
        occupants=True,
        seed=19,
        python_executable="unused",
        pffdtd_root=tmp_path,
        sample_rate_hz=16000,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"source_alpha": [0.5]}, "per source"),
        ({"receiver_alpha": [0.5, np.nan]}, "finite"),
        ({"receiver_alpha": [None, -0.1]}, "alpha"),
        ({"receiver_alpha": [0, None], "fcc": True}, "Cartesian"),
        ({"receiver_alpha": [0.5, 1], "source_alpha": [None, 0, None], "fcc": True}, "Cartesian"),
    ],
)
def test_invalid_patterns_before_build(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], message: str
) -> None:
    build = Mock()
    monkeypatch.setattr("cabinrir.geometry.interior.build_cabin", build)
    with pytest.raises(ValueError, match=message):
        hybrid_rir_tensor(**settings, **kwargs)
    build.assert_not_called()


@pytest.mark.parametrize(
    ("name", "band"),
    [
        ("design_band_hz", (1001, 4000)),
        ("design_band_hz", (200, 1999)),
        ("wave_design_band_hz", (1001, 2000)),
        ("wave_design_band_hz", (200, 1999)),
    ],
)
def test_invalid_overlap_before_build(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch, name: str, band: tuple[int, int]
) -> None:
    build = Mock()
    monkeypatch.setattr("cabinrir.geometry.interior.build_cabin", build)
    with pytest.raises(ValueError, match=f"{name}.*1200–1800 Hz"):
        hybrid_rir_tensor(**settings, **{name: band})
    build.assert_not_called()


@pytest.mark.parametrize("direction", ["forward", "auto"])
@pytest.mark.parametrize("tags", [(), ("carpet", "headliner"), ("glass", "carpet", "headliner")])
def test_failed_path_in_physical_order_before_wave_launch(
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
    tags: tuple[str, ...],
) -> None:
    from cabinrir.rendering import DirectPath, early_band
    from cabinrir.solvers import _cavity

    solve = Mock()
    monkeypatch.setattr(hybrid, "simulate_wave_band", solve)
    monkeypatch.setattr(_cavity, "verify_points", Mock())
    source, mic = settings["sources"][2], settings["receivers"][0]

    def paths(
        shell: object,
        pair: DirectPath,
        profile: object,
        air: Air,
        order: int,
        f: np.ndarray,
        *args: object,
        **kwargs: object,
    ) -> SimpleNamespace:
        assert order == len(tags)
        if (pair.source, pair.receiver) == (source, mic):
            hits = tags
        elif (pair.source, pair.receiver) == (mic, source):
            hits = tags[::-1]
        else:
            return SimpleNamespace(paths=())
        transfer = np.zeros_like(f, dtype=complex)
        transfer[f == 1235] = 1j
        path = SimpleNamespace(
            reflections=tuple(SimpleNamespace(tag=tag) for tag in hits),
            transfer=transfer,
            delay_s=1.5 / air.c0,
            distance_m=1.5,
        )
        return SimpleNamespace(paths=(path,))

    monkeypatch.setattr(early_band, "_evaluate_pair", paths)
    route = " -> ".join(tags) or "direct"
    with pytest.raises(ValueError, match=rf"S3/M1.*{route}.*1\.5 m.*passband.*1235 Hz"):
        hybrid_rir_tensor(**settings, direction=direction, max_order=len(tags))
    solve.assert_not_called()


@pytest.mark.parametrize(("rate", "reverse"), [(16000, False), (48000, True)])
@pytest.mark.parametrize("band", [None, (1000, 2000)])
def test_clock_order_and_replay(
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rate: int,
    reverse: bool,
    band: tuple[int, int] | None,
) -> None:
    settings.update(sample_rate_hz=rate, direction="auto" if reverse else "forward")
    if reverse:
        settings["all_angles"] = True
    if band is not None:
        settings["design_band_hz"] = band
    src, mic = settings["sources"], settings["receivers"]
    pressure = np.zeros((3, 2, 80 * rate // 1000))
    delay = 15 * rate // 1000
    gains = np.array([[1, -2], [3, 4], [5, -6]])
    pressure[..., delay + 17] = gains
    counts = np.zeros((3, 2, 3), dtype=int)
    counts[..., 1] = abs(gains)
    carpet = np.zeros_like(counts)
    carpet[2, 0, 1] = 2
    builds = []

    def wave(shell: object, **kwargs: Any) -> SimpleNamespace:
        assert builds == [shell]
        assert kwargs["design_band_hz"] == (200, 2000) and kwargs["all_angles"] is reverse
        assert kwargs["spec"] is SPEC and kwargs["profile"] is PROFILE
        assert kwargs["direction"] == settings["direction"]
        assert kwargs["ppw"] == 10 and kwargs["fcc"] is False
        np.testing.assert_array_equal(kwargs["source_positions"], [d.position_m for d in src])
        np.testing.assert_array_equal(kwargs["receiver_positions"], [d.position_m for d in mic])
        return SimpleNamespace(
            direction="reciprocal" if reverse else "forward",
            latency_s=0.015,
            design_band_hz=(200, 2000),
            passband_hz=(400, 1800),
            native_time_step_s=2.88e-5,
            energy_fraction=np.zeros(2 if reverse else 3),
            boundary_fits={},
            at_rate=lambda r: pressure if r == rate else None,
        )

    def paths(shell: object, **kwargs: Any) -> EarlyBandResponse:
        builds.append(shell)
        assert "all_angles" not in kwargs
        assert kwargs["profile"] is PROFILE
        assert kwargs["spec"] is SPEC and kwargs["air"].c0 == 343.2 and kwargs["max_order"] == 2
        assert kwargs["sources"] == (mic if reverse else src)
        assert kwargs["receivers"] == (src if reverse else mic)
        assert kwargs["design_band_hz"] == (band or (200, 7000))
        by_order = np.zeros((*counts.shape, pressure.shape[-1]))
        by_order[:, :, 1] = pressure
        if reverse:
            by_order = by_order.swapaxes(0, 1)
        visible = counts.swapaxes(0, 1) if reverse else counts
        return EarlyBandResponse(
            by_order,
            visible,
            rate,
            kwargs["design_band_hz"],
            surface_path_counts={"carpet": carpet.swapaxes(0, 1) if reverse else carpet},
        )

    monkeypatch.setattr(hybrid, "simulate_wave_band", wave)
    monkeypatch.setattr(hybrid, "directional_impulses", paths)
    tensor = hybrid_rir_tensor(**settings)
    save_hdf5(tmp_path / "response.h5", tensor)
    loaded = load_hdf5(tmp_path / "response.h5")
    meta = loaded.metadata
    assert meta == tensor.metadata and str(tmp_path) not in str(meta)
    assert meta["source_normalization"] == "green"
    assert meta["time_origin"] == "digital_drive_start"
    assert meta["direction"] == ("reciprocal" if reverse else "forward")
    assert meta["latency_samples"] == 23 * rate // 1000
    assert meta["wave"]["latency_samples"] == meta["early"]["latency_samples"] == delay
    assert meta["wave"]["design_band_hz"] == [200, 2000]
    assert meta["wave"]["passband_hz"] == [400, 1800]
    assert meta["early"]["design_band_hz"] == list(band or (200, 7000))
    assert meta["early"]["passband_hz"] == ([1200, 1800] if band else [400, 6000])
    assert meta["overlap_hz"] == [1200, 1800]
    assert meta["crossover_latency_samples"] == 8 * rate // 1000
    assert meta["max_order"] == 2 and meta["path_counts"] == counts.tolist()
    assert meta["surface_path_counts"] == {"carpet": carpet.tolist()}
    assert meta["crossover_hz"] == 1500
    assert meta["build"] == {"seats": True, "occupants": True}
    assert meta["material_spec"] == PROFILE.to_dict() and meta["cabin_spec"] == SPEC.to_dict()
    assert meta["directivity"] == "omnidirectional"
    builds.clear()
    explicit = hybrid_rir_tensor(**settings, source_alpha=[1, None, 1], receiver_alpha=[None, 1])
    np.testing.assert_array_equal(explicit.rirs, loaded.rirs)
    assert explicit.metadata == meta
    assert loaded.rirs.shape == (3, 2, 96 * rate // 1000)
    expected = np.zeros_like(loaded.rirs)
    expected[..., 23 * rate // 1000 + 17] = gains
    np.testing.assert_allclose(loaded.rirs, expected, atol=1e-12)
    dry = np.array([[1, 0], [0, 2], [-1, 0]])
    actual = render_microphones(loaded, dry, sample_rate_hz=rate)
    for m in range(2):
        truth = sum(np.convolve(dry[s], expected[s, m]) for s in range(3))
        np.testing.assert_allclose(actual[m], truth, atol=1e-12)


@pytest.mark.parametrize(("role", "rate"), [("receiver", 16000), ("source", 48000)])
def test_directional_playback(
    role: str, rate: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two axial paths. Only the wave dipole survives the rear cardioid null."""
    pytest.importorskip("cadquery")
    from cabinrir.geometry import DeviceSpec
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.solvers._wave_signal import drive
    from cabinrir.solvers.wave_gradient import WaveGradientResponse

    shell = build_cabin(SPEC, seed=19, occupants=True, c0=343.2)
    monkeypatch.setattr("cabinrir.geometry.interior.build_cabin", lambda *a, **kw: shell)
    dt = 0.999 / (16000 * np.sqrt(3))
    zeros = np.zeros((2, 1, int(np.ceil(0.0815 / dt))))
    gradient = np.zeros((2, 1, 3, zeros.shape[-1]))
    pulse = drive(dt)
    gradient[:, 0, 0, : len(pulse)] = np.array([[1], [2]]) * pulse

    def field(shell: object, **kw: Any) -> WaveGradientResponse:
        assert kw["endpoint"] == role and kw["all_angles"] and kw["ppw"] == 8
        reverse = kw["direction"] == "reciprocal" or (
            kw["direction"] == "auto" and role == "source"
        )
        drives = (7 if role == "receiver" else 1) if reverse else (14 if role == "source" else 2)
        p = pffdtd_adapter.WaveBandResponse(
            zeros, dt, "reciprocal" if reverse else "forward", np.zeros(drives)
        )
        return WaveGradientResponse(p, gradient, role, 0.02145)

    monkeypatch.setattr(hybrid, "simulate_wave_gradient", field)

    def render(facing: bool, direction: str = "auto", alpha: float = 0.5) -> Any:
        def point(x: float, toward_rear: bool) -> DeviceSpec:
            return DeviceSpec(
                position_m=(x, 0.045, 0.86), orientation_deg=(0, 0, 0 if toward_rear else 180)
            )

        return hybrid_rir_tensor(
            SPEC,
            profile=PROFILE,
            occupants=True,
            seed=19,
            sample_rate_hz=rate,
            sources=[point(0.81, facing), point(0.855, facing)],
            receivers=[point(1.24, not facing)],
            source_alpha=[alpha, None] if role == "source" else None,
            receiver_alpha=[alpha] if role == "receiver" else None,
            direction=direction,
            ppw=8,
            all_angles=True,
            max_order=0,
            python_executable="unused",
            pffdtd_root=tmp_path,
        )

    rear, front = render(False), render(True)
    expected = "forward" if role == "receiver" else "reciprocal"
    forced = render(False, "forward" if role == "source" else "reciprocal")
    np.testing.assert_array_equal(forced.rirs, rear.rirs)
    path = tmp_path / "cardioid.h5"
    save_hdf5(path, rear)
    loaded = load_hdf5(path)
    meta = loaded.metadata
    assert meta["direction"] == expected and meta["path_counts"] == [[[1]], [[1]]]
    assert meta["latency_samples"] == round(rate * 0.023)
    assert meta[f"{role}_alpha"] == ([0.5] if role == "receiver" else [0.5, 1.0])
    assert meta["wave"]["gradient_endpoint"] == role and meta["wave"]["gradient_step_m"] == 0.02145
    assert len(forced.metadata["wave"]["energy_fraction"]) == (7 if role == "receiver" else 14)
    # The synthetic gradient points toward +X. Rear-facing gain on the
    # direct ray is zero, so this channel contains only the low branch.
    lo, _ = crossover_filters(sample_rate_hz=rate, crossover_hz=1500)
    sign = 1 if role == "receiver" else -1
    f = 1000
    ik = 2j * np.pi * f / 343.2
    g = pulse @ np.exp(-2j * np.pi * f * dt * np.arange(len(pulse)))
    reference = sign * 0.5 * g * np.fft.rfft(lo, n=rate)[f] / ik
    actual = np.fft.rfft(loaded.rirs[0, 0], n=rate)
    assert actual[f] == pytest.approx(reference, rel=7e-5)
    assert abs(actual[3000]) < 1e-5

    omni = pffdtd_adapter.WaveBandResponse(zeros, dt, "reciprocal", np.zeros(1))
    monkeypatch.setattr(hybrid, "simulate_wave_band", Mock(return_value=omni))
    scalar = render(True, alpha=1)
    assert np.linalg.norm(scalar.rirs[0, 0]) > 0
    np.testing.assert_allclose(front.rirs[0] + loaded.rirs[0], scalar.rirs[0], atol=1e-8)
    if role == "source":
        np.testing.assert_array_equal(front.rirs[1], rear.rirs[1])
        np.testing.assert_array_equal(front.rirs[1], scalar.rirs[1])


@pytest.mark.parametrize(
    ("direction", "expected", "drives"), [("auto", "reciprocal", 14), ("forward", "forward", 21)]
)
def test_mixed_gradient_playback(
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    direction: str,
    expected: str,
    drives: int,
) -> None:
    """Only the mixed Y/X derivative can reach the output, in either solve order."""
    from cabinrir.solvers._wave_signal import drive
    from cabinrir.solvers.wave_gradient import WaveGradientPair

    sources = tuple(
        replace(s, orientation_deg=(0, 0, yaw))
        for s, yaw in zip(settings["sources"], (90, 90, -90))
    )
    receivers = tuple(replace(r, orientation_deg=(0, 0, 180)) for r in settings["receivers"])
    settings.update(sources=sources, receivers=receivers, ppw=12, direction=direction)
    dt = 0.999 / (24000 * np.sqrt(3))
    pulse = drive(dt)
    n = int(np.ceil(0.0815 / dt))
    energy = np.arange(drives) / drives
    pressure = pffdtd_adapter.WaveBandResponse(np.zeros((3, 2, n)), dt, expected, energy)
    first = np.zeros((3, 2, 3, n))
    mixed = np.zeros((3, 2, 3, 3, n))
    mixed[:, :, 1, 0, : len(pulse)] = pulse
    field = Mock(return_value=WaveGradientPair(pressure, first, first, mixed, 0.0143))
    monkeypatch.setattr(hybrid, "simulate_wave_gradient_pair", field)
    shape = (2, 3, 3) if expected == "reciprocal" else (3, 2, 3)
    early = EarlyBandResponse(np.zeros((*shape, 1280)), np.zeros(shape, dtype=int), 16000)
    paths = Mock(return_value=early)
    monkeypatch.setattr(hybrid, "directional_impulses", paths)

    result = hybrid_rir_tensor(**settings, source_alpha=[None, 0.25, 0], receiver_alpha=[0.5, None])
    wave = field.call_args.kwargs
    assert wave["direction"] == direction
    np.testing.assert_array_equal(wave["source_positions"], [s.position_m for s in sources])
    np.testing.assert_array_equal(wave["receiver_positions"], [r.position_m for r in receivers])
    kwargs = paths.call_args.kwargs
    assert kwargs["sources"] == (receivers if expected == "reciprocal" else sources)
    src, mic = kwargs["source_patterns"], kwargs["receiver_patterns"]
    if expected == "reciprocal":
        src, mic = mic, src
    assert src[1].alpha == 0.25 and mic[0].alpha == 0.5
    path = tmp_path / "mixed.h5"
    save_hdf5(path, result)
    loaded = load_hdf5(path)
    meta = loaded.metadata
    assert meta["direction"] == expected and meta["latency_samples"] == 368
    assert meta["source_alpha"] == [1, 0.25, 0] and meta["receiver_alpha"] == [0.5, 1]
    assert meta["wave"]["gradient_endpoint"] == "both"
    assert meta["wave"]["energy_fraction"] == energy.tolist()

    # The two directional sources face +Y and -Y. The directional mic faces -X.
    lo, _ = crossover_filters(sample_rate_hz=16000, crossover_hz=1500)
    ik = 2j * np.pi * 1000 / 343.2
    g = pulse @ np.exp(-2j * np.pi * 1000 * dt * np.arange(len(pulse)))
    gains = np.array([[0, 0], [-0.375, 0], [0.5, 0]])
    reference = gains * g * np.fft.rfft(lo, n=16000)[1000] / ik**2
    actual = np.fft.rfft(loaded.rirs, n=16000)[..., 1000]
    np.testing.assert_allclose(actual, reference, rtol=7e-5, atol=1e-12)


def test_third_order_opens_an_occluded_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cadquery")
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.rendering import directional_impulses

    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    devices = resolve_transducers(spec)
    # S1/M7 has no path through order two. S1/M8 also has lower orders.
    sources, receivers = devices.speaker_layout[:1], devices.mic_array_layout[6:8]
    shell = build_cabin(spec, seed=19, occupants=True, c0=343.2)
    monkeypatch.setattr("cabinrir.geometry.interior.build_cabin", lambda *a, **kw: shell)
    points = dict(sources=sources, receivers=receivers, profile=PROFILE, sample_rate_hz=16000)
    early = directional_impulses(shell, spec=spec, **points, air=Air(c0=343.2), max_order=3)
    assert early.path_counts.tolist() == [[[0, 0, 0, 6], [1, 1, 0, 8]]]
    low = np.zeros((1, 2, 1280))
    low[0, :, 360] = [0.02, -0.01]
    wave = SimpleNamespace(
        direction="reciprocal",
        latency_s=0.015,
        design_band_hz=(200, 2000),
        passband_hz=(400, 1800),
        native_time_step_s=2.88e-5,
        energy_fraction=np.zeros(2),
        boundary_fits={},
        at_rate=lambda rate: low,
    )
    monkeypatch.setattr(hybrid, "simulate_wave_band", Mock(return_value=wave))
    (tmp_path / "python").mkdir()
    (tmp_path / "python" / "engine.py").write_text("# test engine\n")
    lo, hi = crossover_filters(sample_rate_hz=16000, crossover_hz=1500)
    expected = np.stack([np.convolve(row, lo) for row in low[0]])
    for order in range(4):
        tensor = hybrid_rir_tensor(
            spec,
            **points,
            occupants=True,
            seed=19,
            direction="reciprocal",
            max_order=order,
            python_executable="unused",
            pffdtd_root=tmp_path,
        )
        path = tmp_path / f"order-{order}.h5"
        save_hdf5(path, tensor)
        saved = load_hdf5(path)
        meta = saved.metadata
        assert meta["max_order"] == order and meta["latency_samples"] == 368
        assert meta["path_counts"] == early.path_counts[..., : order + 1].tolist()
        assert meta["surface_path_counts"] == {
            tag: counts[..., : order + 1].tolist()
            for tag, counts in early.surface_path_counts.items()
        }
        assert (meta["overlap"][0][0] is None) == (order < 3)
        assert meta["overlap"][0][1] is not None
        for mic in range(2):
            expected[mic] += np.convolve(early.by_order[0, mic, order], hi)
        np.testing.assert_allclose(saved.rirs[0], expected, rtol=1e-7, atol=1e-14)


@pytest.mark.parametrize(("all_angles", "low"), [(False, 200), (True, 200), (True, 500)])
def test_saved_boundaries_match_worker_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_angles: bool, low: int
) -> None:
    pytest.importorskip("cadquery")
    upstream = tmp_path / "python/fdtd"
    upstream.mkdir(parents=True)
    (upstream / "sim_fdtd.py").touch()
    source, receiver = DEVICES.speaker_layout[1], DEVICES.mic_array_layout[0]
    band = (low, 4000)
    lining = replace(
        PROFILE.surfaces["headliner"],
        model=PassiveImpedance(branches=((0.0, 500.0, 0.0),), frequency_range_hz=band),
        model_source="sample",
    )
    sample = MaterialSource(
        kind="illustrative",
        reference="Synthetic sample",
        conditions="Locally reacting resistor",
        frequency_range_hz=band,
    )
    profile = replace(
        PROFILE,
        sources={**PROFILE.sources, "sample": sample},
        surfaces={**PROFILE.surfaces, "headliner": lining},
    )
    sent = {}

    def worker(cmd: list[str], *, cwd: Path, **kwargs: object) -> None:
        index = cmd.index("--wave-band") + 1
        wave_band = tuple(map(int, cmd[index : index + 2]))
        assert wave_band == (low, 2000)
        scene = json.loads((cwd / "scene.json").read_text(encoding="utf-8"))
        dt = 0.999 / (20000 * np.sqrt(3))
        for tag in scene["mats_hash"]:
            with h5py.File(cwd / "fits/10-cartesian" / f"{tag}.h5") as file:
                np.testing.assert_array_equal(file.attrs["frequency_range_hz"], wave_band)
                sent[tag] = {
                    "coefficients": file["DEF"][()].tolist(),
                    "max_error": file.attrs["max_error"],
                    "max_reflection_error": file.attrs["max_reflection_error"],
                }
                if "all_angles" in file.attrs:
                    sent[tag]["all_angles"] = bool(file.attrs["all_angles"])
        np.savez(
            cwd / "response.npz",
            sources=[source.position_m],
            receivers=[receiver.position_m],
            reciprocal=False,
            samples=np.ones((1, 1, int(np.ceil(0.0815 / dt)))),
            time_step_s=dt,
            design_band_hz=wave_band,
            energy_fraction=[0.4],
        )

    solve = Mock(wraps=pffdtd_adapter.fit_profile)
    monkeypatch.setattr(pffdtd_adapter, "fit_profile", solve)
    monkeypatch.setattr(subprocess, "run", worker)
    options = dict(
        profile=profile,
        sources=[source],
        receivers=[receiver],
        seats=True,
        sample_rate_hz=16000,
        seed=19,
        python_executable="unused",
        pffdtd_root=tmp_path,
    )
    if all_angles:
        options["all_angles"] = True
    else:
        with pytest.raises(ValueError, match="headliner.*4001 Hz outside"):
            hybrid_rir_tensor(SPEC, **options)
        solve.assert_not_called()
    if low > 200:
        options["wave_design_band_hz"] = (low, 2000)
    tensor = hybrid_rir_tensor(SPEC, **options, design_band_hz=band)
    solve.assert_called_once()
    path = tmp_path / "hybrid.h5"
    save_hdf5(path, tensor)
    meta = load_hdf5(path).metadata
    wave = meta["wave"]
    assert meta["material_spec"] == profile.to_dict()
    assert meta["early"]["passband_hz"] == [low + 200, 3800]
    assert wave["design_band_hz"] == [low, 2000]
    assert wave["passband_hz"] == [low + 200, 1800]
    assert wave["boundary_fits"] == sent
    assert "seat_fabric" in sent and "seat_leather" not in sent and "occupant" not in sent
    air = Air(**meta["air"])
    f = np.array([low, 675, 1100, 2000])
    for tag, record in wave["boundary_fits"].items():
        assert ("all_angles" in record) is all_angles
        model = profile.surfaces[tag].model
        fit = BoundaryFit(
            model=model,
            air=air,
            time_step_s=wave["native_time_step_s"],
            frequency_range_hz=tuple(wave["design_band_hz"]),
            coefficients=tuple(map(tuple, record["coefficients"])),
            max_reflection_error=record["max_reflection_error"],
            all_angles=record.get("all_angles", False),
        )
        assert fit.all_angles is all_angles
        assert fit.max_error == pytest.approx(record["max_error"], abs=1e-12)
        z = model.surface_impedance(f, air=air)
        for u in (1.0, 0.05) if all_angles else (1.0,):
            target = (u * z - air.z0) / (u * z + air.z0)
            error = np.abs(fit.reflection(f, incidence_cosine=u) - target)
            assert error.max() <= fit.max_error + 1e-12


@pytest.mark.parametrize(
    ("key", "value"),
    [("max_order", x) for x in (True, 1.0, -1, 4)]
    + [("all_angles", 1), ("all_angles", None)]
    + [("wave_design_band_hz", band) for band in ((199, 2000), (200, 2001), (200.0, 2000))],
)
def test_invalid_option_before_build(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch, key: str, value: object
) -> None:
    build = Mock()
    monkeypatch.setattr("cabinrir.geometry.interior.build_cabin", build)
    with pytest.raises(ValueError, match=key):
        hybrid_rir_tensor(**settings, **{key: value})
    build.assert_not_called()


@pytest.mark.parametrize("role", ["omni", "source", "receiver", "both"])
@pytest.mark.parametrize("compare_scattering", [False, True])
@pytest.mark.parametrize("band", [(200, 2000), (1000, 2000)])
def test_two_clocks_share_one_wave_batch(
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    compare_scattering: bool,
    band: tuple[int, int],
) -> None:
    from cabinrir.solvers._wave_signal import drive
    from cabinrir.solvers.wave_gradient import WaveGradientPair, WaveGradientResponse

    settings.pop("sample_rate_hz")
    if role in ("source", "both"):
        settings["source_alpha"] = [0.5, None, 0.25]
    if role in ("receiver", "both"):
        settings["receiver_alpha"] = [0.25, None]
    reverse = role != "receiver"
    dt = 0.999 / (20000 * np.sqrt(3))
    native = np.zeros((3, 2, int(np.ceil(0.0815 / dt))))
    if band != (200, 2000):
        settings["wave_design_band_hz"] = band
    pulse = drive(dt, design_band_hz=band)
    native[..., : len(pulse)] = pulse * np.arange(1, 7).reshape(3, 2, 1)
    drives = 14 if role == "both" else (2 if reverse else 3)
    wave = pffdtd_adapter.WaveBandResponse(
        native, dt, "reciprocal" if reverse else "forward", np.zeros(drives), design_band_hz=band
    )
    gradient = np.repeat(native[:, :, None, :], 3, axis=2)
    if role == "omni":
        solver, field = "simulate_wave_band", wave
    elif role == "both":
        mixed = np.repeat(gradient[:, :, :, None, :], 3, axis=3)
        solver = "simulate_wave_gradient_pair"
        field = WaveGradientPair(wave, gradient, -gradient, mixed, 0.01716)
    else:
        solver = "simulate_wave_gradient"
        field = WaveGradientResponse(wave, gradient, role, 0.01716)
    batch = Mock(return_value=field)
    monkeypatch.setattr(hybrid, solver, batch)

    def paths(
        shell: object, *, sample_rate_hz: int, profile: MaterialProfile, **kwargs: Any
    ) -> EarlyBandResponse:
        shape = (2, 3, 3) if reverse else (3, 2, 3)
        signals = np.zeros((*shape, round(0.08 * sample_rate_hz)))
        signals[..., 0, round(0.016 * sample_rate_hz)] = 0.25
        signals[..., 1, round(0.018 * sample_rate_hz)] = profile.surfaces["carpet"].scattering
        return EarlyBandResponse(signals, np.ones(shape, dtype=int), sample_rate_hz)

    monkeypatch.setattr(hybrid, "directional_impulses", paths)
    rates = (48000, 16000) if role == "both" else (16000, 48000)
    profiles = [settings.pop("profile")]
    if compare_scattering:
        profiles.append(_carpet_scattering(0.35))
        sweep = hybrid.hybrid_scattering_sweep(**settings, profiles=profiles, sample_rates_hz=rates)
    else:
        sweep = [hybrid.hybrid_rir_tensors(**settings, profile=PROFILE, sample_rates_hz=rates)]
    batch.assert_called_once()
    assert batch.call_args.kwargs["design_band_hz"] == band
    for profile, outputs in zip(profiles, sweep, strict=True):
        assert tuple(outputs) == rates
        for rate, output in outputs.items():
            single = hybrid_rir_tensor(**settings, profile=profile, sample_rate_hz=rate)
            np.testing.assert_array_equal(output.rirs, single.rirs)
            assert output.metadata == single.metadata
            assert output.metadata["wave"]["passband_hz"] == [band[0] + 200, 1800]
            assert output.metadata["early"]["passband_hz"] == [400, 6000]
            assert output.metadata["latency_samples"] == round(0.023 * rate)
    sweep[0][16000].metadata["wave"]["energy_fraction"][0] = 1
    assert sweep[0][48000].metadata["wave"]["energy_fraction"][0] == 0
    if compare_scattering:
        assert sweep[1][16000].metadata["wave"]["energy_fraction"][0] == 0


def _carpet_scattering(value: float, low: float = 200) -> MaterialProfile:
    data = PROFILE.to_dict()
    data["sources"]["control"] = {
        **data["sources"]["scattering"],
        "frequency_range_hz": [low, 7000],
    }
    data["surfaces"]["carpet"].update(scattering=value, scattering_source="control")
    return MaterialProfile.from_dict(data)


def test_scattering_sweep_rejects_boundary_changes_before_build(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    build = Mock()
    monkeypatch.setattr("cabinrir.geometry.interior.build_cabin", build)
    settings.pop("sample_rate_hz")
    settings.pop("profile")
    for bad in (None, [], "floor", [PROFILE, None]):
        with pytest.raises(ValueError, match="profiles"):
            hybrid.hybrid_scattering_sweep(**settings, profiles=bad)

    # A different foam, a narrower measurement or a different backing record
    # would invalidate the claim that all profiles share the same wave inputs.
    thicker = PROFILE.to_dict()
    thicker["surfaces"]["carpet"]["model"]["thickness"] = 0.035
    limited = PROFILE.to_dict()
    limited["sources"]["floor_foam"]["frequency_range_hz"] = [500, 7000]
    backing = PROFILE.to_dict()
    backing["surfaces"]["seat_leather"]["backing_source"] = "floor_foam"
    for tag, data in (("carpet", thicker), ("carpet", limited), ("seat_leather", backing)):
        with pytest.raises(ValueError, match=rf"profiles\[1\].*{tag}"):
            hybrid.hybrid_scattering_sweep(
                **settings, profiles=[PROFILE, MaterialProfile.from_dict(data)]
            )
    build.assert_not_called()


def test_scattering_sweep_checks_each_profile_and_saves_its_own_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cadquery")
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.rendering import hybrid_scattering_sweep

    shell = build_cabin(SPEC, occupants=True, seed=19, c0=343.2)
    monkeypatch.setattr("cabinrir.geometry.interior.build_cabin", lambda *a, **kw: shell)
    (tmp_path / "python").mkdir()
    (tmp_path / "python" / "engine.py").write_text("# test engine\n")
    settings = dict(
        spec=SPEC,
        sources=DEVICES.speaker_layout,
        receivers=DEVICES.mic_array_layout,
        seed=19,
        occupants=True,
        sample_rates_hz=(16000,),
        python_executable="unused",
        pffdtd_root=tmp_path,
    )
    low = np.zeros((4, 2, 1280))
    low[..., 320] = 0.02
    wave = SimpleNamespace(
        direction="reciprocal",
        latency_s=0.015,
        design_band_hz=(200, 2000),
        passband_hz=(400, 1800),
        native_time_step_s=2.88e-5,
        energy_fraction=np.zeros(2),
        boundary_fits={},
        at_rate=Mock(return_value=low),
    )
    batch = Mock(return_value=wave)
    monkeypatch.setattr(hybrid, "simulate_wave_band", batch)
    with pytest.raises(ValueError, match=r"profiles\[1\].*carpet.*outside"):
        hybrid_scattering_sweep(**settings, profiles=[PROFILE, _carpet_scattering(0.35, 500)])
    batch.assert_not_called()

    changed = _carpet_scattering(0.35)
    first, second = hybrid_scattering_sweep(**settings, profiles=[PROFILE, changed])
    batch.assert_called_once()
    wave.at_rate.assert_called_once_with(16000)
    path = tmp_path / "changed.h5"
    save_hdf5(path, second[16000])
    baseline, result = first[16000], load_hdf5(path)
    assert result.metadata["material_spec"] == changed.to_dict()
    assert baseline.metadata["material_spec"] == PROFILE.to_dict()
    assert result.metadata["overlap"] != baseline.metadata["overlap"]
    via = np.any(baseline.metadata["surface_path_counts"]["carpet"], axis=-1)
    np.testing.assert_array_equal(np.any(baseline.rirs != result.rirs, axis=-1), via)
    assert via.sum() == 5


def test_check_both_rates_before_wave_launch(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.pop("sample_rate_hz")
    wave = Mock()
    monkeypatch.setattr(hybrid, "simulate_wave_band", wave)
    shape = (2, 3, 3)
    first = EarlyBandResponse(np.zeros((*shape, 1280)), np.zeros(shape, dtype=int), 16000)
    early = Mock(side_effect=[first, ValueError("second clock")])
    monkeypatch.setattr(hybrid, "directional_impulses", early)
    for rates in ([], (16000, 16000), (16000, 48000.0), (44100,), None, "16000"):
        with pytest.raises(ValueError, match="sample_rates_hz"):
            hybrid.hybrid_rir_tensors(**settings, sample_rates_hz=rates)
    early.assert_not_called()
    with pytest.raises(ValueError, match="second clock"):
        hybrid.hybrid_rir_tensors(**settings)
    early.side_effect = [first, first]
    with pytest.raises(ValueError, match="early channels"):
        hybrid.hybrid_rir_tensors(**settings)
    wave.assert_not_called()


def test_invalid_setup(settings: dict[str, Any]) -> None:
    for key, bad in [
        ("ppw", 9),
        ("direction", "invalid"),
        ("sample_rate_hz", True),
        ("sample_rate_hz", 44100),
        ("spec", None),
        ("sources", []),
        ("receivers", [[1, 0, 0]]),
        ("profile", None),
    ]:
        with pytest.raises(ValueError):
            hybrid_rir_tensor(**{**settings, key: bad})


def test_absent_high_branch_and_rejected_clocks(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings["direction"] = "forward"
    low = np.zeros((3, 2, 1280))
    low[..., 320] = 1
    wave = SimpleNamespace(
        direction="forward",
        latency_s=0.015,
        design_band_hz=(200, 2000),
        passband_hz=(400, 1800),
        native_time_step_s=2.88e-5,
        energy_fraction=np.zeros(3),
        boundary_fits={},
        at_rate=lambda rate: low,
    )
    paths = EarlyBandResponse(np.zeros((3, 2, 3, 1280)), np.zeros((3, 2, 3), dtype=int), 16000)
    monkeypatch.setattr(hybrid, "simulate_wave_band", lambda shell, **kw: wave)
    monkeypatch.setattr(hybrid, "directional_impulses", lambda shell, **kw: paths)
    tensor = hybrid_rir_tensor(**settings)
    assert tensor.metadata["overlap"] == [[None, None]] * 3
    assert not np.any(tensor.metadata["path_counts"])
    lo, _ = crossover_filters(sample_rate_hz=16000, crossover_hz=1500)
    expected = np.convolve(low[0, 0], lo).astype(np.float32)
    np.testing.assert_array_equal(tensor.rirs, np.broadcast_to(expected, tensor.rirs.shape))

    original = tensor.metadata["wave"]["python_source_sha256"]
    (tmp_path / "python" / "engine.py").write_text("# different source\n")
    assert hybrid_rir_tensor(**settings).metadata["wave"]["python_source_sha256"] != original

    for field, value, reason in [
        ("direction", "reciprocal", "directions"),
        ("latency_s", 0.014, "latency"),
        ("passband_hz", (400, 1700), "cover"),
        ("passband_hz", (700, 1800), "wave_design_band_hz"),
        ("design_band_hz", (500, 2000), "wave_design_band_hz"),
        ("at_rate", lambda rate: low.swapaxes(0, 1), "physical channels"),
        ("at_rate", lambda rate: low[..., :-1], "80 ms"),
        ("at_rate", lambda rate: low * np.nan, "finite"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(wave, field, value)
            with pytest.raises(ValueError, match=reason):
                hybrid_rir_tensor(**settings)
