"""Offline checks of point batching and the isolated CPU handoff."""

import json
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, BinaryIO

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.geometry import load_cabin_spec, pillar_microphones, resolve_transducers
from cabinrir.materials import compose_material_profile, load_material_profile
from cabinrir.solvers import _pffdtd_cpu as cpu
from cabinrir.solvers._wave_signal import drive
from cabinrir.solvers.pffdtd_adapter import (
    PointClearance,
    WaveBandResponse,
    _read_response,
    required_clearance_m,
    simulate_burst,
    simulate_wave_band,
    wave_clearance,
)
from cabinrir.solvers.wave_gradient import (
    _probes,
    simulate_wave_gradient,
    simulate_wave_gradient_pair,
)

pytestmark = pytest.mark.solvers_cpu

if TYPE_CHECKING:
    from cabinrir.geometry.shell import CabinShell

ROOT = Path(__file__).resolve().parents[1]
SOURCES = np.array([[0.65, 0.1, 0.7], [1.1, -0.15, 0.5], [1.4, 0.3, 0.6]])
RECEIVERS = np.array([[1.75, -0.2, 0.7], [1.8, 0.1, 0.5]])


@pytest.mark.parametrize("fcc", [False, True])
def test_clearance_excludes_each_grid_threshold(fcc: bool) -> None:
    resolutions = (8, 10, 12)
    for i, ppw in enumerate(resolutions):
        h = 343.2 / (2000 * ppw)
        limit = required_clearance_m(ppw, fcc=fcc)
        if fcc:
            assert limit == pytest.approx(np.linalg.norm([2 * h] * 3) + np.sqrt(2) * h, rel=1e-14)
        else:
            # Extremes of the convex distance function on the interpolation cube.
            # Include zero-weight corners at points exactly on grid nodes.
            corners = np.array(list(product((0, 1), repeat=3)))
            links = np.vstack((np.eye(3), -np.eye(3)))
            offsets = corners[:, None, :] - corners
            distances = np.linalg.norm((offsets[:, :, None, :] + links) * h, axis=-1)
            assert limit == pytest.approx(distances.max(), rel=1e-14)
            # A gap computed from the physical step must also fail at equality.
            corner = PointClearance("source", 0, float(np.sqrt(6) * h))
            assert ppw not in corner.supported_ppw(fcc=False)
        at = PointClearance("source", 0, limit)
        above = PointClearance("source", 0, float(np.nextafter(limit, np.inf)))
        assert at.supported_ppw(fcc=fcc) == resolutions[i + 1 :]
        assert above.supported_ppw(fcc=fcc) == resolutions[i:]


def test_invalid_clearance_grids() -> None:
    for ppw, fcc in ((9, True), (8.0, False), (True, False), (10, 1)):
        with pytest.raises(ValueError):
            required_clearance_m(ppw, fcc=fcc)
    with pytest.raises(ValueError):
        PointClearance("receiver", 0, 0.2).supported_ppw(fcc=0)


def test_offline_clearance_on_occupied_hatchback() -> None:
    pytest.importorskip("cadquery")
    from cabinrir.geometry.interior import build_cabin

    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    devices = resolve_transducers(spec)
    sources = [p.position_m for p in devices.speaker_layout]
    receivers = [p.position_m for p in devices.mic_array_layout]
    points = wave_clearance(
        shell, spec=spec, source_positions=sources, receiver_positions=receivers
    )
    assert isinstance(points, tuple)
    for i, point in enumerate(points[:4]):
        assert (point.role, point.index) == ("source", i)
        assert point.supported_ppw(fcc=False) == (10, 12)
        assert point.supported_ppw(fcc=True) == ()
    for i, point in enumerate(points[4:]):
        assert (point.role, point.index) == ("receiver", i)
        assert point.supported_ppw(fcc=False) == (8, 10, 12)
        assert point.supported_ppw(fcc=True) == (10, 12)
    np.testing.assert_allclose([p.gap_m for p in points], [0.05] * 4 + [0.102759] * 2, atol=5e-7)
    for bad in ([0.785, -0.355, 0.90], [0.85, 0, 0.10], sources[0]):  # Driver, console, overlap.
        with pytest.raises(ValueError):
            wave_clearance(shell, spec=spec, source_positions=sources, receiver_positions=[bad])


@pytest.mark.parametrize(
    ("name", "speakers", "microphones"),
    [
        ("coupe", (0, 0, 4), 0),
        ("hatchback", (0, 0, 4), 2),
        ("pickup", (2, 2, 6), 4),
        ("sedan", (2, 2, 6), 4),
        ("suv", (2, 2, 8), 6),
        ("mpv_3row", (4, 4, 12), 8),
    ],
)
def test_gradient_probe_clearance(
    name: str, speakers: tuple[int, int, int], microphones: int
) -> None:
    pytest.importorskip("cadquery")
    from cabinrir.geometry.interior import build_cabin

    spec = load_cabin_spec(ROOT / f"configs/vehicles/{name}.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    devices = resolve_transducers(spec)
    sources = np.array([p.position_m for p in devices.speaker_layout])
    receivers = np.array([p.position_m for p in devices.mic_array_layout])
    for ppw, expected in zip((8, 10, 12), speakers, strict=True):
        # Rebuild the seven probes at each spacing. Fixed probes would test
        # a different physical capture when the grid resolution changes.
        h = 343.2 / (2000 * ppw)
        points = wave_clearance(
            shell,
            spec=spec,
            source_positions=_probes(sources, h),
            receiver_positions=_probes(receivers, h),
        )
        gaps = np.array([p.gap_m for p in points]).reshape(-1, 7)
        passing = gaps.min(axis=1) > required_clearance_m(ppw, fcc=False)
        assert passing[: len(sources)].sum() == expected
        assert passing[len(sources) :].sum() == microphones
        if ppw == 12:
            assert gaps[0].min() == pytest.approx(0.0357, abs=1e-8)


def test_loaded_points_follow_the_output_permutation() -> None:
    com = SimpleNamespace(
        in_ixyz=np.array([3, 4]),
        in_sigs=np.ones((2, 5)),
        out_ixyz=np.array([8, 2, 7, 2]),
        out_alpha=np.array([[0.9, 0.1], [0.5, 0.5]]),
    )
    order = com.out_ixyz.argsort()
    eng = SimpleNamespace(**vars(com), out_reorder=np.argsort(order))
    eng.out_ixyz = com.out_ixyz[order]
    cpu.check_points(com, eng)
    eng.out_reorder = np.arange(4)
    with pytest.raises(ValueError, match="stencils"):
        cpu.check_points(com, eng)


@pytest.fixture
def sedan(tmp_path: Path) -> tuple["CabinShell", dict[str, object]]:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from cabinrir.geometry.shell import build_shell

    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec, c0=343.2)
    profile = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
    upstream = tmp_path / "python/fdtd"
    upstream.mkdir(parents=True)
    (upstream / "sim_fdtd.py").touch()
    return shell, dict(
        spec=spec, profile=profile, pffdtd_root=tmp_path, python_executable=sys.executable
    )


@pytest.mark.parametrize(
    ("ns", "nr", "direction", "reverse"),
    [
        (1, 2, "auto", False),
        (3, 2, "auto", True),
        (2, 2, "auto", False),
        (3, 2, "forward", False),
        (2, 2, "reciprocal", True),
    ],
)
def test_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sedan: tuple["CabinShell", dict[str, object]],
    ns: int,
    nr: int,
    direction: str,
    reverse: bool,
) -> None:
    shell, settings = sedan
    sources, receivers = SOURCES[:ns], RECEIVERS[:nr]
    dt = 0.999 / (2000 * 10)
    expected = np.arange(1, ns * nr + 1).reshape(ns, nr, 1) * np.ones(int(np.ceil(0.026 / dt)))
    working = []

    def worker(
        cmd: list[str], *, cwd: Path, env: dict[str, str], check: bool, **kwargs: object
    ) -> None:
        working.append(cwd)
        assert cwd != Path.cwd() and check and kwargs["stderr"] == subprocess.STDOUT
        assert cmd[:3] == [sys.executable, "-B", cpu.__file__]
        assert "--wave-band" not in cmd
        assert ("--reciprocal" in cmd) == reverse
        assert "--fcc" in cmd and cmd[cmd.index("--ppw") + 1] == "10"
        assert env["PYTHONPATH"] == str(tmp_path / "python")
        scene = json.loads((cwd / "scene.json").read_text(encoding="utf-8"))
        assert scene["sources"] == [{"xyz": p} for p in sources.tolist()]
        assert scene["receivers"] == [{"xyz": p} for p in receivers.tolist()]
        assert {p.stem for p in (cwd / "fits/10-fcc").glob("*.h5")} == set(shell.tags)
        np.savez(
            cwd / "response.npz",
            samples=expected.swapaxes(0, 1) if reverse else expected,
            time_step_s=dt,
            sources=sources,
            receivers=receivers,
            reciprocal=reverse,
            energy_fraction=np.full(nr if reverse else ns, 0.45),
        )

    monkeypatch.setattr(subprocess, "run", worker)
    args = dict(
        **settings,
        receiver_positions=receivers,
        direction=direction,
        ppw=10,
        fcc=True,
    )
    result = simulate_burst(shell, source_positions=sources, **args)
    assert result.direction == ("reciprocal" if reverse else "forward")
    assert result.time_step_s == dt
    np.testing.assert_array_equal(result.samples, expected)
    np.testing.assert_array_equal(result.energy_fraction, np.full(nr if reverse else ns, 0.45))
    assert len(working) == 1 and not working[0].exists()


@pytest.mark.parametrize(("direction", "fcc"), [("forward", False), ("reciprocal", True)])
def test_clearance_error_names_only_failing_physical_channels(
    sedan: tuple["CabinShell", dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
    fcc: bool,
) -> None:
    shell, settings = sedan
    limit = required_clearance_m(8, fcc=fcc)
    sources, receivers = SOURCES.copy(), RECEIVERS.copy()
    sources[0, 2] = limit  # Exactly at the minimum above the flat floor.
    receivers[1, 2] = 0.025
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("worker started"))
    for simulate in (simulate_burst, simulate_wave_band):
        with pytest.raises(ValueError, match="insufficient wall clearance") as exc:
            simulate(
                shell,
                **settings,
                source_positions=sources,
                receiver_positions=receivers,
                direction=direction,
                fcc=fcc,
            )
        header, source, receiver = str(exc.value).splitlines()
        assert f"{limit} m" in header
        assert f"source[0] gap {limit} m" in source and "(10, 12)" in source
        assert "receiver[1] gap 0.025 m" in receiver and "none" in receiver


@pytest.mark.parametrize("design", [(200, 2000), (500, 2000)])
def test_wave_band_handoff(
    sedan: tuple["CabinShell", dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
    design: tuple[int, int],
) -> None:
    shell, settings = sedan
    args = dict(**settings, source_positions=SOURCES, receiver_positions=RECEIVERS)
    if design != (200, 2000):
        args["design_band_hz"] = design
        args["profile"] = compose_material_profile(
            args["profile"],
            ROOT / "configs/examples/camry_glass.json",
            zones=["glass"],
            frequencies_hz=design,
        )
    dt = 0.999 / (16000 * np.sqrt(3))
    gains = np.array([[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]])
    native = np.zeros((3, 2, int(np.ceil(0.0815 / dt))))
    pulse = drive(dt, design_band_hz=design)
    native[..., 20 : 20 + pulse.size] = gains[..., None] * pulse

    def worker(cmd: list[str], *, cwd: Path, **kwargs: object) -> None:
        assert "--wave-band" in cmd and "--reciprocal" in cmd
        index = cmd.index("--wave-band") + 1
        assert cmd[index : index + 2] == list(map(str, design))
        sim = SimpleNamespace(fcc=False, c=343.2, Ts=dt)
        tags = sorted(set(shell.tags))
        cpu.read_materials(cwd / "fits", 8, sim, tags, design_band_hz=design)
        with pytest.raises(ValueError, match="incompatible fitted boundary"):
            cpu.read_materials(cwd / "fits", 8, sim, tags, design_band_hz=(300, 2000))
        np.savez(
            cwd / "response.npz",
            design_band_hz=design,
            samples=native.swapaxes(0, 1),
            time_step_s=dt,
            sources=SOURCES,
            receivers=RECEIVERS,
            reciprocal=True,
            energy_fraction=[0.45, 0.35],
        )

    monkeypatch.setattr(subprocess, "run", worker)
    result = simulate_wave_band(shell, **args)
    assert isinstance(result, WaveBandResponse)
    assert not any(fit.all_angles for fit in result.boundary_fits.values())
    assert result.direction == "reciprocal" and result.native_time_step_s == dt
    assert result.latency_s == 0.015 and result.passband_hz == (design[0] + 200, 1800)
    assert result.design_band_hz == design
    assert all(fit.frequency_range_hz == design for fit in result.boundary_fits.values())
    with pytest.raises(ValueError, match="boundary fit does not match"):
        replace(result, design_band_hz=(300, 2000))
    np.testing.assert_array_equal(result.native_samples, native)
    np.testing.assert_array_equal(result.energy_fraction, [0.45, 0.35])
    for rate in (16000, 48000):
        output = result.at_rate(rate)
        assert output.dtype == np.float64 and output.shape == (3, 2, round(0.080 * rate))
        # The 937.5 Hz bin retains both the filter delay and 20 native ticks of flight.
        phase = np.exp(-2j * np.pi * 937.5 * (0.015 + 20 * dt))
        np.testing.assert_allclose(np.fft.rfft(output)[..., 75], gains * phase, rtol=1e-4)
    for bad in (True, 16000.0, 44100):
        with pytest.raises(ValueError):
            result.at_rate(bad)

    result.native_samples[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        result.at_rate(16000)

    native = native[..., :-1]  # Losing even one lookahead sample invalidates the handoff.
    with pytest.raises(ValueError):
        simulate_wave_band(shell, **args)


def test_invalid_or_unsupported_impulse_band_prevents_launch(
    sedan: tuple["CabinShell", dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    shell, settings = sedan
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("worker started"))
    args = dict(**settings, source_positions=SOURCES, receiver_positions=RECEIVERS)
    for band in (
        None,
        (),
        (500,),
        [500, 2000],
        (True, 2000),
        (500.0, 2000),
        (199, 2000),
        (200, 2001),
        (500, 900),
        (1200, 700),
    ):
        with pytest.raises(ValueError, match="design_band_hz"):
            simulate_wave_band(shell, **args, design_band_hz=band)
    args["profile"] = compose_material_profile(
        args["profile"],
        ROOT / "configs/examples/camry_glass.json",
        zones=["glass"],
        frequencies_hz=[500, 2000],
    )
    with pytest.raises(ValueError, match="499 Hz outside"):
        simulate_wave_band(shell, **args, design_band_hz=(499, 2000))


def test_angular_budget_failure_prevents_launch(
    sedan: tuple["CabinShell", dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    shell, settings = sedan
    # Use the leather facing on a door. At 8 PPW FCC this tighter limit
    # admits its normal reflection fit but rejects the near-grazing error.
    profile = settings["profile"]
    settings["profile"] = replace(
        profile, surfaces=dict(profile.surfaces, door_panel=profile.surfaces["seat_leather"])
    )
    monkeypatch.setattr("cabinrir.solvers.pffdtd_adapter.ERROR_LIMIT", 0.005)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("worker started"))
    with pytest.raises(ValueError, match="door_panel.*reflection error"):
        simulate_burst(
            shell,
            **settings,
            source_positions=SOURCES,
            receiver_positions=RECEIVERS,
            fcc=True,
            all_angles=True,
        )


def test_worker_failure_preserves_the_error_and_cleans_up(
    sedan: tuple["CabinShell", dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    shell, settings = sedan
    args = dict(**settings, source_positions=SOURCES, receiver_positions=RECEIVERS)
    working = []

    def fail(cmd: list[str], *, cwd: Path, stdout: BinaryIO, **kwargs: object) -> None:
        working.append(cwd)
        stdout.write(b"diagnostic " * 1000 + b"upstream failure")
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fail)
    for bad in ({"direction": "directional"}, {"ppw": 4}, {"ppw": 8.0}, {"fcc": 1}):
        with pytest.raises(ValueError):
            simulate_burst(shell, **args, **bad)
    with pytest.raises(RuntimeError, match="upstream failure"):
        simulate_burst(shell, **args)
    assert len(working) == 1 and not working[0].exists()


def test_bad_handoff(tmp_path: Path) -> None:
    path = tmp_path / "response.npz"
    dt = 0.999 / (16000 * np.sqrt(3))
    samples = np.ones((2, 3, int(np.ceil(0.026 / dt))))
    fields = dict(
        sources=SOURCES,
        receivers=RECEIVERS,
        reciprocal=True,
        samples=samples,
        energy_fraction=[0.1, 0.2],
        time_step_s=dt,
    )
    for change in (
        {"sources": SOURCES[::-1]},
        {"receivers": RECEIVERS[::-1]},
        {"reciprocal": False},
        {"time_step_s": dt * 1.001},
        {"samples": samples.swapaxes(0, 1)},
        {"samples": samples[:, :, :-1]},
        {"samples": samples * np.nan},
        {"samples": samples * 0},
        {"energy_fraction": [0.1]},
        {"energy_fraction": [0.1, 1.0]},
    ):
        np.savez(path, **{**fields, **change})
        with pytest.raises(ValueError):
            _read_response(path, SOURCES, RECEIVERS, 8, False, True)


def test_reject_missing_or_changed_worker_band(tmp_path: Path) -> None:
    path = tmp_path / "response.npz"
    dt = 0.999 / 16000
    for metadata in ({}, {"design_band_hz": (200, 2000)}, {"design_band_hz": (500, 1800)}):
        np.savez(
            path,
            sources=SOURCES,
            receivers=RECEIVERS,
            reciprocal=True,
            samples=np.ones((2, 3, int(np.ceil(0.0815 / dt)))),
            energy_fraction=[0.1, 0.2],
            time_step_s=dt,
            **metadata,
        )
        with pytest.raises(ValueError, match="worker response does not match"):
            _read_response(path, SOURCES, RECEIVERS, 8, True, True, wave_band=(500, 2000))


def test_windshield_trim_reduces_pillar_microphone_clearance() -> None:
    pytest.importorskip("cadquery")

    from cabinrir.geometry.interior import build_cabin

    original = load_cabin_spec(ROOT / "configs/vehicles/pickup.json")
    assert original.interior is not None
    spec = replace(original, interior=replace(original.interior, a_pillar_depth=0.09))
    mics = pillar_microphones(spec)
    assert mics == pillar_microphones(original)
    source = [[1.26, 0, 0.74]]
    # Halfway up the windshield, 5 mm from the original glass intersection on each axis.
    env = spec.envelope
    x, y, z = mics[1].position_m
    x -= 0.06 / np.sin(np.deg2rad(env.windshield_rake_deg)) - 0.005
    corners = [[x, side * (y + 0.055), z] for side in (-1, 1)]
    plain = build_cabin(original, c0=343.2)
    wave_clearance(plain, spec=original, source_positions=source, receiver_positions=corners)
    trimmed = build_cabin(spec, c0=343.2)
    for point in corners:
        with pytest.raises(ValueError, match="receiver 0 must lie strictly inside"):
            wave_clearance(trimmed, spec=spec, source_positions=source, receiver_positions=[point])
    points = wave_clearance(
        trimmed, spec=spec, source_positions=source, receiver_positions=[p.position_m for p in mics]
    )
    for receiver in points[1:]:
        assert receiver.gap_m == pytest.approx(0.05372, abs=5e-6)
        assert receiver.supported_ppw(fcc=False) == (8, 10, 12)
        assert receiver.supported_ppw(fcc=True) == ()


def test_rear_pillar_cap_leaves_air_below_the_sill() -> None:
    pytest.importorskip("cadquery")

    from cabinrir.geometry.interior import build_cabin

    original = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    assert original.interior is not None
    spec = replace(original, interior=replace(original.interior, rear_pillar_depth=0.09))
    env = spec.envelope
    source = [[1.26, 0, 0.74]]
    # Both points are 25 mm from the rear wall and the side wall at sill height.
    x = env.cabin_length - 0.025
    y = env.cabin_width_shoulder / 2 - 0.025
    z = env.sill_height
    plain = build_cabin(original, c0=343.2)
    trimmed = build_cabin(spec, c0=343.2)
    for side in (-1, 1):
        above = [x, side * y, z + 0.01]
        cap = [x, side * y, z]
        below = [x, side * y, z - 0.01]
        wave_clearance(
            plain, spec=original, source_positions=source, receiver_positions=[above, cap, below]
        )
        for point in (above, cap):
            with pytest.raises(ValueError, match="receiver 0 must lie strictly inside"):
                wave_clearance(
                    trimmed, spec=spec, source_positions=source, receiver_positions=[point]
                )
        _, mic = wave_clearance(
            trimmed, spec=spec, source_positions=source, receiver_positions=[below]
        )
        assert mic.gap_m == pytest.approx(0.01)
        assert not mic.supported_ppw(fcc=False)


@pytest.mark.parametrize(
    ("endpoint", "direction", "reverse", "count"),
    [
        ("receiver", "auto", False, 3),
        ("source", "auto", True, 2),
        ("receiver", "reciprocal", True, 14),
        ("source", "forward", False, 21),
    ],
)
def test_gradient_batch(
    sedan: tuple["CabinShell", dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    direction: str,
    reverse: bool,
    count: int,
) -> None:
    import h5py

    shell, settings = sedan
    band = (500, 2000) if direction == "forward" else cpu.BAND
    sent = {}
    dt = 0.999 / (20000 * np.sqrt(3))
    weights = np.array([2.0, 5.0, 7.0])
    fractions = np.arange(1, count + 1) / 30
    pulse = np.zeros(int(np.ceil(0.0815 / dt)))
    taps = drive(dt, design_band_hz=band)
    pulse[: taps.size] = taps

    def worker(cmd: list[str], *, cwd: Path, **kwargs: object) -> None:
        index = cmd.index("--wave-band") + 1
        assert cmd[index : index + 2] == list(map(str, band)) and "--fcc" not in cmd
        for path in (cwd / "fits/10-cartesian").glob("*.h5"):
            with h5py.File(path, "r") as data:
                assert data.attrs["all_angles"]
                sent[path.stem] = data.attrs["max_error"], data["DEF"][()]
        assert ("--reciprocal" in cmd) == reverse
        scene = json.loads((cwd / "scene.json").read_text(encoding="utf-8"))
        s = np.array([p["xyz"] for p in scene["sources"]])
        r = np.array([p["xyz"] for p in scene["receivers"]])
        expanded = s if endpoint == "source" else r
        # Check the spacing independently of the difference denominator.
        offsets = expanded[:7] - expanded[0]
        np.testing.assert_allclose(offsets[1::2], 0.01716 * np.eye(3))
        np.testing.assert_allclose(offsets[2::2], -0.01716 * np.eye(3))
        # Symmetric quadratic field with exact, signed centered differences.
        gain = (s[:, None] - r) ** 2 @ weights
        np.savez(
            cwd / "response.npz",
            samples=(gain.T if reverse else gain)[..., None] * pulse,
            design_band_hz=band,
            time_step_s=dt,
            sources=s,
            receivers=r,
            reciprocal=reverse,
            energy_fraction=fractions,
        )

    monkeypatch.setattr(subprocess, "run", worker)
    result = simulate_wave_gradient(
        shell,
        **settings,
        source_positions=SOURCES,
        receiver_positions=RECEIVERS,
        endpoint=endpoint,
        direction=direction,
        ppw=10,
        all_angles=True,
        design_band_hz=band,
    )
    assert result.pressure.design_band_hz == band
    assert result.endpoint == endpoint and result.step_m == pytest.approx(0.01716)
    assert result.pressure.direction == ("reciprocal" if reverse else "forward")
    assert sent.keys() == result.pressure.boundary_fits.keys() == set(shell.tags)
    for tag, fit in result.pressure.boundary_fits.items():
        error, rows = sent[tag]
        assert fit.all_angles and fit.max_error == error
        np.testing.assert_array_equal(fit.coefficients, rows)
    np.testing.assert_array_equal(result.pressure.energy_fraction, fractions)
    delta = SOURCES[:, None] - RECEIVERS
    gradient = (2 if endpoint == "source" else -2) * delta * weights
    pressure = delta**2 @ weights
    np.testing.assert_allclose(result.pressure.native_samples, pressure[..., None] * pulse)
    np.testing.assert_allclose(result.native_gradient, gradient[..., None] * pulse, atol=1e-13)
    for rate in (16000, 48000):
        output = result.gradient_at_rate(rate)
        assert output.shape == (3, 2, 3, round(0.080 * rate))
        phase = np.exp(-2j * np.pi * 937.5 * 0.015)
        np.testing.assert_allclose(
            np.fft.rfft(output)[..., 75], gradient * phase, rtol=6e-5, atol=1e-12
        )
    with pytest.raises(ValueError, match="sample_rate_hz"):
        result.gradient_at_rate(44100)


@pytest.mark.parametrize("direction", ["auto", "forward"])
def test_gradient_pair_batch(
    sedan: tuple["CabinShell", dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
) -> None:
    shell, settings = sedan
    band = (500, 2000) if direction == "forward" else cpu.BAND
    reverse = direction == "auto"  # Three sources and two receivers.
    dt = 0.999 / (16000 * np.sqrt(3))
    pulse = np.zeros(int(np.ceil(0.0815 / dt)))
    pulse[100] = 1.0
    # Distinct entries catch transposed derivatives even at equal XYZ coordinates.
    matrix = np.arange(1.0, 10.0).reshape(3, 3)
    fractions = np.arange(1, (14 if reverse else 21) + 1) / 30

    def worker(cmd: list[str], *, cwd: Path, **kwargs: object) -> None:
        index = cmd.index("--wave-band") + 1
        assert cmd[index : index + 2] == list(map(str, band)) and "--fcc" not in cmd
        assert ("--reciprocal" in cmd) == reverse
        scene = json.loads((cwd / "scene.json").read_text(encoding="utf-8"))
        s = np.array([p["xyz"] for p in scene["sources"]])
        r = np.array([p["xyz"] for p in scene["receivers"]])
        np.testing.assert_array_equal(s[::7], SOURCES)
        np.testing.assert_array_equal(r[::7], RECEIVERS)
        gain = s @ matrix @ r.T
        np.savez(
            cwd / "response.npz",
            samples=(gain.T if reverse else gain)[..., None] * pulse,
            design_band_hz=band,
            time_step_s=dt,
            sources=s,
            receivers=r,
            reciprocal=reverse,
            energy_fraction=fractions,
        )

    monkeypatch.setattr(subprocess, "run", worker)
    result = simulate_wave_gradient_pair(
        shell,
        **settings,
        source_positions=SOURCES,
        receiver_positions=RECEIVERS,
        direction=direction,
        all_angles=True,
        design_band_hz=band,
    )
    assert result.pressure.design_band_hz == band
    assert result.step_m == pytest.approx(0.02145)
    assert result.pressure.direction == ("reciprocal" if reverse else "forward")
    np.testing.assert_array_equal(result.pressure.energy_fraction, fractions)
    assert all(fit.all_angles for fit in result.pressure.boundary_fits.values())
    amplitude = SOURCES @ matrix @ RECEIVERS.T
    np.testing.assert_allclose(result.pressure.native_samples, amplitude[..., None] * pulse)
    assert (
        result.native_source_gradient.shape
        == result.native_receiver_gradient.shape
        == (3, 2, 3, pulse.size)
    )
    assert result.native_mixed_gradient.shape == (3, 2, 3, 3, pulse.size)
    for actual, expected in (
        (result.native_source_gradient, RECEIVERS @ matrix.T),
        (result.native_receiver_gradient, (SOURCES @ matrix)[:, None]),
        (result.native_mixed_gradient, matrix),
    ):
        np.testing.assert_allclose(
            actual, np.broadcast_to(expected[..., None] * pulse, actual.shape), atol=2e-11
        )


def test_gradient_checks_offsets_before_launch(
    sedan: tuple["CabinShell", dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    shell, settings = sedan
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("worker started"))
    receivers = RECEIVERS.copy()
    receivers[1, 2] = 0.07  # Center clears the floor at 8 PPW. Its -Z neighbor does not.
    args = dict(**settings, source_positions=SOURCES, receiver_positions=receivers)
    with pytest.raises(ValueError, match=r"receiver\[13\] gap"):
        simulate_wave_gradient(shell, **args)
    with pytest.raises(ValueError, match=r"receiver\[13\] gap"):
        simulate_wave_gradient_pair(shell, **args)
    with pytest.raises(ValueError, match="PPW"):
        simulate_wave_gradient_pair(shell, **args, ppw=8.0)
    for bad in (dict(endpoint="both"), dict(ppw=8.0), dict(ppw=0), dict(direction="reverse")):
        with pytest.raises(ValueError):
            simulate_wave_gradient(shell, **args, **bad)
    for bad in ([[0.8, False, 0.7]], [[0.8, np.inf, 0.7]], []):
        with pytest.raises(ValueError):
            simulate_wave_gradient(shell, **{**args, "receiver_positions": bad})
