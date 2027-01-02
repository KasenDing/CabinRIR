"""Opt-in CPU checks with the external PFFDTD environment in the scene guide."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

if "CABINRIR_PFFDTD_TRIAL" not in os.environ:
    pytest.skip(
        "set CABINRIR_PFFDTD_TRIAL to the isolated experiment directory", allow_module_level=True
    )

import numpy as np
import trimesh

from cabinrir.geometry import DeviceSpec, load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import build_shell
from cabinrir.materials import compose_material_profile, load_material_profile
from cabinrir.solvers import _wave_signal as wave
from cabinrir.solvers.pffdtd_adapter import simulate_burst, simulate_wave_band
from cabinrir.solvers.wave_gradient import (
    _probes,
    simulate_wave_gradient,
    simulate_wave_gradient_pair,
)

ROOT = Path(__file__).resolve().parents[1]
TRIAL = Path(os.environ["CABINRIR_PFFDTD_TRIAL"])
SETTINGS = {
    "python_executable": TRIAL / "env/bin/python",
    "pffdtd_root": TRIAL / "pffdtd",
    "profile": load_material_profile(ROOT / "configs/materials/illustrative_cabin.json"),
}


@pytest.mark.parametrize("fcc", [False, True])
def test_occupied_hatchback(fcc: bool) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, c0=343.2)
    points = dict(
        source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80], [0.95, -0.03, 0.81]],
        receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
    )
    reverse = simulate_burst(shell, spec=spec, fcc=fcc, **points, **SETTINGS)
    forward = simulate_burst(shell, spec=spec, fcc=fcc, direction="forward", **points, **SETTINGS)
    assert reverse.direction == "reciprocal" and reverse.energy_fraction.shape == (2,)
    assert forward.direction == "forward" and forward.energy_fraction.shape == (3,)
    assert forward.time_step_s == reverse.time_step_s
    assert forward.samples.shape[:2] == (3, 2)
    error = np.linalg.norm(forward.samples - reverse.samples, axis=-1)
    relative = error / np.linalg.norm(forward.samples, axis=-1)
    print(f"Maximum relative error {relative.max():.6g}")
    assert relative.max() < 0.01


@pytest.mark.parametrize(
    ("ppw", "fcc", "expected"),
    [
        (8, False, [0.02267, 0.04694]),
        (8, True, [0.17298, 0.14962]),
        (10, False, [0.03243, 0.03582]),
        (10, True, [0.08821, 0.04829]),
        (12, False, [0.01876, 0.02509]),
        (12, True, [0.04031, 0.05627]),
    ],
)
def test_direct_burst_before_reflections(ppw: int, fcc: bool, expected: list[float]) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec, c0=343.2)
    source = [1.20, -0.01, 0.61]
    receivers = [[1.32, 0.04, 0.60], [1.00, -0.07, 0.60]]
    result = simulate_burst(
        shell,
        spec=spec,
        fcc=fcc,
        ppw=ppw,
        source_positions=[source],
        receiver_positions=receivers,
        **SETTINGS,
    )
    assert result.direction == "forward" and result.energy_fraction.shape == (1,)
    # Bound numerical propagation by one stencil link per step, even for high frequencies.
    h = 343.2 / (ppw * 2000)
    step = np.sqrt(2) * h if fcc else h
    radius = (2 if fcc else 1) * np.sqrt(3) * h + step
    _, gaps, _ = trimesh.proximity.closest_point_naive(shell.mesh, [source, *receivers])
    earliest = (gaps[0] + min(gaps[1:]) - 2 * radius) * result.time_step_s / step
    t = np.arange(result.samples.shape[-1]) * result.time_step_s
    distances = np.linalg.norm(np.asarray(receivers) - source, axis=1)
    errors = []
    for r, trace in zip(distances, result.samples[0], strict=True):
        tau = r / 343.2
        assert tau + 0.00115 < earliest
        gate = (t >= tau) & (t < tau + 0.00115)
        s = t[gate] - tau
        reference = np.sin(np.pi * s / 0.006) ** 4 * np.sin(2000 * np.pi * s) / (4 * np.pi * r)
        errors.append(np.linalg.norm(trace[gate] - reference) / np.linalg.norm(reference))
    # Regression values on these grids, not an acoustic accuracy requirement.
    np.testing.assert_allclose(errors, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("fcc", [False, True])
def test_wave_band(fcc: bool) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, c0=343.2)
    settings = dict(
        **SETTINGS,
        spec=spec,
        fcc=fcc,
        source_positions=[[0.81, -0.05, 0.77]],
        receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
    )
    forward = simulate_wave_band(shell, **settings)
    reverse = simulate_wave_band(shell, direction="reciprocal", **settings)
    assert forward.direction == "forward" and reverse.direction == "reciprocal"
    assert forward.native_time_step_s == reverse.native_time_step_s
    assert forward.energy_fraction.shape == (1,) and reverse.energy_fraction.shape == (2,)
    print(f"Post-drive fractions {forward.energy_fraction}, {reverse.energy_fraction}")
    for rate in (16000, 48000):
        traces = forward.at_rate(rate)
        assert traces.shape == (1, 2, round(0.080 * rate))
        error = np.linalg.norm(traces - reverse.at_rate(rate), axis=-1)
        relative = error / np.linalg.norm(traces, axis=-1)
        print(f"{rate} Hz maximum relative error {relative.max():.6g}")
        assert relative.max() < 0.01
    # At common instants, digital impulse weights scale with the sample interval.
    np.testing.assert_allclose(forward.at_rate(16000), 3 * traces[..., ::3], atol=1e-13, rtol=0)

    # Check timing and absolute scaling against the earlier burst on the same grid.
    # For a causal linear system (H * band) * burst == (H * burst) * band.
    burst = simulate_burst(shell, **settings)
    dt = burst.time_step_s
    assert dt == forward.native_time_step_s
    count = burst.samples.shape[-1]
    t = np.arange(count) * dt
    drive = np.where(t < 0.006, np.sin(np.pi * t / 0.006) ** 4, 0) * np.sin(2000 * np.pi * t)
    for x, y in zip(forward.native_samples[0], burst.samples[0], strict=True):
        a = np.convolve(x, drive)[:count]
        b = np.convolve(y, wave.drive(dt))[:count]
        difference = np.linalg.norm(a - b) / np.linalg.norm(b)
        print(f"Burst consistency {difference:.6g}")
        assert difference < 1e-9


@pytest.mark.parametrize("fcc", [False, True])
def test_seven_zone_impulse(fcc: bool) -> None:
    from scripts.check_material_evidence import corduroy_bounds

    examples = ROOT / "configs/examples"
    band = (500, 2000)
    profile = compose_material_profile(
        load_material_profile(ROOT / "configs/materials/trim_comparison.json"),
        SETTINGS["profile"],
        zones=["carpet"],
        additional_donors=[
            (examples / "layered_headliner.json", ["headliner"]),
            (examples / "camry_glass.json", ["glass"]),
            (examples / "dash_insulator.json", ["dashboard_trim"]),
            (examples / "camry_door_trim.json", ["door_panel"]),
        ],
        frequencies_hz=band,
    )
    # Use the same C-2 tube specimen and 20 mm gap as the early comparison.
    cloth = corduroy_bounds(profile, gap_m=0.020, frequencies_hz=band).profiles[1]
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    settings = dict(
        SETTINGS,
        spec=spec,
        profile=cloth,
        design_band_hz=band,
        fcc=fcc,
        source_positions=[[0.81, -0.05, 0.77]],
        receiver_positions=[[1.24, 0.045, 0.86]],
    )
    forward = simulate_wave_band(shell, direction="forward", **settings)
    reverse = simulate_wave_band(shell, direction="reciprocal", **settings)
    assert forward.direction == "forward" and reverse.direction == "reciprocal"
    assert forward.native_time_step_s == reverse.native_time_step_s
    for response in (forward, reverse):
        assert response.latency_s == 0.015 and response.passband_hz == (700, 1800)
        assert set(response.boundary_fits) == set(shell.tags)
        assert all(fit.frequency_range_hz == band for fit in response.boundary_fits.values())
        assert 0 <= response.energy_fraction.item() < 1
        print(f"{response.direction} post-drive fraction {response.energy_fraction.item():.8g}")
    for rate in (16000, 48000):
        a, b = forward.at_rate(rate), reverse.at_rate(rate)
        assert a.shape == b.shape == (1, 1, round(rate * 0.080))
        relative = np.linalg.norm(a - b) / np.linalg.norm(a)
        print(f"{rate} Hz relative error {relative:.6g}")
        assert relative < 0.01
    np.testing.assert_allclose(forward.at_rate(16000), 3 * a[..., ::3], atol=1e-13, rtol=0)


@pytest.mark.parametrize("leather_fcc", [False, True], ids=["fabric-cartesian", "leather-fcc"])
def test_hybrid_rir_tensor(leather_fcc: bool) -> None:
    from cabinrir.rendering import hybrid_rir_tensors

    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    if leather_fcc:
        spec = replace(spec, interior=replace(spec.interior, seat_trim_type="leather"))
    sources = ((0.81, -0.05, 0.77), (0.855, 0.05, 0.80))
    receiver = (1.24, 0.045, 0.86)
    settings = dict(
        **SETTINGS,
        sources=[DeviceSpec(position_m=p, orientation_deg=(0, 0, 0)) for p in sources],
        receivers=[DeviceSpec(position_m=receiver, orientation_deg=(0, 0, 0))],
        occupants=True,
        seed=19,
        ppw=8,
        fcc=leather_fcc,
    )
    forwards = hybrid_rir_tensors(spec, direction="forward", all_angles=leather_fcc, **settings)
    reverses = hybrid_rir_tensors(spec, all_angles=leather_fcc, **settings)
    for rate in (16000, 48000):
        forward, reverse = forwards[rate], reverses[rate]
        for result, direction, drives in ((forward, "forward", 2), (reverse, "reciprocal", 1)):
            assert result.sample_rate_hz == rate
            assert result.rirs.shape == (2, 1, round(0.096 * rate))
            meta = result.metadata
            assert meta["direction"] == direction and meta["latency_samples"] == round(0.023 * rate)
            np.testing.assert_array_equal(meta["source_positions"], sources)
            np.testing.assert_array_equal(meta["receiver_positions"], [receiver])
            assert meta["path_counts"] == [[[1, 7, 12]], [[1, 8, 14]]]
            energy = np.asarray(meta["wave"]["energy_fraction"])
            assert energy.shape == (drives,) and np.all((0 <= energy) & (energy < 1))

        # Check both passbands above crossover stopband leakage on these two paths.
        f = np.fft.rfftfreq(forward.rirs.shape[-1], 1 / forward.sample_rate_hz)
        spectrum = np.abs(np.fft.rfft(forward.rirs))
        for low, high in ((500, 1000), (2500, 4000)):
            peak = spectrum[..., (f >= low) & (f <= high)].max(axis=-1)
            assert np.all(peak > 1e-3 * spectrum.max(axis=-1))
        error = np.linalg.norm(forward.rirs - reverse.rirs, axis=-1)
        assert np.all(error < 0.01 * np.linalg.norm(forward.rirs, axis=-1))

    if leather_fcc:
        normals = hybrid_rir_tensors(spec, **settings)
        for rate, normal in normals.items():
            forward, reverse = forwards[rate], reverses[rate]
            base = normal.metadata["wave"]["boundary_fits"]
            checked = reverse.metadata["wave"]["boundary_fits"]
            assert checked == forward.metadata["wave"]["boundary_fits"]
            assert all(fit["all_angles"] and fit["max_error"] <= 0.02 for fit in checked.values())
            changed = {
                tag for tag in checked if checked[tag]["coefficients"] != base[tag]["coefficients"]
            }
            assert changed == {"seat_leather"}
            delta = np.linalg.norm(reverse.rirs - normal.rirs, axis=-1)
            relative = delta / np.linalg.norm(normal.rirs, axis=-1)
            print("Relative change from the normal fit", relative.ravel())
            assert np.all(np.isfinite(relative) & (relative > 0))


@pytest.mark.parametrize("paired", [False, True], ids=["receiver", "both"])
def test_hybrid_cardioid_reciprocity(paired: bool) -> None:
    """Drive the source side, then the seven probes around the physical microphone."""
    from cabinrir.rendering import hybrid_rir_tensor

    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    sources = [(0.81, -0.05, 0.77)]
    if not paired:
        sources.append((0.855, 0.05, 0.80))
    settings = dict(
        **SETTINGS,
        sources=[DeviceSpec(position_m=p, orientation_deg=(0, 0, 0)) for p in sources],
        receivers=[DeviceSpec(position_m=(1.24, 0.045, 0.86), orientation_deg=(0, 0, 180))],
        source_alpha=[0.5] if paired else None,
        receiver_alpha=[0.5],
        occupants=True,
        seed=19,
        ppw=8,
        sample_rate_hz=16000,
    )
    auto = hybrid_rir_tensor(spec, **settings)
    reverse = hybrid_rir_tensor(spec, direction="reciprocal", **settings)
    for result, direction, drives in (
        (auto, "forward", 7 if paired else 2),
        (reverse, "reciprocal", 7),
    ):
        meta = result.metadata
        assert meta["direction"] == direction and meta["latency_samples"] == 368
        assert meta["path_counts"] == [[[1, 7, 12]], [[1, 8, 14]]][: len(sources)]
        assert len(meta["wave"]["energy_fraction"]) == drives
        assert meta["wave"]["gradient_endpoint"] == ("both" if paired else "receiver")
        assert np.all(np.asarray(meta["wave"]["energy_fraction"]) < 1)
    error = np.linalg.norm(auto.rirs - reverse.rirs, axis=-1) / np.linalg.norm(auto.rirs, axis=-1)
    print("Cardioid relative errors", error.ravel())
    assert np.all(error < 0.01)


def test_door_probe_clearance() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    devices = resolve_transducers(spec)
    h = 343.2 / (2000 * 12)
    sources = _probes(np.array([p.position_m for p in devices.speaker_layout]), h)
    receivers = _probes(np.array([p.position_m for p in devices.mic_array_layout]), h)
    # Drive S1's outward (-Y) probe and monitor both microphone stencils.
    # Drive M1's center and monitor all four speaker stencils, including that probe.
    settings = dict(spec=spec, ppw=12, **SETTINGS)
    a = simulate_burst(
        shell, source_positions=sources[4:5], receiver_positions=receivers, **settings
    )
    b = simulate_burst(
        shell, source_positions=sources, receiver_positions=receivers[:1], **settings
    )
    assert a.direction == "forward" and a.samples.shape[:2] == (1, 14)
    assert b.direction == "reciprocal" and b.samples.shape[:2] == (28, 1)
    reference = a.samples[0, 0]
    error = np.linalg.norm(reference - b.samples[4, 0]) / np.linalg.norm(reference)
    print(
        "Relative waveform error and final energy fractions",
        error,
        a.energy_fraction,
        b.energy_fraction,
    )
    assert error < 0.01


def test_wave_gradient_reciprocity() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    points = dict(
        source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80], [0.95, -0.03, 0.81]],
        receiver_positions=[[1.24, 0.045, 0.86]],
    )
    forward = simulate_wave_gradient(shell, spec=spec, **points, **SETTINGS)
    reverse = simulate_wave_gradient(shell, spec=spec, direction="reciprocal", **points, **SETTINGS)
    assert forward.pressure.direction == "forward" and reverse.pressure.direction == "reciprocal"
    assert forward.pressure.energy_fraction.shape == (3,)
    assert reverse.pressure.energy_fraction.shape == (7,)
    assert forward.pressure.native_time_step_s == reverse.pressure.native_time_step_s

    def relative(a: np.ndarray, b: np.ndarray) -> float:
        # Compare each physical pair separately. Combine XYZ for the vector error.
        x, y = a.reshape(3, -1), b.reshape(3, -1)
        return float(np.max(np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)))

    errors = [relative(forward.pressure.native_samples, reverse.pressure.native_samples)]
    gradients = [relative(forward.native_gradient, reverse.native_gradient)]
    for rate in (16000, 48000):
        errors.append(relative(forward.pressure.at_rate(rate), reverse.pressure.at_rate(rate)))
        gradients.append(relative(forward.gradient_at_rate(rate), reverse.gradient_at_rate(rate)))
    print(f"Relative errors at native, 16 and 48 kHz: {errors=} {gradients=}")
    for batch in (forward, reverse):
        print(batch.pressure.direction, batch.pressure.energy_fraction.max())
    assert np.all(np.array(errors + gradients) < 0.01)


def test_wave_gradient_pair_reciprocity() -> None:
    from cabinrir.rendering import first_order_wave_pair

    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    settings = dict(
        spec=spec,
        source_positions=[[0.81, -0.05, 0.77]],
        receiver_positions=[[1.24, 0.045, 0.86]],
        **SETTINGS,
    )
    forward = simulate_wave_gradient_pair(shell, **settings)
    reverse = simulate_wave_gradient_pair(shell, direction="reciprocal", **settings)
    assert forward.pressure.direction == "forward" and reverse.pressure.direction == "reciprocal"
    for field in (forward, reverse):
        assert field.pressure.energy_fraction.shape == (7,)
        print(field.pressure.direction, field.pressure.energy_fraction.max())

    def relative(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b) / np.linalg.norm(a))

    errors = [relative(forward.native_mixed_gradient, reverse.native_mixed_gradient)]
    for rate in (16000, 48000):
        for alpha in (0.0, 0.5):
            x, y = (
                first_order_wave_pair(
                    field,
                    [[1, 0, 0]],
                    [[0, -1, 0]],
                    source_alpha=alpha,
                    receiver_alpha=alpha,
                    sample_rate_hz=rate,
                ).transfer
                for field in (forward, reverse)
            )
            errors.append(relative(x, y))
    print(
        "Relative errors for mixed derivatives, then dipoles and cardioids at 16 and 48 kHz", errors
    )
    assert np.all(np.array(errors) < 0.01)


def test_all_angles_on_leather_seats() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    spec = replace(spec, interior=replace(spec.interior, seat_trim_type="leather"))
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    args = dict(
        spec=spec,
        fcc=True,
        ppw=8,
        source_positions=[[0.81, -0.05, 0.77]],
        receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
        **SETTINGS,
    )
    base = simulate_wave_band(shell, **args)
    forward = simulate_wave_band(shell, all_angles=True, **args)
    reverse = simulate_wave_band(shell, all_angles=True, direction="reciprocal", **args)
    for tag, fit in forward.boundary_fits.items():
        assert fit.all_angles and fit.max_error <= 0.02
        changed = fit.coefficients != base.boundary_fits[tag].coefficients
        assert changed == (tag == "seat_leather")
    for result in (base, forward, reverse):
        print(
            result.direction, result.boundary_fits["seat_leather"].max_error, result.energy_fraction
        )

    def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(a, axis=-1)

    for rate in (None, 16000, 48000):
        x, y, z = (
            r.native_samples if rate is None else r.at_rate(rate) for r in (base, forward, reverse)
        )
        change, reciprocal = relative(x, y), relative(y, z)
        print(rate, "change", change, "reciprocal", reciprocal)
        assert np.all(np.isfinite(change) & (change > 0))
        assert np.all(reciprocal < 0.01)
