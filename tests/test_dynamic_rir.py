"""Offline CPU unit tests for dynamic time-varying cabin RIR rendering."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")

import numpy as np
from scipy.signal import firwin

from cabinrir.geometry import DeviceSpec
from cabinrir.rendering import (
    DynamicTrajectory,
    FirstOrderRIRBasis,
    PoseKeyframe,
    device_axis,
    estimate_fractional_delay_samples,
    first_order_basis_from_wave_gradient,
    fractional_delay_shift,
    interpolate_rir_pair,
    interpolate_rir_trajectory,
    render_dynamic_microphones,
    render_microphones,
)
from cabinrir.rendering.wave_patterns import _first_order_samples
from cabinrir.solvers.pffdtd_adapter import WaveBandResponse
from cabinrir.solvers.rir_tensor import RIRTensor
from cabinrir.solvers.wave_gradient import WaveGradientResponse


def _make_tensor(rirs: np.ndarray, rate: int = 16000) -> RIRTensor:
    s_count, r_count, _ = rirs.shape
    metadata = {
        "cabin_spec": {"fixture": "dynamic-test"},
        "material_spec": {"fixture": "dynamic-test"},
        "source_positions": [[0.7 + 0.1 * i, -0.3, 0.9] for i in range(s_count)],
        "receiver_positions": [[1.2, -0.2 + 0.2 * j, 1.1] for j in range(r_count)],
        "direction": "forward",
        "solver_version": "dynamic-fixture.v1",
        "seed": 7,
        "c0": 343.0,
        "crossover_hz": None,
    }
    return RIRTensor(rirs.astype(np.float32), rate, metadata)


def _bandlimited_pulse(length: int, delay_samples: float, rate: int = 16000) -> np.ndarray:
    """Create a causal bandlimited pulse centered at fractional sample delay_samples."""
    taps = firwin(65, [400.0, 5500.0], fs=rate, pass_zero=False)
    base = np.zeros(length, dtype=np.float64)
    center = 64
    base[center - 32 : center + 33] = taps
    return fractional_delay_shift(base, delay_samples - center)


@pytest.mark.parametrize("n_samples", [1, 17, 256, 1500])
@pytest.mark.parametrize("hop_samples", [32, 128, 256])
def test_stationary_equivalence_to_render_microphones(n_samples: int, hop_samples: int) -> None:
    """Stationary dynamic rendering must match LTI render_microphones to < 1e-6 (machine prec)."""
    rng = np.random.default_rng(42)
    rirs = rng.normal(scale=0.1, size=(2, 3, 256)).astype(np.float32)
    tensor = _make_tensor(rirs, rate=16000)
    signals = rng.normal(size=(2, n_samples))

    expected = render_microphones(tensor, signals, sample_rate_hz=16000)
    traj = DynamicTrajectory((PoseKeyframe(time_s=0.0, yaw_deg=0.0),))
    actual = render_dynamic_microphones(
        tensor,
        signals,
        traj,
        sample_rate_hz=16000,
        hop_samples=hop_samples,
    )
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)

    # Multi-keyframe stationary trajectory over multi-snapshot sequence also matches exactly.
    traj_multi = DynamicTrajectory(
        (
            PoseKeyframe(time_s=0.0, yaw_deg=15.0, snapshot_index=1.0),
            PoseKeyframe(time_s=0.5, yaw_deg=15.0, snapshot_index=1.0),
        )
    )
    assert traj_multi.is_stationary()
    other = _make_tensor(rng.normal(scale=0.1, size=(2, 3, 256)).astype(np.float32), rate=16000)
    actual_multi = render_dynamic_microphones(
        [other, tensor, other],
        signals,
        traj_multi,
        sample_rate_hz=16000,
        hop_samples=hop_samples,
    )
    np.testing.assert_allclose(actual_multi, expected, rtol=0.0, atol=1e-12)


def test_pose_keyframe_matches_device_axis_adr0002() -> None:
    """PoseKeyframe orientation convention must agree identically with devices.device_axis."""
    for roll, pitch, yaw in [(0, 0, 0), (0, 0, 90), (0, -20, 45), (15, 10, -135)]:
        kf = PoseKeyframe(time_s=0.1, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
        dev = DeviceSpec(position_m=(1.0, 0.0, 1.0), orientation_deg=(roll, pitch, yaw))
        np.testing.assert_allclose(kf.axis(), device_axis(dev), atol=1e-14)


def test_yaw_sweep_matches_analytic_cardioid_gain_curve() -> None:
    """Continuous head yaw sweep on FirstOrderRIRBasis follows exact cardioid 0.5*(1+cos(theta))."""
    rate = 16000
    taps = 64
    delay = 16
    # Bearing from source toward receiver along cabin +X => cos(yaw) * cos(pitch).
    bearing = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    pressure = np.zeros((1, 1, taps), dtype=np.float64)
    pressure[0, 0, delay] = 1.0
    dipole = np.zeros((1, 1, 3, taps), dtype=np.float64)
    for c in range(3):
        dipole[0, 0, c, delay] = bearing[c]

    basis = FirstOrderRIRBasis(
        pressure=pressure,
        dipole=dipole,
        sample_rate_hz=rate,
        endpoint="source",
        alpha=0.5,
    )

    duration_s = 1.0
    traj = DynamicTrajectory.from_yaw_sweep(0.0, 180.0, duration_s, n_keyframes=5)

    # 1. Exact interpolated impulse response amplitude at arbitrary timestamps.
    eval_times = np.linspace(0.0, duration_s, 37)
    rirs_t = interpolate_rir_trajectory(basis, traj, eval_times)
    expected_gain = 0.5 * (1.0 + np.cos(np.deg2rad(180.0 * eval_times / duration_s)))
    np.testing.assert_allclose(rirs_t[:, 0, 0, delay], expected_gain, atol=1e-13)

    # 2. Continuous dynamic rendering of a pure cosine carrier matches the cardioid envelope.
    n_samples = int(rate * duration_s)
    t_sig = np.arange(n_samples, dtype=np.float64) / rate
    carrier = np.cos(2.0 * np.pi * 1000.0 * t_sig)[None, :]
    rendered = render_dynamic_microphones(
        basis,
        carrier,
        traj,
        sample_rate_hz=rate,
        hop_samples=128,
    )
    assert rendered.shape == (1, n_samples + taps - 1)
    # Inspect local RMS envelope across interior windows (avoiding start/end edges).
    win = 256
    centers = np.arange(512, n_samples - 512, 512)
    measured_env = np.array(
        [
            np.sqrt(2.0 * np.mean(rendered[0, c + delay - win // 2 : c + delay + win // 2] ** 2))
            for c in centers
        ]
    )
    analytic_env = 0.5 * (1.0 + np.cos(np.deg2rad(180.0 * (centers / rate) / duration_s)))
    np.testing.assert_allclose(measured_env, analytic_env, atol=0.015)


def test_first_order_basis_from_wave_gradient_matches_wave_patterns() -> None:
    """FirstOrderRIRBasis converted from WaveGradientResponse matches _first_order_samples."""
    dt = 1.0 / 32000.0
    n_native = 3200
    rng = np.random.default_rng(123)
    native_p = rng.normal(scale=0.05, size=(2, 2, n_native))
    native_g = rng.normal(scale=0.05, size=(2, 2, 3, n_native))
    wb = WaveBandResponse(
        native_samples=native_p,
        native_time_step_s=dt,
        direction="forward",
        energy_fraction=np.ones(2),
    )
    grad = WaveGradientResponse(
        pressure=wb, native_gradient=native_g, endpoint="source", step_m=0.02
    )

    basis = first_order_basis_from_wave_gradient(grad, sample_rate_hz=16000, alpha=0.5)
    kf = PoseKeyframe(time_s=0.0, yaw_deg=35.0, pitch_deg=-10.0)
    axis = kf.axis()
    actual = basis.synthesize(axis)
    expected = _first_order_samples(
        grad,
        np.tile(axis, (2, 1)),
        np.full(2, 0.5),
        16000,
    )
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_delay_aligned_translation_avoids_double_peak_comb_artifacts() -> None:
    """Delay-aligned interpolation eliminates double impulses & comb notches on translation."""
    rate = 16000
    length = 512
    tau0, tau1 = 120.0, 132.4  # +12.4 sample physical translation (~0.266 m at 16 kHz)
    h0 = _bandlimited_pulse(length, tau0, rate=rate)
    h1 = _bandlimited_pulse(length, tau1, rate=rate)

    est_delta = estimate_fractional_delay_samples(h0, h1)
    assert abs(est_delta - (tau1 - tau0)) < 0.02

    mid_aligned = interpolate_rir_pair(h0, h1, 0.5, delay_aligned=True)
    mid_naive = interpolate_rir_pair(h0, h1, 0.5, delay_aligned=False)
    expected_mid = _bandlimited_pulse(length, 0.5 * (tau0 + tau1), rate=rate)

    # 1. Delay-aligned midpoint matches the true physical midpoint impulse closely.
    rel_err_aligned = np.linalg.norm(mid_aligned - expected_mid) / np.linalg.norm(expected_mid)
    rel_err_naive = np.linalg.norm(mid_naive - expected_mid) / np.linalg.norm(expected_mid)
    assert rel_err_aligned < 0.02
    assert rel_err_naive > 0.90

    # 2. Delay-aligned midpoint preserves pulse energy; naive blend loses ~50% energy.
    e_ref = float(np.dot(expected_mid, expected_mid))
    assert abs(float(np.dot(mid_aligned, mid_aligned)) / e_ref - 1.0) < 0.02
    assert float(np.dot(mid_naive, mid_naive)) / e_ref < 0.65

    # 3. Spectral deviation vs true midpoint in passband (600-4500 Hz): naive suffers comb notches.
    freqs = np.fft.rfftfreq(2048, 1.0 / rate)
    band = (freqs >= 600.0) & (freqs <= 4500.0)
    mag_expected_db = 20.0 * np.log10(np.abs(np.fft.rfft(expected_mid, n=2048)[band]) + 1e-12)
    mag_aligned_db = 20.0 * np.log10(np.abs(np.fft.rfft(mid_aligned, n=2048)[band]) + 1e-12)
    mag_naive_db = 20.0 * np.log10(np.abs(np.fft.rfft(mid_naive, n=2048)[band]) + 1e-12)
    aligned_err_db = float(np.max(np.abs(mag_aligned_db - mag_expected_db)))
    naive_notch_db = float(np.max(np.abs(mag_naive_db - mag_expected_db)))
    assert aligned_err_db < 0.25
    assert naive_notch_db > 15.0


def test_delay_aligned_multichannel_and_opposite_polarity() -> None:
    """Per-channel independent shift handles opposite-sign translations and dipole flips."""
    length = 512
    # Channel (0, 0): moves further (+8.3 samples); Channel (0, 1): moves closer (-6.7 samples).
    # Channel (1, 0): opposite polarity at identical delay (dipole null crossing).
    h_a = np.zeros((2, 2, length), dtype=np.float64)
    h_b = np.zeros((2, 2, length), dtype=np.float64)

    h_a[0, 0] = _bandlimited_pulse(length, 120.0)
    h_b[0, 0] = _bandlimited_pulse(length, 128.3)

    h_a[0, 1] = _bandlimited_pulse(length, 140.0)
    h_b[0, 1] = _bandlimited_pulse(length, 133.3)

    pulse = _bandlimited_pulse(length, 110.0)
    h_a[1, 0] = pulse
    h_b[1, 0] = -pulse

    h_a[1, 1] = 0.0  # Silent channel must remain strictly zero.
    h_b[1, 1] = 0.0

    mid = interpolate_rir_pair(h_a, h_b, 0.5, delay_aligned=True)
    assert np.argmax(np.abs(mid[0, 0])) == 124
    assert np.argmax(np.abs(mid[0, 1])) == 137
    # Opposite-polarity same-delay channels cancel cleanly at weight=0.5.
    assert np.max(np.abs(mid[1, 0])) < 1e-10
    np.testing.assert_array_equal(mid[1, 1], 0.0)


def test_causality_and_determinism() -> None:
    """Rendered output must be strictly causal and bit-identical across repeated calls."""
    rate = 16000
    taps = 256
    snap0 = np.zeros((2, 2, taps), dtype=np.float64)
    snap1 = np.zeros((2, 2, taps), dtype=np.float64)
    snap0[:, :, 20:] = np.random.default_rng(1).normal(scale=0.05, size=(2, 2, taps - 20))
    snap1[:, :, 25:] = np.random.default_rng(2).normal(scale=0.05, size=(2, 2, taps - 25))

    n_samples = 1024
    onset = 300
    signals = np.zeros((2, n_samples), dtype=np.float64)
    signals[:, onset:] = np.random.default_rng(3).normal(size=(2, n_samples - onset))

    traj = DynamicTrajectory.from_translation(
        (0.5, -0.3, 0.8),
        (0.8, 0.1, 0.9),
        duration_s=n_samples / rate,
    )
    out1 = render_dynamic_microphones(
        np.stack([snap0, snap1]),
        signals,
        traj,
        sample_rate_hz=rate,
        hop_samples=128,
        delay_aligned=False,
    )
    out2 = render_dynamic_microphones(
        np.stack([snap0, snap1]),
        signals,
        traj,
        sample_rate_hz=rate,
        hop_samples=128,
        delay_aligned=False,
    )
    # Bit-exact determinism.
    np.testing.assert_array_equal(out1, out2)
    # Strict causality: zero output before onset + minimum RIR delay (20 samples).
    np.testing.assert_allclose(out1[:, : onset + 20], 0.0, atol=1e-14)

    # Also check strict causality with delay_aligned=True (zero before onset).
    out_aligned = render_dynamic_microphones(
        np.stack([snap0, snap1]),
        signals,
        traj,
        sample_rate_hz=rate,
        hop_samples=128,
        delay_aligned=True,
    )
    np.testing.assert_allclose(out_aligned[:, :onset], 0.0, atol=1e-14)


def test_shortest_arc_yaw_wraparound_and_spatial_polyline_and_cubic() -> None:
    """Verify shortest-arc yaw interpolation across +-180 deg, polyline projection, and cubic."""
    # Shortest-arc yaw from -170 to +170 passes through +-180 (local -X), not 0 (+X).
    traj_wrap = DynamicTrajectory(
        (
            PoseKeyframe(time_s=0.0, yaw_deg=-170.0),
            PoseKeyframe(time_s=1.0, yaw_deg=170.0),
        )
    )
    ev = traj_wrap.evaluate([0.5])
    np.testing.assert_allclose(ev.axes[0], [-1.0, 0.0, 0.0], atol=1e-13)

    # Spatial polyline projection onto snapshot_positions_m.
    snaps = np.zeros((3, 1, 1, 32), dtype=np.float64)
    snaps[0, 0, 0, 5] = 1.0
    snaps[1, 0, 0, 5] = 2.0
    snaps[2, 0, 0, 5] = 4.0
    snap_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    traj_pos = DynamicTrajectory(
        (
            PoseKeyframe(time_s=0.0, position_m=(0.0, 0.0, 0.0)),
            PoseKeyframe(time_s=1.0, position_m=(1.0, 0.0, 0.0)),
            PoseKeyframe(time_s=2.0, position_m=(1.0, 1.0, 0.0)),
        )
    )
    interp = interpolate_rir_trajectory(
        snaps,
        traj_pos,
        [0.0, 0.5, 1.0, 1.5, 2.0],
        snapshot_positions_m=snap_pos,
        delay_aligned=False,
    )
    np.testing.assert_allclose(interp[:, 0, 0, 5], [1.0, 1.5, 2.0, 3.0, 4.0], atol=1e-13)

    # Yaw snapshot table lookup with unsorted grid.
    yaw_interp = interpolate_rir_trajectory(
        snaps,
        DynamicTrajectory.from_yaw_sweep(-30.0, 30.0, 1.0),
        [0.0, 0.25, 0.5, 0.75, 1.0],
        snapshot_yaws_deg=[30.0, -30.0, 0.0],
        delay_aligned=False,
    )
    # At -30 -> snap 1 (2.0), at 0 -> snap 2 (4.0), at +30 -> snap 0 (1.0).
    np.testing.assert_allclose(yaw_interp[:, 0, 0, 5], [2.0, 3.0, 4.0, 2.5, 1.0], atol=1e-13)

    # Cubic spline interpolation over >= 3 keyframes.
    traj_cubic = DynamicTrajectory(
        (
            PoseKeyframe(time_s=0.0, yaw_deg=0.0),
            PoseKeyframe(time_s=0.5, yaw_deg=45.0),
            PoseKeyframe(time_s=1.0, yaw_deg=90.0),
        ),
        interpolation="cubic",
    )
    np.testing.assert_allclose(traj_cubic.evaluate([0.0, 0.5, 1.0]).yaw_deg, [0.0, 45.0, 90.0])


def test_active_channels_and_input_validation() -> None:
    """Only active_channels rotate in FirstOrderRIRBasis; invalid inputs raise ValueError."""
    p = np.zeros((2, 1, 16), dtype=np.float64)
    p[:, 0, 4] = 1.0
    d = np.zeros((2, 1, 3, 16), dtype=np.float64)
    d[:, 0, 0, 4] = 1.0  # +X bearing

    basis = FirstOrderRIRBasis(
        pressure=p,
        dipole=d,
        sample_rate_hz=16000,
        endpoint="source",
        alpha=0.5,
        active_channels=(0,),
    )
    # Rotate active source 0 to -X (yaw=180 -> cardioid null 0.0); source 1 stays at +X (1.0).
    rirs = basis.synthesize([-1.0, 0.0, 0.0])
    np.testing.assert_allclose(rirs[0, 0, 4], 0.0, atol=1e-14)
    np.testing.assert_allclose(rirs[1, 0, 4], 1.0, atol=1e-14)

    with pytest.raises(ValueError, match="nonnegative"):
        PoseKeyframe(time_s=-0.1)
    with pytest.raises(ValueError, match="strictly increasing"):
        DynamicTrajectory((PoseKeyframe(time_s=0.5), PoseKeyframe(time_s=0.5)))
    with pytest.raises(ValueError, match="position_m"):
        DynamicTrajectory(
            (PoseKeyframe(time_s=0.0, position_m=(0, 0, 0)), PoseKeyframe(time_s=1.0))
        )
    with pytest.raises(ValueError, match="weight"):
        interpolate_rir_pair(np.ones(8), np.ones(8), 1.5)
    with pytest.raises(ValueError, match="sample_rate_hz"):
        render_dynamic_microphones(
            _make_tensor(np.ones((1, 1, 16), dtype=np.float32), rate=16000),
            np.ones((1, 32)),
            DynamicTrajectory((PoseKeyframe(time_s=0.0),)),
            sample_rate_hz=48000,
        )
