"""Directional wave responses at one or both endpoints, without an external engine."""

from dataclasses import replace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import DeviceSpec
from cabinrir.rendering import device_axis, first_order_wave, first_order_wave_pair
from cabinrir.rendering.wave_patterns import _first_order, _first_order_samples
from cabinrir.solvers._wave_signal import drive
from cabinrir.solvers.pffdtd_adapter import WaveBandResponse
from cabinrir.solvers.wave_gradient import WaveGradientPair, WaveGradientResponse


def _pulse_field(ppw: int) -> WaveGradientResponse:
    dt = 0.999 / (2000 * ppw * np.sqrt(3))
    pulse = np.zeros(int(np.ceil(0.0815 / dt)))
    taps = drive(dt)
    pulse[: taps.size] = taps
    pressure = np.arange(1, 7).reshape(2, 3, 1) * pulse
    batch = WaveBandResponse(pressure, dt, "reciprocal", np.full(3, 0.05))
    g = pressure[:, :, None, :] * np.array([2.0, -3.0, 4.0])[:, None]
    return WaveGradientResponse(batch, g, "source", 343.2 / (2000 * ppw))


@pytest.fixture
def field() -> WaveGradientResponse:
    return _pulse_field(10)


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize(("ppw", "rtol"), [(8, 7e-5), (10, 2e-5), (12, 7e-6)])
def test_first_order_samples(rate: int, ppw: int, rtol: float) -> None:
    # A complete zero-mean pulse lets us check the complex 1/(ik) response at every Hz.
    field = _pulse_field(ppw)
    pressure = np.fft.rfft(field.pressure.at_rate(rate), n=rate)[..., 400:1801]
    ik = 2j * np.pi * np.arange(400, 1801) / 343.2
    for endpoint, axes, weights, projection in (
        ("source", [[1, 0, 0], [0, 0.6, -0.8]], [0.0, 0.5], [2, -5]),
        ("receiver", [[0, 0, -1], [0, -1, 0], [1, 0, 0]], [0.0, 0.25, 1.0], [-4, 3, 2]),
    ):
        alpha = np.array(weights)
        samples = _first_order_samples(
            replace(field, endpoint=endpoint), np.array(axes, dtype=float), alpha, rate
        )
        assert samples.shape == (2, 3, round(0.080 * rate))
        gain = alpha[:, None] + ((1 - alpha) * projection)[:, None] / ik
        expected = pressure * (gain[:, None] if endpoint == "source" else gain)
        actual = np.fft.rfft(samples, n=rate)[..., 400:1801]
        np.testing.assert_allclose(actual, expected, rtol=rtol)


def test_late_gradient_does_not_wrap(field: WaveGradientResponse) -> None:
    # A late impulse leaves a nonzero integral at the end of the finite record.
    gradient = np.zeros_like(field.native_gradient)
    gradient[..., 0, round(0.078 / field.pressure.native_time_step_s)] = 1
    late = replace(field, native_gradient=gradient)
    axes = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    dipoles = _first_order_samples(late, axes, np.zeros(2), 16000)
    assert not dipoles[..., : round(0.076 * 16000)].any()  # Allow 1.5 ms resampler lookahead.
    assert dipoles[0, 0, -1] > 0
    np.testing.assert_array_equal(dipoles[0], -dipoles[1])


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("endpoint", ["source", "receiver"])
def test_first_order_batch(field: WaveGradientResponse, rate: int, endpoint: str) -> None:
    field = replace(field, endpoint=endpoint)
    axes = np.eye(3)[: 2 if endpoint == "source" else 3]
    response = first_order_wave(field, axes, sample_rate_hz=rate)
    f = np.arange(400, 1801, 12.5)
    np.testing.assert_allclose(response.frequencies_hz, f, rtol=1e-14)
    assert response.transfer.shape == (2, 3, 113) and response.latency_s == 0.015
    factor = (
        np.array([2, -3])[:, None, None] if endpoint == "source" else np.array([2, -3, 4])[:, None]
    )
    omni = np.fft.rfft(field.pressure.at_rate(rate))[..., 32:145]
    expected = 0.5 * omni * (1 + factor * 343.2 / (2j * np.pi * f))
    np.testing.assert_allclose(response.transfer, expected, rtol=1e-12)
    opposite = first_order_wave(field, -axes, sample_rate_hz=rate)
    np.testing.assert_allclose(response.transfer + opposite.transfer, omni, atol=1e-13)
    np.testing.assert_array_equal(
        first_order_wave(field, axes, alpha=1, sample_rate_hz=rate).transfer, omni
    )


def test_spherical_rear_lobe_and_far_field_null() -> None:
    # At the receiver the wave travels along +X. Its bearing is -X.
    device = DeviceSpec(position_m=(1.1, -0.5, 1.0), orientation_deg=(0, 0, 0))
    rear = device_axis(device)[None]
    front = device_axis(replace(device, orientation_deg=(40, 0, 180)))[None]
    up = device_axis(replace(device, orientation_deg=(0, -90, 0)))[None]
    np.testing.assert_allclose(up, [[0, 0, 1]], atol=1e-14)
    f = np.array([400.0, 1800.0])
    k = 2 * np.pi * f / 343.2
    r = 0.09
    p = (np.exp(-1j * k * r) / (4 * np.pi * r))[None, None]
    g = np.zeros((1, 1, 3, 2), dtype=np.complex128)
    g[..., 0, :] = -(1 / r + 1j * k) * p
    actual = _first_order(p, g, f, rear, "receiver", 0.5)
    np.testing.assert_allclose(actual / p, (1j / (2 * k * r))[None, None])
    np.testing.assert_allclose(_first_order(p, g, f, up, "receiver", 0), 0, atol=1e-15)
    g[..., 0, :] = -1j * k * p  # Plane wave at the same point.
    np.testing.assert_allclose(_first_order(p, g, f, rear, "receiver", 0.5), 0, atol=1e-15)
    np.testing.assert_allclose(_first_order(p, g, f, front, "receiver", 0.5), p)


def test_pattern_inputs(field: WaveGradientResponse) -> None:
    axes = np.eye(3)[:2]
    for bad in (np.eye(3), axes[0], 2 * axes, [[1, 0, False]] * 2, axes * np.nan):
        with pytest.raises(ValueError):
            first_order_wave(field, bad)
    for alpha in (1.1, -0.1, [0.5], np.inf, False, "omni"):
        with pytest.raises(ValueError):
            first_order_wave(field, axes, alpha=alpha)
    with pytest.raises(ValueError, match="sample_rate_hz"):
        first_order_wave(field, axes, sample_rate_hz=44100)
    with pytest.raises(ValueError, match="matching"):
        first_order_wave(replace(field, native_gradient=field.native_gradient[:, :1]), axes)
    field.native_gradient[0, 0, 1, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        first_order_wave(field, axes)


@pytest.fixture
def pair(field: WaveGradientResponse) -> WaveGradientPair:
    p = field.pressure.native_samples
    receiver = p[:, :, None, :] * np.array([-1.0, 0.0, 2.0])[:, None]
    mixed = p[:, :, None, None, :] * np.arange(1, 10).reshape(3, 3, 1)
    return WaveGradientPair(field.pressure, field.native_gradient, receiver, mixed, field.step_m)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_rotate_both_endpoints(pair: WaveGradientPair, rate: int) -> None:
    source = np.array([[1, 0, 0], [0, 0.6, -0.8]])
    receiver = np.eye(3)
    result = first_order_wave_pair(
        pair, source, receiver, source_alpha=0.25, receiver_alpha=0.75, sample_rate_hz=rate
    )
    f = np.arange(400, 1801, 12.5)
    np.testing.assert_allclose(result.frequencies_hz, f, rtol=1e-14)
    assert result.transfer.shape == (2, 3, 113) and result.latency_s == 0.015
    ik = 2j * np.pi * f / 343.2
    pressure = np.fft.rfft(pair.pressure.at_rate(rate))[..., 32:145]
    gs = np.array([2, -5])[:, None, None]
    gr = np.array([-1, 0, 2])[:, None]
    cross = np.array([[1, 2, 3], [-3.2, -3.4, -3.6]])[..., None]
    expected = pressure * (3 + (9 * gs + gr) / ik + 3 * cross / ik**2) / 16
    np.testing.assert_allclose(result.transfer, expected, atol=1e-13)

    # Opposite cardioids at one end sum to a single directional endpoint.
    front = first_order_wave_pair(pair, source, receiver, sample_rate_hz=rate).transfer
    for endpoint, axes, gradient, opposite in (
        ("source", source, pair.native_source_gradient, (source, -receiver)),
        ("receiver", receiver, pair.native_receiver_gradient, (-source, receiver)),
    ):
        single = WaveGradientResponse(pair.pressure, gradient, endpoint, pair.step_m)
        reference = first_order_wave(single, axes, sample_rate_hz=rate).transfer
        back = first_order_wave_pair(pair, *opposite, sample_rate_hz=rate).transfer
        np.testing.assert_allclose(front + back, reference, atol=1e-13)
    omni = first_order_wave_pair(
        pair, source, receiver, source_alpha=1, receiver_alpha=1, sample_rate_hz=rate
    )
    np.testing.assert_array_equal(omni.transfer, pressure)


def test_pair_inputs(field: WaveGradientResponse, pair: WaveGradientPair) -> None:
    s, r = np.eye(3)[:2], np.eye(3)
    with pytest.raises(ValueError, match="mixed"):
        first_order_wave_pair(field, s, r)
    for bad_s, bad_r in ((r, s), (s * 2, r), (s, r * np.nan)):
        with pytest.raises(ValueError):
            first_order_wave_pair(pair, bad_s, bad_r)
    for bad in (dict(source_alpha=True), dict(receiver_alpha=1.1), dict(sample_rate_hz=44100)):
        with pytest.raises(ValueError):
            first_order_wave_pair(pair, s, r, **bad)
    with pytest.raises(ValueError, match="matching"):
        first_order_wave_pair(
            replace(pair, native_mixed_gradient=pair.native_source_gradient), s, r
        )
    pair.native_mixed_gradient[0, 0, 1, 2, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        first_order_wave_pair(pair, s, r)
