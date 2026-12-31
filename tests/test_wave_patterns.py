"""Directional wave spectra at one physical endpoint, without an external engine."""

from dataclasses import replace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import DeviceSpec
from cabinrir.rendering import device_axis, first_order_wave
from cabinrir.rendering.wave_patterns import _first_order
from cabinrir.solvers._wave_signal import drive
from cabinrir.solvers.pffdtd_adapter import WaveBandResponse
from cabinrir.solvers.wave_gradient import WaveGradientResponse


@pytest.fixture
def field() -> WaveGradientResponse:
    dt = 0.999 / (20000 * np.sqrt(3))
    pulse = np.zeros(int(np.ceil(0.0815 / dt)))
    taps = drive(dt)
    pulse[: taps.size] = taps
    pressure = np.arange(1, 7).reshape(2, 3, 1) * pulse
    batch = WaveBandResponse(pressure, dt, "reciprocal", np.full(3, 0.05))
    g = pressure[:, :, None, :] * np.array([2.0, -3.0, 4.0])[:, None]
    return WaveGradientResponse(batch, g, "source", 0.01716)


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
