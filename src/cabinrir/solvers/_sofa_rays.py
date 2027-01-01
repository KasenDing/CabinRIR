"""SOFA source arrays with separate visible pressure and reflected ray energy."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pyroomacoustics.directivities import Directivity
from pyroomacoustics.doa import fibonacci_spherical_sampling

from ..geometry import DeviceSpec
from ..rendering import _early_signal as signal
from ..rendering.devices import _rotation
from ..rendering.direct import DirectPath
from ..rendering.early_band import Pattern
from ..rendering.sofa import SofaDirectivity
from .energy_bands import octave_centers


class RayLaunch(Directivity):
    """Cache deterministic launch weights across all scattering passes for one source."""

    is_impulse_response = False
    filter_len_ir = 1

    def __init__(
        self,
        source: DeviceSpec,
        pattern: Pattern,
        sample_rate_hz: int,
        n_rays: int,
        *,
        interpolate_magnitude: bool = False,
    ) -> None:
        self.source = source
        self.pattern = pattern
        self.rate = sample_rate_hz
        self.directions = fibonacci_spherical_sampling(n_rays).T
        self.taps = signal._bandpass(sample_rate_hz)
        centers = np.array(octave_centers(sample_rate_hz))
        self.energy = np.ones((n_rays, len(centers)))
        if pattern is None:
            return
        local = _rotation(source).apply(self.directions, inverse=True)
        if not isinstance(pattern, SofaDirectivity):
            gain = pattern.alpha + (1 - pattern.alpha) * local[:, 0]
            self.energy[:] = gain[:, None] ** 2
            return
        # Keep self.pattern unchanged for complex pressure on visible direct paths.
        gain_at = pattern.interpolated_magnitude if interpolate_magnitude else pattern.gain
        for i, bearing in enumerate(local):
            try:
                with np.errstate(over="raise", invalid="raise"):
                    power = abs(gain_at(bearing, centers)) ** 2
                if not np.all(np.isfinite(power) & (power <= np.finfo(np.float32).max)):
                    raise ValueError("energy outside float32 range")
            except (ArithmeticError, ValueError) as exc:
                raise ValueError(f"ray {i} at local XYZ {bearing.tolist()}: {exc}") from exc
            self.energy[i] = power

    def sample_rays(
        self, n_rays: int, rng: object = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if rng is not None or n_rays != len(self.directions):
            raise ValueError("expected the configured deterministic ray grid")
        return self.directions, self.energy

    def get_response(
        self,
        azimuth: ArrayLike,
        colatitude: ArrayLike | None = None,
        magnitude: bool = False,
        degrees: bool = True,
    ) -> NDArray[np.float64]:
        # The order-zero image step still determines visibility. Suppress its
        # scalar direct sound because render() handles complex pressure once.
        return np.zeros_like(azimuth, dtype=float)

    def render(
        self,
        reflected: NDArray[np.float32],
        receiver: DeviceSpec,
        visible: bool,
        c0: float,
        path_duration_s: float,
    ) -> NDArray[np.float64]:
        """Give every channel the same digital drive, including the stochastic tail."""
        result = np.convolve(reflected, self.taps)[: len(reflected)]
        if visible:
            path = DirectPath(self.source, receiver, c0=c0)
            f = signal.frequencies_hz()
            gain = 1.0 if self.pattern is None else self.pattern.gain(path.departure_xyz, f)
            direct = signal.synthesize(
                path.transfer(f, source_gain=gain),
                path.delay_s,
                path.distance_m,
                self.rate,
                path_duration_s=path_duration_s,
            )
            # The direct reference includes 1/(4πr). Return to PRA's 1/r here
            # so the caller can normalize the complete array in one place.
            result[: len(direct)] += 4 * np.pi * direct
        return result
