"""Linear time-varying (LTV) cabin RIR interpolation and dynamic microphone rendering.

Supports continuous talker head yaw/pitch sweeps, handheld device translations,
first-order pressure + gradient directional bases, and physical delay-aligned
snapshot interpolation using exact-identity Hann overlap-add convolution.

Strictly linear acoustic path rendering only; nonlinear playback distortion and
background driving noise belong in ``cabinrir.augmentation``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import irfft, next_fast_len, rfft
from scipy.interpolate import CubicSpline
from scipy.signal.windows import hann
from scipy.spatial.transform import Rotation

from ..solvers._arrays import finite_numbers
from ..solvers.rir_tensor import RIRTensor
from ..solvers.wave_gradient import Endpoint, WaveGradientResponse
from .wave_patterns import _integrate, _resample_for_pressure

InterpolationKind = Literal["linear", "cubic"]


def _scalar_float(value: object, name: str) -> float:
    arr = finite_numbers(value, name)
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a finite scalar")
    return float(arr)


def _orientation_axis(roll_deg: float, pitch_deg: float, yaw_deg: float) -> NDArray[np.float64]:
    """Return local +X unit vector in the ADR-0002 right-handed cabin frame."""
    rot = Rotation.from_euler("xyz", (roll_deg, pitch_deg, yaw_deg), degrees=True)
    axis = np.asarray(rot.apply([1.0, 0.0, 0.0]), dtype=np.float64)
    return axis / float(np.linalg.norm(axis))


def _unwrap_deg(angles_deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """Unwrap degree sequence along shortest angular arcs."""
    return np.rad2deg(np.unwrap(np.deg2rad(angles_deg)))


@dataclass(frozen=True)
class PoseKeyframe:
    """Single timestamped acoustic pose keyframe in the ADR-0002 cabin frame.

    Parameters
    ----------
    time_s:
        Keyframe timestamp in seconds (finite, >= 0).
    position_m:
        Optional cabin-frame XYZ coordinates in meters.
    yaw_deg:
        Rotation about cabin +Z in degrees (matching ``DeviceSpec.orientation_deg[2]``).
    pitch_deg:
        Rotation about cabin +Y in degrees (matching ``DeviceSpec.orientation_deg[1]``).
    roll_deg:
        Rotation about cabin +X in degrees (matching ``DeviceSpec.orientation_deg[0]``).
    snapshot_index:
        Optional continuous index into an ordered RIR snapshot bank.
    """

    time_s: float
    position_m: tuple[float, float, float] | None = None
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    snapshot_index: float | None = None

    def __post_init__(self) -> None:
        t = _scalar_float(self.time_s, "time_s")
        if t < 0.0:
            raise ValueError("time_s must be nonnegative")
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "yaw_deg", _scalar_float(self.yaw_deg, "yaw_deg"))
        object.__setattr__(self, "pitch_deg", _scalar_float(self.pitch_deg, "pitch_deg"))
        object.__setattr__(self, "roll_deg", _scalar_float(self.roll_deg, "roll_deg"))

        if self.position_m is not None:
            pos = finite_numbers(self.position_m, "position_m")
            if pos.shape != (3,):
                raise ValueError("position_m must be an XYZ triple in meters")
            object.__setattr__(self, "position_m", (float(pos[0]), float(pos[1]), float(pos[2])))

        if self.snapshot_index is not None:
            idx = _scalar_float(self.snapshot_index, "snapshot_index")
            if idx < 0.0:
                raise ValueError("snapshot_index must be nonnegative")
            object.__setattr__(self, "snapshot_index", idx)

    @property
    def orientation_deg(self) -> tuple[float, float, float]:
        """Return (roll, pitch, yaw) in degrees, matching ``DeviceSpec.orientation_deg``."""
        return (self.roll_deg, self.pitch_deg, self.yaw_deg)

    def axis(self) -> NDArray[np.float64]:
        """Return the local +X unit bearing vector in cabin coordinates."""
        return _orientation_axis(self.roll_deg, self.pitch_deg, self.yaw_deg)


@dataclass(frozen=True)
class EvaluatedTrajectory:
    """Interpolated trajectory samples at requested timestamps."""

    times_s: NDArray[np.float64]
    yaw_deg: NDArray[np.float64]
    pitch_deg: NDArray[np.float64]
    roll_deg: NDArray[np.float64]
    axes: NDArray[np.float64]
    positions_m: NDArray[np.float64] | None
    snapshot_indices: NDArray[np.float64] | None


@dataclass(frozen=True)
class DynamicTrajectory:
    """Continuous pose trajectory defined by timestamped keyframes.

    Outside ``[keyframes[0].time_s, keyframes[-1].time_s]``, poses are clamped
    to the boundary keyframes so rendering remains well-defined over arbitrary
    signal durations and reverberation tails.
    """

    keyframes: tuple[PoseKeyframe, ...]
    interpolation: InterpolationKind = "linear"

    def __post_init__(self) -> None:
        if not isinstance(self.keyframes, Sequence) or not self.keyframes:
            raise ValueError("keyframes must be a nonempty sequence of PoseKeyframe")
        frames = tuple(self.keyframes)
        if any(not isinstance(kf, PoseKeyframe) for kf in frames):
            raise ValueError("all entries in keyframes must be PoseKeyframe instances")
        times = [kf.time_s for kf in frames]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("keyframe timestamps must be strictly increasing")
        has_pos = [kf.position_m is not None for kf in frames]
        if any(has_pos) and not all(has_pos):
            raise ValueError("either all keyframes or no keyframes must specify position_m")
        has_idx = [kf.snapshot_index is not None for kf in frames]
        if any(has_idx) and not all(has_idx):
            raise ValueError("either all keyframes or no keyframes must specify snapshot_index")
        if self.interpolation not in ("linear", "cubic"):
            raise ValueError("interpolation must be 'linear' or 'cubic'")
        object.__setattr__(self, "keyframes", frames)

    @classmethod
    def from_yaw_sweep(
        cls,
        start_deg: float,
        end_deg: float,
        duration_s: float,
        *,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        n_keyframes: int = 2,
        position_m: tuple[float, float, float] | None = None,
        interpolation: InterpolationKind = "linear",
    ) -> DynamicTrajectory:
        """Build a constant-rate talker head or device yaw sweep trajectory."""
        dur = _scalar_float(duration_s, "duration_s")
        if dur < 0.0:
            raise ValueError("duration_s must be nonnegative")
        if type(n_keyframes) is not int or n_keyframes < 2:
            raise ValueError("n_keyframes must be an integer >= 2")
        if dur == 0.0:
            return cls(
                (
                    PoseKeyframe(
                        time_s=0.0,
                        position_m=position_m,
                        yaw_deg=start_deg,
                        pitch_deg=pitch_deg,
                        roll_deg=roll_deg,
                    ),
                ),
                interpolation=interpolation,
            )
        times = np.linspace(0.0, dur, n_keyframes)
        yaws = np.linspace(float(start_deg), float(end_deg), n_keyframes)
        frames = tuple(
            PoseKeyframe(
                time_s=float(t),
                position_m=position_m,
                yaw_deg=float(y),
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
            )
            for t, y in zip(times, yaws, strict=True)
        )
        return cls(frames, interpolation=interpolation)

    @classmethod
    def from_translation(
        cls,
        start_m: ArrayLike,
        end_m: ArrayLike,
        duration_s: float,
        *,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        n_keyframes: int = 2,
        interpolation: InterpolationKind = "linear",
    ) -> DynamicTrajectory:
        """Build a smooth linear translation trajectory (e.g. handheld smartphone)."""
        dur = _scalar_float(duration_s, "duration_s")
        if dur < 0.0:
            raise ValueError("duration_s must be nonnegative")
        if type(n_keyframes) is not int or n_keyframes < 2:
            raise ValueError("n_keyframes must be an integer >= 2")
        p0 = finite_numbers(start_m, "start_m")
        p1 = finite_numbers(end_m, "end_m")
        if p0.shape != (3,) or p1.shape != (3,):
            raise ValueError("start_m and end_m must be XYZ triples in meters")
        if dur == 0.0:
            return cls(
                (
                    PoseKeyframe(
                        time_s=0.0,
                        position_m=(float(p0[0]), float(p0[1]), float(p0[2])),
                        yaw_deg=yaw_deg,
                        pitch_deg=pitch_deg,
                        roll_deg=roll_deg,
                    ),
                ),
                interpolation=interpolation,
            )
        times = np.linspace(0.0, dur, n_keyframes)
        fracs = np.linspace(0.0, 1.0, n_keyframes)
        frames = tuple(
            PoseKeyframe(
                time_s=float(t),
                position_m=tuple(float(v) for v in (p0 + f * (p1 - p0))),
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                roll_deg=roll_deg,
            )
            for t, f in zip(times, fracs, strict=True)
        )
        return cls(frames, interpolation=interpolation)

    def is_stationary(self, *, atol: float = 1e-12) -> bool:
        """Return True when all keyframes represent the exact same pose."""
        if len(self.keyframes) == 1:
            return True
        ref = self.keyframes[0]
        ref_axis = ref.axis()
        for kf in self.keyframes[1:]:
            if not np.allclose(kf.axis(), ref_axis, rtol=0.0, atol=atol):
                return False
            if ref.position_m is not None and kf.position_m is not None:
                if not np.allclose(kf.position_m, ref.position_m, rtol=0.0, atol=atol):
                    return False
            if ref.snapshot_index is not None and kf.snapshot_index is not None:
                if abs(kf.snapshot_index - ref.snapshot_index) > atol:
                    return False
        return True

    def _interp_1d(
        self, t_keys: NDArray[np.float64], values: NDArray[np.float64], t_eval: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        t_clamped = np.clip(t_eval, t_keys[0], t_keys[-1])
        if len(t_keys) == 1:
            return np.full(t_eval.shape, float(values[0]), dtype=np.float64)
        if self.interpolation == "cubic" and len(t_keys) >= 3:
            spline = CubicSpline(t_keys, values, bc_type="natural")
            return np.asarray(spline(t_clamped), dtype=np.float64)
        return np.interp(t_clamped, t_keys, values)

    def evaluate(self, times_s: ArrayLike) -> EvaluatedTrajectory:
        """Evaluate continuous pose parameters at 1D timestamps in seconds."""
        t = finite_numbers(times_s, "times_s")
        if t.ndim != 1 or not t.size:
            raise ValueError("times_s must be a nonempty 1D array of finite times in seconds")
        if np.any(t < 0.0):
            raise ValueError("times_s must be nonnegative")

        t_keys = np.array([kf.time_s for kf in self.keyframes], dtype=np.float64)
        yaws_u = _unwrap_deg(np.array([kf.yaw_deg for kf in self.keyframes], dtype=np.float64))
        pitches_u = _unwrap_deg(np.array([kf.pitch_deg for kf in self.keyframes], dtype=np.float64))
        rolls_u = _unwrap_deg(np.array([kf.roll_deg for kf in self.keyframes], dtype=np.float64))

        yaw = self._interp_1d(t_keys, yaws_u, t)
        pitch = self._interp_1d(t_keys, pitches_u, t)
        roll = self._interp_1d(t_keys, rolls_u, t)

        axes = np.stack(
            [_orientation_axis(r, p, y) for r, p, y in zip(roll, pitch, yaw, strict=True)],
            axis=0,
        )

        positions_m: NDArray[np.float64] | None = None
        if self.keyframes[0].position_m is not None:
            pos_keys = np.array([kf.position_m for kf in self.keyframes], dtype=np.float64)
            positions_m = np.column_stack(
                [self._interp_1d(t_keys, pos_keys[:, axis], t) for axis in range(3)]
            )

        snapshot_indices: NDArray[np.float64] | None = None
        if self.keyframes[0].snapshot_index is not None:
            idx_keys = np.array([kf.snapshot_index for kf in self.keyframes], dtype=np.float64)
            snapshot_indices = self._interp_1d(t_keys, idx_keys, t)

        return EvaluatedTrajectory(
            times_s=t,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            axes=axes,
            positions_m=positions_m,
            snapshot_indices=snapshot_indices,
        )


@dataclass(frozen=True, eq=False)
class FirstOrderRIRBasis:
    """Time-domain pressure + first-order dipole basis for continuous directional rotation.

    For a unit orientation axis ``q`` in cabin coordinates and pressure weight
    ``alpha in [0, 1]``, the instantaneous directional impulse response is:

        h(q) = alpha * pressure + (1 - alpha) * sum_c q[c] * dipole[..., c, :]

    where ``dipole`` corresponds to the time-domain integrated spatial pressure
    gradient ``1/(i*k) * grad(P)`` from ``cabinrir.rendering.wave_patterns``.
    """

    pressure: NDArray[np.float64]
    dipole: NDArray[np.float64]
    sample_rate_hz: int
    endpoint: Endpoint = "source"
    alpha: float | NDArray[np.float64] = 0.5
    active_channels: tuple[int, ...] | None = None
    reference_axes: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        if type(self.sample_rate_hz) is not int or self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be a positive integer")
        if self.endpoint not in ("source", "receiver"):
            raise ValueError("endpoint must be 'source' or 'receiver'")
        p = finite_numbers(self.pressure, "pressure")
        d = finite_numbers(self.dipole, "dipole")
        if p.ndim != 3 or not p.size:
            raise ValueError("pressure must have nonempty shape [sources, receivers, samples]")
        if d.shape != (p.shape[0], p.shape[1], 3, p.shape[2]):
            raise ValueError("dipole must have shape [sources, receivers, 3, samples]")

        count = p.shape[0] if self.endpoint == "source" else p.shape[1]
        alpha_arr = finite_numbers(self.alpha, "alpha")
        if alpha_arr.ndim == 0:
            alpha_vec = np.full(count, float(alpha_arr), dtype=np.float64)
        elif alpha_arr.shape == (count,):
            alpha_vec = alpha_arr.astype(np.float64)
        else:
            raise ValueError(f"alpha must be a scalar or vector of length {count}")
        if np.any((alpha_vec < 0.0) | (alpha_vec > 1.0)):
            raise ValueError("alpha weights must lie in [0, 1]")

        if self.active_channels is None:
            active = tuple(range(count))
        else:
            active = tuple(int(i) for i in self.active_channels)
            if not active or len(set(active)) != len(active):
                raise ValueError("active_channels must contain distinct channel indices")
            if any(i < 0 or i >= count for i in active):
                raise ValueError(f"active_channels indices must be in [0, {count - 1}]")

        if self.reference_axes is None:
            ref = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float64), (count, 1))
        else:
            ref = finite_numbers(self.reference_axes, "reference_axes")
            if ref.shape != (count, 3) or not np.allclose(
                np.linalg.norm(ref, axis=1), 1.0, rtol=0.0, atol=1e-6
            ):
                raise ValueError(f"reference_axes must have {count} unit XYZ rows")
            ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)

        object.__setattr__(self, "pressure", p)
        object.__setattr__(self, "dipole", d)
        object.__setattr__(self, "alpha", alpha_vec)
        object.__setattr__(self, "active_channels", active)
        object.__setattr__(self, "reference_axes", ref)

    def synthesize(self, axis: ArrayLike) -> NDArray[np.float64]:
        """Evaluate directional RIRs [sources, receivers, samples] for a cabin-frame unit axis."""
        q = finite_numbers(axis, "axis")
        if q.shape != (3,):
            raise ValueError("axis must be a 3D cabin-frame vector")
        norm = float(np.linalg.norm(q))
        if norm <= 0.0:
            raise ValueError("axis must have positive norm")
        q = q / norm

        axes = self.reference_axes.copy()
        for ch in self.active_channels:
            axes[ch] = q

        alpha_vec = np.asarray(self.alpha, dtype=np.float64)
        if self.endpoint == "source":
            proj = np.einsum("srct,sc->srt", self.dipole, axes)
            w = alpha_vec[:, None, None]
        else:
            proj = np.einsum("srct,rc->srt", self.dipole, axes)
            w = alpha_vec[None, :, None]
        return w * self.pressure + (1.0 - w) * proj


def first_order_basis_from_wave_gradient(
    field: WaveGradientResponse,
    *,
    sample_rate_hz: int = 16000,
    alpha: float | ArrayLike = 0.5,
    active_channels: Sequence[int] | None = None,
    reference_axes: ArrayLike | None = None,
) -> FirstOrderRIRBasis:
    """Convert a ``WaveGradientResponse`` into a time-domain ``FirstOrderRIRBasis``.

    Reuses the exact six-point Adams-Moulton integration and output resampling
    from ``cabinrir.rendering.wave_patterns`` so stationary evaluation matches
    the wave-pattern renderer directly.
    """
    if not isinstance(field, WaveGradientResponse) or field.endpoint not in ("source", "receiver"):
        raise ValueError("expected a WaveGradientResponse at the source or receiver")
    pressure_obj = field.pressure
    pressure = _resample_for_pressure(pressure_obj.native_samples, pressure_obj, sample_rate_hz)
    integrated = _integrate(field.native_gradient, pressure_obj.native_time_step_s)
    dipole = _resample_for_pressure(integrated, pressure_obj, sample_rate_hz)
    return FirstOrderRIRBasis(
        pressure=pressure,
        dipole=dipole,
        sample_rate_hz=sample_rate_hz,
        endpoint=field.endpoint,
        alpha=alpha,
        active_channels=tuple(active_channels) if active_channels is not None else None,
        reference_axes=None if reference_axes is None else np.asarray(reference_axes, dtype=float),
    )


def _direct_peak_index(rir: NDArray[np.float64]) -> int:
    """Locate the first significant direct-path peak index of a 1D RIR."""
    mag = np.abs(rir)
    peak = float(mag.max())
    if peak == 0.0:
        return 0
    onset = int(np.argmax(mag >= 0.25 * peak))
    search_end = min(len(rir), onset + 48)
    return onset + int(np.argmax(mag[onset:search_end]))


def estimate_fractional_delay_samples(
    reference: ArrayLike,
    target: ArrayLike,
    *,
    max_shift_samples: int | None = None,
    window_samples: int | None = None,
    upsample_factor: int = 16,
) -> float:
    """Estimate fractional sample delay of ``target`` relative to ``reference``.

    Positive return value ``delta`` means ``target[n] ≈ reference[n - delta]``
    (``target`` arrives later than ``reference``). Uses direct-path windowed
    zero-padded FFT cross-correlation with parabolic peak refinement so both
    bandlimited and broadband impulses achieve sub-0.01-sample accuracy while
    handling opposite-polarity directional crossings cleanly via ``abs(xcorr)``.
    """
    h0 = finite_numbers(reference, "reference")
    h1 = finite_numbers(target, "target")
    if h0.ndim != 1 or h1.ndim != 1 or len(h0) != len(h1) or not h0.size:
        raise ValueError("reference and target must be nonempty 1D arrays of equal length")
    if max_shift_samples is not None and (
        type(max_shift_samples) is not int or max_shift_samples < 0
    ):
        raise ValueError("max_shift_samples must be a nonnegative integer or None")
    if window_samples is not None and (type(window_samples) is not int or window_samples < 4):
        raise ValueError("window_samples must be an integer >= 4 or None")
    if type(upsample_factor) is not int or upsample_factor < 1:
        raise ValueError("upsample_factor must be a positive integer")

    if np.array_equal(h0, h1):
        return 0.0
    if float(np.max(np.abs(h0))) == 0.0 or float(np.max(np.abs(h1))) == 0.0:
        return 0.0

    length = len(h0)
    p0 = _direct_peak_index(h0)
    p1 = _direct_peak_index(h1)
    coarse = p1 - p0
    if max_shift_samples is not None:
        coarse = int(np.clip(coarse, -max_shift_samples, max_shift_samples))

    half_win = (
        min(64, max(8, length // 4)) if window_samples is None else max(2, window_samples // 2)
    )
    win_len = 2 * half_win + 1
    taper = hann(win_len, sym=True)

    def _extract(sig: NDArray[np.float64], center: int) -> NDArray[np.float64]:
        out = np.zeros(win_len, dtype=np.float64)
        src_start = max(0, center - half_win)
        src_end = min(length, center + half_win + 1)
        dst_start = src_start - (center - half_win)
        dst_end = dst_start + (src_end - src_start)
        if src_end > src_start:
            out[dst_start:dst_end] = sig[src_start:src_end]
        return out * taper

    w0 = _extract(h0, p0)
    w1 = _extract(h1, p0 + coarse)
    if float(np.max(np.abs(w0))) == 0.0 or float(np.max(np.abs(w1))) == 0.0:
        return float(coarse)

    n_base = int(next_fast_len(2 * win_len))
    n_up = n_base * upsample_factor
    s0 = rfft(w0, n=n_base)
    s1 = rfft(w1, n=n_base)
    cross = s1 * np.conj(s0)
    # Zero-pad the one-sided cross-spectrum to upsample cross-correlation.
    cross_up = np.zeros(n_up // 2 + 1, dtype=np.complex128)
    cross_up[: len(cross)] = cross
    corr = irfft(cross_up, n=n_up)

    # Search lags in [-search_radius, +search_radius] around the coarse offset.
    search_radius = min(win_len // 2, 16)
    if max_shift_samples is not None:
        search_radius = min(search_radius, max_shift_samples)
    max_up = search_radius * upsample_factor
    if max_up == 0:
        return float(coarse)

    pos_lags = np.arange(0, max_up + 1)
    neg_lags = np.arange(n_up - max_up, n_up)
    indices = np.concatenate([neg_lags, pos_lags])
    lags_up = np.concatenate([np.arange(-max_up, 0), pos_lags])
    mag = np.abs(corr[indices])
    best = int(np.argmax(mag))

    # Parabolic sub-bin refinement on the upsampled magnitude peak.
    fine_up = float(lags_up[best])
    if 0 < best < len(mag) - 1:
        y_m, y_0, y_p = float(mag[best - 1]), float(mag[best]), float(mag[best + 1])
        denom = y_m - 2.0 * y_0 + y_p
        if denom < -1e-15:
            fine_up += float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5))

    total = float(coarse) + fine_up / upsample_factor
    if max_shift_samples is not None:
        total = float(np.clip(total, -max_shift_samples, max_shift_samples))
    return total


def fractional_delay_shift(rir: ArrayLike, shift_samples: float) -> NDArray[np.float64]:
    """Shift a 1D (or last-axis) RIR by ``shift_samples`` using linear-phase FFT padding.

    Positive ``shift_samples`` delays the impulse (moves energy toward larger
    sample indices); negative values advance it. Zero-padding prevents circular
    wraparound and preserves exact identity when ``shift_samples == 0``.
    """
    arr = finite_numbers(rir, "rir")
    if arr.ndim < 1 or not arr.size:
        raise ValueError("rir must be a nonempty array")
    shift = _scalar_float(shift_samples, "shift_samples")
    if shift == 0.0:
        return arr.copy()

    length = arr.shape[-1]
    pad = max(64, int(np.ceil(abs(shift))) + 64)
    n_fft = int(next_fast_len(length + 2 * pad))
    if n_fft % 2 == 1:
        n_fft += 1

    freqs = np.arange(n_fft // 2 + 1, dtype=np.float64) / n_fft
    phase = np.exp(-2j * np.pi * freqs * shift)
    # Keep Nyquist purely real for real-valued irfft symmetry.
    phase[-1] = np.cos(np.pi * shift)

    spectrum = rfft(arr, n=n_fft, axis=-1)
    shifted = irfft(spectrum * phase, n=n_fft, axis=-1)[..., :length]
    return np.asarray(shifted, dtype=np.float64)


def interpolate_rir_pair(
    rir_a: ArrayLike,
    rir_b: ArrayLike,
    weight: float,
    *,
    delay_aligned: bool = True,
    max_shift_samples: int | None = None,
    window_samples: int | None = None,
) -> NDArray[np.float64]:
    """Interpolate between two RIR snapshots ``rir_a`` (weight=0) and ``rir_b`` (weight=1).

    Supports 1D ``[T]`` or multi-channel ``[..., T]`` arrays of identical shape.
    When ``delay_aligned=True``, each channel's relative direct-path fractional
    delay ``delta`` is estimated and both snapshots are shifted to the target
    interpolated arrival time before blending, eliminating double-impulse comb
    filtering during spatial translation.
    """
    a = finite_numbers(rir_a, "rir_a")
    b = finite_numbers(rir_b, "rir_b")
    if a.shape != b.shape or a.ndim < 1 or not a.size:
        raise ValueError("rir_a and rir_b must be nonempty arrays of identical shape")
    w = _scalar_float(weight, "weight")
    if not 0.0 <= w <= 1.0:
        raise ValueError("weight must lie in [0, 1]")
    if type(delay_aligned) is not bool:
        raise ValueError("delay_aligned must be a boolean")

    if w == 0.0:
        return a.copy()
    if w == 1.0:
        return b.copy()
    if not delay_aligned:
        return (1.0 - w) * a + w * b

    out = np.empty_like(a, dtype=np.float64)
    lead_shape = a.shape[:-1]
    if not lead_shape:
        delta = estimate_fractional_delay_samples(
            a, b, max_shift_samples=max_shift_samples, window_samples=window_samples
        )
        sa = fractional_delay_shift(a, w * delta)
        sb = fractional_delay_shift(b, -(1.0 - w) * delta)
        return (1.0 - w) * sa + w * sb

    for idx in np.ndindex(lead_shape):
        h0, h1 = a[idx], b[idx]
        delta = estimate_fractional_delay_samples(
            h0, h1, max_shift_samples=max_shift_samples, window_samples=window_samples
        )
        sa = fractional_delay_shift(h0, w * delta)
        sb = fractional_delay_shift(h1, -(1.0 - w) * delta)
        out[idx] = (1.0 - w) * sa + w * sb
    return out


def _normalize_snapshots(
    snapshots: Sequence[RIRTensor] | ArrayLike,
    sample_rate_hz: int | None,
) -> tuple[NDArray[np.float64], int | None]:
    """Validate and stack an ordered RIR snapshot bank into float64 [K, S, R, T]."""
    if isinstance(snapshots, RIRTensor):
        snapshots._validate()
        if sample_rate_hz is not None and sample_rate_hz != snapshots.sample_rate_hz:
            raise ValueError("sample_rate_hz must match the RIRTensor")
        return snapshots.rirs[None, ...].astype(np.float64), snapshots.sample_rate_hz

    if isinstance(snapshots, Sequence) and snapshots and isinstance(snapshots[0], RIRTensor):
        if any(not isinstance(item, RIRTensor) for item in snapshots):
            raise ValueError("all snapshot sequence entries must be RIRTensor instances")
        rate = snapshots[0].sample_rate_hz
        if sample_rate_hz is not None and sample_rate_hz != rate:
            raise ValueError("sample_rate_hz must match the RIRTensor snapshots")
        shape = snapshots[0].rirs.shape
        arrays = []
        for item in snapshots:
            item._validate()
            if item.sample_rate_hz != rate:
                raise ValueError("all RIRTensor snapshots must share sample_rate_hz")
            if item.rirs.shape != shape:
                raise ValueError("all RIRTensor snapshots must share [sources, receivers, samples]")
            arrays.append(item.rirs.astype(np.float64))
        return np.stack(arrays, axis=0), rate

    arr = finite_numbers(snapshots, "snapshots")
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or not arr.size:
        raise ValueError(
            "snapshots must have nonempty shape [snapshots, sources, receivers, samples]"
        )
    return arr, sample_rate_hz


def _resolve_snapshot_brackets(
    num_snapshots: int,
    evaluated: EvaluatedTrajectory,
    trajectory: DynamicTrajectory,
    *,
    snapshot_yaws_deg: ArrayLike | None,
    snapshot_positions_m: ArrayLike | None,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Map evaluated trajectory poses to bracketing snapshot indices (k0, k1, weight)."""
    n_times = len(evaluated.times_s)
    if num_snapshots == 1:
        zeros = np.zeros(n_times, dtype=np.intp)
        return zeros, zeros, np.zeros(n_times, dtype=np.float64)

    if snapshot_yaws_deg is not None and snapshot_positions_m is not None:
        raise ValueError("specify at most one of snapshot_yaws_deg or snapshot_positions_m")

    # Priority 1: explicit continuous snapshot_index on keyframes.
    if evaluated.snapshot_indices is not None:
        u = np.clip(evaluated.snapshot_indices, 0.0, float(num_snapshots - 1))
        k0 = np.floor(u).astype(np.intp)
        k1 = np.minimum(k0 + 1, num_snapshots - 1)
        w = u - k0
        return k0, k1, w

    # Priority 2: explicit yaw angle grid for snapshots (degrees).
    if snapshot_yaws_deg is not None:
        grid = finite_numbers(snapshot_yaws_deg, "snapshot_yaws_deg")
        if grid.shape != (num_snapshots,):
            raise ValueError(f"snapshot_yaws_deg must have length {num_snapshots}")
        order = np.argsort(grid)
        sorted_grid = grid[order]
        if np.any(np.diff(sorted_grid) <= 0.0):
            raise ValueError("snapshot_yaws_deg entries must be strictly distinct")
        q = evaluated.yaw_deg
        # Wrap query angles into the grid's 360-degree branch when grid spans a circle.
        span = float(sorted_grid[-1] - sorted_grid[0])
        if span >= 300.0:
            q = ((q - sorted_grid[0]) % 360.0) + sorted_grid[0]
        k0 = np.empty(n_times, dtype=np.intp)
        k1 = np.empty(n_times, dtype=np.intp)
        w = np.empty(n_times, dtype=np.float64)
        for i, angle in enumerate(q):
            if angle <= sorted_grid[0]:
                k0[i] = k1[i] = order[0]
                w[i] = 0.0
            elif angle >= sorted_grid[-1]:
                if span >= 300.0:
                    gap = 360.0 - span
                    k0[i], k1[i] = order[-1], order[0]
                    w[i] = float((angle - sorted_grid[-1]) / gap) if gap > 0.0 else 0.0
                else:
                    k0[i] = k1[i] = order[-1]
                    w[i] = 0.0
            else:
                pos = int(np.searchsorted(sorted_grid, angle, side="right")) - 1
                k0[i], k1[i] = order[pos], order[pos + 1]
                w[i] = float((angle - sorted_grid[pos]) / (sorted_grid[pos + 1] - sorted_grid[pos]))
        return k0, k1, w

    # Priority 3: spatial polyline projection onto snapshot_positions_m.
    if snapshot_positions_m is not None:
        pts = finite_numbers(snapshot_positions_m, "snapshot_positions_m")
        if pts.shape != (num_snapshots, 3):
            raise ValueError(f"snapshot_positions_m must have shape ({num_snapshots}, 3)")
        if evaluated.positions_m is None:
            raise ValueError("trajectory keyframes must specify position_m for spatial lookup")
        k0 = np.empty(n_times, dtype=np.intp)
        k1 = np.empty(n_times, dtype=np.intp)
        w = np.empty(n_times, dtype=np.float64)
        segs = pts[1:] - pts[:-1]
        seg_len2 = np.sum(segs * segs, axis=1)
        for i, pos in enumerate(evaluated.positions_m):
            best_dist2 = np.inf
            best_k = 0
            best_w = 0.0
            for k in range(num_snapshots - 1):
                if seg_len2[k] <= 1e-18:
                    proj = 0.0
                else:
                    proj = float(np.clip(np.dot(pos - pts[k], segs[k]) / seg_len2[k], 0.0, 1.0))
                closest = pts[k] + proj * segs[k]
                d2 = float(np.sum((pos - closest) ** 2))
                if d2 < best_dist2:
                    best_dist2 = d2
                    best_k = k
                    best_w = proj
            k0[i], k1[i], w[i] = best_k, best_k + 1, best_w
        return k0, k1, w

    # Default: map trajectory span [t_0, t_{-1}] linearly across [0, K - 1].
    t0 = trajectory.keyframes[0].time_s
    t1 = trajectory.keyframes[-1].time_s
    if t1 <= t0:
        zeros = np.zeros(n_times, dtype=np.intp)
        return zeros, zeros, np.zeros(n_times, dtype=np.float64)
    u = np.clip((evaluated.times_s - t0) / (t1 - t0), 0.0, 1.0) * (num_snapshots - 1)
    k0 = np.floor(u).astype(np.intp)
    k1 = np.minimum(k0 + 1, num_snapshots - 1)
    w = u - k0
    return k0, k1, w


def interpolate_rir_trajectory(
    snapshots: Sequence[RIRTensor] | ArrayLike | FirstOrderRIRBasis,
    trajectory: DynamicTrajectory,
    times_s: ArrayLike,
    *,
    sample_rate_hz: int | None = None,
    snapshot_yaws_deg: ArrayLike | None = None,
    snapshot_positions_m: ArrayLike | None = None,
    delay_aligned: bool = True,
    max_shift_samples: int | None = None,
) -> NDArray[np.float64]:
    """Evaluate interpolated cabin RIRs ``[len(times_s), sources, receivers, samples]``.

    Accepts either:
    - A ``FirstOrderRIRBasis`` (exact analytical rotation across continuous yaw/pitch), or
    - An ordered snapshot bank (``Sequence[RIRTensor]`` or ndarray ``[K, S, R, T]``)
      with optional physical direct-path delay-aligned interpolation.
    """
    if not isinstance(trajectory, DynamicTrajectory):
        raise ValueError("trajectory must be a DynamicTrajectory")
    evaluated = trajectory.evaluate(times_s)

    if isinstance(snapshots, FirstOrderRIRBasis):
        if sample_rate_hz is not None and sample_rate_hz != snapshots.sample_rate_hz:
            raise ValueError("sample_rate_hz must match FirstOrderRIRBasis.sample_rate_hz")
        return np.stack([snapshots.synthesize(axis) for axis in evaluated.axes], axis=0)

    bank, _ = _normalize_snapshots(snapshots, sample_rate_hz)
    k0, k1, weights = _resolve_snapshot_brackets(
        bank.shape[0],
        evaluated,
        trajectory,
        snapshot_yaws_deg=snapshot_yaws_deg,
        snapshot_positions_m=snapshot_positions_m,
    )
    out = np.empty((len(evaluated.times_s), *bank.shape[1:]), dtype=np.float64)
    for i in range(len(evaluated.times_s)):
        if k0[i] == k1[i] or weights[i] == 0.0:
            out[i] = bank[k0[i]]
        elif weights[i] == 1.0:
            out[i] = bank[k1[i]]
        else:
            out[i] = interpolate_rir_pair(
                bank[k0[i]],
                bank[k1[i]],
                float(weights[i]),
                delay_aligned=delay_aligned,
                max_shift_samples=max_shift_samples,
            )
    return out


def render_dynamic_microphones(
    snapshots: Sequence[RIRTensor] | ArrayLike | FirstOrderRIRBasis,
    signals: ArrayLike,
    trajectory: DynamicTrajectory,
    *,
    sample_rate_hz: int,
    hop_samples: int = 256,
    snapshot_yaws_deg: ArrayLike | None = None,
    snapshot_positions_m: ArrayLike | None = None,
    delay_aligned: bool = True,
    max_shift_samples: int | None = None,
) -> NDArray[np.float64]:
    """Render dynamic time-varying microphone signals ``[receivers, samples + taps - 1]``.

    Uses input-windowed 50%-overlap periodic Hann overlap-add (WOLA) block
    convolution:
    - Partition of unity ``sum_m w_m[n] == 1`` holds identically for every sample
      ``0 <= n < N``, guaranteeing exact LTI equivalence to ``render_microphones``
      when the trajectory is stationary (within floating-point roundoff).
    - Strict causality: output at sample ``n`` depends only on input samples
      ``<= n`` and causal filter taps ``>= 0``.
    - Artifact-free raised-cosine crossfades across moving RIR frames while
      preserving full reverberation tails.
    """
    if type(sample_rate_hz) is not int or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a positive integer")
    if type(hop_samples) is not int or hop_samples < 1:
        raise ValueError("hop_samples must be a positive integer")
    if not isinstance(trajectory, DynamicTrajectory):
        raise ValueError("trajectory must be a DynamicTrajectory")

    tracks = finite_numbers(signals, "signals")
    if tracks.ndim != 2 or not tracks.shape[0] or not tracks.shape[1]:
        raise ValueError("signals must have nonempty shape [sources, samples]")

    if isinstance(snapshots, FirstOrderRIRBasis):
        if snapshots.sample_rate_hz != sample_rate_hz:
            raise ValueError("sample_rate_hz must match FirstOrderRIRBasis.sample_rate_hz")
        sources, receivers, taps = snapshots.pressure.shape
    else:
        bank, _ = _normalize_snapshots(snapshots, sample_rate_hz)
        sources, receivers, taps = bank.shape[1:]

    if tracks.shape[0] != sources:
        raise ValueError(f"expected {sources} source tracks with shape [sources, samples]")

    n_samples = tracks.shape[1]
    hop = hop_samples
    win_len = 2 * hop
    window = hann(win_len, sym=False)

    # Frame index m spans [-1, (n_samples - 1) // hop] so sum_m w(n - m*hop) == 1 everywhere.
    m_values = list(range(-1, (n_samples - 1) // hop + 1))
    frame_times = np.array(
        [
            float(
                np.clip(
                    (m * hop + hop) / sample_rate_hz,
                    0.0,
                    max(0.0, (n_samples - 1) / sample_rate_hz),
                )
            )
            for m in m_values
        ],
        dtype=np.float64,
    )

    frame_rirs = interpolate_rir_trajectory(
        snapshots,
        trajectory,
        frame_times,
        sample_rate_hz=sample_rate_hz,
        snapshot_yaws_deg=snapshot_yaws_deg,
        snapshot_positions_m=snapshot_positions_m,
        delay_aligned=delay_aligned,
        max_shift_samples=max_shift_samples,
    )

    output = np.zeros((receivers, n_samples + taps - 1), dtype=np.float64)
    n_fft = int(next_fast_len(win_len + taps - 1))

    with np.errstate(over="ignore", invalid="ignore"):
        for frame_idx, m in enumerate(m_values):
            start = m * hop
            end = start + win_len
            clip_start = max(0, start)
            clip_end = min(n_samples, end)
            if clip_start >= clip_end:
                continue

            block = tracks[:, clip_start:clip_end] * window[clip_start - start : clip_end - start]
            conv_len = (clip_end - clip_start) + taps - 1
            x_spec = rfft(block, n=n_fft, axis=-1)
            h_spec = rfft(frame_rirs[frame_idx], n=n_fft, axis=-1)
            y_spec = np.einsum("sf,srf->rf", x_spec, h_spec)
            y_block = irfft(y_spec, n=n_fft, axis=-1)[:, :conv_len]
            output[:, clip_start : clip_start + conv_len] += y_block

    if not np.isfinite(output).all():
        raise ValueError("nonfinite rendered samples, check source levels and RIR gains")
    return output
