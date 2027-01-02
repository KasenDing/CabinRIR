"""Deterministic micro time-varying echo-path perturbations for AEC augmentation.

All non-stationary echo-path variations (causal fractional delay jitter, slow
gain drift, and hardware buffer offsets) live strictly in ``augmentation/`` and
never modify linear ``RIRTensor`` instances or ``solvers/`` (Guardrail #5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..solvers._arrays import finite_numbers


def _check_nonneg_scalar(value: object, name: str) -> float:
    scalar = finite_numbers(value, name)
    if scalar.ndim or not np.isfinite(scalar) or float(scalar) < 0.0:
        raise ValueError(f"{name} must be a nonnegative finite scalar")
    return float(scalar)


def _check_pos_scalar(value: object, name: str) -> float:
    scalar = finite_numbers(value, name)
    if scalar.ndim or not np.isfinite(scalar) or float(scalar) <= 0.0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return float(scalar)


@dataclass(frozen=True)
class EchoPathPerturbationConfig:
    """Causal micro time-varying echo-path perturbation applied after linear RIRs.

    Models subtle automotive echo-path non-stationarity caused by occupant head
    movement, trim/panel vibration, thermal air drift, and small playback
    buffer latency offsets:

    - ``base_delay_ms``: constant causal delay offset (>= 0 ms).
    - ``max_delay_jitter_ms``: peak-to-peak causal fractional delay modulation
      depth (>= 0 ms). Instantaneous delay stays strictly >= 0 so the operator
      is strictly causal.
    - ``delay_mod_hz``: fundamental modulation frequency of the slow delay
      trajectory (> 0 Hz).
    - ``gain_mod_depth``: fractional slow amplitude drift in ``[0, 0.5)`` so the
      time-varying envelope ``1 + delta_g(t)`` stays strictly positive.
    - ``gain_mod_hz``: fundamental modulation frequency of the gain envelope (> 0 Hz).
    - ``seed``: integer seed controlling deterministic channel modulation phases.
    """

    base_delay_ms: float = 0.0
    max_delay_jitter_ms: float = 0.5
    delay_mod_hz: float = 0.8
    gain_mod_depth: float = 0.08
    gain_mod_hz: float = 0.6
    seed: int = 0

    def __post_init__(self) -> None:
        base_d = _check_nonneg_scalar(self.base_delay_ms, "base_delay_ms")
        jitter = _check_nonneg_scalar(self.max_delay_jitter_ms, "max_delay_jitter_ms")
        d_hz = _check_pos_scalar(self.delay_mod_hz, "delay_mod_hz")
        g_depth = _check_nonneg_scalar(self.gain_mod_depth, "gain_mod_depth")
        if g_depth >= 0.5:
            raise ValueError("gain_mod_depth must lie in [0, 0.5)")
        g_hz = _check_pos_scalar(self.gain_mod_hz, "gain_mod_hz")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        object.__setattr__(self, "base_delay_ms", base_d)
        object.__setattr__(self, "max_delay_jitter_ms", jitter)
        object.__setattr__(self, "delay_mod_hz", d_hz)
        object.__setattr__(self, "gain_mod_depth", g_depth)
        object.__setattr__(self, "gain_mod_hz", g_hz)


def sample_echo_path_perturbation(
    *,
    seed: int,
    base_delay_ms_range: tuple[float, float] = (0.0, 0.0),
    max_delay_jitter_ms_range: tuple[float, float] = (0.15, 0.8),
    delay_mod_hz_range: tuple[float, float] = (0.3, 1.8),
    gain_mod_depth_range: tuple[float, float] = (0.03, 0.12),
    gain_mod_hz_range: tuple[float, float] = (0.25, 1.5),
) -> EchoPathPerturbationConfig:
    """Deterministically sample realistic automotive micro echo-path perturbations."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    def _check_range(
        pair: tuple[float, float], name: str, *, allow_zero: bool, upper_bound: float | None = None
    ) -> tuple[float, float]:
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x)
                for x in pair
            )
        ):
            raise ValueError(f"{name} must be an ordered pair of finite scalars")
        lo, hi = float(pair[0]), float(pair[1])
        min_ok = lo >= 0.0 if allow_zero else lo > 0.0
        if not min_ok or lo > hi:
            raise ValueError(f"{name} must be a valid ordered range")
        if upper_bound is not None and hi >= upper_bound:
            raise ValueError(f"{name} upper bound must be < {upper_bound}")
        return lo, hi

    bd_lo, bd_hi = _check_range(base_delay_ms_range, "base_delay_ms_range", allow_zero=True)
    jt_lo, jt_hi = _check_range(
        max_delay_jitter_ms_range, "max_delay_jitter_ms_range", allow_zero=True
    )
    dh_lo, dh_hi = _check_range(delay_mod_hz_range, "delay_mod_hz_range", allow_zero=False)
    gd_lo, gd_hi = _check_range(
        gain_mod_depth_range, "gain_mod_depth_range", allow_zero=True, upper_bound=0.5
    )
    gh_lo, gh_hi = _check_range(gain_mod_hz_range, "gain_mod_hz_range", allow_zero=False)

    rng = np.random.default_rng(seed)
    return EchoPathPerturbationConfig(
        base_delay_ms=float(rng.uniform(bd_lo, bd_hi)),
        max_delay_jitter_ms=float(rng.uniform(jt_lo, jt_hi)),
        delay_mod_hz=float(rng.uniform(dh_lo, dh_hi)),
        gain_mod_depth=float(rng.uniform(gd_lo, gd_hi)),
        gain_mod_hz=float(rng.uniform(gh_lo, gh_hi)),
        seed=int(rng.integers(0, 2**31 - 1)),
    )


def _causal_cubic_fractional_delay(
    x: NDArray[np.float64], delay_samples: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Evaluate ``x[n - delay_samples[n]]`` causally via 4-point Lagrange interpolation.

    Strictly enforces causality: for any sample index ``n`` where ``n - delay < 0``,
    past samples before index 0 are zero, and interpolation never reads beyond
    ``floor(n - delay) + 1`` when ``delay > 0`` (and reads exactly ``x[n]`` when
    ``delay == 0``). To preserve strict causality even for tiny fractional delays
    ``0 < d < 1``, uses linear interpolation on ``[floor(t), floor(t) + 1]`` where
    ``t = n - d <= n`` and switches to centered cubic only when ``floor(t) + 2 <= n``.
    """
    n = x.shape[0]
    t = np.arange(n, dtype=np.float64) - delay_samples
    k = np.floor(t).astype(np.int64)
    frac = t - k

    def _safe_read(idx: NDArray[np.int64]) -> NDArray[np.float64]:
        valid = (idx >= 0) & (idx < n)
        clipped = np.clip(idx, 0, n - 1)
        return np.where(valid, x[clipped], 0.0)

    # Strictly causal linear interpolation on [k, k+1] (note k+1 <= n whenever delay >= 0,
    # except at exact integer delay where frac == 0 so weight on k+1 is identically 0).
    y0 = _safe_read(k)
    y1 = _safe_read(k + 1)
    lin = (1.0 - frac) * y0 + frac * y1

    # Use 4-point Catmull-Rom cubic interpolation wherever k + 2 <= n (strictly causal:
    # highest index accessed is k + 2 <= n, never reading future samples > n!).
    use_cubic = (k + 2 <= np.arange(n, dtype=np.int64)) & (k >= 1)
    if not np.any(use_cubic):
        return np.where(t >= 0.0, lin, 0.0)

    ym1 = _safe_read(k - 1)
    y2 = _safe_read(k + 2)
    f = frac
    f2 = f * f
    f3 = f2 * f
    cubic = 0.5 * (
        (2.0 * y0)
        + (-ym1 + y1) * f
        + (2.0 * ym1 - 5.0 * y0 + 4.0 * y1 - y2) * f2
        + (-ym1 + 3.0 * y0 - 3.0 * y1 + y2) * f3
    )
    out = np.where(use_cubic, cubic, lin)
    return np.where(t >= 0.0, out, 0.0)


def apply_echo_path_perturbation(
    echo_signals: ArrayLike,
    *,
    sample_rate_hz: int,
    config: EchoPathPerturbationConfig,
) -> NDArray[np.float64]:
    """Apply causal micro time-varying delay jitter and slow gain drift to ``[M, N]`` echo.

    Does not mutate ``echo_signals``. Preserves shape ``[receivers, samples]``
    and guarantees strict causality: an impulse at sample ``n0`` produces exact
    zeros for all ``n < n0``.
    """
    if type(sample_rate_hz) is not int or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a positive integer")
    if not isinstance(config, EchoPathPerturbationConfig):
        raise ValueError("config must be an EchoPathPerturbationConfig")

    tracks = finite_numbers(echo_signals, "echo_signals")
    if tracks.ndim != 2 or not tracks.size:
        raise ValueError("echo_signals must have nonempty shape [receivers, samples]")

    n_ch, n_samples = tracks.shape
    t_sec = np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)
    rng = np.random.default_rng(config.seed)

    # Shared cabin vibration + tiny per-channel phase offset for physical coherence.
    base_delay_samp = config.base_delay_ms * 1e-3 * sample_rate_hz
    jitter_samp = config.max_delay_jitter_ms * 1e-3 * sample_rate_hz
    shared_d_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    shared_d_phase2 = float(rng.uniform(0.0, 2.0 * np.pi))
    shared_g_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    out = np.empty_like(tracks, dtype=np.float64)
    for ch in range(n_ch):
        ch_d_off = float(rng.uniform(-0.15, 0.15))
        ch_g_off = float(rng.uniform(-0.20, 0.20))

        # Two-harmonic smooth trajectory mapped into [0, 1] so delay >= base_delay >= 0.
        wave_d = 0.65 * np.sin(
            2.0 * np.pi * config.delay_mod_hz * t_sec + shared_d_phase + ch_d_off
        ) + 0.35 * np.sin(
            2.0 * np.pi * (1.73 * config.delay_mod_hz) * t_sec + shared_d_phase2 + ch_d_off
        )
        delay_traj = base_delay_samp + 0.5 * jitter_samp * (1.0 + np.clip(wave_d, -1.0, 1.0))

        shifted = (
            _causal_cubic_fractional_delay(tracks[ch], delay_traj)
            if (base_delay_samp > 0.0 or jitter_samp > 0.0)
            else tracks[ch].copy()
        )

        if config.gain_mod_depth > 0.0:
            gain_env = 1.0 + config.gain_mod_depth * np.sin(
                2.0 * np.pi * config.gain_mod_hz * t_sec + shared_g_phase + ch_g_off
            )
            shifted = shifted * gain_env
        out[ch] = shifted

    return out
