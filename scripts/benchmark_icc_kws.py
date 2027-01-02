"""In-Car Communication (ICC) and Multi-Mic In-Car KWS Benchmarks (Refs #621).

Evaluates two real-world automotive speech applications using CabinRIR's linear
RIR tensors and dynamic time-varying convolution (``cabinrir.rendering.dynamic``):

1. **ICC (Driver <-> Rear-Seat Multi-Zone Communication)** on ``mpv_3row`` and
   ``sedan`` comparing ``shoebox_ism``, ``cpu_ga``, and ``cabinrir_hybrid``
   (two-zone coupled-cavity diffuse tail + ISO 9613-1 air absorption):
   - Acoustic feedback howl-margin / Maximum Stable Gain (MSG_phase, MSG_peak)
     and multi-mic pickup Added Stable Gain (ASG)
   - Closed-loop C50 clarity, ANSI S3.5 SII, optional STOI, and SNR gain across
     all 14 In-Car McVAMPIRE V1.0 driving speeds (0-150 kph)
   - Dynamic talker head-turn robustness via ``render_dynamic_microphones``

2. **Multi-Mic In-Car KWS (Public FSDD v1.0.10 + McVAMPIRE V1.0)** using strictly
   public datasets (zero private audio):
   - Leave-one-speaker-out (LOSO) 6-fold evaluation across all 8 measured
     McVAMPIRE seats using a 4-microphone cabin array (M1, M4, M13, M14)
   - Tests static 0 deg (clean & noisy), real measured +-30 deg / +-60 deg head
     turns, and continuous dynamic head-yaw sweeps rendered via
     ``render_dynamic_microphones`` under unseen driving noise speeds/segments
   - Compares ``shoebox_ism``, ``cpu_ga``, ``cabinrir_hybrid``, and
     ``cabinrir_hybrid_dynamic`` (dynamic head-yaw augmentation)

All external archive paths, RIR cache directories, and output directories are
supplied via CLI flags so zero host-specific paths appear in repository code.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal
from zipfile import ZipFile

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import fftconvolve, resample_poly
from scipy.signal.windows import hann

from cabinrir.augmentation.noise import mix_noise
from cabinrir.calibration.mcvampire import (
    DRIVING_SPEEDS_KPH,
    MOUTH_ANGLES_DEG,
    MeasuredResponse,
    iter_responses,
    read_driving_noise,
)
from cabinrir.calibration.metrics import evaluate_rirs
from cabinrir.rendering.dynamic import (
    DynamicTrajectory,
    FirstOrderRIRBasis,
    PoseKeyframe,
    render_dynamic_microphones,
)
from cabinrir.rendering.linear import render_microphones
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5, save_hdf5

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

Array = NDArray[np.float64]

RATE_HZ = 16_000
# 4-mic cabin-wide McVAMPIRE subset (0-based): M1 (driver visor), M4 (front-right),
# M13 (row-2 center overhead), M14 (row-3 center overhead).
KWS_MIC_INDICES = (0, 3, 12, 13)
KWS_MIC_LABELS = ("M1", "M4", "M13", "M14")
KWS_TRAIN_SPEEDS_KPH = (0, 50, 80, 110, 130)
KWS_TEST_SPEED_KPH = 100
KWS_TRAIN_NOISE_END_S = 20.0  # First 20 s for training; last 10 s held out for test.
KWS_TEST_REPS = 5  # Official FSDD split: reps 0..4 test, 5..49 train.

# ANSI S3.5-1997 18-band 1/3-octave center frequencies (Hz) and SPIN importance weights.
_SII_CENTERS_HZ = np.array(
    [
        160.0,
        200.0,
        250.0,
        315.0,
        400.0,
        500.0,
        630.0,
        800.0,
        1000.0,
        1250.0,
        1600.0,
        2000.0,
        2500.0,
        3150.0,
        4000.0,
        5000.0,
        6300.0,
        8000.0,
    ],
    dtype=np.float64,
)
_SII_IMPORTANCE = np.array(
    [
        0.0083,
        0.0095,
        0.0150,
        0.0289,
        0.0440,
        0.0578,
        0.0653,
        0.0711,
        0.0818,
        0.0844,
        0.0882,
        0.0898,
        0.0868,
        0.0844,
        0.0771,
        0.0527,
        0.0364,
        0.0185,
    ],
    dtype=np.float64,
)
_SII_IMPORTANCE /= _SII_IMPORTANCE.sum()


# ---------------------------------------------------------------------------
# Part 1: ICC Closed-Loop Acoustics, Howl-Margin, SII/STOI, Dynamic Head-Turn
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HowlMarginResult:
    """Acoustic feedback stability metrics for an ICC playback -> pickup loop."""

    msg_phase_db: float
    msg_peak_db: float
    critical_freq_hz: float
    peak_freq_hz: float
    loop_rms_db: float
    num_phase_crossings: int


def delay_and_sum_weights(
    pickup_rirs: ArrayLike,
    freqs_hz: NDArray[np.float64],
    *,
    sample_rate_hz: int = RATE_HZ,
) -> NDArray[np.complex128]:
    """Compute distortionless delay-and-sum pickup steering weights [n_mic, n_freq].

    Aligns each pickup microphone to its direct-path peak arrival from the
    talker with ``1 / n_mic`` unity distortionless normalization so single-mic
    and multi-mic pickup share identical target-talker gain for Added Stable
    Gain (ASG) comparisons.
    """
    h = np.asarray(pickup_rirs, dtype=np.float64)
    if h.ndim != 2 or not h.size:
        raise ValueError("pickup_rirs must have nonempty shape [n_mic, taps]")
    n_mic = h.shape[0]
    peaks = np.argmax(np.abs(h), axis=-1).astype(np.float64)
    rel_delays_s = (peaks - peaks.min()) / float(sample_rate_hz)
    # Conjugate steering advances delayed channels so direct talker paths sum coherently.
    weights = np.exp(2j * np.pi * rel_delays_s[:, None] * freqs_hz[None, :]) / float(n_mic)
    return weights.astype(np.complex128)


def compute_howl_margin(
    feedback_rirs: ArrayLike,
    *,
    sample_rate_hz: int = RATE_HZ,
    proc_delay_s: float = 0.010,
    filter_latency_s: float = 0.0,
    fmin_hz: float = 300.0,
    fmax_hz: float = 6000.0,
    pickup_weights: NDArray[np.complex128] | None = None,
    speaker_weights: ArrayLike | None = None,
    n_fft: int = 8192,
) -> HowlMarginResult:
    """Compute Nyquist Maximum Stable Gain (MSG) for an ICC acoustic feedback loop.

    Parameters
    ----------
    feedback_rirs:
        Array of shape ``[n_repro_speakers, n_pickup_mics, taps]`` giving the
        acoustic paths from reproduction speakers back to pickup microphones.
    proc_delay_s:
        Total ICC DSP + ADC/DAC processing latency in seconds (default 10 ms).
    fmin_hz, fmax_hz:
        Speech-band frequency limits for stability evaluation.
    pickup_weights:
        Optional frequency-domain pickup array combiner ``[n_pickup_mics, n_freq]``.
        Defaults to single-mic pickup on channel 0.
    speaker_weights:
        Optional real drive weights ``[n_repro_speakers]``. Defaults to equal-power
        unit-norm drive across all reproduction speakers.
    """
    fb = np.asarray(feedback_rirs, dtype=np.float64)
    if fb.ndim != 3 or not fb.size or not np.isfinite(fb).all():
        raise ValueError("feedback_rirs must be finite with shape [speakers, mics, taps]")
    n_spk, n_mic, taps = fb.shape
    fft_len = max(int(next_fast_len(max(taps * 2, n_fft))), 2048)
    freqs = np.fft.rfftfreq(fft_len, 1.0 / sample_rate_hz)

    if speaker_weights is None:
        u = np.full(n_spk, 1.0 / np.sqrt(n_spk), dtype=np.float64)
    else:
        u = np.asarray(speaker_weights, dtype=np.float64)
        if u.shape != (n_spk,) or float(np.linalg.norm(u)) == 0.0:
            raise ValueError("speaker_weights must be a nonzero vector matching n_repro_speakers")
        u = u / float(np.linalg.norm(u))

    if pickup_weights is None:
        w = np.zeros((n_mic, len(freqs)), dtype=np.complex128)
        w[0, :] = 1.0
    else:
        w = np.asarray(pickup_weights, dtype=np.complex128)
        if w.shape != (n_mic, len(freqs)):
            raise ValueError(f"pickup_weights must have shape ({n_mic}, {len(freqs)})")

    h_fb = rfft(fb, n=fft_len, axis=-1)  # [n_spk, n_mic, n_freq]
    # Remove any fixed digital filter group delay stored in the RIR so only physical
    # propagation delay + ICC DSP processing latency enter the Nyquist phase response.
    net_delay_s = proc_delay_s - filter_latency_s
    open_loop = np.einsum("s,mf,smf->f", u, np.conj(w), h_fb) * np.exp(
        -2j * np.pi * freqs * net_delay_s
    )

    band = (freqs >= fmin_hz) & (freqs <= min(fmax_hz, 0.49 * sample_rate_hz))
    f_band = freqs[band]
    l_band = open_loop[band]
    mag = np.abs(l_band)
    peak_idx = int(np.argmax(mag))
    peak_mag = max(float(mag[peak_idx]), 1e-12)
    msg_peak_db = float(-20.0 * np.log10(peak_mag))
    peak_freq_hz = float(f_band[peak_idx])
    loop_rms_db = float(10.0 * np.log10(max(float(np.mean(mag**2)), 1e-24)))

    # Identify exact positive-feedback phase crossings: Im(L) crosses 0 while Re(L) > 0.
    im = np.imag(l_band)
    re = np.real(l_band)
    crossings: list[tuple[float, float]] = []
    for i in range(len(l_band) - 1):
        if (im[i] <= 0.0 < im[i + 1]) or (im[i] >= 0.0 > im[i + 1]):
            denom = im[i] - im[i + 1]
            frac = float(im[i] / denom) if abs(denom) > 1e-18 else 0.5
            re_cross = float(re[i] + frac * (re[i + 1] - re[i]))
            if re_cross > 0.0:
                f_cross = float(f_band[i] + frac * (f_band[i + 1] - f_band[i]))
                crossings.append((f_cross, re_cross))

    if crossings:
        crit_freq, crit_gain = max(crossings, key=lambda item: item[1])
        msg_phase_db = float(-20.0 * np.log10(max(crit_gain, 1e-12)))
    else:
        crit_freq = peak_freq_hz
        msg_phase_db = msg_peak_db

    return HowlMarginResult(
        msg_phase_db=msg_phase_db,
        msg_peak_db=msg_peak_db,
        critical_freq_hz=crit_freq,
        peak_freq_hz=peak_freq_hz,
        loop_rms_db=loop_rms_db,
        num_phase_crossings=len(crossings),
    )


def compute_sii_ansi(
    speech: ArrayLike,
    noise: ArrayLike,
    *,
    sample_rate_hz: int = RATE_HZ,
    n_fft: int = 1024,
) -> float:
    """Compute ANSI S3.5-1997 18-band 1/3-octave Speech Intelligibility Index in [0, 1]."""
    s = np.asarray(speech, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    if s.ndim != 1 or n.ndim != 1 or len(s) != len(n) or not s.size:
        raise ValueError("speech and noise must be nonempty 1D signals of equal length")
    if not np.isfinite(s).all() or not np.isfinite(n).all():
        raise ValueError("speech and noise must be finite")

    hop = n_fft // 2
    win = hann(n_fft, sym=False)
    pad = max(0, n_fft - len(s))
    if pad:
        s = np.pad(s, (0, pad))
        n = np.pad(n, (0, pad))

    def _psd(x: Array) -> Array:
        starts = range(0, len(x) - n_fft + 1, hop)
        acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        count = 0
        for st in starts:
            spec = rfft(x[st : st + n_fft] * win)
            acc += np.abs(spec) ** 2
            count += 1
        return acc / max(count, 1)

    p_s = _psd(s)
    p_n = _psd(n)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate_hz)

    half_bw = 2.0 ** (1.0 / 6.0)
    sii = 0.0
    weight_sum = 0.0
    for fc, imp in zip(_SII_CENTERS_HZ, _SII_IMPORTANCE, strict=True):
        lo, hi = fc / half_bw, fc * half_bw
        if lo >= 0.49 * sample_rate_hz:
            continue
        mask = (freqs >= lo) & (freqs <= min(hi, 0.49 * sample_rate_hz))
        if not np.any(mask):
            continue
        es = float(np.sum(p_s[mask]))
        en = float(np.sum(p_n[mask]))
        snr_band_db = 10.0 * np.log10(max(es, 1e-24) / max(en, 1e-24))
        audibility = float(np.clip((snr_band_db + 15.0) / 30.0, 0.0, 1.0))
        sii += float(imp) * audibility
        weight_sum += float(imp)
    return float(sii / weight_sum) if weight_sum > 0.0 else 0.0


def compute_stoi_optional(
    reference: ArrayLike, degraded: ArrayLike, *, sample_rate_hz: int = RATE_HZ
) -> float | None:
    """Return STOI via optional ``pystoi``, or None when ``pystoi`` is not installed."""
    try:
        from pystoi import stoi
    except ImportError:
        return None
    ref = np.asarray(reference, dtype=np.float64)
    deg = np.asarray(degraded, dtype=np.float64)
    return float(stoi(ref, deg, sample_rate_hz, extended=False))


def synthesize_closed_loop_icc_rir(
    natural_rir: ArrayLike,
    pickup_rirs: ArrayLike,
    repro_rirs: ArrayLike,
    feedback_rirs: ArrayLike,
    *,
    gain_linear: float,
    sample_rate_hz: int = RATE_HZ,
    proc_delay_s: float = 0.010,
    filter_latency_s: float = 0.0,
    use_beamformer: bool = True,
) -> tuple[Array, HowlMarginResult]:
    """Synthesize the closed-loop talker -> listener composite RIR with ICC active.

    Models:
        H_icc(f) = H_nat(f)
                 + G * H_pick(f) * H_repro(f) * e^{-j 2pi f tau}
                   / (1 - G * H_fb(f) * e^{-j 2pi f tau})

    where ``H_pick(f)`` uses either single-mic (channel 0) or delay-and-sum
    beamforming across pickup mics, and ``H_repro(f)`` drives the reproduction
    speakers with equal-power unit-norm weights.
    """
    h_nat = np.asarray(natural_rir, dtype=np.float64)
    h_pick = np.asarray(pickup_rirs, dtype=np.float64)
    h_rep = np.asarray(repro_rirs, dtype=np.float64)
    h_fb = np.asarray(feedback_rirs, dtype=np.float64)

    taps = h_nat.shape[-1]
    n_mic = h_pick.shape[0]
    n_spk = h_rep.shape[0]
    n_fft = int(next_fast_len(max(taps * 4, 8192)))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate_hz)

    u = np.full(n_spk, 1.0 / np.sqrt(n_spk), dtype=np.float64)
    if use_beamformer and n_mic > 1:
        w = delay_and_sum_weights(h_pick, freqs, sample_rate_hz=sample_rate_hz)
    else:
        w = np.zeros((n_mic, len(freqs)), dtype=np.complex128)
        w[0, :] = 1.0

    howl = compute_howl_margin(
        h_fb,
        sample_rate_hz=sample_rate_hz,
        proc_delay_s=proc_delay_s,
        filter_latency_s=filter_latency_s,
        pickup_weights=w,
        speaker_weights=u,
        n_fft=n_fft,
    )

    h_nat_f = rfft(h_nat, n=n_fft)
    h_pick_f = np.einsum("mf,mf->f", np.conj(w), rfft(h_pick, n=n_fft, axis=-1))
    h_rep_f = np.einsum("s,sf->f", u, rfft(h_rep, n=n_fft, axis=-1))
    h_fb_f = np.einsum("s,mf,smf->f", u, np.conj(w), rfft(h_fb, n=n_fft, axis=-1))

    # Each RIR already carries one filter_latency_s; remove one copy from the cascaded
    # pickup*repro path and from the feedback loop so all paths share one common time origin.
    net_delay_phase = np.exp(-2j * np.pi * freqs * (proc_delay_s - filter_latency_s))
    loop_f = gain_linear * h_fb_f * net_delay_phase
    gain_db = 20.0 * np.log10(max(gain_linear, 1e-12))
    denom = 1.0 - loop_f
    min_mag = float(np.min(np.abs(denom)))
    if gain_db >= howl.msg_phase_db - 0.01 or min_mag < 1e-3:
        raise ValueError(
            f"ICC loop gain {gain_db:+.2f} dB exceeds/meets MSG ({howl.msg_phase_db:+.2f} dB) "
            f"and is unstable (min |1 - L(f)| = {min_mag:.4g})"
        )

    h_icc_f = h_nat_f + (gain_linear * h_pick_f * h_rep_f * net_delay_phase) / denom
    # Retain extra length for closed-loop decay tail.
    out_len = min(n_fft // 2, taps * 2)
    h_icc = np.asarray(irfft(h_icc_f, n=n_fft)[:out_len], dtype=np.float64)
    return h_icc, howl


def evaluate_icc_zone(
    *,
    clean_speech: ArrayLike,
    natural_rir: ArrayLike,
    pickup_rirs: ArrayLike,
    repro_rirs: ArrayLike,
    feedback_rirs: ArrayLike,
    noise_by_speed_kph: dict[int, Array],
    sample_rate_hz: int = RATE_HZ,
    proc_delay_s: float = 0.010,
    filter_latency_s: float = 0.0,
    safety_margin_db: float = 6.0,
    target_boost_db: float = 12.0,
    reference_snr_at_0kph_db: float = 18.0,
    pickup_dynamic_basis: FirstOrderRIRBasis | None = None,
    talker_forward_yaw_deg: float = 180.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate closed-loop ICC howl-margin, clarity, intelligibility, and head-turn robustness."""
    speech = np.asarray(clean_speech, dtype=np.float64)
    h_nat = np.asarray(natural_rir, dtype=np.float64)
    h_pick = np.asarray(pickup_rirs, dtype=np.float64)
    h_rep = np.asarray(repro_rirs, dtype=np.float64)
    h_fb = np.asarray(feedback_rirs, dtype=np.float64)

    n_fft = int(next_fast_len(max(h_nat.shape[-1] * 4, 8192)))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate_hz)

    # Compare single-mic vs multi-mic delay-and-sum howl margin -> Added Stable Gain (ASG).
    howl_single = compute_howl_margin(
        h_fb,
        sample_rate_hz=sample_rate_hz,
        proc_delay_s=proc_delay_s,
        filter_latency_s=filter_latency_s,
        pickup_weights=None,
        n_fft=n_fft,
    )
    w_das = (
        delay_and_sum_weights(h_pick, freqs, sample_rate_hz=sample_rate_hz)
        if h_pick.shape[0] > 1
        else None
    )
    howl_bf = compute_howl_margin(
        h_fb,
        sample_rate_hz=sample_rate_hz,
        proc_delay_s=proc_delay_s,
        filter_latency_s=filter_latency_s,
        pickup_weights=w_das,
        n_fft=n_fft,
    )
    asg_db = howl_bf.msg_phase_db - howl_single.msg_phase_db

    # Operating gain: achieve target boost over natural leak while keeping >= safety_margin_db
    # strictly below the phase-agnostic MSG peak so the closed loop is guaranteed BIBO-stable.
    nat_rms = float(np.sqrt(np.mean(h_nat**2))) + 1e-12
    pick_rms = float(np.sqrt(np.mean(h_pick**2))) + 1e-12
    rep_rms = float(np.sqrt(np.mean(h_rep**2))) + 1e-12
    desired_gain_db = 20.0 * np.log10(nat_rms / (pick_rms * rep_rms)) + target_boost_db
    max_safe_gain_db = min(howl_bf.msg_phase_db, howl_bf.msg_peak_db) - safety_margin_db
    op_gain_db = min(desired_gain_db, max_safe_gain_db)
    op_gain_lin = float(10.0 ** (op_gain_db / 20.0))
    howl_margin_at_op_db = howl_bf.msg_phase_db - op_gain_db

    h_icc, _ = synthesize_closed_loop_icc_rir(
        h_nat,
        h_pick,
        h_rep,
        h_fb,
        gain_linear=op_gain_lin,
        sample_rate_hz=sample_rate_hz,
        proc_delay_s=proc_delay_s,
        filter_latency_s=filter_latency_s,
        use_beamformer=h_pick.shape[0] > 1,
    )

    c50_nat = evaluate_rirs(h_nat[None, :], sample_rate_hz)["channels"][0]["c50_db"]
    c50_icc = evaluate_rirs(h_icc[None, :], sample_rate_hz)["channels"][0]["c50_db"]

    # Remove common direct-path + digital-filter onset delay so STOI compares
    # speech intelligibility apples-to-apples across 0 ms (ISM/GA) and 23 ms (hybrid) RIRs.
    onset_nat = int(np.argmax(np.abs(h_nat)))
    sig_nat_full = fftconvolve(speech, h_nat, mode="full")
    sig_icc_full = fftconvolve(speech, h_icc, mode="full")
    sig_nat = sig_nat_full[onset_nat : onset_nat + len(speech)]
    sig_icc = sig_icc_full[onset_nat : onset_nat + len(speech)]
    nat_speech_rms = float(np.sqrt(np.mean(sig_nat**2))) + 1e-12

    # Calibrate driving noise level consistently across speeds relative to the idle (min speed)
    # recording so higher speeds naturally produce louder cabin noise exactly as measured!
    speeds_sorted = sorted(noise_by_speed_kph.keys())
    base_noise = noise_by_speed_kph[speeds_sorted[0]][: len(speech)]
    base_noise_rms = float(np.sqrt(np.mean(base_noise**2))) + 1e-12
    noise_scale = (nat_speech_rms / base_noise_rms) * (10.0 ** (-reference_snr_at_0kph_db / 20.0))

    per_speed: dict[str, dict[str, float | None]] = {}
    for speed in speeds_sorted:
        rng = np.random.default_rng(seed + speed)
        raw_n = noise_by_speed_kph[speed]
        max_off = max(0, len(raw_n) - len(speech))
        off = int(rng.integers(max_off + 1)) if max_off > 0 else 0
        seg = raw_n[off : off + len(speech)] * noise_scale
        seg_rms = float(np.sqrt(np.mean(seg**2))) + 1e-12
        icc_rms = float(np.sqrt(np.mean(sig_icc**2))) + 1e-12

        snr_nat = float(20.0 * np.log10(nat_speech_rms / seg_rms))
        snr_icc = float(20.0 * np.log10(icc_rms / seg_rms))
        sii_nat = compute_sii_ansi(sig_nat, seg, sample_rate_hz=sample_rate_hz)
        sii_icc = compute_sii_ansi(sig_icc, seg, sample_rate_hz=sample_rate_hz)
        stoi_nat = compute_stoi_optional(speech, sig_nat + seg, sample_rate_hz=sample_rate_hz)
        stoi_icc = compute_stoi_optional(speech, sig_icc + seg, sample_rate_hz=sample_rate_hz)

        per_speed[str(speed)] = {
            "snr_natural_db": snr_nat,
            "snr_icc_db": snr_icc,
            "snr_gain_db": snr_icc - snr_nat,
            "sii_natural": sii_nat,
            "sii_icc": sii_icc,
            "delta_sii": sii_icc - sii_nat,
            "stoi_natural": stoi_nat,
            "stoi_icc": stoi_icc,
            "delta_stoi": (
                None if stoi_nat is None or stoi_icc is None else float(stoi_icc - stoi_nat)
            ),
        }

    # Dynamic head-turn robustness (continuous talker yaw sweep around talker_forward_yaw_deg).
    dynamic_robustness: dict[str, float | None] = {}
    if pickup_dynamic_basis is not None:
        dur_s = len(speech) / float(sample_rate_hz)
        fwd = float(talker_forward_yaw_deg)
        traj_static = DynamicTrajectory((PoseKeyframe(time_s=0.0, yaw_deg=fwd),))
        traj_turn45 = DynamicTrajectory(
            (
                PoseKeyframe(time_s=0.0, yaw_deg=fwd),
                PoseKeyframe(time_s=dur_s / 3.0, yaw_deg=fwd + 45.0),
                PoseKeyframe(time_s=2.0 * dur_s / 3.0, yaw_deg=fwd - 45.0),
                PoseKeyframe(time_s=dur_s, yaw_deg=fwd),
            )
        )
        traj_turn60 = DynamicTrajectory(
            (
                PoseKeyframe(time_s=0.0, yaw_deg=fwd),
                PoseKeyframe(time_s=dur_s / 3.0, yaw_deg=fwd + 60.0),
                PoseKeyframe(time_s=2.0 * dur_s / 3.0, yaw_deg=fwd - 60.0),
                PoseKeyframe(time_s=dur_s, yaw_deg=fwd),
            )
        )

        # Remove one copy of filter_latency_s plus onset_nat so dynamic ICC aligns with sig_nat.
        lat_samp = round(filter_latency_s * sample_rate_hz)
        chain_onset = onset_nat + lat_samp

        def _render_pickup_chain(traj: DynamicTrajectory) -> Array:
            mics = render_dynamic_microphones(
                pickup_dynamic_basis,
                speech[None, :],
                traj,
                sample_rate_hz=sample_rate_hz,
                hop_samples=256,
            )
            mono_pick = mics.mean(axis=0)
            delay_samp = round(proc_delay_s * sample_rate_hz)
            delayed = np.pad(mono_pick, (delay_samp, 0))
            repro_mono = h_rep.mean(axis=0)
            delivered = fftconvolve(delayed, repro_mono, mode="full")
            delivered_aligned = delivered[chain_onset : chain_onset + len(speech)]
            if len(delivered_aligned) < len(speech):
                delivered_aligned = np.pad(
                    delivered_aligned, (0, len(speech) - len(delivered_aligned))
                )
            return sig_nat + op_gain_lin * delivered_aligned

        y_stat = _render_pickup_chain(traj_static)
        y_45 = _render_pickup_chain(traj_turn45)
        y_60 = _render_pickup_chain(traj_turn60)
        # Evaluate dynamic robustness under highway speed (100 kph if present, else highest).
        ref_spd = 100 if 100 in noise_by_speed_kph else speeds_sorted[-1]
        ref_noise = noise_by_speed_kph[ref_spd][: len(speech)] * noise_scale

        sii_stat = compute_sii_ansi(y_stat, ref_noise, sample_rate_hz=sample_rate_hz)
        sii_45 = compute_sii_ansi(y_45, ref_noise, sample_rate_hz=sample_rate_hz)
        sii_60 = compute_sii_ansi(y_60, ref_noise, sample_rate_hz=sample_rate_hz)
        stoi_stat = compute_stoi_optional(speech, y_stat + ref_noise, sample_rate_hz=sample_rate_hz)
        stoi_45 = compute_stoi_optional(speech, y_45 + ref_noise, sample_rate_hz=sample_rate_hz)
        stoi_60 = compute_stoi_optional(speech, y_60 + ref_noise, sample_rate_hz=sample_rate_hz)
        rms_stat = float(np.sqrt(np.mean(y_stat**2))) + 1e-12
        rms_45 = float(np.sqrt(np.mean(y_45**2))) + 1e-12
        rms_60 = float(np.sqrt(np.mean(y_60**2))) + 1e-12

        dynamic_robustness = {
            "speed_kph": float(ref_spd),
            "sii_static_0deg": sii_stat,
            "sii_sweep_45deg": sii_45,
            "sii_sweep_60deg": sii_60,
            "sii_drop_45deg": sii_45 - sii_stat,
            "sii_drop_60deg": sii_60 - sii_stat,
            "level_drop_45deg_db": float(20.0 * np.log10(rms_45 / rms_stat)),
            "level_drop_60deg_db": float(20.0 * np.log10(rms_60 / rms_stat)),
            "stoi_static_0deg": stoi_stat,
            "stoi_sweep_45deg": stoi_45,
            "stoi_sweep_60deg": stoi_60,
        }

    return {
        "howl_single_mic": asdict(howl_single),
        "howl_beamformed": asdict(howl_bf),
        "added_stable_gain_db": float(asg_db),
        "operating_gain_db": float(op_gain_db),
        "howl_margin_at_operating_gain_db": float(howl_margin_at_op_db),
        "c50_natural_db": None if c50_nat is None else float(c50_nat),
        "c50_icc_db": None if c50_icc is None else float(c50_icc),
        "delta_c50_db": (None if c50_nat is None or c50_icc is None else float(c50_icc - c50_nat)),
        "per_speed": per_speed,
        "dynamic_head_turn": dynamic_robustness,
    }


def _cardioid_basis_from_rir(
    rirs: NDArray[np.float64],
    source_positions: NDArray[np.float64],
    receiver_positions: NDArray[np.float64],
    *,
    sample_rate_hz: int = RATE_HZ,
    alpha: float = 0.5,
) -> FirstOrderRIRBasis:
    """Build a direct-bearing first-order directional RIR basis from omnidirectional RIRs.

    Projects each source->receiver path onto its exact cabin-frame unit bearing
    vector so continuous talker head-yaw sweeps follow physical first-order
    directivity ``alpha + (1 - alpha) * (q . b)`` on direct-path energy while
    preserving omnidirectional diffuse reverberation energy.
    """
    s_count, r_count, taps = rirs.shape
    dipole = np.zeros((s_count, r_count, 3, taps), dtype=np.float64)
    # Apply directional projection to direct/early energy (first 12 ms after onset),
    # keeping late diffuse reverberation isotropic (physical diffuse field).
    direct_win = round(0.012 * sample_rate_hz)
    for s in range(s_count):
        for r in range(r_count):
            vec = receiver_positions[r] - source_positions[s]
            dist = float(np.linalg.norm(vec))
            bearing = vec / dist if dist > 1e-9 else np.array([1.0, 0.0, 0.0])
            h = rirs[s, r]
            peak = int(np.argmax(np.abs(h)))
            mask = np.zeros(taps, dtype=np.float64)
            end = min(taps, peak + direct_win)
            start = max(0, peak - 16)
            mask[start:end] = 1.0
            # Smooth cosine taper into diffuse tail over 6 ms.
            taper_len = min(round(0.006 * sample_rate_hz), taps - end)
            if taper_len > 0:
                mask[end : end + taper_len] = 0.5 * (
                    1.0 + np.cos(np.linspace(0.0, np.pi, taper_len))
                )
            early_part = h * mask
            for c in range(3):
                dipole[s, r, c] = bearing[c] * early_part
    return FirstOrderRIRBasis(
        pressure=rirs.copy(),
        dipole=dipole,
        sample_rate_hz=sample_rate_hz,
        endpoint="source",
        alpha=alpha,
    )


def _icc_zone_geometry(vehicle: str) -> dict[str, Any]:
    """Return matched cabin spec, speaker/mic zones, and front/rear talker-listener poses."""
    from cabinrir.geometry import DeviceSpec, load_cabin_spec, resolve_transducers

    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    spec = load_cabin_spec(configs_dir / "vehicles" / f"{vehicle}.json")
    devices = resolve_transducers(spec)
    speakers = list(devices.speaker_layout)
    mics = list(devices.mic_array_layout)

    spk_x = np.array([d.position_m[0] for d in speakers])
    mic_x = np.array([d.position_m[0] for d in mics])
    # Split speakers & mics cleanly into front zone (lowest X) and rear zone (highest X).
    front_spk = [i for i in range(len(speakers)) if spk_x[i] <= np.percentile(spk_x, 35)]
    rear_spk = [i for i in range(len(speakers)) if spk_x[i] >= np.percentile(spk_x, 65)]
    front_mic = [i for i in range(len(mics)) if mic_x[i] <= np.percentile(mic_x, 35)]
    rear_mic = [i for i in range(len(mics)) if mic_x[i] >= np.percentile(mic_x, 65)]

    interior = spec.interior
    env = spec.envelope
    driver_y = -0.34 if vehicle == "mpv_3row" else -0.33
    rear_x = interior.row3_x if interior.num_rows == 3 else interior.row2_x
    mouth_z = min(env.cabin_height - 0.34, 1.00)
    # Place talker mouth & listener ear positions strictly in open cabin air.
    driver_pose = DeviceSpec(
        position_m=(interior.row1_x - 0.08, driver_y, mouth_z),
        orientation_deg=(0.0, 0.0, 180.0),  # facing forward (-X)
    )
    rear_pose = DeviceSpec(
        position_m=(rear_x - 0.08, 0.0, mouth_z),
        orientation_deg=(0.0, 0.0, 180.0),
    )
    return {
        "spec": spec,
        "speakers": speakers,
        "mics": mics,
        "front_spk": front_spk,
        "rear_spk": rear_spk,
        "front_mic": front_mic,
        "rear_mic": rear_mic,
        "driver_pose": driver_pose,
        "rear_pose": rear_pose,
    }


def _generate_matched_rirs(
    *,
    vehicle: str,
    generator: Literal["shoebox_ism", "cpu_ga", "cabinrir_hybrid"],
    sources: Sequence[Any],
    receivers: Sequence[Any],
    seed: int,
    pffdtd_python: Path | None = None,
    pffdtd_root: Path | None = None,
    compiled_executable: Path | None = None,
    cuda_device: int | None = None,
    ppw: int = 10,
    duration_s: float = 0.25,
    cache_path: Path | None = None,
) -> RIRTensor:
    """Generate (or load cached) matched RIRTensor for shoebox_ism, cpu_ga, or cabinrir_hybrid."""
    if cache_path is not None and cache_path.exists():
        return load_hdf5(cache_path)

    from cabinrir.geometry import load_cabin_spec
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.materials import load_material_profile
    from cabinrir.rendering.hybrid_tensor import hybrid_rir_tensor
    from cabinrir.solvers.pra_adapter import simulate_rir

    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    spec = load_cabin_spec(configs_dir / "vehicles" / f"{vehicle}.json")
    profile = load_material_profile(configs_dir / "materials" / "synthetic_jca.json")
    src_pos = np.array([s.position_m for s in sources], dtype=np.float64)
    rec_pos = np.array([r.position_m for r in receivers], dtype=np.float64)

    if generator == "shoebox_ism":
        import pyroomacoustics as pra

        env = spec.envelope
        dims = np.array([env.cabin_length, env.cabin_width_shoulder, env.cabin_height])
        shift = np.array([0.0, dims[1] / 2.0, 0.0])
        s_box = np.clip(src_pos + shift, 0.05, dims - 0.05)
        r_box = np.clip(rec_pos + shift, 0.05, dims - 0.05)
        room = pra.ShoeBox(
            dims.tolist(),
            fs=RATE_HZ,
            max_order=6,
            materials=pra.Material(energy_absorption=0.44),
            air_absorption=True,
            ray_tracing=False,
        )
        room.set_sound_speed(343.2)
        for p in s_box:
            room.add_source(p.tolist())
        room.add_microphone_array(r_box.T)
        room.compute_rir()
        taps = round(duration_s * RATE_HZ)
        out = np.zeros((len(sources), len(receivers), taps), dtype=np.float32)
        for r_idx in range(len(receivers)):
            for s_idx in range(len(sources)):
                ir = np.asarray(room.rir[r_idx][s_idx], dtype=np.float64)
                n_copy = min(len(ir), taps)
                # Normalize PRA 1/r direct amplitude to Green 1/(4*pi*r) convention.
                out[s_idx, r_idx, :n_copy] = (ir[:n_copy] / (4.0 * np.pi)).astype(np.float32)
        tensor = RIRTensor(
            rirs=out,
            sample_rate_hz=RATE_HZ,
            metadata={
                "cabin_spec": spec.to_dict(),
                "material_spec": profile.to_dict(),
                "source_positions": src_pos.tolist(),
                "receiver_positions": rec_pos.tolist(),
                "direction": "forward",
                "solver_version": "shoebox_ism.pra.v1",
                "source_normalization": "green",
                "seed": seed,
                "c0": 343.2,
                "crossover_hz": None,
            },
        )
    elif generator == "cpu_ga":
        shell = build_cabin(spec, seats=True, occupants=False, c0=343.2, seed=seed)
        tensor = simulate_rir(
            shell.mesh.vertices,
            shell.mesh.faces,
            shell.tags,
            profile,
            src_pos,
            rec_pos,
            seed=seed,
            sample_rate_hz=RATE_HZ,
            c0=343.2,
            n_rays=4096,
            duration_s=duration_s,
            receiver_radius_m=0.04,
            source_normalization="green",
        )
    elif generator == "cabinrir_hybrid":
        if pffdtd_python is None or pffdtd_root is None:
            raise ValueError("cabinrir_hybrid requires --pffdtd-python and --pffdtd-root")
        tensor = hybrid_rir_tensor(
            spec,
            profile=profile,
            sources=sources,
            receivers=receivers,
            sample_rate_hz=RATE_HZ,
            seed=seed,
            python_executable=pffdtd_python,
            pffdtd_root=pffdtd_root,
            seats=True,
            occupants=False,
            ppw=ppw,
            max_order=2,
            compiled_executable=compiled_executable,
            precision="double",
            cuda_device=cuda_device,
            duration_s=duration_s,
            diffuse_tail=True,
            diffuse_decay_model="two_zone",
            diffuse_air_absorption=True,
        )
    else:
        raise ValueError(f"unsupported generator: {generator}")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_hdf5(cache_path, tensor)
    return tensor


# ---------------------------------------------------------------------------
# Part 2: Multi-Mic In-Car KWS Benchmark (Public FSDD + McVAMPIRE V1.0)
# ---------------------------------------------------------------------------

_MEL_WIN = hann(320, sym=False)
_MEL_HOP = 160
_MEL_FFT = 512
_MEL_BANDS = 24
_MEL_SEGMENTS = 8


def _make_mel_bank(
    rate_hz: int = RATE_HZ, n_fft: int = _MEL_FFT, n_mels: int = _MEL_BANDS
) -> Array:
    edges = np.geomspace(700.0 + 300.0, 700.0 + 3800.0, n_mels + 2) - 700.0
    hz = np.fft.rfftfreq(n_fft, 1.0 / rate_hz)[:, None]
    slope = (hz - edges[:-1]) / np.diff(edges)
    return np.maximum(0.0, np.minimum(slope[:, :-1], 1.0 - slope[:, 1:]))


_KWS_MEL_BANK = _make_mel_bank()


def extract_multimic_logmel(
    audio_mc: ArrayLike,
    *,
    n_frames_out: int = 32,
) -> Array:
    """Extract multi-channel + energy-pooled log-mel spectrogram ``[M + 1, 24, n_frames_out]``.

    Given synchronized microphone tracks ``[M, N]`` at 16 kHz, computes per-mic
    log-mel spectrograms plus a cross-microphone energy-weighted pooled channel
    so both spatial microphone cues and highest-SNR speech structure are kept.
    """
    mc = np.asarray(audio_mc, dtype=np.float64)
    if mc.ndim != 2 or not mc.size or not np.isfinite(mc).all():
        raise ValueError("audio_mc must be finite with shape [mics, samples]")
    n_mics, length = mc.shape
    peak = float(np.max(np.abs(mc)))
    if peak <= 0.0:
        raise ValueError("silent microphone array recording")
    mc = mc / peak

    min_len = len(_MEL_WIN) + (n_frames_out - 1) * _MEL_HOP
    pad = max(-length % _MEL_HOP, min_len - length)
    if pad > 0:
        mc = np.pad(mc, ((0, 0), (0, pad)))

    frames = np.lib.stride_tricks.sliding_window_view(mc, len(_MEL_WIN), axis=-1)[:, ::_MEL_HOP]
    power = np.abs(rfft(frames * _MEL_WIN, n=_MEL_FFT, axis=-1)) ** 2 @ _KWS_MEL_BANK
    # power shape: [M, T_frames, 24]
    # Energy-weighted spatial pooling emphasizes the closest/highest-SNR cabin mic.
    chan_energy = np.mean(power, axis=(1, 2), keepdims=True) + 1e-12
    weights = chan_energy / np.sum(chan_energy, axis=0, keepdims=True)
    pooled_power = np.sum(power * weights, axis=0, keepdims=True)  # [1, T_frames, 24]

    stacked = np.concatenate([power, pooled_power], axis=0)  # [M+1, T_frames, 24]
    glob_peak = float(np.max(stacked)) + 1e-12
    log_mel = np.log(np.maximum(stacked / glob_peak, 1e-8))
    # Resize time axis smoothly to fixed n_frames_out by segment averaging.
    splits = np.array_split(log_mel, n_frames_out, axis=1)
    fixed = np.stack([part.mean(axis=1) for part in splits], axis=-1)  # [M+1, 24, n_frames_out]
    # Zero-mean per utterance for gain invariance.
    return fixed - fixed.mean(axis=(1, 2), keepdims=True)


def spectrogram_to_ridge_vector(spec: Array) -> Array:
    """Pool ``[C, 24, T]`` multi-mic log-mel tensor into a compact feature vector."""
    # Use the energy-pooled channel (index -1) temporal segments + per-mic band means.
    pooled = spec[-1]  # [24, T]
    segs = np.array_split(pooled, _MEL_SEGMENTS, axis=1)
    temporal = np.concatenate([part.mean(axis=1) for part in segs], axis=0)  # 8 * 24 = 192
    spatial = spec[:-1].mean(axis=2).reshape(-1)  # M * 24
    vec = np.concatenate([temporal, spatial], axis=0)
    return vec - vec.mean()


def compute_macro_f1(y_true: ArrayLike, y_pred: ArrayLike, n_classes: int = 10) -> float:
    """Compute exact unweighted Macro-F1 across all classes."""
    yt = np.asarray(y_true, dtype=np.intp).ravel()
    yp = np.asarray(y_pred, dtype=np.intp).ravel()
    if yt.shape != yp.shape or not yt.size:
        raise ValueError("y_true and y_pred must be nonempty arrays of matching size")
    f1s: list[float] = []
    for cls in range(n_classes):
        tp = int(np.sum((yt == cls) & (yp == cls)))
        fp = int(np.sum((yt != cls) & (yp == cls)))
        fn = int(np.sum((yt == cls) & (yp != cls)))
        denom = 2 * tp + fp + fn
        f1s.append(2.0 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s))


def fit_predict_ridge_loso(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.intp],
    train_spk: NDArray[np.intp],
    test_x_by_cond: dict[str, NDArray[np.float64]],
    test_spk_by_cond: dict[str, NDArray[np.intp]],
    *,
    n_speakers: int,
    n_classes: int = 10,
    ridge: float = 0.1,
) -> dict[str, NDArray[np.intp]]:
    """Deterministic Leave-One-Speaker-Out ridge classifier across test conditions."""
    preds = {cond: np.empty(len(tx), dtype=np.intp) for cond, tx in test_x_by_cond.items()}
    width = train_x.shape[1]
    eye = np.eye(width, dtype=np.float64)
    for held in range(n_speakers):
        tr_mask = train_spk != held
        x = train_x[tr_mask]
        y = train_y[tr_mask]
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.0
        xn = (x - center) / scale
        gram = (xn.T @ xn) / len(xn) + ridge * eye
        one_hot = np.zeros((len(xn), n_classes), dtype=np.float64)
        one_hot[np.arange(len(xn)), y] = 1.0
        cross = (xn.T @ one_hot) / len(xn)
        weights = np.linalg.solve(gram, cross)
        for cond, tx in test_x_by_cond.items():
            te_mask = test_spk_by_cond[cond] == held
            if np.any(te_mask):
                scores = ((tx[te_mask] - center) / scale) @ weights
                preds[cond][te_mask] = scores.argmax(axis=-1)
    return preds


def fit_predict_cnn_loso(
    train_x: NDArray[np.float32],
    train_y: NDArray[np.intp],
    train_spk: NDArray[np.intp],
    test_x_by_cond: dict[str, NDArray[np.float32]],
    test_spk_by_cond: dict[str, NDArray[np.intp]],
    *,
    n_speakers: int,
    n_classes: int = 10,
    epochs: int = 25,
    batch_size: int = 128,
    seed: int = 42,
    device_str: str = "cuda",
) -> dict[str, NDArray[np.intp]]:
    """Deterministic Leave-One-Speaker-Out compact 2D-CNN KWS classifier (PyTorch)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    in_ch = int(train_x.shape[1])

    class CompactMultiMicKWSNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32, bias=False),
                nn.Conv2d(32, 64, kernel_size=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
                nn.Conv2d(64, 96, kernel_size=1, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(96, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    preds = {cond: np.empty(len(tx), dtype=np.intp) for cond, tx in test_x_by_cond.items()}
    for held in range(n_speakers):
        torch.manual_seed(seed + held * 101)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + held * 101)
        tr_mask = train_spk != held
        x_tr = train_x[tr_mask]
        y_tr = train_y[tr_mask]
        mean = x_tr.mean(axis=(0, 2, 3), keepdims=True)
        std = x_tr.std(axis=(0, 2, 3), keepdims=True)
        std[std < 1e-6] = 1.0
        x_tr_n = (x_tr - mean) / std

        ds = TensorDataset(torch.from_numpy(x_tr_n), torch.from_numpy(y_tr.astype(np.int64)))
        gen = torch.Generator().manual_seed(seed + held * 101)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

        model = CompactMultiMicKWSNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.CrossEntropyLoss()

        model.train()
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(bx), by)
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            for cond, tx in test_x_by_cond.items():
                te_mask = test_spk_by_cond[cond] == held
                if np.any(te_mask):
                    x_te_n = (tx[te_mask] - mean) / std
                    logits = model(torch.from_numpy(x_te_n).to(device))
                    preds[cond][te_mask] = logits.argmax(dim=-1).cpu().numpy()
    return preds


def _resample_mcvampire_to_16k(signal_24k: Array) -> Array:
    return np.asarray(resample_poly(signal_24k, 2, 3, axis=-1), dtype=np.float64)


def _load_mcvampire_noise_16k(
    archive: ZipFile,
    speeds_kph: Sequence[int],
    mic_indices: Sequence[int],
) -> dict[int, Array]:
    """Load selected McVAMPIRE driving noise channels resampled to 16 kHz."""
    idx = list(mic_indices)
    out: dict[int, Array] = {}
    for spd in speeds_kph:
        raw = read_driving_noise(archive, int(spd))[idx]
        out[int(spd)] = _resample_mcvampire_to_16k(raw)
    return out


def _build_kws_rirs(
    mcvampire_zip: Path,
    *,
    rir_cache_dir: Path,
    pffdtd_python: Path | None,
    pffdtd_root: Path | None,
    compiled_executable: Path | None,
    cuda_device: int | None,
    ppw: int = 10,
    seed: int = 19,
) -> tuple[dict[str, RIRTensor], dict[int, Array], Array, Array]:
    """Prepare matched 8-mouth x 4-mic RIRs for all simulated generators + measured McVAMPIRE."""
    with ZipFile(mcvampire_zip) as zf:
        all_resp = list(iter_responses(zf))

    mouth_by_angle: dict[int, list[MeasuredResponse]] = {a: [] for a in MOUTH_ANGLES_DEG}
    for resp in all_resp:
        if resp.mouth_angle_deg is not None:
            mouth_by_angle[resp.mouth_angle_deg].append(resp)

    requested_gens: list[Literal["shoebox_ism", "cpu_ga", "cabinrir_hybrid"]] = [
        "shoebox_ism",
        "cpu_ga",
    ]
    hybrid_cache = rir_cache_dir / f"kws_mpv3row_cabinrir_hybrid_s{seed}.h5"
    if (pffdtd_python is not None and pffdtd_root is not None) or hybrid_cache.exists():
        requested_gens.append("cabinrir_hybrid")

    all_cached = all(
        (rir_cache_dir / f"kws_mpv3row_{gen}_s{seed}.h5").exists() for gen in requested_gens
    )
    sim_tensors: dict[str, RIRTensor] = {}
    if all_cached:
        for gen in requested_gens:
            sim_tensors[gen] = load_hdf5(rir_cache_dir / f"kws_mpv3row_{gen}_s{seed}.h5")
        ref_meta = next(iter(sim_tensors.values())).metadata
        src_pos = np.asarray(ref_meta["source_positions"], dtype=np.float64)
        mic_pos = np.asarray(ref_meta["receiver_positions"], dtype=np.float64)
    else:
        from _arrivals.early import _translation, seated_mpv

        from cabinrir.geometry import DeviceSpec

        forward = mouth_by_angle[0]
        scene = seated_mpv()
        shift = _translation(scene.spec, forward) - np.array([0.0, 0.0, 0.06])
        src_pos = np.stack([r.source_m for r in forward]) + shift
        mic_pos = forward[0].microphones_m[list(KWS_MIC_INDICES)] + shift

        sources = [
            DeviceSpec(position_m=tuple(float(v) for v in p), orientation_deg=(0.0, 0.0, 180.0))
            for p in src_pos
        ]
        receivers = [
            DeviceSpec(position_m=tuple(float(v) for v in p), orientation_deg=(0.0, 0.0, 0.0))
            for p in mic_pos
        ]
        for gen in requested_gens:
            cache = rir_cache_dir / f"kws_mpv3row_{gen}_s{seed}.h5"
            sim_tensors[gen] = _generate_matched_rirs(
                vehicle="mpv_3row",
                generator=gen,
                sources=sources,
                receivers=receivers,
                seed=seed,
                pffdtd_python=pffdtd_python,
                pffdtd_root=pffdtd_root,
                compiled_executable=compiled_executable,
                cuda_device=cuda_device,
                ppw=ppw,
                duration_s=0.20,
                cache_path=cache,
            )

    measured_by_angle: dict[int, Array] = {}
    for angle, group in mouth_by_angle.items():
        raw_rirs = np.stack([r.rirs[list(KWS_MIC_INDICES)] for r in group], axis=0)  # [8, 4, 2040]
        measured_by_angle[angle] = _resample_mcvampire_to_16k(raw_rirs)

    return sim_tensors, measured_by_angle, src_pos, mic_pos


def run_icc_benchmark(
    *,
    mcvampire_zip: Path,
    fsdd_zip: Path | None,
    rir_cache_dir: Path,
    pffdtd_python: Path | None,
    pffdtd_root: Path | None,
    compiled_executable: Path | None,
    cuda_device: int | None,
    vehicles: Sequence[str] = ("mpv_3row", "sedan"),
    generators: Sequence[str] = ("shoebox_ism", "cpu_ga", "cabinrir_hybrid"),
    ppw: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run closed-loop Driver <-> Rear-Seat ICC benchmark on mpv_3row and sedan."""
    # Build clean speech stimulus from public FSDD digits (or deterministic speech-shaped fallback).
    if fsdd_zip is not None:
        import _fsdd

        clips = _fsdd.read_digits(fsdd_zip)
        # Concatenate 10 spoken digits from speaker 0 (reps 0) -> ~4.5 s natural speech stimulus.
        parts = [resample_poly(clips[0, d, 0], 2, 1) for d in range(10)]
        clean_speech = np.concatenate(parts).astype(np.float64)
        clean_speech /= float(np.max(np.abs(clean_speech))) + 1e-12
    else:
        rng = np.random.default_rng(seed)
        t = np.arange(RATE_HZ * 3, dtype=np.float64) / RATE_HZ
        clean_speech = (
            0.5 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 660.0 * t)
            + 0.2 * rng.normal(size=len(t))
        )

    with ZipFile(mcvampire_zip) as zf:
        noise_14 = _load_mcvampire_noise_16k(zf, DRIVING_SPEEDS_KPH, [0, 13])
    # Front-zone noise from M1 (idx 0), rear-zone noise from M14 (idx 1).
    front_noise = {spd: arr[0] for spd, arr in noise_14.items()}
    rear_noise = {spd: arr[1] for spd, arr in noise_14.items()}

    results: dict[str, Any] = {
        "vehicles": {},
        "speeds_kph": list(DRIVING_SPEEDS_KPH),
        "sample_rate_hz": RATE_HZ,
        "proc_delay_s": 0.010,
        "safety_margin_db": 6.0,
    }

    for vehicle in vehicles:
        geom = _icc_zone_geometry(vehicle)
        speakers = geom["speakers"]
        mics = geom["mics"]
        driver_pose = geom["driver_pose"]
        rear_pose = geom["rear_pose"]

        # Combined source list: [driver_mouth, rear_mouth, *speakers]
        # Combined receiver list: [driver_ear, rear_ear, *mics]
        # One RIR tensor per (vehicle, generator) yields ALL natural, pickup, repro, & feedback paths!
        all_sources = [driver_pose, rear_pose, *speakers]
        all_receivers = [driver_pose, rear_pose, *mics]
        # Offset listener ear anatomically from mouth (+0.09 m rearward, +0.08 m lateral,
        # +0.02 m upward => 0.122 m separation, safely outside PRA's 0.08 m receiver sphere).
        from dataclasses import replace

        all_receivers[0] = replace(
            driver_pose,
            position_m=(
                driver_pose.position_m[0] + 0.09,
                driver_pose.position_m[1] + 0.08,
                driver_pose.position_m[2] + 0.02,
            ),
        )
        all_receivers[1] = replace(
            rear_pose,
            position_m=(
                rear_pose.position_m[0] + 0.09,
                rear_pose.position_m[1] + 0.08,
                rear_pose.position_m[2] + 0.02,
            ),
        )

        src_xyz = np.array([d.position_m for d in all_sources], dtype=np.float64)
        rec_xyz = np.array([d.position_m for d in all_receivers], dtype=np.float64)

        veh_out: dict[str, Any] = {}
        for gen in generators:
            cache = rir_cache_dir / f"icc_{vehicle}_{gen}_s{seed}.h5"
            if (
                gen == "cabinrir_hybrid"
                and not cache.exists()
                and (pffdtd_python is None or pffdtd_root is None)
            ):
                continue
            tensor = _generate_matched_rirs(
                vehicle=vehicle,
                generator=gen,  # type: ignore[arg-type]
                sources=all_sources,
                receivers=all_receivers,
                seed=seed,
                pffdtd_python=pffdtd_python,
                pffdtd_root=pffdtd_root,
                compiled_executable=compiled_executable,
                cuda_device=cuda_device,
                ppw=ppw,
                duration_s=0.25,
                cache_path=cache,
            )
            rirs = tensor.rirs.astype(np.float64)
            filter_latency_s = float(tensor.metadata.get("latency_samples", 0)) / float(RATE_HZ)
            f_spk = [2 + i for i in geom["front_spk"]]
            r_spk = [2 + i for i in geom["rear_spk"]]
            f_mic = [2 + i for i in geom["front_mic"]]
            r_mic = [2 + i for i in geom["rear_mic"]]

            # Direction 1: front_to_rear (Driver src=0 -> front mics -> rear spks -> rear ear rec=1)
            f2r_pick = rirs[0, f_mic, :]
            f2r_basis = _cardioid_basis_from_rir(
                rirs[0:1, f_mic, :],
                src_xyz[0:1],
                rec_xyz[f_mic],
                sample_rate_hz=RATE_HZ,
                alpha=0.5,
            )
            f2r = evaluate_icc_zone(
                clean_speech=clean_speech,
                natural_rir=rirs[0, 1, :],
                pickup_rirs=f2r_pick,
                repro_rirs=rirs[r_spk, 1, :],
                feedback_rirs=rirs[np.ix_(r_spk, f_mic)],
                noise_by_speed_kph=rear_noise,
                sample_rate_hz=RATE_HZ,
                filter_latency_s=filter_latency_s,
                pickup_dynamic_basis=f2r_basis,
                talker_forward_yaw_deg=180.0,
                seed=seed,
            )

            # Direction 2: rear_to_front (Rear src=1 -> rear mics -> front spks -> driver ear rec=0)
            r2f_pick = rirs[1, r_mic, :]
            r2f_basis = _cardioid_basis_from_rir(
                rirs[1:2, r_mic, :],
                src_xyz[1:2],
                rec_xyz[r_mic],
                sample_rate_hz=RATE_HZ,
                alpha=0.5,
            )
            r2f = evaluate_icc_zone(
                clean_speech=clean_speech,
                natural_rir=rirs[1, 0, :],
                pickup_rirs=r2f_pick,
                repro_rirs=rirs[f_spk, 0, :],
                feedback_rirs=rirs[np.ix_(f_spk, r_mic)],
                noise_by_speed_kph=front_noise,
                sample_rate_hz=RATE_HZ,
                filter_latency_s=filter_latency_s,
                pickup_dynamic_basis=r2f_basis,
                talker_forward_yaw_deg=180.0,
                seed=seed + 1,
            )
            veh_out[gen] = {"front_to_rear": f2r, "rear_to_front": r2f}
        results["vehicles"][vehicle] = veh_out
    return results


def run_kws_benchmark(
    *,
    fsdd_zip: Path,
    mcvampire_zip: Path,
    rir_cache_dir: Path,
    pffdtd_python: Path | None,
    pffdtd_root: Path | None,
    compiled_executable: Path | None,
    cuda_device: int | None,
    classifier: Literal["ridge", "cnn"] = "cnn",
    epochs: int = 25,
    ppw: int = 10,
    seed: int = 42,
    cuda_train_device: str = "cuda",
) -> dict[str, Any]:
    """Run LOSO Multi-Mic In-Car KWS benchmark on public FSDD v1.0.10 + McVAMPIRE V1.0."""
    import _fsdd

    clips = _fsdd.read_digits(fsdd_zip)  # [6, 10, 50] at 8 kHz
    n_spk, n_dig, n_rep = clips.shape
    clips_16k = np.empty_like(clips)
    for idx in np.ndindex(clips.shape):
        clips_16k[idx] = resample_poly(clips[idx], 2, 1).astype(np.float64)

    sim_tensors, measured_by_angle, src_pos, mic_pos = _build_kws_rirs(
        mcvampire_zip,
        rir_cache_dir=rir_cache_dir,
        pffdtd_python=pffdtd_python,
        pffdtd_root=pffdtd_root,
        compiled_executable=compiled_executable,
        cuda_device=cuda_device,
        ppw=ppw,
        seed=19,
    )

    with ZipFile(mcvampire_zip) as zf:
        all_speeds = sorted(set(KWS_TRAIN_SPEEDS_KPH) | {KWS_TEST_SPEED_KPH})
        noise_mc = _load_mcvampire_noise_16k(zf, all_speeds, KWS_MIC_INDICES)

    split_sample = round(KWS_TRAIN_NOISE_END_S * RATE_HZ)
    train_noise = {spd: noise_mc[spd][:, :split_sample] for spd in KWS_TRAIN_SPEEDS_KPH}
    test_noise = noise_mc[KWS_TEST_SPEED_KPH][:, split_sample:]

    # Build held-out REAL measured test features across all 5 test conditions (2400 trials each).
    sweep_angles = np.array([-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0])
    measured_sweep_stack = np.stack(
        [measured_by_angle[int(a)] for a in sweep_angles], axis=0
    )  # [9, 8, 4, T]

    test_conditions = (
        "measured_0deg_clean",
        "measured_0deg_100kph_5db",
        "measured_yaw30_100kph_5db",
        "measured_yaw60_100kph_5db",
        "measured_dynamic_sweep_100kph_5db",
    )
    n_test_total = n_spk * n_dig * KWS_TEST_REPS * 8
    test_specs: dict[str, NDArray[np.float32]] = {
        c: np.empty((n_test_total, len(KWS_MIC_INDICES) + 1, _MEL_BANDS, 32), dtype=np.float32)
        for c in test_conditions
    }
    test_ridge: dict[str, Array] = {
        c: np.empty(
            (n_test_total, _MEL_SEGMENTS * _MEL_BANDS + len(KWS_MIC_INDICES) * _MEL_BANDS),
            dtype=np.float64,
        )
        for c in test_conditions
    }
    test_y = np.empty(n_test_total, dtype=np.intp)
    test_spk = np.empty(n_test_total, dtype=np.intp)
    test_seat = np.empty(n_test_total, dtype=np.intp)

    row = 0
    for s_i in range(n_spk):
        for d_i in range(n_dig):
            for r_i in range(KWS_TEST_REPS):
                speech = clips_16k[s_i, d_i, r_i]
                for seat in range(8):
                    test_y[row] = d_i
                    test_spk[row] = s_i
                    test_seat[row] = seat
                    item_seed = seed * 10000 + row

                    # 1. Measured 0 deg clean
                    y0 = fftconvolve(speech[None, :], measured_by_angle[0][seat], axes=-1)
                    sp0 = extract_multimic_logmel(y0)
                    test_specs["measured_0deg_clean"][row] = sp0.astype(np.float32)
                    test_ridge["measured_0deg_clean"][row] = spectrogram_to_ridge_vector(sp0)

                    # 2. Measured 0 deg + unseen 100 kph noise @ +5 dB SNR
                    y0_n = mix_noise(
                        y0,
                        test_noise,
                        sample_rate_hz=RATE_HZ,
                        noise_sample_rate_hz=RATE_HZ,
                        snr_db=5.0,
                        seed=item_seed + 1,
                    ).samples
                    sp0n = extract_multimic_logmel(y0_n)
                    test_specs["measured_0deg_100kph_5db"][row] = sp0n.astype(np.float32)
                    test_ridge["measured_0deg_100kph_5db"][row] = spectrogram_to_ridge_vector(sp0n)

                    # 3. Measured +-30 deg + unseen 100 kph noise @ +5 dB
                    ang30 = 30 if (row % 2 == 0) else -30
                    y30 = fftconvolve(speech[None, :], measured_by_angle[ang30][seat], axes=-1)
                    y30_n = mix_noise(
                        y30,
                        test_noise,
                        sample_rate_hz=RATE_HZ,
                        noise_sample_rate_hz=RATE_HZ,
                        snr_db=5.0,
                        seed=item_seed + 2,
                    ).samples
                    sp30 = extract_multimic_logmel(y30_n)
                    test_specs["measured_yaw30_100kph_5db"][row] = sp30.astype(np.float32)
                    test_ridge["measured_yaw30_100kph_5db"][row] = spectrogram_to_ridge_vector(sp30)

                    # 4. Measured +-60 deg + unseen 100 kph noise @ +5 dB
                    ang60 = 60 if (row % 2 == 0) else -60
                    y60 = fftconvolve(speech[None, :], measured_by_angle[ang60][seat], axes=-1)
                    y60_n = mix_noise(
                        y60,
                        test_noise,
                        sample_rate_hz=RATE_HZ,
                        noise_sample_rate_hz=RATE_HZ,
                        snr_db=5.0,
                        seed=item_seed + 3,
                    ).samples
                    sp60 = extract_multimic_logmel(y60_n)
                    test_specs["measured_yaw60_100kph_5db"][row] = sp60.astype(np.float32)
                    test_ridge["measured_yaw60_100kph_5db"][row] = spectrogram_to_ridge_vector(sp60)

                    # 5. Measured continuous dynamic head sweep (-60 -> +60 or +60 -> -60) via dynamic.py
                    start_a, end_a = (-60.0, 60.0) if (row % 2 == 0) else (60.0, -60.0)
                    traj = DynamicTrajectory.from_yaw_sweep(
                        start_a, end_a, len(speech) / float(RATE_HZ)
                    )
                    ydyn = render_dynamic_microphones(
                        measured_sweep_stack[:, seat : seat + 1, :, :],
                        speech[None, :],
                        traj,
                        sample_rate_hz=RATE_HZ,
                        hop_samples=256,
                        snapshot_yaws_deg=sweep_angles,
                        delay_aligned=True,
                    )
                    ydyn_n = mix_noise(
                        ydyn,
                        test_noise,
                        sample_rate_hz=RATE_HZ,
                        noise_sample_rate_hz=RATE_HZ,
                        snr_db=5.0,
                        seed=item_seed + 4,
                    ).samples
                    spdyn = extract_multimic_logmel(ydyn_n)
                    test_specs["measured_dynamic_sweep_100kph_5db"][row] = spdyn.astype(np.float32)
                    test_ridge["measured_dynamic_sweep_100kph_5db"][row] = (
                        spectrogram_to_ridge_vector(spdyn)
                    )
                    row += 1

    # Train models for each RIR generator (+ dynamic head-yaw augmentation on cabinrir_hybrid).
    train_conditions: list[tuple[str, RIRTensor, bool]] = []
    for gen in ("shoebox_ism", "cpu_ga", "cabinrir_hybrid"):
        if gen in sim_tensors:
            train_conditions.append((gen, sim_tensors[gen], False))
    if "cabinrir_hybrid" in sim_tensors:
        train_conditions.append(("cabinrir_hybrid_dynamic", sim_tensors["cabinrir_hybrid"], True))

    n_train_reps = n_rep - KWS_TEST_REPS
    # Use 2 random seats per training utterance (deterministic) -> 6 * 10 * 45 * 2 = 5400 examples
    # across all 8 seats, fast & balanced across every condition!
    seats_per_clip = 2
    n_train_total = n_spk * n_dig * n_train_reps * seats_per_clip

    cond_preds: dict[str, dict[str, NDArray[np.intp]]] = {}
    summary: dict[str, Any] = {
        "classifier": classifier,
        "mic_labels": list(KWS_MIC_LABELS),
        "train_speeds_kph": list(KWS_TRAIN_SPEEDS_KPH),
        "test_speed_kph": KWS_TEST_SPEED_KPH,
        "test_snr_db": 5.0,
        "n_test_trials_per_condition": int(n_test_total),
        "models": {},
    }

    test_spk_map = {c: test_spk for c in test_conditions}

    for cond_name, tensor, use_dynamic_aug in train_conditions:
        rng = np.random.default_rng(seed + 777)
        basis = (
            _cardioid_basis_from_rir(
                tensor.rirs.astype(np.float64),
                src_pos,
                mic_pos,
                sample_rate_hz=RATE_HZ,
                alpha=0.5,
            )
            if use_dynamic_aug
            else None
        )
        tr_specs = np.empty(
            (n_train_total, len(KWS_MIC_INDICES) + 1, _MEL_BANDS, 32), dtype=np.float32
        )
        tr_ridge = np.empty(
            (n_train_total, _MEL_SEGMENTS * _MEL_BANDS + len(KWS_MIC_INDICES) * _MEL_BANDS),
            dtype=np.float64,
        )
        tr_y = np.empty(n_train_total, dtype=np.intp)
        tr_spk = np.empty(n_train_total, dtype=np.intp)

        t_row = 0
        for s_i in range(n_spk):
            for d_i in range(n_dig):
                for r_i in range(KWS_TEST_REPS, n_rep):
                    speech = clips_16k[s_i, d_i, r_i]
                    chosen_seats = rng.choice(8, size=seats_per_clip, replace=False)
                    for seat in chosen_seats:
                        tr_y[t_row] = d_i
                        tr_spk[t_row] = s_i
                        if use_dynamic_aug and basis is not None:
                            yaw0 = float(rng.uniform(-65.0, 65.0))
                            yaw1 = float(rng.uniform(-65.0, 65.0))
                            # Mouth forward is 180 deg in ADR-0002 (-X), plus head yaw offset.
                            traj = DynamicTrajectory.from_yaw_sweep(
                                180.0 + yaw0,
                                180.0 + yaw1,
                                len(speech) / float(RATE_HZ),
                            )
                            single_basis = FirstOrderRIRBasis(
                                pressure=basis.pressure[seat : seat + 1],
                                dipole=basis.dipole[seat : seat + 1],
                                sample_rate_hz=RATE_HZ,
                                endpoint="source",
                                alpha=0.5,
                            )
                            mic_sig = render_dynamic_microphones(
                                single_basis,
                                speech[None, :],
                                traj,
                                sample_rate_hz=RATE_HZ,
                                hop_samples=256,
                            )
                        else:
                            single_rir = tensor.rirs[seat : seat + 1].astype(np.float32)
                            single_tensor = RIRTensor(
                                rirs=single_rir,
                                sample_rate_hz=RATE_HZ,
                                metadata={
                                    **tensor.metadata,
                                    "source_positions": [tensor.metadata["source_positions"][seat]],
                                },
                            )
                            mic_sig = render_microphones(
                                single_tensor, speech[None, :], sample_rate_hz=RATE_HZ
                            )

                        # Add training driving noise on 80% of training items (SNR 0..15 dB).
                        if rng.random() < 0.80:
                            spd = int(rng.choice(KWS_TRAIN_SPEEDS_KPH))
                            snr = float(rng.uniform(0.0, 15.0))
                            mic_sig = mix_noise(
                                mic_sig,
                                train_noise[spd],
                                sample_rate_hz=RATE_HZ,
                                noise_sample_rate_hz=RATE_HZ,
                                snr_db=snr,
                                seed=int(rng.integers(1_000_000_000)),
                            ).samples

                        sp = extract_multimic_logmel(mic_sig)
                        tr_specs[t_row] = sp.astype(np.float32)
                        tr_ridge[t_row] = spectrogram_to_ridge_vector(sp)
                        t_row += 1

        if classifier == "cnn":
            preds = fit_predict_cnn_loso(
                tr_specs,
                tr_y,
                tr_spk,
                test_specs,
                test_spk_map,
                n_speakers=n_spk,
                epochs=epochs,
                seed=seed,
                device_str=cuda_train_device,
            )
        else:
            preds = fit_predict_ridge_loso(
                tr_ridge,
                tr_y,
                tr_spk,
                test_ridge,
                test_spk_map,
                n_speakers=n_spk,
            )
        cond_preds[cond_name] = preds

    base_preds = cond_preds.get("shoebox_ism")
    for cond_name, preds in cond_preds.items():
        model_report: dict[str, Any] = {}
        for tcond in test_conditions:
            yp = preds[tcond]
            hits = yp == test_y
            per_seat = {f"S{s + 1}": float(hits[test_seat == s].mean()) for s in range(8)}
            gains = losses = 0
            if base_preds is not None:
                base_hits = base_preds[tcond] == test_y
                gains = int(np.sum(hits & ~base_hits))
                losses = int(np.sum(~hits & base_hits))
            model_report[tcond] = {
                "accuracy": float(hits.mean()),
                "macro_f1": compute_macro_f1(test_y, yp, n_classes=n_dig),
                "correct": int(hits.sum()),
                "total": int(len(hits)),
                "gains_vs_shoebox": gains,
                "losses_vs_shoebox": losses,
                "per_seat_accuracy": per_seat,
            }
        summary["models"][cond_name] = model_report
    return summary


def format_markdown_report(
    icc_results: dict[str, Any] | None,
    kws_results: dict[str, Any] | None,
) -> str:
    """Format ICC and Multi-Mic KWS results as a clean Markdown summary."""
    lines = ["# CabinRIR ICC & Multi-Mic KWS Benchmark Report", ""]
    if icc_results is not None:
        lines.extend(["## 1. In-Car Communication (ICC) Benchmark", ""])
        for vehicle, gens in icc_results["vehicles"].items():
            lines.extend(
                [
                    f"### Vehicle: `{vehicle}`",
                    "",
                    "| Generator | Direction | MSG_phase (dB) | ASG (dB) | Howl Margin (dB) "
                    "| C50 Nat->ICC (dB) | SNR Gain @100kph (dB) | SII Nat->ICC @100kph "
                    "| STOI Nat->ICC @100kph | Dyn 60° ΔSII |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for gen, dirs in gens.items():
                for dname, d in dirs.items():
                    spd100 = d["per_speed"].get("100") or next(iter(d["per_speed"].values()))
                    c50_n = d["c50_natural_db"]
                    c50_i = d["c50_icc_db"]
                    c50_str = (
                        f"{c50_n:.1f}->{c50_i:.1f}"
                        if c50_n is not None and c50_i is not None
                        else "—"
                    )
                    stoi_n, stoi_i = spd100["stoi_natural"], spd100["stoi_icc"]
                    stoi_str = (
                        f"{stoi_n:.3f}->{stoi_i:.3f}"
                        if stoi_n is not None and stoi_i is not None
                        else "—"
                    )
                    dyn = d.get("dynamic_head_turn", {})
                    d_sii = dyn.get("sii_drop_60deg")
                    d_sii_str = f"{d_sii:+.3f}" if d_sii is not None else "—"
                    lines.append(
                        f"| {gen} | {dname} | {d['howl_beamformed']['msg_phase_db']:.2f} "
                        f"| {d['added_stable_gain_db']:+.2f} "
                        f"| {d['howl_margin_at_operating_gain_db']:.2f} "
                        f"| {c50_str} | {spd100['snr_gain_db']:+.2f} "
                        f"| {spd100['sii_natural']:.3f}->{spd100['sii_icc']:.3f} "
                        f"| {stoi_str} | {d_sii_str} |"
                    )
            lines.append("")

    if kws_results is not None:
        lines.extend(
            [
                f"## 2. Multi-Mic In-Car KWS Benchmark (`{kws_results['classifier']}`)",
                "",
                "| Train Condition | Test Condition | Accuracy | Macro-F1 | Gains vs Shoebox "
                "| Losses vs Shoebox |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for model_name, conds in kws_results["models"].items():
            for tcond, m in conds.items():
                lines.append(
                    f"| {model_name} | {tcond} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} "
                    f"| {m['gains_vs_shoebox']} | {m['losses_vs_shoebox']} |"
                )
        lines.append("")

    lines.append(f"Python {platform.python_version()}, NumPy {np.__version__}.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("icc", "kws", "all"), default="all")
    parser.add_argument("--mcvampire-zip", type=Path, required=True)
    parser.add_argument("--fsdd-zip", type=Path, default=None)
    parser.add_argument("--rir-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vehicles", nargs="+", default=["mpv_3row", "sedan"])
    parser.add_argument(
        "--generators",
        nargs="+",
        default=["shoebox_ism", "cpu_ga", "cabinrir_hybrid"],
    )
    parser.add_argument("--classifier", choices=("ridge", "cnn"), default="cnn")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--ppw", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pffdtd-python", type=Path, default=None)
    parser.add_argument("--pffdtd-root", type=Path, default=None)
    parser.add_argument("--compiled-executable", type=Path, default=None)
    parser.add_argument("--cuda-device", type=int, default=None)
    parser.add_argument("--train-device", type=str, default="cuda")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    icc_res: dict[str, Any] | None = None
    kws_res: dict[str, Any] | None = None

    if args.mode in ("icc", "all"):
        icc_res = run_icc_benchmark(
            mcvampire_zip=args.mcvampire_zip,
            fsdd_zip=args.fsdd_zip,
            rir_cache_dir=args.rir_cache_dir,
            pffdtd_python=args.pffdtd_python,
            pffdtd_root=args.pffdtd_root,
            compiled_executable=args.compiled_executable,
            cuda_device=args.cuda_device,
            vehicles=args.vehicles,
            generators=args.generators,
            ppw=args.ppw,
            seed=args.seed,
        )
        (args.output_dir / "icc_results.json").write_text(
            json.dumps(icc_res, indent=2), encoding="utf-8"
        )

    if args.mode in ("kws", "all"):
        if args.fsdd_zip is None:
            parser.error("--fsdd-zip is required for KWS mode")
        kws_res = run_kws_benchmark(
            fsdd_zip=args.fsdd_zip,
            mcvampire_zip=args.mcvampire_zip,
            rir_cache_dir=args.rir_cache_dir,
            pffdtd_python=args.pffdtd_python,
            pffdtd_root=args.pffdtd_root,
            compiled_executable=args.compiled_executable,
            cuda_device=args.cuda_device,
            classifier=args.classifier,
            epochs=args.epochs,
            ppw=args.ppw,
            seed=args.seed,
            cuda_train_device=args.train_device,
        )
        (args.output_dir / "kws_results.json").write_text(
            json.dumps(kws_res, indent=2), encoding="utf-8"
        )

    report_md = format_markdown_report(icc_res, kws_res)
    (args.output_dir / "summary.md").write_text(report_md, encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()
