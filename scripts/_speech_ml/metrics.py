"""Objective speech quality, echo cancellation, beamforming and ASR metrics.

Core signal and text metrics rely only on NumPy/Python so unit tests run
offline on CPU without GPU or external ML frameworks. Optional perceptual
metrics (PESQ, STOI) wrap third-party libraries cleanly when installed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

TIE_TOL = 1e-10
_PUNCT_RE = re.compile(r"[^\w\s']", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def _signal_1d(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values)
    if (
        np.ma.isMaskedArray(values)
        or arr.dtype == np.bool_
        or arr.dtype.kind not in "iu f"
        or arr.ndim != 1
        or not arr.size
    ):
        raise ValueError(f"{name} must be a nonempty 1D real array")
    out = arr.astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must contain only finite numbers")
    return out


def _pair_1d(
    a: ArrayLike, b: ArrayLike, name_a: str, name_b: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = _signal_1d(a, name_a)
    y = _signal_1d(b, name_b)
    if x.shape != y.shape:
        raise ValueError(f"{name_a} and {name_b} must have identical shapes")
    return x, y


def _energy(x: NDArray[np.float64], name: str) -> float:
    power = float(np.dot(x, x))
    if not np.isfinite(power) or power <= 0.0:
        raise ValueError(f"{name} must have finite positive energy")
    return power


def erle_db(echo: ArrayLike, residual: ArrayLike) -> float:
    """Echo Return Loss Enhancement in dB: 10 * log10(||echo||^2 / ||residual||^2)."""
    e_in, e_out = _pair_1d(echo, residual, "echo", "residual")
    return float(10.0 * np.log10(_energy(e_in, "echo") / _energy(e_out, "residual")))


def segmental_erle_db(
    echo: ArrayLike,
    residual: ArrayLike,
    *,
    frame_len: int = 320,
    hop: int = 160,
    active_db: float = -40.0,
    eps: float = 1e-12,
) -> float:
    """Mean active-frame ERLE in dB over frames exceeding active_db below peak echo frame."""
    e_in, e_out = _pair_1d(echo, residual, "echo", "residual")
    if type(frame_len) is not int or frame_len <= 0 or frame_len > len(e_in):
        raise ValueError("frame_len must be a positive integer <= signal length")
    if type(hop) is not int or hop <= 0:
        raise ValueError("hop must be a positive integer")
    if isinstance(active_db, bool) or not isinstance(active_db, (int, float)) or active_db > 0:
        raise ValueError("active_db must be a nonpositive scalar in dB")

    starts = range(0, len(e_in) - frame_len + 1, hop)
    in_pow = np.array(
        [float(np.dot(e_in[s : s + frame_len], e_in[s : s + frame_len])) for s in starts]
    )
    out_pow = np.array(
        [float(np.dot(e_out[s : s + frame_len], e_out[s : s + frame_len])) for s in starts]
    )
    peak = float(in_pow.max())
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError("echo has no active frames")
    threshold = peak * (10.0 ** (active_db / 10.0))
    active = in_pow >= threshold
    ratios = 10.0 * np.log10(in_pow[active] / np.maximum(out_pow[active], eps))
    return float(np.mean(ratios))


def sdr_db(reference: ArrayLike, estimate: ArrayLike) -> float:
    """Reference-aligned Signal-to-Distortion Ratio: 10 * log10(||s||^2 / ||s - s_hat||^2)."""
    ref, est = _pair_1d(reference, estimate, "reference", "estimate")
    ref_energy = _energy(ref, "reference")
    err = ref - est
    err_energy = _energy(err, "error")
    return float(10.0 * np.log10(ref_energy / err_energy))


def si_sdr_db(reference: ArrayLike, estimate: ArrayLike, *, zero_mean: bool = True) -> float:
    """Scale-Invariant Signal-to-Distortion Ratio (Le Roux et al., 2019) in dB."""
    ref, est = _pair_1d(reference, estimate, "reference", "estimate")
    if zero_mean:
        ref = ref - np.mean(ref)
        est = est - np.mean(est)
    ref_energy = _energy(ref, "reference")
    scale = float(np.dot(est, ref)) / ref_energy
    proj = scale * ref
    noise = est - proj
    proj_energy = _energy(proj, "target projection")
    noise_energy = _energy(noise, "residual noise")
    return float(10.0 * np.log10(proj_energy / noise_energy))


def sir_db(target: ArrayLike, interferer: ArrayLike) -> float:
    """Signal-to-Interference Ratio in dB: 10 * log10(||target||^2 / ||interferer||^2)."""
    tgt, itf = _pair_1d(target, interferer, "target", "interferer")
    return float(10.0 * np.log10(_energy(tgt, "target") / _energy(itf, "interferer")))


def delta_sir_db(
    target_in: ArrayLike,
    interferer_in: ArrayLike,
    target_out: ArrayLike,
    interferer_out: ArrayLike,
) -> float:
    """Output SIR minus input SIR in dB for component-decomposed beamforming."""
    return sir_db(target_out, interferer_out) - sir_db(target_in, interferer_in)


def snr_db(signal: ArrayLike, noise: ArrayLike) -> float:
    """Signal-to-Noise Ratio in dB: 10 * log10(||signal||^2 / ||noise||^2)."""
    sig, nse = _pair_1d(signal, noise, "signal", "noise")
    return float(10.0 * np.log10(_energy(sig, "signal") / _energy(nse, "noise")))


def delta_snr_db(
    signal_in: ArrayLike,
    noise_in: ArrayLike,
    signal_out: ArrayLike,
    noise_out: ArrayLike,
) -> float:
    """Output SNR minus input SNR in dB."""
    return snr_db(signal_out, noise_out) - snr_db(signal_in, noise_in)


@dataclass(frozen=True)
class BSSDecomposition:
    """BSS-Eval style projection decomposition for nonlinear / neural source separation."""

    sdr_db: float
    sir_db: float
    sar_db: float


def bss_sir_sdr(
    target: ArrayLike,
    interferer: ArrayLike,
    estimate: ArrayLike,
) -> BSSDecomposition:
    """Decompose ``estimate`` into target, interference, and artifact via least-squares projection.

    Follows Vincent et al. (2006) single-lag projection onto ``span(target, interferer)``.
    """
    tgt, itf = _pair_1d(target, interferer, "target", "interferer")
    est = _signal_1d(estimate, "estimate")
    if est.shape != tgt.shape:
        raise ValueError("estimate must match target and interferer length")
    t_energy = _energy(tgt, "target")
    _energy(itf, "interferer")

    s_target = (float(np.dot(est, tgt)) / t_energy) * tgt
    basis = np.column_stack((tgt, itf))
    coeffs, _, rank, _ = np.linalg.lstsq(basis, est, rcond=None)
    if rank < 2:
        raise ValueError("target and interferer must be linearly independent")
    proj_sources = basis @ coeffs
    e_interf = proj_sources - s_target
    e_artif = est - proj_sources
    e_total = est - s_target

    st_e = _energy(s_target, "s_target")
    sdr = float(10.0 * np.log10(st_e / _energy(e_total, "total error")))
    sir = float(10.0 * np.log10(st_e / _energy(e_interf, "interference error")))
    sar = float(
        10.0
        * np.log10(_energy(proj_sources, "source projection") / _energy(e_artif, "artifact error"))
    )
    return BSSDecomposition(sdr_db=sdr, sir_db=sir, sar_db=sar)


def pesq_wb(reference: ArrayLike, estimate: ArrayLike, *, sample_rate_hz: int = 16000) -> float:
    """Wideband PESQ (ITU-T P.862.2) using the optional ``pesq`` package."""
    if sample_rate_hz != 16000:
        raise ValueError("wideband PESQ requires sample_rate_hz=16000")
    ref, est = _pair_1d(reference, estimate, "reference", "estimate")
    _energy(ref, "reference")
    try:
        from pesq import pesq
    except ImportError as exc:
        raise ImportError(
            "optional package 'pesq' is required for PESQ scoring (install in eval_venv)"
        ) from exc
    return float(pesq(sample_rate_hz, ref.astype(np.float32), est.astype(np.float32), "wb"))


def stoi_score(reference: ArrayLike, estimate: ArrayLike, *, sample_rate_hz: int = 16000) -> float:
    """Short-Time Objective Intelligibility (STOI) using the optional ``pystoi`` package."""
    if type(sample_rate_hz) is not int or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a positive integer")
    ref, est = _pair_1d(reference, estimate, "reference", "estimate")
    _energy(ref, "reference")
    try:
        from pystoi import stoi
    except ImportError as exc:
        raise ImportError(
            "optional package 'pystoi' is required for STOI scoring (install in eval_venv)"
        ) from exc
    return float(stoi(ref, est, sample_rate_hz, extended=False))


def normalize_transcript(text: str) -> str:
    """Deterministic lowercase punctuation-stripped transcript normalization."""
    if not isinstance(text, str):
        raise ValueError("transcript must be a string")
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def _edit_counts(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) via optimal Levenshtein alignment."""
    n, m = len(ref_tokens), len(hyp_tokens)
    # dp[j] holds (total_edits, subs, dels, ins) for prefix ref[:i], hyp[:j].
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr = [(i, 0, i, 0)]
        r_tok = ref_tokens[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_tok == hyp_tokens[j - 1] else 1
            sub = (
                prev[j - 1][0] + cost,
                prev[j - 1][1] + cost,
                prev[j - 1][2],
                prev[j - 1][3],
            )
            dele = (prev[j][0] + 1, prev[j][1], prev[j][2] + 1, prev[j][3])
            ins = (curr[j - 1][0] + 1, curr[j - 1][1], curr[j - 1][2], curr[j - 1][3] + 1)
            curr.append(min(sub, dele, ins))
        prev = curr
    _, subs, dels, ins = prev[m]
    return subs, dels, ins


@dataclass(frozen=True)
class ErrorRateResult:
    """Corpus-level WER or CER summary with exact edit breakdown."""

    rate: float
    substitutions: int
    deletions: int
    insertions: int
    reference_units: int


def word_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> ErrorRateResult:
    """Compute corpus-level Word Error Rate (S + D + I) / N_ref."""
    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be nonempty sequences of equal length")
    subs = dels = ins = total_ref = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        r_words = normalize_transcript(ref).split()
        h_words = normalize_transcript(hyp).split()
        s, d, i = _edit_counts(r_words, h_words)
        subs += s
        dels += d
        ins += i
        total_ref += len(r_words)
    if total_ref == 0:
        raise ValueError("references contain zero non-empty words")
    return ErrorRateResult(
        rate=(subs + dels + ins) / total_ref,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        reference_units=total_ref,
    )


def char_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> ErrorRateResult:
    """Compute corpus-level Character Error Rate excluding spaces."""
    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be nonempty sequences of equal length")
    subs = dels = ins = total_ref = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        r_chars = list(normalize_transcript(ref).replace(" ", ""))
        h_chars = list(normalize_transcript(hyp).replace(" ", ""))
        s, d, i = _edit_counts(r_chars, h_chars)
        subs += s
        dels += d
        ins += i
        total_ref += len(r_chars)
    if total_ref == 0:
        raise ValueError("references contain zero non-empty characters")
    return ErrorRateResult(
        rate=(subs + dels + ins) / total_ref,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        reference_units=total_ref,
    )


@dataclass(frozen=True)
class PairedComparison:
    """Within-item paired comparison summary (candidate minus baseline)."""

    n: int
    median_delta: float
    mean_delta: float
    ci95_low: float
    ci95_high: float
    wins: int
    losses: int
    ties: int
    min_delta: float
    max_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "median_delta": self.median_delta,
            "mean_delta": self.mean_delta,
            "ci95_low": self.ci95_low,
            "ci95_high": self.ci95_high,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "min_delta": self.min_delta,
            "max_delta": self.max_delta,
        }


def paired_summary(
    candidate: ArrayLike,
    baseline: ArrayLike,
    *,
    higher_is_better: bool = True,
    tie_tol: float = TIE_TOL,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> PairedComparison:
    """Compare candidate against baseline item-by-item with seeded bootstrap 95% CI.

    Always reports ``delta = candidate - baseline``. When ``higher_is_better=False``
    (e.g. WER), a win corresponds to ``delta < -tie_tol``.
    """
    cand, base = _pair_1d(candidate, baseline, "candidate", "baseline")
    if type(n_bootstrap) is not int or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(tie_tol, bool) or not isinstance(tie_tol, (int, float)) or tie_tol < 0:
        raise ValueError("tie_tol must be nonnegative")

    delta = cand - base
    if higher_is_better:
        wins = int(np.count_nonzero(delta > tie_tol))
        losses = int(np.count_nonzero(delta < -tie_tol))
    else:
        wins = int(np.count_nonzero(delta < -tie_tol))
        losses = int(np.count_nonzero(delta > tie_tol))
    ties = len(delta) - wins - losses

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_bootstrap, len(delta)))
    boot_medians = np.median(delta[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_medians, [2.5, 97.5])
    return PairedComparison(
        n=len(delta),
        median_delta=float(np.median(delta)),
        mean_delta=float(np.mean(delta)),
        ci95_low=float(ci_lo),
        ci95_high=float(ci_hi),
        wins=wins,
        losses=losses,
        ties=ties,
        min_delta=float(delta.min()),
        max_delta=float(delta.max()),
    )
