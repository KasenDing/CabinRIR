"""Reproducible sim-to-real AEC (ERLE, PESQ, SDR) & Beamforming (SIR, WER) benchmark.

Evaluates identical model families trained/configured on matched synthetic RIR
corpora (Shoebox ISM vs. Pure Geometric Ray Tracing CPU GA vs. CabinRIR Hybrid)
on held-out speech and held-out vehicles, reporting paired differences with
bootstrap 95% confidence intervals and strict provenance digests.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from _speech_ml.corpus import CorpusManifest, GeneratorName
from _speech_ml.metrics import (
    PairedComparison,
    delta_sir_db,
    delta_snr_db,
    erle_db,
    paired_summary,
    pesq_wb,
    sdr_db,
    segmental_erle_db,
    si_sdr_db,
    sir_db,
    word_error_rate,
)
from _speech_ml.models import AdaptiveNLMSAEC, FrequencyDomainMVDR, rir_energy_prior
from numpy.typing import NDArray

Real = NDArray[np.float64]


@dataclass(frozen=True)
class AECTestCase:
    """One verified AEC evaluation item (single-talk or double-talk)."""

    case_id: str
    mode: str  # "single_talk" or "double_talk"
    vehicle: str
    mic_mix: Real  # [N] mono target channel
    farend_ref: Real  # [N] dry far-end reference
    echo_ref: Real | None = None  # [N] ground-truth echo (for ERLE)
    nearend_ref: Real | None = None  # [N] ground-truth near-end (for SDR/SI-SDR/PESQ)
    sample_rate_hz: int = 16000


@dataclass(frozen=True)
class BeamformingTestCase:
    """One verified multi-microphone beamforming evaluation item."""

    case_id: str
    vehicle: str
    mic_mix: Real  # [M, N]
    target_mic: Real  # [M, N]
    interferer_mic: Real | None = None  # [M, N]
    noise_mic: Real | None = None  # [M, N]
    ref_mic: int = 0
    transcript: str | None = None
    sample_rate_hz: int = 16000


@dataclass(frozen=True)
class AECItemMetrics:
    """Objective AEC metrics for one test case."""

    case_id: str
    mode: str
    vehicle: str
    erle_db: float | None
    seg_erle_db: float | None
    sdr_db: float | None
    si_sdr_db: float | None
    delta_si_sdr_db: float | None
    pesq_wb: float | None


@dataclass(frozen=True)
class BeamformingItemMetrics:
    """Objective beamforming metrics for one test case."""

    case_id: str
    vehicle: str
    sir_out_db: float | None
    delta_sir_db: float | None
    delta_snr_db: float | None
    si_sdr_db: float | None
    delta_si_sdr_db: float | None
    pesq_wb: float | None
    hypothesis: str | None = None


def evaluate_aec_processor(
    cases: Sequence[AECTestCase],
    processor: Callable[[Real, Real], Real],
    *,
    compute_pesq: bool = False,
) -> list[AECItemMetrics]:
    """Run an AEC model ``processor(mic, farend) -> est`` over verified test cases."""
    if not cases:
        raise ValueError("cases must be nonempty")
    results: list[AECItemMetrics] = []
    for case in cases:
        est = np.asarray(processor(case.mic_mix, case.farend_ref), dtype=np.float64)
        if est.shape != case.mic_mix.shape or not np.isfinite(est).all():
            raise ValueError(
                f"{case.case_id}: processor returned invalid shape or nonfinite values"
            )

        erle = seg_erle = sdr = sisdr = d_sisdr = pesq = None
        if case.mode == "single_talk":
            echo_src = case.echo_ref if case.echo_ref is not None else case.mic_mix
            erle = erle_db(echo_src, est)
            if len(echo_src) >= 320:
                seg_erle = segmental_erle_db(echo_src, est)
        elif case.mode == "double_talk":
            if case.nearend_ref is None:
                raise ValueError(f"{case.case_id}: double_talk requires nearend_ref")
            sdr = sdr_db(case.nearend_ref, est)
            sisdr = si_sdr_db(case.nearend_ref, est)
            d_sisdr = sisdr - si_sdr_db(case.nearend_ref, case.mic_mix)
            if compute_pesq:
                pesq = pesq_wb(case.nearend_ref, est, sample_rate_hz=case.sample_rate_hz)
        else:
            raise ValueError(f"{case.case_id}: unknown AEC mode {case.mode!r}")

        results.append(
            AECItemMetrics(
                case_id=case.case_id,
                mode=case.mode,
                vehicle=case.vehicle,
                erle_db=erle,
                seg_erle_db=seg_erle,
                sdr_db=sdr,
                si_sdr_db=sisdr,
                delta_si_sdr_db=d_sisdr,
                pesq_wb=pesq,
            )
        )
    return results


def evaluate_linear_beamformer(
    cases: Sequence[BeamformingTestCase],
    beamformer_for: Callable[[BeamformingTestCase], FrequencyDomainMVDR],
    *,
    compute_pesq: bool = False,
    asr_fn: Callable[[list[Real]], list[str]] | None = None,
) -> tuple[list[BeamformingItemMetrics], float | None]:
    """Evaluate a linear multi-channel beamformer with exact component-level ΔSIR and ΔSNR."""
    if not cases:
        raise ValueError("cases must be nonempty")
    outputs: list[Real] = []
    partial: list[dict[str, Any]] = []
    for case in cases:
        bf = beamformer_for(case)
        out_mix = bf.apply(case.mic_mix)
        out_tgt = bf.apply(case.target_mic)
        ref_tgt = case.target_mic[case.ref_mic]
        ref_mix = case.mic_mix[case.ref_mic]

        sir_out = d_sir = d_snr = None
        if case.interferer_mic is not None and np.any(case.interferer_mic):
            out_itf = bf.apply(case.interferer_mic)
            sir_out = sir_db(out_tgt, out_itf)
            d_sir = delta_sir_db(ref_tgt, case.interferer_mic[case.ref_mic], out_tgt, out_itf)
        if case.noise_mic is not None and np.any(case.noise_mic):
            out_nse = bf.apply(case.noise_mic)
            d_snr = delta_snr_db(ref_tgt, case.noise_mic[case.ref_mic], out_tgt, out_nse)

        sisdr = si_sdr_db(ref_tgt, out_mix)
        d_sisdr = sisdr - si_sdr_db(ref_tgt, ref_mix)
        pesq = (
            pesq_wb(ref_tgt, out_mix, sample_rate_hz=case.sample_rate_hz) if compute_pesq else None
        )
        outputs.append(out_mix)
        partial.append(
            {
                "case_id": case.case_id,
                "vehicle": case.vehicle,
                "sir_out_db": sir_out,
                "delta_sir_db": d_sir,
                "delta_snr_db": d_snr,
                "si_sdr_db": sisdr,
                "delta_si_sdr_db": d_sisdr,
                "pesq_wb": pesq,
            }
        )

    hypotheses: list[str | None] = [None] * len(cases)
    wer: float | None = None
    if asr_fn is not None:
        hyps = asr_fn(outputs)
        if len(hyps) != len(cases):
            raise ValueError("asr_fn must return one hypothesis per case")
        hypotheses = list(hyps)
        refs = [c.transcript for c in cases if c.transcript is not None]
        paired_hyps = [h for c, h in zip(cases, hyps, strict=True) if c.transcript is not None]
        if refs:
            wer = word_error_rate(refs, paired_hyps).rate

    items = [
        BeamformingItemMetrics(**row, hypothesis=hyp)
        for row, hyp in zip(partial, hypotheses, strict=True)
    ]
    return items, wer


def _extract_metric(items: Sequence[Any], attr: str) -> NDArray[np.float64]:
    vals = [getattr(item, attr) for item in items if getattr(item, attr) is not None]
    return np.asarray(vals, dtype=np.float64)


def _format_paired_cell(comp: PairedComparison | None, unit: str = "dB") -> str:
    if comp is None:
        return "—"
    return (
        f"{comp.median_delta:+.3f} {unit} "
        f"[{comp.ci95_low:+.3f}, {comp.ci95_high:+.3f}] ({comp.wins}/{comp.n})"
    )


def format_benchmark_report(
    *,
    title: str,
    scope_note: str,
    aec_results: Mapping[str, Sequence[AECItemMetrics]],
    bf_results: Mapping[str, tuple[Sequence[BeamformingItemMetrics], float | None]],
    baseline_name: str = "shoebox_ism",
    provenance: Mapping[str, str] | None = None,
    seed: int = 0,
) -> str:
    """Format an honest, paired Markdown report comparing generators against ``baseline_name``."""
    lines = [
        f"# {title}",
        "",
        scope_note,
        "",
    ]

    if aec_results:
        lines.extend(
            [
                "## Echo Cancellation (AEC)",
                "",
                "Paired deltas subtract the baseline within each test item before taking the median "
                "(95% bootstrap CI and win counts shown in parentheses). Higher is better for all metrics.",
                "",
                "| Model / Generator | ERLE (dB) | ΔERLE vs Baseline | SDR (dB) | ΔSI-SDR (dB) | PESQ (WB) |",
                "| --- | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        base_aec = aec_results.get(baseline_name)
        base_erle = _extract_metric(base_aec, "erle_db") if base_aec else np.array([])
        for name, items in aec_results.items():
            erle = _extract_metric(items, "erle_db")
            sdr = _extract_metric(items, "sdr_db")
            dsisdr = _extract_metric(items, "delta_si_sdr_db")
            pesq = _extract_metric(items, "pesq_wb")
            erle_str = f"{np.median(erle):.3f}" if erle.size else "—"
            sdr_str = f"{np.median(sdr):.3f}" if sdr.size else "—"
            dsisdr_str = f"{np.median(dsisdr):+.3f}" if dsisdr.size else "—"
            pesq_str = f"{np.median(pesq):.3f}" if pesq.size else "—"
            if name == baseline_name or not base_erle.size or len(erle) != len(base_erle):
                delta_str = "—"
            else:
                delta_str = _format_paired_cell(paired_summary(erle, base_erle, seed=seed))
            lines.append(
                f"| {name} | {erle_str} | {delta_str} | {sdr_str} | {dsisdr_str} | {pesq_str} |"
            )
        lines.append("")

    if bf_results:
        lines.extend(
            [
                "## Multi-Microphone Beamforming",
                "",
                "Paired ΔSIR compares output SIR within each test mixture. Lower WER is better.",
                "",
                "| Model / Generator | ΔSIR (dB) | Paired Δ vs Baseline | ΔSNR (dB) | ΔSI-SDR (dB) | PESQ (WB) | WER |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        base_bf = bf_results.get(baseline_name)
        base_dsir = _extract_metric(base_bf[0], "delta_sir_db") if base_bf else np.array([])
        for name, (items, wer) in bf_results.items():
            dsir = _extract_metric(items, "delta_sir_db")
            dsnr = _extract_metric(items, "delta_snr_db")
            dsisdr = _extract_metric(items, "delta_si_sdr_db")
            pesq = _extract_metric(items, "pesq_wb")
            dsir_str = f"{np.median(dsir):+.3f}" if dsir.size else "—"
            dsnr_str = f"{np.median(dsnr):+.3f}" if dsnr.size else "—"
            dsisdr_str = f"{np.median(dsisdr):+.3f}" if dsisdr.size else "—"
            pesq_str = f"{np.median(pesq):.3f}" if pesq.size else "—"
            wer_str = f"{wer:.2%}" if wer is not None else "—"
            if name == baseline_name or not base_dsir.size or len(dsir) != len(base_dsir):
                delta_str = "—"
            else:
                delta_str = _format_paired_cell(paired_summary(dsir, base_dsir, seed=seed))
            lines.append(
                f"| {name} | {dsir_str} | {delta_str} | {dsnr_str} | {dsisdr_str} | {pesq_str} | {wer_str} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Provenance",
            "",
            f"- Python {platform.python_version()}",
        ]
    )
    if provenance:
        for key, val in provenance.items():
            lines.append(f"- {key}: `{val}`")
    return "\n".join(lines) + "\n"


def _write_new_file(path: Path, content: str) -> None:
    """Atomically create a new report file without overwriting any existing report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(str(path), flags, 0o644)
    except FileExistsError as exc:
        raise FileExistsError(f"output already exists; choose a new file: {path}") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)


def _script_digest() -> str:
    root = Path(__file__).resolve().parent / "_speech_ml"
    digest = sha256()
    for p in sorted(root.glob("*.py")):
        digest.update(p.name.encode() + b"\0")
        digest.update(p.read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def run_cpu_smoke_benchmark(
    manifest_path: Path,
    *,
    seed: int = 0,
    filter_len: int = 512,
) -> tuple[str, dict[str, Any]]:
    """Run deterministic CPU adaptive-AEC + MVDR smoke check on a saved corpus manifest.

    Uses held-out vehicle RIRs from the highest-fidelity generator in the manifest as
    the synthetic test plant. For each generator, the adaptive AEC tap prior is pooled
    from its training-vehicle split (``split == "train"``) to check cross-vehicle
    transfer, while MVDR spatial steering uses that generator's simulated RIRs for
    the held-out cabin's microphone geometry. Note that when ``gen == ref_gen`` in
    this synthetic smoke check, MVDR steering matches the synthetic reference plant;
    real-vehicle transfer requires measured recordings or impulse responses.
    """
    from cabinrir.augmentation import (
        sample_nonlinear_playback,
        synthesize_aec_mixture,
        synthesize_beamforming_mixture,
    )
    from cabinrir.solvers.rir_tensor import load_hdf5

    manifest = CorpusManifest.load(manifest_path)
    root = manifest_path.parent
    rng = np.random.default_rng(seed)

    # Pick held-out reference tensors from the highest-fidelity available generator in manifest.
    ref_gen: GeneratorName = (
        "cabinrir_hybrid"
        if "cabinrir_hybrid" in manifest.generators
        else ("cpu_ga" if "cpu_ga" in manifest.generators else manifest.generators[0])
    )
    held_echo = [
        e
        for e in manifest.entries
        if e.split == "held_out" and e.generator == ref_gen and e.task_role == "echo_speaker_to_mic"
    ]
    held_talk = [
        e
        for e in manifest.entries
        if e.split == "held_out" and e.generator == ref_gen and e.task_role == "talker_to_mic"
    ]
    if not held_echo or not held_talk:
        raise ValueError(
            "manifest must contain held_out echo_speaker_to_mic and talker_to_mic entries"
        )

    echo_tensor = load_hdf5(root / held_echo[0].relative_path)
    talk_tensor = load_hdf5(root / held_talk[0].relative_path)
    rate = manifest.sample_rate_hz
    n_samples = rate  # 1.0 s synthetic probe speech
    s_far, n_mics, _ = echo_tensor.rirs.shape
    s_talk = talk_tensor.rirs.shape[0]

    # Build deterministic band-limited synthetic probe utterances for held-out test.
    far_dry = rng.standard_normal((s_far, n_samples)) * 0.25
    near_dry = rng.standard_normal((s_talk, n_samples)) * 0.25
    noise_bg = rng.standard_normal((n_mics, n_samples + 4096)) * 0.05
    playback = sample_nonlinear_playback(s_far, seed=seed + 7)

    single_mix = synthesize_aec_mixture(
        echo_tensor,
        far_dry,
        sample_rate_hz=rate,
        seed=seed + 1,
        playback=playback,
        noise=noise_bg,
        noise_sample_rate_hz=rate,
        snr_db=25.0,
    )
    double_mix = synthesize_aec_mixture(
        echo_tensor,
        far_dry,
        sample_rate_hz=rate,
        seed=seed + 2,
        nearend_rir=talk_tensor,
        nearend_dry=near_dry,
        ser_db=0.0,
        playback=playback,
        noise=noise_bg,
        noise_sample_rate_hz=rate,
        snr_db=15.0,
    )
    aec_cases = [
        AECTestCase(
            case_id=f"{held_echo[0].vehicle}:m{m}:single",
            mode="single_talk",
            vehicle=held_echo[0].vehicle,
            mic_mix=single_mix.mic_mix[m],
            farend_ref=single_mix.farend_ref.mean(axis=0),
            echo_ref=single_mix.echo_mic[m],
            sample_rate_hz=rate,
        )
        for m in range(min(n_mics, 4))
    ] + [
        AECTestCase(
            case_id=f"{held_echo[0].vehicle}:m{m}:double",
            mode="double_talk",
            vehicle=held_echo[0].vehicle,
            mic_mix=double_mix.mic_mix[m],
            farend_ref=double_mix.farend_ref.mean(axis=0),
            echo_ref=double_mix.echo_mic[m],
            nearend_ref=double_mix.nearend_mic[m],
            sample_rate_hz=rate,
        )
        for m in range(min(n_mics, 4))
    ]

    # Beamforming cases: seat 0 target vs seat 1 interferer + driving noise.
    bf_cases: list[BeamformingTestCase] = []
    if s_talk >= 2 and n_mics >= 2:
        from cabinrir.solvers.rir_tensor import RIRTensor

        tgt_meta = dict(talk_tensor.metadata)
        tgt_meta["source_positions"] = [talk_tensor.metadata["source_positions"][0]]
        itf_meta = dict(talk_tensor.metadata)
        itf_meta["source_positions"] = [talk_tensor.metadata["source_positions"][1]]
        tgt_t = RIRTensor(talk_tensor.rirs[0:1], rate, tgt_meta)
        itf_t = RIRTensor(talk_tensor.rirs[1:2], rate, itf_meta)
        bf_mix = synthesize_beamforming_mixture(
            tgt_t,
            near_dry[0:1],
            sample_rate_hz=rate,
            seed=seed + 3,
            interferer_rir=itf_t,
            interferer_dry=near_dry[1:2],
            sir_db=0.0,
            noise=noise_bg,
            noise_sample_rate_hz=rate,
            snr_db=10.0,
        )
        bf_cases.append(
            BeamformingTestCase(
                case_id=f"{held_talk[0].vehicle}:seat0_vs_seat1",
                vehicle=held_talk[0].vehicle,
                mic_mix=bf_mix.mic_mix,
                target_mic=bf_mix.target_mic,
                interferer_mic=bf_mix.interferer_mic,
                noise_mic=bf_mix.noise_mic,
                ref_mic=0,
                sample_rate_hz=rate,
            )
        )

    aec_results: dict[str, list[AECItemMetrics]] = {}
    bf_results: dict[str, tuple[list[BeamformingItemMetrics], float | None]] = {}
    for gen in manifest.generators:
        gen_train_echo = [
            e
            for e in manifest.entries
            if e.split == "train" and e.generator == gen and e.task_role == "echo_speaker_to_mic"
        ]
        gen_held_talk = [
            e
            for e in manifest.entries
            if e.split == "held_out" and e.generator == gen and e.task_role == "talker_to_mic"
        ]
        if not gen_train_echo:
            raise ValueError(f"manifest missing train echo_speaker_to_mic entries for {gen}")
        train_rirs = [load_hdf5(root / entry.relative_path).rirs for entry in gen_train_echo]
        max_len = max(r.shape[-1] for r in train_rirs)
        taps_eff = max(filter_len, max_len)
        # Pool mean echo energy across all training vehicles for genuine cross-vehicle transfer.
        pooled_energy = np.zeros(taps_eff, dtype=np.float64)
        for rir in train_rirs:
            flat = rir.reshape(-1, rir.shape[-1]).astype(np.float64)
            peak = np.max(np.abs(flat), axis=1, keepdims=True)
            normed = flat / np.where(peak > 0, peak, 1.0)
            pooled_energy[: rir.shape[-1]] += np.mean(normed**2, axis=0)
        pooled_profile = np.sqrt(pooled_energy / len(train_rirs))[None, :]
        weights = rir_energy_prior(pooled_profile, taps_eff)[0]
        aec_model = AdaptiveNLMSAEC(filter_len=taps_eff, tap_prior=weights)
        aec_results[gen] = evaluate_aec_processor(
            aec_cases, lambda mic, far, m=aec_model: m.process(mic, far).estimate
        )

        if bf_cases and gen_held_talk:
            steer_tensor = load_hdf5(root / gen_held_talk[0].relative_path)
            steer_rirs = steer_tensor.rirs[0]  # [M, L] for target seat 0
            mvdr = FrequencyDomainMVDR(steer_rirs, sample_rate_hz=rate)
            bf_results[gen] = evaluate_linear_beamformer(bf_cases, lambda _c, b=mvdr: b)

    md = format_benchmark_report(
        title="CabinRIR Sim-to-Real Speech ML Benchmark (CPU Baseline Verification)",
        scope_note=(
            "Synthetic held-out vehicle probe check: adaptive NLMS AEC tap priors are pooled "
            "from each generator's training-vehicle split (cross-vehicle transfer), while "
            "frequency-domain MVDR uses each generator's simulated steering vectors for the "
            "held-out cabin geometry against the chosen synthetic reference plant "
            f"(`{ref_gen}`). Real recorded in-car speech and neural GPU evaluations are "
            "reported separately."
        ),
        aec_results=aec_results,
        bf_results=bf_results,
        baseline_name=manifest.generators[0],
        provenance={
            "manifest": str(manifest_path),
            "held_out_reference_generator": ref_gen,
            "benchmark_code_sha256": _script_digest(),
        },
        seed=seed,
    )
    payload = {
        "manifest": str(manifest_path),
        "generators": list(manifest.generators),
        "aec": {k: [asdict(x) for x in v] for k, v in aec_results.items()},
        "beamforming": {
            k: {"items": [asdict(x) for x in v[0]], "wer": v[1]} for k, v in bf_results.items()
        },
    }
    return md, payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to manifest.json produced by scripts/generate_sim2real_corpus.py",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        required=True,
        help="New Markdown report path (must not exist; keep outside Git)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional new JSON summary path (must not exist; keep outside Git)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic evaluation seed")
    parser.add_argument("--filter-len", type=int, default=512, help="Adaptive AEC tap length")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        md, payload = run_cpu_smoke_benchmark(
            args.manifest, seed=args.seed, filter_len=args.filter_len
        )
        _write_new_file(args.output_md, md)
        if args.output_json is not None:
            _write_new_file(args.output_json, json.dumps(payload, indent=2) + "\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(args.output_md)


if __name__ == "__main__":
    main()
