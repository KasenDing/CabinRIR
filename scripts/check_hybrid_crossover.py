"""Live GPU verification for 1.5–4.0 kHz hybrid crossover, diffuse tail, and McVAMPIRE anchor.

Runs on a CUDA-capable host with a compiled PFFDTD GPU binary (e.g. RTX 4090) and reports
honest measurements:
  1. 1.5, 2.5, and 4.0 kHz crossovers on the occupied hatchback at 16 and 48 kHz:
     forward vs reciprocal error, crossover phase/energy continuity, HDF5 roundtrip,
     and wall-clock runtime.
  2. Real-vehicle comparison of GPU hybrid (sedan + mpv_3row with default_automotive_materials)
     against measured In-Car McVAMPIRE V1.0 medians (when --mcvampire-zip is provided).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ as MCVAMPIRE_FS
from cabinrir.calibration.mcvampire import iter_responses
from cabinrir.calibration.metrics import evaluate_rirs
from cabinrir.calibration.registration import (
    check_cabin_array_placement,
    diagnose_channel_polarity,
    estimate_direct_tdoa_offset,
    evaluate_bounded_si_sensitivity,
    evaluate_heldout_seat_si_sensitivity,
    extract_direct_onsets_s,
)
from cabinrir.geometry import DeviceSpec, load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import Air, load_material_profile
from cabinrir.materials.candidates import automotive_material_bounds
from cabinrir.rendering.early import early_response
from cabinrir.rendering.hybrid_tensor import hybrid_rir_tensors
from cabinrir.solvers.diffuse_tail import (
    first_order_directivity_factor,
    hrir_sofa_directivity_factor,
    piston_directivity_factor,
)
from cabinrir.solvers.energy_bands import octave_centers
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5, save_hdf5

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"


def _reciprocity_db(a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)))
    den = float(np.linalg.norm(a.astype(np.float64)))
    if den == 0.0:
        return float("inf")
    if num == 0.0:
        return float("-inf")
    return float(20.0 * np.log10(num / den))


def _summarize_tensor_metrics(tensor: RIRTensor) -> dict[str, object]:
    """Compute CabinRIR canonical RIR metrics across all sources in a tensor."""
    rirs = tensor.rirs.astype(np.float64)
    latency = int(tensor.metadata.get("latency_samples", 0))
    # Remove shared pre-drive filter latency so Schroeder & DRR start from physical causal impulse.
    causal = rirs[..., latency:] if 0 < latency < rirs.shape[-1] else rirs
    vals: dict[str, list[float]] = defaultdict(list)
    total_channels = 0
    for s_idx in range(causal.shape[0]):
        report = evaluate_rirs(causal[s_idx], tensor.sample_rate_hz)
        for ch in report["channels"]:
            total_channels += 1
            for key in ("edt_s", "t60_s", "t30_s"):
                v = ch["broadband"][key]
                if v is not None:
                    vals[f"broadband_{key}_ms"].append(1000.0 * v)
            if ch["drr_db"] is not None:
                vals["drr_db"].append(float(ch["drr_db"]))
            if ch["c50_db"] is not None:
                vals["c50_db"].append(float(ch["c50_db"]))
            for hz, decay in ch["octaves"].items():
                if decay["t60_s"] is not None:
                    vals[f"t60_{hz}hz_ms"].append(1000.0 * decay["t60_s"])
        msc = report["msc"]
        if 1000 in msc["frequency_hz"]:
            idx = msc["frequency_hz"].index(1000)
            for pair in msc["pairs"]:
                v = pair["values"][idx]
                if v is not None:
                    vals["msc_1000hz"].append(float(v))
    return {
        "total_channels": total_channels,
        "medians": {k: round(float(median(v)), 4) for k, v in sorted(vals.items()) if v},
        "coverage": {k: f"{len(v)}/{total_channels}" for k, v in sorted(vals.items()) if v},
    }


def _summarize_mcvampire(zip_path: Path) -> dict[str, object]:
    """Summarize In-Car McVAMPIRE V1.0 built-in speaker and mouth simulator medians."""
    groups: dict[str, dict[str, list[float]]] = {
        "built_in": defaultdict(list),
        "mouth": defaultdict(list),
    }
    totals = {"built_in": 0, "mouth": 0}
    with ZipFile(zip_path) as archive:
        for resp in iter_responses(archive):
            group = "built_in" if resp.mouth_angle_deg is None else "mouth"
            report = evaluate_rirs(resp.rirs, MCVAMPIRE_FS)
            for ch in report["channels"]:
                totals[group] += 1
                for key in ("edt_s", "t60_s", "t30_s"):
                    v = ch["broadband"][key]
                    if v is not None:
                        groups[group][f"broadband_{key}_ms"].append(1000.0 * v)
                if ch["drr_db"] is not None:
                    groups[group]["drr_db"].append(float(ch["drr_db"]))
                if ch["c50_db"] is not None:
                    groups[group]["c50_db"].append(float(ch["c50_db"]))
                for hz, decay in ch["octaves"].items():
                    if decay["t60_s"] is not None:
                        groups[group][f"t60_{hz}hz_ms"].append(1000.0 * decay["t60_s"])
            msc = report["msc"]
            idx = msc["frequency_hz"].index(1000)
            for pair in msc["pairs"]:
                v = pair["values"][idx]
                if v is not None:
                    groups[group]["msc_1000hz"].append(float(v))

    summary: dict[str, object] = {}
    for group in ("built_in", "mouth"):
        summary[group] = {
            "total_channels": totals[group],
            "medians": {
                k: round(float(median(v)), 4) for k, v in sorted(groups[group].items()) if v
            },
            "coverage": {
                k: f"{len(v)}/{totals[group]}" for k, v in sorted(groups[group].items()) if v
            },
        }
    return summary


def _run_hf_ablation(
    *,
    python_exe: Path,
    pffdtd_root: Path,
    gpu_double: Path,
    cuda_device: int,
    ppw: int,
    duration_s: float,
    sofa_hrir: Path | None,
    mcvampire_zip: Path | None = None,
) -> dict[str, object]:
    """Track 2A ablation on mpv_3row: uniform Eyring vs two-zone + air absorption + Q(f)."""
    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    devices = resolve_transducers(spec)
    profile = load_material_profile(CONFIGS / "materials/default_automotive_materials.json")
    centers_48 = octave_centers(48000)

    # Physically grounded transducer directivity factors (no black-box fitting):
    # - Built-in door/dash loudspeaker cone: baffled circular piston, a = 0.055 m (Q >= 2).
    # - Overhead headliner-mounted microphone: baffled hemisphere / cardioid-like Q_r = 2.0 (baffled).
    # - Human talker mouth simulator: unbaffled circular piston, a = 0.025 m + overhead mic Q_r = 2.0.
    q_speaker = piston_directivity_factor(centers_48, radius_m=0.055, c0=343.2, baffled=True)
    q_mouth = piston_directivity_factor(centers_48, radius_m=0.025, c0=343.2, baffled=False)
    q_mic_hemisphere = np.full((1, len(centers_48)), 2.0, dtype=np.float64)
    q_cardioid = first_order_directivity_factor(0.5)

    configs: list[tuple[str, dict[str, object]]] = [
        (
            "baseline_eyring_omni",
            {
                "diffuse_decay_model": "eyring",
                "diffuse_air_absorption": False,
                "source_directivity_q": None,
                "receiver_directivity_q": None,
            },
        ),
        (
            "two_zone_air_omni",
            {
                "diffuse_decay_model": "two_zone",
                "diffuse_air_absorption": True,
                "source_directivity_q": None,
                "receiver_directivity_q": None,
            },
        ),
        (
            "two_zone_air_cardioid_q3",
            {
                "diffuse_decay_model": "two_zone",
                "diffuse_air_absorption": True,
                "source_directivity_q": q_cardioid,
                "receiver_directivity_q": 2.0,
            },
        ),
        (
            "two_zone_air_piston_speaker",
            {
                "diffuse_decay_model": "two_zone",
                "diffuse_air_absorption": True,
                "source_directivity_q": q_speaker[None, :],
                "receiver_directivity_q": q_mic_hemisphere,
            },
        ),
        (
            "two_zone_air_piston_mouth",
            {
                "diffuse_decay_model": "two_zone",
                "diffuse_air_absorption": True,
                "source_directivity_q": q_mouth[None, :],
                "receiver_directivity_q": q_mic_hemisphere,
            },
        ),
    ]

    ablation: dict[str, object] = {"variants": {}, "reciprocity_two_zone_dir_db": None}
    print(
        f"\n=== 4. Track 2A High-Frequency Ablation on mpv_3row "
        f"(48 kHz, {1000 * duration_s:g} ms, RTX 4090) ==="
    )
    for label, opts in configs:
        t0 = time.perf_counter()
        tensors = hybrid_rir_tensors(
            spec,
            profile=profile,
            sources=devices.speaker_layout,
            receivers=devices.mic_array_layout,
            seed=19,
            python_executable=python_exe,
            pffdtd_root=pffdtd_root,
            sample_rates_hz=(48000,),
            occupants=True,
            direction="reciprocal",
            ppw=ppw,
            max_order=2,
            design_band_hz=(500, 2000),
            wave_design_band_hz=(500, 2000),
            compiled_executable=gpu_double,
            precision="double",
            cuda_device=cuda_device,
            max_branches=11,
            crossover_hz=1500,
            diffuse_tail=True,
            duration_s=duration_s,
            **opts,
        )
        wall_s = time.perf_counter() - t0
        m48 = _summarize_tensor_metrics(tensors[48000])
        med = m48["medians"]
        ablation["variants"][label] = {
            "wall_s": round(wall_s, 2),
            "metrics_48khz": m48,
            "diffuse_tail_meta": {
                k: v
                for k, v in tensors[48000].metadata["diffuse_tail"].items()
                if k in ("decay_model", "eyring_t60_s", "two_zone_t60_s", "coupling_factor")
            },
        }
        print(
            f"  {label:28s} | wall={wall_s:6.1f}s | "
            f"T60@1k={med.get('t60_1000hz_ms')} | 2k={med.get('t60_2000hz_ms')} | "
            f"4k={med.get('t60_4000hz_ms')} | 8k={med.get('t60_8000hz_ms')} ms | "
            f"EDT={med.get('broadband_edt_s_ms')} ms | DRR={med.get('drr_db')} dB | "
            f"C50={med.get('c50_db')} dB | MSC@1k={med.get('msc_1000hz')}"
        )

    # Verify strict forward vs reciprocal invariance on RTX 4090 for two-zone + asymmetric Q(f).
    hatch_spec = load_cabin_spec(CONFIGS / "vehicles/hatchback.json")
    hatch_dev = resolve_transducers(hatch_spec)
    q_s_hatch = np.vstack(
        [
            piston_directivity_factor(centers_48, 0.055, c0=343.2, baffled=True),
            piston_directivity_factor(centers_48, 0.055, c0=343.2, baffled=True),
            piston_directivity_factor(centers_48, 0.040, c0=343.2, baffled=True),
            piston_directivity_factor(centers_48, 0.040, c0=343.2, baffled=True),
        ]
    )
    q_r_hatch = np.full((len(hatch_dev.mic_array_layout), len(centers_48)), 2.0)
    common_kwargs = dict(
        profile=load_material_profile(CONFIGS / "materials/illustrative_cabin.json"),
        sources=hatch_dev.speaker_layout,
        receivers=hatch_dev.mic_array_layout,
        seed=19,
        python_executable=python_exe,
        pffdtd_root=pffdtd_root,
        sample_rates_hz=(48000,),
        occupants=True,
        ppw=10,
        max_order=2,
        compiled_executable=gpu_double,
        precision="double",
        cuda_device=cuda_device,
        max_branches=11,
        crossover_hz=1500,
        diffuse_tail=True,
        diffuse_decay_model="two_zone",
        diffuse_air_absorption=True,
        source_directivity_q=q_s_hatch,
        receiver_directivity_q=q_r_hatch,
    )
    fwd_tz = hybrid_rir_tensors(hatch_spec, direction="forward", **common_kwargs)[48000]
    rec_tz = hybrid_rir_tensors(hatch_spec, direction="reciprocal", **common_kwargs)[48000]
    recip_db = _reciprocity_db(fwd_tz.rirs, rec_tz.rirs)
    assert recip_db < -40.0 or np.isneginf(recip_db), f"two-zone reciprocity failed: {recip_db}"
    ablation["reciprocity_two_zone_dir_db"] = recip_db
    print(f"  Two-zone + directional Q(f) GPU reciprocity (hatchback 48 kHz): {recip_db:.2f} dB")

    if sofa_hrir is not None and sofa_hrir.is_file():
        q_l = hrir_sofa_directivity_factor(sofa_hrir, centers_48, receiver_index=0, reference="max")
        q_r = hrir_sofa_directivity_factor(sofa_hrir, centers_48, receiver_index=1, reference="max")
        ablation["sofa_hrir_q"] = {
            "file": sofa_hrir.name,
            "centers_hz": centers_48,
            "left_ear_q": [round(float(x), 3) for x in q_l],
            "right_ear_q": [round(float(x), 3) for x in q_r],
        }
        print(
            f"  SOFA HRIR Q(f) ({sofa_hrir.name}, 1-8 kHz L): "
            + ", ".join(f"{c}Hz={q_l[centers_48.index(c)]:.2f}" for c in (1000, 2000, 4000, 8000))
        )

    # Matched McVAMPIRE 8-mouth -> 14-overhead-mic layout inside mpv_3row (unoccupied seated cabin
    # matching the McVAMPIRE measurement protocol: 1 mouth simulator, 14 overhead mics, Z_M1=1.21 m).
    if mcvampire_zip is not None and mcvampire_zip.is_file():
        with ZipFile(mcvampire_zip) as archive:
            mouth_fwd = [r for r in iter_responses(archive) if r.mouth_angle_deg == 0]
        mics_rel = mouth_fwd[0].microphones_m
        row_x = np.array([0.91, 0.91, 1.81, 1.81, 1.81, 2.66, 2.66, 2.66])
        x_nom = float(np.median(row_x - np.stack([r.center_m for r in mouth_fwd])[:, 0]))
        y_nom = float(-mics_rel[12, 1])
        shift = np.array([x_nom, y_nom, 1.21], dtype=np.float64)
        # Forward mouths face -X (yaw 180 deg in ADR-0002 cabin frame); overhead mics face -Z (pitch +90).
        mc_sources = [
            DeviceSpec(position_m=tuple((r.source_m + shift).tolist()), orientation_deg=(0, 0, 180))
            for r in mouth_fwd
        ]
        mc_mics = [
            DeviceSpec(position_m=tuple((m + shift).tolist()), orientation_deg=(0, 90, 0))
            for m in mics_rel
        ]
        ablation["mcvampire_layout_variants"] = {}
        print(
            "\n=== 4b. Matched McVAMPIRE 8-Mouth x 14-Mic Layout in mpv_3row "
            f"(48 kHz, {1000 * duration_s:g} ms, RTX 4090) ==="
        )
        mc_configs: list[tuple[str, dict[str, object]]] = [
            (
                "mc_layout_eyring_omni",
                {
                    "direction": "forward",
                    "diffuse_decay_model": "eyring",
                    "diffuse_air_absorption": False,
                },
            ),
            (
                "mc_layout_two_zone_air_piston_mouth",
                {
                    "direction": "forward",
                    "diffuse_decay_model": "two_zone",
                    "diffuse_air_absorption": True,
                    "source_directivity_q": q_mouth[None, :],
                    "receiver_directivity_q": q_mic_hemisphere,
                },
            ),
            (
                "mc_layout_two_zone_air_cardioid_full",
                {
                    "direction": "auto",
                    "source_alpha": [0.5] * len(mc_sources),
                    "diffuse_decay_model": "two_zone",
                    "diffuse_air_absorption": True,
                    "receiver_directivity_q": q_mic_hemisphere,
                },
            ),
        ]
        for label, opts in mc_configs:
            t0 = time.perf_counter()
            tensors = hybrid_rir_tensors(
                spec,
                profile=profile,
                sources=mc_sources,
                receivers=mc_mics,
                seed=19,
                python_executable=python_exe,
                pffdtd_root=pffdtd_root,
                sample_rates_hz=(48000,),
                seats=True,
                occupants=False,
                ppw=ppw,
                max_order=2,
                design_band_hz=(500, 2000),
                wave_design_band_hz=(500, 2000),
                compiled_executable=gpu_double,
                precision="double",
                cuda_device=cuda_device,
                max_branches=11,
                crossover_hz=1500,
                diffuse_tail=True,
                duration_s=duration_s,
                **opts,
            )
            wall_s = time.perf_counter() - t0
            m48 = _summarize_tensor_metrics(tensors[48000])
            med = m48["medians"]
            ablation["mcvampire_layout_variants"][label] = {
                "wall_s": round(wall_s, 2),
                "metrics_48khz": m48,
            }
            print(
                f"  {label:38s} | wall={wall_s:6.1f}s | "
                f"T60@1k={med.get('t60_1000hz_ms')} | 2k={med.get('t60_2000hz_ms')} | "
                f"4k={med.get('t60_4000hz_ms')} | 8k={med.get('t60_8000hz_ms')} ms | "
                f"EDT={med.get('broadband_edt_s_ms')} ms | DRR={med.get('drr_db')} dB | "
                f"C50={med.get('c50_db')} dB | MSC@1k={med.get('msc_1000hz')}"
            )
    return ablation


def _run_mcvampire_diagnostics(zip_path: Path) -> dict[str, object]:
    """Track 2B: 3D TDOA array registration + LOMO CV, M13 polarity physics, bounded SI checks."""
    print("\n=== 5. Track 2B McVAMPIRE Registration, M13 Polarity & Bounded-SI Diagnostics ===")
    with ZipFile(zip_path) as archive:
        resps = list(iter_responses(archive))

    mouth_all = [r for r in resps if r.mouth_angle_deg is not None]
    mouth_fwd = [r for r in resps if r.mouth_angle_deg == 0]
    builtin = [r for r in resps if r.mouth_angle_deg is None]

    mics_rel = mouth_fwd[0].microphones_m
    src_mouth_all = np.stack([r.source_m for r in mouth_all])
    rirs_mouth_all = np.stack([r.rirs for r in mouth_all])
    src_mouth_fwd = np.stack([r.source_m for r in mouth_fwd])
    rirs_mouth_fwd = np.stack([r.rirs for r in mouth_fwd])
    src_builtin = np.stack([r.source_m for r in builtin])
    rirs_builtin = np.stack([r.rirs for r in builtin])

    # 1. Direct-arrival TDOA offset + LOMO cross-validation (all 88 mouth sweeps, 14 mics).
    onsets_mouth = extract_direct_onsets_s(
        rirs_mouth_all, MCVAMPIRE_FS, threshold_ratio=0.1, subsample=True
    )
    tdoa_fixed = estimate_direct_tdoa_offset(
        src_mouth_all, mics_rel, onsets_mouth, c0=343.2, estimate_c0=False
    )
    tdoa_joint_c0 = estimate_direct_tdoa_offset(
        src_mouth_all, mics_rel, onsets_mouth, c0=343.2, estimate_c0=True
    )
    print(
        f"  TDOA 3D offset (88 mouths, c0=343.2): d={np.round(tdoa_fixed.offset_m, 4).tolist()} m | "
        f"LOMO med={tdoa_fixed.lomo_median_abs_ms:.4f} ms "
        f"(base {tdoa_fixed.baseline_lomo_median_abs_ms:.4f} ms)"
    )
    print(
        f"  TDOA 3D offset + c0 fit:              d={np.round(tdoa_joint_c0.offset_m, 4).tolist()} m, "
        f"c0={tdoa_joint_c0.c0_m_s:.2f} m/s | LOMO med={tdoa_joint_c0.lomo_median_abs_ms:.4f} ms"
    )

    # 2. Cabin placement clearance & visibility check inside mpv_3row.json.
    mpv_spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    row_x = np.array([0.91, 0.91, 1.81, 1.81, 1.81, 2.66, 2.66, 2.66])
    mouth_centers = np.stack([r.center_m for r in mouth_fwd])
    x_nom = float(np.median(row_x - mouth_centers[:, 0]))
    y_nom = float(-mics_rel[12, 1])  # M13 on centerline
    candidates_t = [
        (x_nom, y_nom, 1.27),
        (x_nom, y_nom, 1.24),
        (x_nom, y_nom, 1.21),
        (
            x_nom + tdoa_fixed.offset_m[0],
            y_nom + tdoa_fixed.offset_m[1],
            1.24 + tdoa_fixed.offset_m[2],
        ),
    ]
    placements = check_cabin_array_placement(
        mpv_spec,
        src_mouth_fwd,
        mics_rel,
        candidates_t,
        seats=True,
        occupants=False,
        check_direct_visibility=True,
    )
    for cand in placements:
        print(
            f"  MPV placement {tuple(round(v, 4) for v in cand.translation_m)}: "
            f"inside={cand.all_inside}, min_clr={1000 * cand.min_clearance_m:.2f} mm, "
            f"direct={cand.visible_direct_pairs}/{cand.total_pairs}"
        )

    # 3. Cross-frequency polarity & group-delay physics diagnostic (all 88 mouths + 6 built-ins).
    pol_mouth = diagnose_channel_polarity(
        rirs_mouth_all, src_mouth_all, mics_rel, MCVAMPIRE_FS, c0=343.2
    )
    pol_builtin = diagnose_channel_polarity(
        rirs_builtin, src_builtin, mics_rel, MCVAMPIRE_FS, c0=343.2
    )
    print(
        f"  Polarity diagnostic (88 mouths): inverted={[i + 1 for i in pol_mouth.flagged_inverted_indices]}, "
        f"delayed={[i + 1 for i in pol_mouth.flagged_delayed_indices]} | "
        f"M13 sign={pol_mouth.estimated_sign[12]:+d}, delay={1e6 * pol_mouth.estimated_delay_s[12]:+.1f} us, "
        f"coh raw={pol_mouth.coherence_raw[12]:+.4f} -> fit={pol_mouth.coherence_fitted[12]:+.4f}"
    )

    # 4. Bounded physical-SI parameter sensitivity strictly within AUTOMOTIVE_SI_LIMITS.
    shell_occ = build_cabin(mpv_spec, seed=19, c0=343.2, seats=True, occupants=True)
    # Measured McVAMPIRE mouth octave T60 targets (1-8 kHz).
    targets_mouth = {1000: 0.0900216, 2000: 0.0887744, 4000: 0.0848942, 8000: 0.0823055}
    si_two_zone = evaluate_bounded_si_sensitivity(
        shell_occ.report.volume_m3,
        shell_occ.report.area_by_tag_m2,
        targets_mouth,
        sample_rate_hz=48000,
        air=Air(c0=343.2),
        decay_model="two_zone",
        air_absorption=True,
    )
    si_eyring = evaluate_bounded_si_sensitivity(
        shell_occ.report.volume_m3,
        shell_occ.report.area_by_tag_m2,
        targets_mouth,
        sample_rate_hz=48000,
        air=Air(c0=343.2),
        decay_model="eyring",
        air_absorption=False,
    )
    print(
        f"  Bounded SI T60 sensitivity (1-8 kHz, within_limits={si_two_zone.all_candidates_within_si_limits}): "
        f"Eyring base RMSE={si_eyring.baseline_rmse_ms:.2f} ms (best={si_eyring.best_joint_rmse_ms:.2f} ms) | "
        f"Two-zone+air base RMSE={si_two_zone.baseline_rmse_ms:.2f} ms (best={si_two_zone.best_joint_rmse_ms:.2f} ms)"
    )

    # 5. Held-out seat spatial-loss sensitivity across all 5 sourced automotive profiles (500-2000 Hz).
    shell_empty = build_cabin(mpv_spec, seed=19, c0=343.2, seats=True, occupants=False)
    t_ref = np.array([x_nom, y_nom, 1.24], dtype=np.float64)
    src_cab = src_mouth_fwd + t_ref[None, :]
    mic_cab = mics_rel + t_ref[None, :]
    hz_grid = np.arange(700.0, 1801.0, 20.0)
    nfft_m = MCVAMPIRE_FS
    freqs_m = np.fft.rfftfreq(nfft_m, 1.0 / MCVAMPIRE_FS)
    idx_m = np.searchsorted(freqs_m, hz_grid)
    meas_spec = np.fft.rfft(rirs_mouth_fwd, n=nfft_m, axis=-1)[:, :, idx_m]

    bounds = automotive_material_bounds()
    air = Air(c0=343.2)
    cand_preds: list[np.ndarray] = []
    cand_labels: list[str] = []
    for p_idx, prof in enumerate(bounds.profiles):
        pred = np.zeros((len(src_cab), len(mic_cab), len(hz_grid)), dtype=np.complex128)
        for s_i, s_pos in enumerate(src_cab):
            for m_j, m_pos in enumerate(mic_cab):
                resp = early_response(
                    shell_empty,
                    spec=mpv_spec,
                    profile=prof,
                    source=DeviceSpec(position_m=tuple(s_pos.tolist()), orientation_deg=(0, 0, 0)),
                    receiver=DeviceSpec(
                        position_m=tuple(m_pos.tolist()), orientation_deg=(0, 0, 0)
                    ),
                    frequencies_hz=hz_grid,
                    air=air,
                    max_order=2,
                )
                pred[s_i, m_j] = sum(
                    (p.transfer for p in resp.paths),
                    np.zeros(len(hz_grid), dtype=np.complex128),
                )
        cand_preds.append(pred)
        cand_labels.append(f"automotive_profile_{p_idx}")

    heldout_raw = evaluate_heldout_seat_si_sensitivity(
        cand_preds,
        meas_spec,
        training_seats=[0, 2, 4, 6],
        candidate_labels=cand_labels,
        candidate_profiles=bounds.profiles,
    )
    # Also report diagnostic with M13 polarity sign reversed (read-only copy).
    meas_m13_inv = meas_spec.copy()
    meas_m13_inv[:, 12, :] *= -1.0
    heldout_m13_inv = evaluate_heldout_seat_si_sensitivity(
        cand_preds,
        meas_m13_inv,
        training_seats=[0, 2, 4, 6],
        candidate_labels=cand_labels,
        candidate_profiles=bounds.profiles,
    )
    print(
        f"  Held-out seats (2,4,6,8) SI sensitivity (700-1800 Hz): "
        f"released base={heldout_raw.baseline_test_loss:.4f} -> sel={heldout_raw.selected_test_loss:.4f} "
        f"({heldout_raw.selected_label}) | "
        f"M13-sign-diagnostic base={heldout_m13_inv.baseline_test_loss:.4f} -> sel={heldout_m13_inv.selected_test_loss:.4f}"
    )

    return {
        "tdoa_fixed_c0": tdoa_fixed.to_dict(),
        "tdoa_joint_c0": tdoa_joint_c0.to_dict(),
        "mpv_placements": [p.to_dict() for p in placements],
        "polarity_mouth_all": pol_mouth.to_dict(),
        "polarity_builtin": pol_builtin.to_dict(),
        "bounded_si_t60_two_zone": si_two_zone.to_dict(),
        "bounded_si_t60_eyring": si_eyring.to_dict(),
        "heldout_seat_si_released": heldout_raw.to_dict(),
        "heldout_seat_si_m13_diagnostic": heldout_m13_inv.to_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True, help="PFFDTD Python interpreter")
    parser.add_argument("--pffdtd-root", type=Path, required=True, help="PFFDTD checkout root")
    parser.add_argument("--gpu-double", type=Path, required=True, help="Compiled GPU double binary")
    parser.add_argument("--cuda-device", type=int, default=2, help="CUDA device index")
    parser.add_argument("--ppw", type=int, default=8, help="Points per wavelength")
    parser.add_argument(
        "--crossovers",
        type=int,
        nargs="+",
        default=[1500, 2500, 4000],
        help="Crossover frequencies in Hz",
    )
    parser.add_argument(
        "--anchor-duration-s",
        type=float,
        default=0.25,
        help="Full-decay duration in seconds for real-vehicle anchors (default 0.25)",
    )
    parser.add_argument(
        "--mcvampire-zip",
        type=Path,
        default=None,
        help="Optional In-Car_McVAMPIRE_V1.0.zip path for measured anchor comparison",
    )
    parser.add_argument(
        "--hf-ablation",
        action="store_true",
        help="Run Track 2A high-frequency two-zone & directivity Q(f) ablation on mpv_3row",
    )
    parser.add_argument(
        "--sofa-hrir",
        type=Path,
        default=None,
        help="Optional SimpleFreeFieldHRIR SOFA file (e.g. MIT KEMAR) for Q(f) verification",
    )
    parser.add_argument(
        "--mcvampire-diagnostics",
        action="store_true",
        help="Run Track 2B 3D TDOA registration, M13 polarity physics, and bounded SI sensitivity",
    )
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip steps 1-2 (hatchback sweep & default anchors) to run only ablation/diagnostics",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    results: dict[str, object] = {
        "cuda_device": args.cuda_device,
        "ppw": args.ppw,
        "crossover_sweep": [],
        "vehicle_anchors": {},
    }

    # 1. Crossover sweep (1.5 / 2.5 / 4.0 kHz) on occupied hatchback at 16 & 48 kHz.
    if not args.skip_base:
        hatch_spec = load_cabin_spec(CONFIGS / "vehicles/hatchback.json")
        hatch_devices = resolve_transducers(hatch_spec)
        illustrative = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")

        print("=== 1. Occupied Hatchback GPU Hybrid Crossover Sweep (16 & 48 kHz) ===")
        with tempfile.TemporaryDirectory(prefix="cabinrir_xover_") as tmp:
            tmp_dir = Path(tmp)
            for fc in args.crossovers:
                fc_ppw = max(args.ppw, 10) if fc <= 1500 else args.ppw
                t0 = time.perf_counter()
                fwd = hybrid_rir_tensors(
                    hatch_spec,
                    profile=illustrative,
                    sources=hatch_devices.speaker_layout,
                    receivers=hatch_devices.mic_array_layout,
                    seed=19,
                    python_executable=args.python,
                    pffdtd_root=args.pffdtd_root,
                    sample_rates_hz=(16000, 48000),
                    occupants=True,
                    direction="forward",
                    ppw=fc_ppw,
                    max_order=2,
                    compiled_executable=args.gpu_double,
                    precision="double",
                    cuda_device=args.cuda_device,
                    max_branches=11,
                    crossover_hz=fc,
                    diffuse_tail=True,
                )
                dt_fwd = time.perf_counter() - t0

                t1 = time.perf_counter()
                rec = hybrid_rir_tensors(
                    hatch_spec,
                    profile=illustrative,
                    sources=hatch_devices.speaker_layout,
                    receivers=hatch_devices.mic_array_layout,
                    seed=19,
                    python_executable=args.python,
                    pffdtd_root=args.pffdtd_root,
                    sample_rates_hz=(16000, 48000),
                    occupants=True,
                    direction="reciprocal",
                    ppw=fc_ppw,
                    max_order=2,
                    compiled_executable=args.gpu_double,
                    precision="double",
                    cuda_device=args.cuda_device,
                    max_branches=11,
                    crossover_hz=fc,
                    diffuse_tail=True,
                )
                dt_rec = time.perf_counter() - t1

                entry: dict[str, object] = {
                    "crossover_hz": fc,
                    "ppw": fc_ppw,
                    "forward_wall_s": round(dt_fwd, 2),
                    "reciprocal_wall_s": round(dt_rec, 2),
                    "rates": {},
                }
                for rate in (16000, 48000):
                    h5_path = tmp_dir / f"hatch_{fc}_{rate}.h5"
                    save_hdf5(h5_path, rec[rate])
                    reloaded = load_hdf5(h5_path)
                    assert reloaded.metadata == rec[rate].metadata
                    np.testing.assert_array_equal(reloaded.rirs, rec[rate].rirs)

                    recip_db = _reciprocity_db(fwd[rate].rirs, rec[rate].rirs)
                    assert recip_db < -40.0 or np.isneginf(recip_db), (
                        f"reciprocity failed: {recip_db}"
                    )
                    cont = rec[rate].metadata["crossover_continuity"]
                    metrics = _summarize_tensor_metrics(rec[rate])
                    rate_summary = {
                        "shape": list(rec[rate].rirs.shape),
                        "latency_samples": rec[rate].metadata["latency_samples"],
                        "wave_passband_hz": rec[rate].metadata["wave"]["passband_hz"],
                        "early_passband_hz": rec[rate].metadata["early"]["passband_hz"],
                        "reciprocity_db": recip_db,
                        "worst_phase_ratio": cont["worst_phase_ratio"],
                        "worst_energy_continuity_db": cont["worst_energy_continuity_db"],
                        "max_abs_branch_level_diff_db": cont["max_abs_branch_level_diff_db"],
                        "eyring_t60_1khz_ms": round(
                            1000.0
                            * rec[rate].metadata["diffuse_tail"]["eyring_t60_s"][
                                rec[rate]
                                .metadata["diffuse_tail"]["center_frequencies_hz"]
                                .index(1000)
                            ],
                            2,
                        ),
                        "metrics": metrics,
                    }
                    entry["rates"][str(rate)] = rate_summary
                    print(
                        f"  fc={fc:4d} Hz | {rate:5d} Hz | shape={rate_summary['shape']} | "
                        f"fwd={dt_fwd:.2f}s rec={dt_rec:.2f}s | recip={recip_db:.2f} dB | "
                        f"phase_min={cont['worst_phase_ratio']:.4f} | "
                        f"e_cont={cont['worst_energy_continuity_db']:.3f} dB | "
                        f"DRR={metrics['medians'].get('drr_db')} dB | "
                        f"EDT={metrics['medians'].get('broadband_edt_s_ms')} ms"
                    )
                results["crossover_sweep"].append(entry)

        # 2. Real-vehicle anchors (CCSA sedan + 3-row MPV) with default_automotive_materials.json.
        auto_profile = load_material_profile(
            CONFIGS / "materials/default_automotive_materials.json"
        )
        anchor_ppw = max(args.ppw, 10)
        print(
            f"\n=== 2. Real-Vehicle GPU Hybrid Anchors "
            f"(default_automotive_materials.json, {1000 * args.anchor_duration_s:g} ms) ==="
        )
        for vehicle_name in ("sedan", "mpv_3row"):
            spec = load_cabin_spec(CONFIGS / f"vehicles/{vehicle_name}.json")
            devices = resolve_transducers(spec)
            t0 = time.perf_counter()
            tensors = hybrid_rir_tensors(
                spec,
                profile=auto_profile,
                sources=devices.speaker_layout,
                receivers=devices.mic_array_layout,
                seed=19,
                python_executable=args.python,
                pffdtd_root=args.pffdtd_root,
                sample_rates_hz=(16000, 48000),
                occupants=True,
                direction="auto",
                ppw=anchor_ppw,
                max_order=2,
                design_band_hz=(500, 2000),
                wave_design_band_hz=(500, 2000),
                compiled_executable=args.gpu_double,
                precision="double",
                cuda_device=args.cuda_device,
                max_branches=11,
                crossover_hz=1500,
                diffuse_tail=True,
                duration_s=args.anchor_duration_s,
            )
            wall_s = time.perf_counter() - t0
            m48 = _summarize_tensor_metrics(tensors[48000])
            m16 = _summarize_tensor_metrics(tensors[16000])
            dtail = tensors[48000].metadata["diffuse_tail"]
            eyring_by_hz = {
                str(hz): round(1000.0 * t60, 2)
                for hz, t60 in zip(
                    dtail["center_frequencies_hz"], dtail["eyring_t60_s"], strict=True
                )
            }
            results["vehicle_anchors"][vehicle_name] = {
                "wall_s": round(wall_s, 2),
                "direction": tensors[48000].metadata["direction"],
                "volume_m3": round(dtail["volume_m3"], 3),
                "total_area_m2": round(dtail["total_area_m2"], 3),
                "shape_48khz": list(tensors[48000].rirs.shape),
                "eyring_t60_ms": eyring_by_hz,
                "metrics_48khz": m48,
                "metrics_16khz": m16,
            }
            print(
                f"  {vehicle_name:8s} | V={dtail['volume_m3']:.2f} m^3 | wall={wall_s:.2f}s | "
                f"shape={list(tensors[48000].rirs.shape)} | Eyring T60@1k={eyring_by_hz['1000']} ms | "
                f"48k DRR={m48['medians'].get('drr_db')} dB | "
                f"C50={m48['medians'].get('c50_db')} dB | "
                f"EDT={m48['medians'].get('broadband_edt_s_ms')} ms"
            )

    if args.mcvampire_zip is not None:
        print("\n=== 3. In-Car McVAMPIRE V1.0 Measured Anchor (24 kHz, Mercedes V-Class) ===")
        mc = _summarize_mcvampire(args.mcvampire_zip)
        results["mcvampire_measured"] = mc
        for group in ("built_in", "mouth"):
            med = mc[group]["medians"]
            print(
                f"  {group:8s} | n={mc[group]['total_channels']} | "
                f"EDT={med.get('broadband_edt_s_ms')} ms | "
                f"T60={med.get('broadband_t60_s_ms')} ms | "
                f"T60@1k={med.get('t60_1000hz_ms')} ms | "
                f"DRR={med.get('drr_db')} dB | C50={med.get('c50_db')} dB | "
                f"MSC@1k={med.get('msc_1000hz')}"
            )

    if args.hf_ablation:
        results["hf_ablation"] = _run_hf_ablation(
            python_exe=args.python,
            pffdtd_root=args.pffdtd_root,
            gpu_double=args.gpu_double,
            cuda_device=args.cuda_device,
            ppw=max(args.ppw, 10),
            duration_s=args.anchor_duration_s,
            sofa_hrir=args.sofa_hrir,
            mcvampire_zip=args.mcvampire_zip,
        )

    if args.mcvampire_diagnostics:
        if args.mcvampire_zip is None:
            parser.error("--mcvampire-diagnostics requires --mcvampire-zip")
        results["mcvampire_diagnostics"] = _run_mcvampire_diagnostics(args.mcvampire_zip)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")
    print("\nALL HYBRID CROSSOVER GPU CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
