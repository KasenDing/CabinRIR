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
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.materials import load_material_profile
from cabinrir.rendering.hybrid_tensor import hybrid_rir_tensors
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
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    results: dict[str, object] = {
        "cuda_device": args.cuda_device,
        "ppw": args.ppw,
        "crossover_sweep": [],
        "vehicle_anchors": {},
    }

    # 1. Crossover sweep (1.5 / 2.5 / 4.0 kHz) on occupied hatchback at 16 & 48 kHz.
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
                assert recip_db < -40.0 or np.isneginf(recip_db), f"reciprocity failed: {recip_db}"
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
                            rec[rate].metadata["diffuse_tail"]["center_frequencies_hz"].index(1000)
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
    auto_profile = load_material_profile(CONFIGS / "materials/default_automotive_materials.json")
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
            for hz, t60 in zip(dtail["center_frequencies_hz"], dtail["eyring_t60_s"], strict=True)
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

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")
    print("\nALL HYBRID CROSSOVER GPU CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
