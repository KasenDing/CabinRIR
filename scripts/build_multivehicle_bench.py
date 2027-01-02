"""Multi-GPU CabinRIR-MultiVehicle-Bench builder and single-vs-double Pareto verifier.

Two reproducible modes:
  1. ``--mode bench`` (default): Generate a multi-vehicle full-band GPU hybrid RIR corpus
     spanning all 6 CabinRIR vehicle presets (coupe, hatchback, pickup, sedan, suv, mpv_3row),
     diverse occupancy states, fabric/leather seat trims, installed/pillar arrays and
     dashboard/handheld/lap smartphone poses, and bounded literature material draws via
     ``automotive_material_bounds()``.
  2. ``--mode pareto``: Benchmark ``precision="single"`` vs ``precision="double"`` full-band
     hybrid RIRs across 1.5, 2.5, and 4.0 kHz crossovers at 16 & 48 kHz (8, 10, 12 PPW) on
     occupied hatchback, sedan, and mpv_3row with ``diffuse_tail=True``, measuring exact
     wall-clock speedup, reciprocity (dB), RMS waveform error (dB), and octave-band
     T60 / EDT / DRR / C50 / MSC differences.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from cabinrir.calibration.metrics import evaluate_rirs
from cabinrir.geometry import DeviceSpec, load_cabin_spec, resolve_transducers
from cabinrir.geometry.spec import BodyClass
from cabinrir.materials import load_material_profile
from cabinrir.rendering.hybrid_tensor import hybrid_rir_tensors
from cabinrir.solvers.batch_runner import (
    VEHICLE_PRESETS,
    BatchJob,
    SolverRuntimeConfig,
    run_batch,
)
from cabinrir.solvers.pffdtd_cuda import (
    PFFDTDPrecision,
    parse_cuda_devices,
    resolve_pffdtd_binary,
    select_idle_cuda_devices,
)
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"

# Interior hatchback reference points passing 8, 10, and 12 PPW at fmax=2000 Hz.
_HATCHBACK_INTERIOR_SOURCES = (
    DeviceSpec(position_m=(0.81, -0.05, 0.77), orientation_deg=(0, 0, 0)),
    DeviceSpec(position_m=(0.855, 0.05, 0.80), orientation_deg=(0, 0, 0)),
)
_HATCHBACK_INTERIOR_RECEIVERS = (
    DeviceSpec(position_m=(1.24, 0.045, 0.86), orientation_deg=(0, 0, 180)),
    DeviceSpec(position_m=(1.15, -0.035, 0.70), orientation_deg=(0, 0, 180)),
)

# Seat counts per vehicle preset (matches configs/vehicles/*.json).
_SEAT_COUNTS: dict[BodyClass, int] = {
    "coupe": 4,
    "hatchback": 5,
    "pickup": 5,
    "sedan": 5,
    "suv": 5,
    "mpv_3row": 8,
}


def build_multivehicle_jobs(
    *,
    vehicles: tuple[BodyClass, ...] = VEHICLE_PRESETS,
    variants_per_vehicle: int = 6,
    base_seed: int = 1000,
    precision: PFFDTDPrecision = "single",
    sample_rates_hz: tuple[int, ...] = (16000,),
    crossover_hz: int = 1500,
    duration_s: float = 0.25,
    ppw: int = 10,
) -> list[BatchJob]:
    """Construct the deterministic CabinRIR-MultiVehicle-Bench job matrix across all 6 presets.

    Every job strictly respects Cartesian PFFDTD clearance bounds:
      - ``coupe`` uses ``pillar`` microphones (0.0577 m gap) or smartphone poses (>= 0.060 m)
        because its preset overhead console mics sit 0.0348 m from the low fastback roof, and
        keeps front-row occupancy (rear seats have 0 m fastback glass clearance).
      - ``pickup`` lap-phone jobs use 12 PPW (0.0400 m gap > 0.03503 m threshold at 12 PPW).
    """
    if not 1 <= variants_per_vehicle <= 6:
        raise ValueError("variants_per_vehicle must be between 1 and 6")

    jobs: list[BatchJob] = []
    for v_idx, vehicle in enumerate(vehicles):
        n_seats = _SEAT_COUNTS[vehicle]
        driver_mask = (True,) + (False,) * (n_seats - 1)
        # Coupe fastback rear seats cannot host adult occupants under the 60 mm feature gate.
        full_mask = (True, True, False, False) if vehicle == "coupe" else (True,) * n_seats
        base_rec_mode = "pillar" if vehicle == "coupe" else "installed"
        hybrid_rec_mode = "pillar" if vehicle == "coupe" else "installed_and_phones"
        lap_ppw = max(ppw, 12) if vehicle == "pickup" else ppw

        variant_specs: list[dict[str, Any]] = [
            {
                "suffix": "v0_installed_fabric_preset_default",
                "occupants": True,
                "occupant_mask": None,
                "seat_trim_type": "fabric",
                "receiver_mode": base_rec_mode,
                "phone_placements": (),
                "material_mode": "default_automotive",
                "ppw": ppw,
                "scenario": "installed_baseline_fabric",
            },
            {
                "suffix": "v1_installed_leather_empty_draw",
                "occupants": False,
                "occupant_mask": None,
                "seat_trim_type": "leather",
                "receiver_mode": base_rec_mode,
                "phone_placements": (),
                "material_mode": "automotive_bounds",
                "ppw": ppw,
                "scenario": "installed_empty_leather",
            },
            {
                "suffix": "v2_installed_fabric_driver_draw",
                "occupants": True,
                "occupant_mask": driver_mask,
                "seat_trim_type": "fabric",
                "receiver_mode": base_rec_mode,
                "phone_placements": (),
                "material_mode": "automotive_bounds",
                "ppw": ppw,
                "scenario": "installed_driver_fabric",
            },
            {
                "suffix": "v3_phones_dhl_leather_preset_draw",
                "occupants": True,
                "occupant_mask": None,
                "seat_trim_type": "leather",
                "receiver_mode": "phones",
                "phone_placements": ("dashboard", "handheld", "lap"),
                "material_mode": "automotive_bounds",
                "ppw": lap_ppw,
                "scenario": "phones_all_leather",
            },
            {
                "suffix": "v4_array_plus_phones_fabric_full_draw",
                "occupants": True,
                "occupant_mask": full_mask,
                "seat_trim_type": "fabric",
                "receiver_mode": hybrid_rec_mode,
                "phone_placements": ("dashboard", "handheld"),
                "material_mode": "automotive_bounds",
                "ppw": ppw,
                "scenario": "array_plus_phones_full",
            },
            {
                "suffix": "v5_phones_hl_leather_driver_draw",
                "occupants": True,
                "occupant_mask": driver_mask,
                "seat_trim_type": "leather",
                "receiver_mode": "phones",
                "phone_placements": ("handheld", "lap"),
                "material_mode": "automotive_bounds",
                "ppw": lap_ppw,
                "scenario": "phones_handheld_lap_driver",
            },
        ]

        for j_idx, cfg in enumerate(variant_specs[:variants_per_vehicle]):
            seed = base_seed + v_idx * 100 + j_idx
            jobs.append(
                BatchJob(
                    job_id=f"{vehicle}_{cfg['suffix']}_s{seed}",
                    vehicle_class=vehicle,
                    seed=seed,
                    seats=True,
                    occupants=cfg["occupants"],
                    occupant_mask=cfg["occupant_mask"],
                    seat_trim_type=cfg["seat_trim_type"],
                    receiver_mode=cfg["receiver_mode"],
                    phone_placements=cfg["phone_placements"],
                    material_mode=cfg["material_mode"],
                    sample_rates_hz=sample_rates_hz,
                    crossover_hz=crossover_hz,
                    duration_s=duration_s,
                    ppw=cfg["ppw"],
                    max_order=2,
                    max_branches=11,
                    direction="auto",
                    precision=precision,
                    diffuse_tail=True,
                    tags={
                        "suite": "multivehicle_bench_v1",
                        "scenario": cfg["scenario"],
                        "seat_trim": cfg["seat_trim_type"],
                        "occupied": cfg["occupants"],
                    },
                )
            )
    return jobs


def _rel_rms_db(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    den = float(np.linalg.norm(b64))
    if den == 0.0:
        return float("inf")
    num = float(np.linalg.norm(a64 - b64))
    if num == 0.0:
        return float("-inf")
    return float(20.0 * np.log10(num / den))


def _worst_channel_rms_db(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    num = np.linalg.norm(a64 - b64, axis=-1)
    den = np.linalg.norm(b64, axis=-1)
    rel = np.divide(num, den, out=np.full_like(num, np.inf), where=den > 0)
    worst = float(np.max(rel))
    if worst == 0.0:
        return float("-inf")
    return float(20.0 * np.log10(worst))


def _extract_channel_metrics(tensor: RIRTensor) -> dict[str, list[float | None]]:
    """Evaluate canonical CabinRIR acoustic metrics per channel after removing drive latency."""
    rirs = tensor.rirs.astype(np.float64)
    latency = int(tensor.metadata.get("latency_samples", 0))
    causal = rirs[..., latency:] if 0 < latency < rirs.shape[-1] else rirs
    out: dict[str, list[float | None]] = defaultdict(list)
    for s_idx in range(causal.shape[0]):
        rep = evaluate_rirs(causal[s_idx], tensor.sample_rate_hz)
        for ch in rep["channels"]:
            out["edt_ms"].append(
                1000.0 * ch["broadband"]["edt_s"] if ch["broadband"]["edt_s"] is not None else None
            )
            out["t60_ms"].append(
                1000.0 * ch["broadband"]["t60_s"] if ch["broadband"]["t60_s"] is not None else None
            )
            out["drr_db"].append(float(ch["drr_db"]) if ch["drr_db"] is not None else None)
            out["c50_db"].append(float(ch["c50_db"]) if ch["c50_db"] is not None else None)
            for hz, dec in ch["octaves"].items():
                out[f"t60_{hz}hz_ms"].append(
                    1000.0 * dec["t60_s"] if dec["t60_s"] is not None else None
                )
        msc = rep["msc"]
        freqs = msc["frequency_hz"]
        idx_1k = freqs.index(1000) if 1000 in freqs else None
        for pair in msc["pairs"]:
            vals = [v for v in pair["values"] if v is not None]
            out["msc_mean"].append(float(np.mean(vals)) if vals else None)
            if idx_1k is not None:
                v1k = pair["values"][idx_1k]
                out["msc_1000hz"].append(float(v1k) if v1k is not None else None)
    return dict(out)


def _compare_metric_dicts(
    ref: dict[str, list[float | None]], test: dict[str, list[float | None]]
) -> dict[str, dict[str, float | int]]:
    """Compute paired max and median absolute differences between double (ref) and single (test)."""
    summary: dict[str, dict[str, float | int]] = {}
    for key in sorted(ref.keys() & test.keys()):
        diffs = [
            abs(a - b)
            for a, b in zip(ref[key], test[key], strict=True)
            if a is not None and b is not None
        ]
        ref_vals = [a for a in ref[key] if a is not None]
        if not diffs:
            continue
        summary[key] = {
            "n_paired": len(diffs),
            "ref_median": round(float(median(ref_vals)), 4),
            "median_abs_diff": round(float(median(diffs)), 6),
            "max_abs_diff": round(float(max(diffs)), 6),
        }
    return summary


def _run_pareto_cell(
    cell: dict[str, Any],
    *,
    python_executable: Path,
    pffdtd_root: Path,
    gpu_double: Path,
    gpu_single: Path,
    cuda_device: str,
) -> dict[str, Any]:
    """Run one matched double-vs-single Pareto cell on a single pinned CUDA GPU."""
    for env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ.setdefault(env_key, "1")

    vehicle = cell["vehicle"]
    spec = load_cabin_spec(CONFIGS_DIR / f"vehicles/{vehicle}.json")
    profile = load_material_profile(CONFIGS_DIR / f"materials/{cell['material_file']}")
    if cell["use_interior_points"]:
        sources = _HATCHBACK_INTERIOR_SOURCES
        receivers = _HATCHBACK_INTERIOR_RECEIVERS
    else:
        devices = resolve_transducers(spec)
        sources = tuple(devices.speaker_layout)
        receivers = tuple(devices.mic_array_layout)

    common: dict[str, Any] = dict(
        profile=profile,
        sources=sources,
        receivers=receivers,
        seed=19,
        python_executable=python_executable,
        pffdtd_root=pffdtd_root,
        sample_rates_hz=(16000, 48000),
        seats=True,
        occupants=True,
        ppw=cell["ppw"],
        fcc=False,
        max_order=2,
        max_branches=11,
        crossover_hz=cell["crossover_hz"],
        diffuse_tail=True,
        duration_s=cell["duration_s"],
        cuda_device=cuda_device,
    )
    if cell["design_band_hz"] is not None:
        common["design_band_hz"] = tuple(cell["design_band_hz"])
    if cell["wave_design_band_hz"] is not None:
        common["wave_design_band_hz"] = tuple(cell["wave_design_band_hz"])

    # Primary direction ("auto" = minimum excitations for timing & accuracy).
    t0 = time.perf_counter()
    dbl_auto = hybrid_rir_tensors(
        spec,
        direction="auto",
        compiled_executable=gpu_double,
        precision="double",
        **common,
    )
    t_double = time.perf_counter() - t0

    t1 = time.perf_counter()
    sgl_auto = hybrid_rir_tensors(
        spec,
        direction="auto",
        compiled_executable=gpu_single,
        precision="single",
        **common,
    )
    t_single = time.perf_counter() - t1

    # Reverse direction for strict reciprocity verification when requested.
    primary_dir = dbl_auto[16000].metadata["direction"]
    opp_dir = "forward" if primary_dir == "reciprocal" else "reciprocal"
    dbl_opp = None
    sgl_opp = None
    if cell["check_reciprocity"]:
        dbl_opp = hybrid_rir_tensors(
            spec,
            direction=opp_dir,
            compiled_executable=gpu_double,
            precision="double",
            **common,
        )
        sgl_opp = hybrid_rir_tensors(
            spec,
            direction=opp_dir,
            compiled_executable=gpu_single,
            precision="single",
            **common,
        )

    rates_out: dict[str, Any] = {}
    for rate in (16000, 48000):
        td = dbl_auto[rate]
        ts = sgl_auto[rate]
        rms_err_db = _rel_rms_db(ts.rirs, td.rirs)
        worst_ch_rms_db = _worst_channel_rms_db(ts.rirs, td.rirs)
        dbl_recip_db = _worst_channel_rms_db(td.rirs, dbl_opp[rate].rirs) if dbl_opp else None
        sgl_recip_db = _worst_channel_rms_db(ts.rirs, sgl_opp[rate].rirs) if sgl_opp else None
        metric_diffs = _compare_metric_dicts(
            _extract_channel_metrics(td), _extract_channel_metrics(ts)
        )
        rates_out[str(rate)] = {
            "shape": list(td.rirs.shape),
            "rms_error_db": round(rms_err_db, 3) if np.isfinite(rms_err_db) else rms_err_db,
            "worst_channel_rms_error_db": (
                round(worst_ch_rms_db, 3) if np.isfinite(worst_ch_rms_db) else worst_ch_rms_db
            ),
            "double_reciprocity_db": (
                round(dbl_recip_db, 3)
                if dbl_recip_db is not None and np.isfinite(dbl_recip_db)
                else dbl_recip_db
            ),
            "single_reciprocity_db": (
                round(sgl_recip_db, 3)
                if sgl_recip_db is not None and np.isfinite(sgl_recip_db)
                else sgl_recip_db
            ),
            "double_monitor_energy_max": float(max(td.metadata["wave"]["monitor_energy_fraction"])),
            "single_monitor_energy_max": float(max(ts.metadata["wave"]["monitor_energy_fraction"])),
            "metric_diffs": metric_diffs,
        }

    return {
        "cell_id": cell["cell_id"],
        "suite": cell["suite"],
        "vehicle": vehicle,
        "material_file": cell["material_file"],
        "crossover_hz": cell["crossover_hz"],
        "ppw": cell["ppw"],
        "duration_s": cell["duration_s"],
        "direction": primary_dir,
        "cuda_device": cuda_device,
        "double_wall_s": round(t_double, 3),
        "single_wall_s": round(t_single, 3),
        "speedup": round(t_double / t_single, 4) if t_single > 0 else 0.0,
        "rates": rates_out,
    }


def _pareto_worker(
    args_tuple: tuple[dict[str, Any], Path, Path, Path, Path, str],
) -> dict[str, Any]:
    cell, py_exe, root, dbl_exe, sgl_exe, dev = args_tuple
    return _run_pareto_cell(
        cell,
        python_executable=py_exe,
        pffdtd_root=root,
        gpu_double=dbl_exe,
        gpu_single=sgl_exe,
        cuda_device=dev,
    )


def default_pareto_cells(*, duration_s: float = 0.25) -> list[dict[str, Any]]:
    """Define the Pareto verification matrix covering 1.5/2.5/4.0 kHz and 8/10/12 PPW."""
    cells: list[dict[str, Any]] = []
    # Track A: Sourced 7-zone default_automotive_materials.json (valid 500–2000 Hz, fc=1500 Hz).
    # Hatchback interior points test 8, 10, 12 PPW; installed arrays test 10 & 12 PPW on all 3.
    for ppw in (8, 10, 12):
        cells.append(
            {
                "cell_id": f"auto_hatchback_interior_fc1500_ppw{ppw}",
                "suite": "default_automotive_1500hz",
                "vehicle": "hatchback",
                "material_file": "default_automotive_materials.json",
                "crossover_hz": 1500,
                "ppw": ppw,
                "duration_s": duration_s,
                "design_band_hz": (500, 2000),
                "wave_design_band_hz": (500, 2000),
                "use_interior_points": True,
                "check_reciprocity": True,
            }
        )
    for vehicle in ("hatchback", "sedan", "mpv_3row"):
        for ppw in (10, 12):
            cells.append(
                {
                    "cell_id": f"auto_{vehicle}_installed_fc1500_ppw{ppw}",
                    "suite": "default_automotive_1500hz",
                    "vehicle": vehicle,
                    "material_file": "default_automotive_materials.json",
                    "crossover_hz": 1500,
                    "ppw": ppw,
                    "duration_s": duration_s,
                    "design_band_hz": (500, 2000),
                    "wave_design_band_hz": (500, 2000),
                    "use_interior_points": False,
                    "check_reciprocity": vehicle != "mpv_3row" or ppw == 10,
                }
            )

    # Track B: Broadband illustrative_cabin.json across 1.5, 2.5, and 4.0 kHz crossovers.
    # (default_automotive_materials.json declares 2000 Hz evidence ceiling on headliner/door.)
    for vehicle in ("hatchback", "sedan", "mpv_3row"):
        for fc in (1500, 2500, 4000):
            # Installed speakers need >=10 PPW at fmax=2000 Hz, and pass 8 PPW at fmax>=3200 Hz.
            ppw_list = (10, 12) if fc == 1500 else (8, 10) if fc == 2500 else (8,)
            if vehicle == "hatchback" and fc == 4000:
                ppw_list = (8, 10, 12)
            elif vehicle == "hatchback" and fc == 2500:
                ppw_list = (8, 10, 12)
            for ppw in ppw_list:
                cells.append(
                    {
                        "cell_id": f"broadband_{vehicle}_fc{fc}_ppw{ppw}",
                        "suite": "broadband_crossover_sweep",
                        "vehicle": vehicle,
                        "material_file": "illustrative_cabin.json",
                        "crossover_hz": fc,
                        "ppw": ppw,
                        "duration_s": duration_s if fc <= 2500 else min(duration_s, 0.16),
                        "design_band_hz": None,
                        "wave_design_band_hz": None,
                        "use_interior_points": False,
                        "check_reciprocity": vehicle == "hatchback" and ppw == min(ppw_list),
                    }
                )
    return cells


def _run_pareto_mode(args: argparse.Namespace, devices: tuple[str, ...]) -> int:
    gpu_double = resolve_pffdtd_binary(
        args.pffdtd_root, precision="double", explicit_path=args.gpu_double
    )
    gpu_single = resolve_pffdtd_binary(
        args.pffdtd_root, precision="single", explicit_path=args.gpu_single
    )
    cells = default_pareto_cells(duration_s=args.duration_s)
    print(
        f"Running Single-vs-Double Pareto Verification ({len(cells)} cells) across GPUs {devices}",
        flush=True,
    )
    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    if len(devices) == 1:
        for cell in cells:
            res = _run_pareto_cell(
                cell,
                python_executable=args.python,
                pffdtd_root=args.pffdtd_root,
                gpu_double=gpu_double,
                gpu_single=gpu_single,
                cuda_device=devices[0],
            )
            results.append(res)
            _print_pareto_row(res)
    else:
        # Round-robin dispatch across dedicated GPUs so each cell runs alone on its GPU.
        ctx = multiprocessing.get_context("spawn")
        free_devs = list(devices)
        queue_cells = list(cells)
        in_flight: dict[Any, tuple[str, str]] = {}
        by_id: dict[str, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=len(devices), mp_context=ctx) as pool:
            while queue_cells or in_flight:
                while queue_cells and free_devs:
                    cell = queue_cells.pop(0)
                    dev = free_devs.pop(0)
                    fut = pool.submit(
                        _pareto_worker,
                        (cell, args.python, args.pffdtd_root, gpu_double, gpu_single, dev),
                    )
                    in_flight[fut] = (cell["cell_id"], dev)
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    cell_id, dev = in_flight.pop(fut)
                    free_devs.append(dev)
                    res = fut.result()
                    by_id[cell_id] = res
                    _print_pareto_row(res)
        results = [by_id[cell["cell_id"]] for cell in cells]

    payload = {
        "schema": "cabinrir.gpu_precision_pareto.v1",
        "cuda_devices": list(devices),
        "total_wall_s": round(time.perf_counter() - t_all, 3),
        "cells": results,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved Pareto JSON report to {args.json_out}", flush=True)
    return 0


def _print_pareto_row(res: dict[str, Any]) -> None:
    r16 = res["rates"]["16000"]
    r48 = res["rates"]["48000"]
    m16 = r16["metric_diffs"]
    t60_1k = m16.get("t60_1000hz_ms", {}).get("max_abs_diff")
    drr = m16.get("drr_db", {}).get("max_abs_diff")
    c50 = m16.get("c50_db", {}).get("max_abs_diff")
    msc = m16.get("msc_1000hz", {}).get("max_abs_diff")
    print(
        f"  {res['cell_id']:40s} | GPU {res['cuda_device']} | "
        f"dbl={res['double_wall_s']:6.2f}s sgl={res['single_wall_s']:6.2f}s ({res['speedup']:.2f}x) | "
        f"RMS16={r16['rms_error_db']:7.2f} dB RMS48={r48['rms_error_db']:7.2f} dB | "
        f"recip_sgl={r16['single_reciprocity_db']} dB | "
        f"dT60@1k={t60_1k} ms dDRR={drr} dB dC50={c50} dB dMSC={msc}",
        flush=True,
    )


def _verify_bench_outputs(output_dir: Path, report_dict: dict[str, Any]) -> None:
    """Independently reload every generated HDF5 tensor and verify passivity and integrity."""
    checked = 0
    for job in report_dict["jobs"]:
        assert job["status"] in ("completed", "skipped_verified"), f"job failed: {job}"
        for rate_str, info in job["outputs"].items():
            h5_path = output_dir / info["path"]
            tensor = load_hdf5(h5_path)
            assert tensor.sample_rate_hz == int(rate_str)
            assert np.isfinite(tensor.rirs).all() and np.any(tensor.rirs != 0.0)
            mon = tensor.metadata["wave"].get("monitor_energy_fraction")
            if mon is not None:
                assert all(0.0 <= v < 1.0 for v in mon), f"non-passive output in {h5_path}"
            checked += 1
    print(f"Verified {checked} HDF5 RIRTensor outputs (100% finite, passive, schema-valid).")


def _run_bench_mode(args: argparse.Namespace, devices: tuple[str, ...]) -> int:
    gpu_double = resolve_pffdtd_binary(
        args.pffdtd_root, precision="double", explicit_path=args.gpu_double
    )
    gpu_single = resolve_pffdtd_binary(
        args.pffdtd_root, precision="single", explicit_path=args.gpu_single
    )
    rates = tuple(args.sample_rates)
    jobs = build_multivehicle_jobs(
        variants_per_vehicle=args.variants_per_vehicle,
        base_seed=args.base_seed,
        precision=args.precision,
        sample_rates_hz=rates,
        crossover_hz=args.crossover_hz,
        duration_s=args.duration_s,
        ppw=args.ppw,
    )
    runtime = SolverRuntimeConfig(
        python_executable=args.python,
        pffdtd_root=args.pffdtd_root,
        compiled_double=gpu_double,
        compiled_single=gpu_single,
        cuda_devices=devices,
        configs_dir=CONFIGS_DIR,
    )
    print(
        f"Building CabinRIR-MultiVehicle-Bench ({len(jobs)} jobs, precision={args.precision}, "
        f"GPUs={devices}) -> {args.output_dir}",
        flush=True,
    )
    report = run_batch(jobs, args.output_dir, runtime=runtime, resume=not args.no_resume)
    print(
        f"Batch finished: completed={report.completed_jobs} skipped={report.skipped_jobs} "
        f"failed={report.failed_jobs} | wall={report.total_wall_s:.2f}s | "
        f"sum_job_wall={report.sum_job_wall_s:.2f}s | "
        f"effective_parallel_speedup={report.effective_parallel_speedup:.2f}x",
        flush=True,
    )
    if report.failed_jobs > 0:
        for job in report.jobs:
            if job.status == "failed":
                print(f"  FAILED {job.job_id}: {job.error}", file=sys.stderr)
        return 1
    _verify_bench_outputs(args.output_dir, report.to_dict())

    if args.scaling_check and len(devices) > 1:
        scaling_jobs = build_multivehicle_jobs(
            variants_per_vehicle=1,
            base_seed=args.base_seed + 9000,
            precision=args.precision,
            sample_rates_hz=(16000,),
            crossover_hz=args.crossover_hz,
            duration_s=args.duration_s,
            ppw=args.ppw,
        )
        single_dir = args.output_dir / "_scaling_1gpu"
        multi_dir = args.output_dir / f"_scaling_{len(devices)}gpu"
        rt_1 = SolverRuntimeConfig(
            python_executable=args.python,
            pffdtd_root=args.pffdtd_root,
            compiled_double=gpu_double,
            compiled_single=gpu_single,
            cuda_devices=(devices[0],),
            configs_dir=CONFIGS_DIR,
        )
        rt_n = SolverRuntimeConfig(
            python_executable=args.python,
            pffdtd_root=args.pffdtd_root,
            compiled_double=gpu_double,
            compiled_single=gpu_single,
            cuda_devices=devices,
            configs_dir=CONFIGS_DIR,
        )
        print(
            f"\n--- Scaling Check: 6-vehicle suite on 1 GPU vs {len(devices)} GPUs ---", flush=True
        )
        rep_1 = run_batch(scaling_jobs, single_dir, runtime=rt_1, resume=False)
        rep_n = run_batch(scaling_jobs, multi_dir, runtime=rt_n, resume=False)
        speedup = rep_1.total_wall_s / rep_n.total_wall_s if rep_n.total_wall_s > 0 else 0.0
        scaling_summary = {
            "num_jobs": len(scaling_jobs),
            "precision": args.precision,
            "single_gpu_device": devices[0],
            "multi_gpu_devices": list(devices),
            "single_gpu_wall_s": round(rep_1.total_wall_s, 3),
            "multi_gpu_wall_s": round(rep_n.total_wall_s, 3),
            "measured_scaling_speedup": round(speedup, 4),
            "efficiency_pct": round(100.0 * speedup / len(devices), 2),
        }
        (args.output_dir / "scaling_benchmark.json").write_text(
            json.dumps(scaling_summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Scaling result: {json.dumps(scaling_summary)}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bench", "pareto"), default="bench")
    parser.add_argument("--python", type=Path, required=True, help="Isolated PFFDTD Python 3.10")
    parser.add_argument("--pffdtd-root", type=Path, required=True, help="PFFDTD checkout root")
    parser.add_argument("--gpu-double", type=Path, default=None, help="fdtd_main_gpu_double.x")
    parser.add_argument("--gpu-single", type=Path, default=None, help="fdtd_main_gpu_single.x")
    parser.add_argument(
        "--cuda-devices",
        type=str,
        default=None,
        help="Comma-separated CUDA device IDs (e.g. '0,2,3,4'). Omit with --auto-idle-gpus.",
    )
    parser.add_argument(
        "--auto-idle-gpus",
        action="store_true",
        help="Auto-select idle GPUs via nvidia-smi (<=10%% util, >=8 GiB free VRAM).",
    )
    parser.add_argument("--max-gpus", type=int, default=4, help="Limit for --auto-idle-gpus")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/multivehicle_bench_v1"),
        help="Output directory for --mode bench",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Report JSON for --mode pareto")
    parser.add_argument("--precision", choices=("single", "double"), default="single")
    parser.add_argument("--variants-per-vehicle", type=int, default=6)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--sample-rates", type=int, nargs="+", default=[16000])
    parser.add_argument("--crossover-hz", type=int, default=1500)
    parser.add_argument("--duration-s", type=float, default=0.25)
    parser.add_argument("--ppw", type=int, default=10, choices=(8, 10, 12))
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--scaling-check", action="store_true")
    args = parser.parse_args(argv)

    if args.cuda_devices is not None:
        devices = parse_cuda_devices(args.cuda_devices)
    elif args.auto_idle_gpus:
        devices = select_idle_cuda_devices(limit=args.max_gpus)
        if not devices:
            parser.error("no idle CUDA GPUs found via nvidia-smi")
    else:
        devices = ("0",)

    if args.mode == "pareto":
        return _run_pareto_mode(args, devices)
    return _run_bench_mode(args, devices)


if __name__ == "__main__":
    raise SystemExit(main())
