"""Benchmark and verify PFFDTD CUDA GPU execution vs CPU on an occupied CabinRIR hatchback."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import load_material_profile
from cabinrir.rendering import hybrid_rir_tensors
from cabinrir.solvers.pffdtd_adapter import simulate_burst, simulate_wave_band
from cabinrir.solvers.wave_gradient import simulate_wave_gradient, simulate_wave_gradient_pair

ROOT = Path(__file__).resolve().parents[1]


def _reciprocity_db(forward: np.ndarray, reverse: np.ndarray) -> float:
    rel = np.linalg.norm(forward - reverse, axis=-1) / np.linalg.norm(forward, axis=-1)
    worst = float(np.max(rel))
    return float(20.0 * np.log10(worst)) if worst > 0 else -np.inf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True, help="Isolated PFFDTD Python 3.10")
    parser.add_argument("--pffdtd-root", type=Path, required=True, help="PFFDTD checkout root")
    parser.add_argument("--gpu-double", type=Path, required=True, help="fdtd_main_gpu_double.x")
    parser.add_argument(
        "--gpu-single", type=Path, default=None, help="Optional fdtd_main_gpu_single.x"
    )
    parser.add_argument("--cuda-device", type=str, default="0", help="CUDA_VISIBLE_DEVICES ID")
    parser.add_argument("--ppw", type=int, nargs="+", default=[8, 10, 12], choices=(8, 10, 12))
    parser.add_argument("--fmax", type=int, default=2000, help="Grid fmax in Hz (default 2000)")
    args = parser.parse_args()

    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    profile = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
    sources = [[0.81, -0.05, 0.77], [0.855, 0.05, 0.80]]
    receivers = [[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]]
    common = dict(
        spec=spec,
        profile=profile,
        source_positions=sources,
        receiver_positions=receivers,
        python_executable=args.python,
        pffdtd_root=args.pffdtd_root,
        max_branches=11,
        fmax_hz=args.fmax,
    )

    print(
        f"Cabin: occupied hatchback ({shell.report.triangle_count} tris, "
        f"{shell.report.volume_m3:.6f} m^3) | fmax={args.fmax} Hz | GPU={args.cuda_device}",
        flush=True,
    )
    print(
        "\n--- 1. Wave-band (80 ms, 16 & 48 kHz) CPU vs GPU double benchmark & reciprocity ---",
        flush=True,
    )
    for ppw in args.ppw:
        for fcc in (False, True):
            grid = "FCC" if fcc else "Cartesian"
            t0 = time.perf_counter()
            cpu_f = simulate_wave_band(
                shell,
                direction="forward",
                ppw=ppw,
                fcc=fcc,
                design_band_hz=(200, args.fmax),
                **common,
            )
            t_cpu = time.perf_counter() - t0

            t0 = time.perf_counter()
            gpu_f = simulate_wave_band(
                shell,
                direction="forward",
                ppw=ppw,
                fcc=fcc,
                design_band_hz=(200, args.fmax),
                compiled_executable=args.gpu_double,
                cuda_device=args.cuda_device,
                **common,
            )
            t_gpu = time.perf_counter() - t0

            gpu_r = simulate_wave_band(
                shell,
                direction="reciprocal",
                ppw=ppw,
                fcc=fcc,
                design_band_hz=(200, args.fmax),
                compiled_executable=args.gpu_double,
                cuda_device=args.cuda_device,
                **common,
            )
            diff_16 = float(
                np.max(
                    np.linalg.norm(gpu_f.at_rate(16000) - cpu_f.at_rate(16000), axis=-1)
                    / np.linalg.norm(cpu_f.at_rate(16000), axis=-1)
                )
            )
            diff_48 = float(
                np.max(
                    np.linalg.norm(gpu_f.at_rate(48000) - cpu_f.at_rate(48000), axis=-1)
                    / np.linalg.norm(cpu_f.at_rate(48000), axis=-1)
                )
            )
            recip_16 = _reciprocity_db(gpu_f.at_rate(16000), gpu_r.at_rate(16000))
            recip_48 = _reciprocity_db(gpu_f.at_rate(48000), gpu_r.at_rate(48000))
            speedup = t_cpu / t_gpu
            print(
                f"{grid:9s} {ppw:2d} PPW | CPU {t_cpu:6.2f}s | GPU {t_gpu:5.2f}s | "
                f"speedup {speedup:5.2f}x | GPU-vs-CPU 16k={diff_16:.3e} 48k={diff_48:.3e} | "
                f"recip 16k={recip_16:.2f} dB 48k={recip_48:.2f} dB | "
                f"cpu_H={cpu_f.energy_fraction.max():.3e} gpu_mon={gpu_f.monitor_energy_fraction.max():.3e}",
                flush=True,
            )
            assert diff_16 < 1e-11 and diff_48 < 1e-11
            assert recip_16 < -40.0 and recip_48 < -40.0

    if args.gpu_single is not None:
        print("\n--- 2. GPU single-precision (diff+integrate) vs GPU double ---", flush=True)
        for fcc in (False, True):
            grid = "FCC" if fcc else "Cartesian"
            gd = simulate_burst(
                shell,
                direction="forward",
                ppw=8,
                fcc=fcc,
                compiled_executable=args.gpu_double,
                cuda_device=args.cuda_device,
                **common,
            )
            t0 = time.perf_counter()
            gs_f = simulate_burst(
                shell,
                direction="forward",
                ppw=8,
                fcc=fcc,
                compiled_executable=args.gpu_single,
                precision="single",
                cuda_device=args.cuda_device,
                **common,
            )
            t_s = time.perf_counter() - t0
            gs_r = simulate_burst(
                shell,
                direction="reciprocal",
                ppw=8,
                fcc=fcc,
                compiled_executable=args.gpu_single,
                precision="single",
                cuda_device=args.cuda_device,
                **common,
            )
            err = float(
                np.max(
                    np.linalg.norm(gs_f.samples - gd.samples, axis=-1)
                    / np.linalg.norm(gd.samples, axis=-1)
                )
            )
            recip_s = _reciprocity_db(gs_f.samples, gs_r.samples)
            print(
                f"{grid:9s} 8 PPW single | time {t_s:5.2f}s | vs double {err:.3e} | "
                f"reciprocity {recip_s:.2f} dB",
                flush=True,
            )
            assert recip_s < -40.0

    print("\n--- 3. GPU reciprocal pressure-gradient & hybrid (16 & 48 kHz) ---", flush=True)
    grad_f = simulate_wave_gradient(
        shell,
        spec=spec,
        profile=profile,
        source_positions=sources,
        receiver_positions=receivers[:1],
        python_executable=args.python,
        pffdtd_root=args.pffdtd_root,
        direction="forward",
        ppw=8,
        compiled_executable=args.gpu_double,
        cuda_device=args.cuda_device,
        max_branches=11,
    )
    grad_r = simulate_wave_gradient(
        shell,
        spec=spec,
        profile=profile,
        source_positions=sources,
        receiver_positions=receivers[:1],
        python_executable=args.python,
        pffdtd_root=args.pffdtd_root,
        direction="reciprocal",
        ppw=8,
        compiled_executable=args.gpu_double,
        cuda_device=args.cuda_device,
        max_branches=11,
    )
    for rate in (16000, 48000):
        p_db = _reciprocity_db(grad_f.pressure.at_rate(rate), grad_r.pressure.at_rate(rate))
        g_db = _reciprocity_db(
            grad_f.gradient_at_rate(rate).reshape(2, -1),
            grad_r.gradient_at_rate(rate).reshape(2, -1),
        )
        print(
            f"Gradient {rate} Hz | pressure recip={p_db:.2f} dB | grad recip={g_db:.2f} dB",
            flush=True,
        )
        assert p_db < -40.0 and g_db < -40.0

    pair_f = simulate_wave_gradient_pair(
        shell,
        spec=spec,
        profile=profile,
        source_positions=sources[:1],
        receiver_positions=receivers[:1],
        python_executable=args.python,
        pffdtd_root=args.pffdtd_root,
        direction="forward",
        ppw=8,
        compiled_executable=args.gpu_double,
        cuda_device=args.cuda_device,
        max_branches=11,
    )
    pair_r = simulate_wave_gradient_pair(
        shell,
        spec=spec,
        profile=profile,
        source_positions=sources[:1],
        receiver_positions=receivers[:1],
        python_executable=args.python,
        pffdtd_root=args.pffdtd_root,
        direction="reciprocal",
        ppw=8,
        compiled_executable=args.gpu_double,
        cuda_device=args.cuda_device,
        max_branches=11,
    )
    mixed_db = _reciprocity_db(
        pair_f.native_mixed_gradient.reshape(1, -1), pair_r.native_mixed_gradient.reshape(1, -1)
    )
    print(f"Paired mixed gradient reciprocity: {mixed_db:.2f} dB", flush=True)
    assert mixed_db < -40.0

    tensors_f = hybrid_rir_tensors(
        spec,
        profile=profile,
        sources=[DeviceSpec(position_m=tuple(p), orientation_deg=(0, 0, 0)) for p in sources],
        receivers=[DeviceSpec(position_m=tuple(receivers[0]), orientation_deg=(0, 0, 180))],
        seed=19,
        occupants=True,
        direction="forward",
        ppw=8,
        python_executable=args.python,
        pffdtd_root=args.pffdtd_root,
        compiled_executable=args.gpu_double,
        cuda_device=args.cuda_device,
        max_branches=11,
    )
    tensors_r = hybrid_rir_tensors(
        spec,
        profile=profile,
        sources=[DeviceSpec(position_m=tuple(p), orientation_deg=(0, 0, 0)) for p in sources],
        receivers=[DeviceSpec(position_m=tuple(receivers[0]), orientation_deg=(0, 0, 180))],
        seed=19,
        occupants=True,
        direction="reciprocal",
        ppw=8,
        python_executable=args.python,
        pffdtd_root=args.pffdtd_root,
        compiled_executable=args.gpu_double,
        cuda_device=args.cuda_device,
        max_branches=11,
    )
    for rate in (16000, 48000):
        db = _reciprocity_db(tensors_f[rate].rirs, tensors_r[rate].rirs)
        print(
            f"Hybrid {rate} Hz | shape={tensors_f[rate].rirs.shape} | "
            f"engine={tensors_f[rate].metadata['wave']['engine']} | recip={db:.2f} dB",
            flush=True,
        )
        assert db < -40.0
    print("\nALL PFFDTD GPU VERIFICATION CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
