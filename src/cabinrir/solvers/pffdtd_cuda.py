"""Build and locate MIT-licensed PFFDTD C/CUDA executables without mutating upstream."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

PFFDTDTarget = Literal["gpu_double", "gpu_single", "cpu_double", "cpu_single"]
PFFDTDPrecision = Literal["double", "single"]
PFFDTD_TARGETS: tuple[PFFDTDTarget, ...] = ("gpu_double", "gpu_single", "cpu_double", "cpu_single")
PFFDTD_PRECISIONS: tuple[PFFDTDPrecision, ...] = ("double", "single")

_OLD_MEM_BW_LINE = (
    '   printf("  Peak Memory Bandwidth: %.3f GB/s\\n", '
    "2.0*prop.memoryClockRate*(prop.memoryBusWidth/8)/1.0e6);"
)
_NEW_MEM_BW_BLOCK = (
    "   int mem_clock_khz = 0;\n"
    "   cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, i);\n"
    '   printf("  Peak Memory Bandwidth: %.3f GB/s\\n", '
    "2.0*mem_clock_khz*(prop.memoryBusWidth/8)/1.0e6);"
)


def cuda_device_spec(device: int | str) -> str:
    """Validate a CUDA_VISIBLE_DEVICES specification (nonnegative int or comma-separated ints)."""
    if isinstance(device, bool):
        raise ValueError("cuda_device must be a nonnegative integer or comma-separated device IDs")
    if isinstance(device, int):
        if device < 0:
            raise ValueError("cuda_device must be nonnegative")
        return str(device)
    if not isinstance(device, str) or not device.strip():
        raise ValueError("cuda_device must be a nonnegative integer or comma-separated device IDs")
    tokens = device.split(",")
    cleaned = []
    for token in tokens:
        if not token.isdigit():
            raise ValueError(f"invalid cuda_device token {token!r}; expected nonnegative integers")
        cleaned.append(str(int(token)))
    return ",".join(cleaned)


def parse_cuda_devices(devices: int | str | Sequence[int | str]) -> tuple[str, ...]:
    """Parse and validate distinct CUDA device IDs for multi-GPU worker scheduling."""
    if isinstance(devices, bool):
        raise ValueError("cuda_devices must be nonnegative integers or comma-separated device IDs")
    raw_items: list[str] = []
    if isinstance(devices, (int, str)):
        raw_items.extend(cuda_device_spec(devices).split(","))
    elif isinstance(devices, Sequence):
        if not devices:
            raise ValueError("cuda_devices must be nonempty")
        for item in devices:
            raw_items.extend(cuda_device_spec(item).split(","))
    else:
        raise ValueError("cuda_devices must be an int, comma-separated str, or sequence of IDs")
    seen: set[str] = set()
    ordered: list[str] = []
    for dev in raw_items:
        if dev in seen:
            raise ValueError(f"duplicate CUDA device ID {dev!r} in cuda_devices")
        seen.add(dev)
        ordered.append(dev)
    return tuple(ordered)


def target_for_precision(precision: PFFDTDPrecision, *, gpu: bool = True) -> PFFDTDTarget:
    """Map solver precision ('double' or 'single') and accelerator flag to a PFFDTDTarget."""
    if not isinstance(precision, str) or precision not in PFFDTD_PRECISIONS:
        raise ValueError(f"precision must be one of {PFFDTD_PRECISIONS}, got {precision!r}")
    if type(gpu) is not bool:
        raise ValueError("gpu must be a boolean")
    if gpu:
        return "gpu_double" if precision == "double" else "gpu_single"
    return "cpu_double" if precision == "double" else "cpu_single"


def resolve_pffdtd_binary(
    pffdtd_root: str | Path,
    *,
    precision: PFFDTDPrecision = "double",
    gpu: bool = True,
    explicit_path: str | Path | None = None,
) -> Path:
    """Resolve and verify an executable PFFDTD binary for the requested precision."""
    if explicit_path is not None:
        path = Path(explicit_path).resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"executable PFFDTD binary not found at {path}")
        return path
    target = target_for_precision(precision, gpu=gpu)
    return find_pffdtd_binary(pffdtd_root, target=target)


@dataclass(frozen=True, kw_only=True)
class CudaDeviceInfo:
    """Snapshot of one CUDA GPU's utilization and memory state from nvidia-smi."""

    index: int
    name: str
    utilization_pct: int
    memory_used_mib: int
    memory_total_mib: int

    @property
    def memory_free_mib(self) -> int:
        return max(0, self.memory_total_mib - self.memory_used_mib)


def parse_nvidia_smi_csv(stdout: str) -> tuple[CudaDeviceInfo, ...]:
    """Parse `nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total` CSV."""
    devices: list[CudaDeviceInfo] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            raise ValueError(f"unexpected nvidia-smi CSV row: {raw_line!r}")
        idx = int(parts[0])
        name = parts[1]
        util = int(float(parts[2].rstrip(" %")))
        used = int(float(parts[3].removesuffix("MiB").strip()))
        total = int(float(parts[4].removesuffix("MiB").strip()))
        devices.append(
            CudaDeviceInfo(
                index=idx,
                name=name,
                utilization_pct=util,
                memory_used_mib=used,
                memory_total_mib=total,
            )
        )
    return tuple(devices)


def query_cuda_devices(
    *,
    nvidia_smi: str = "nvidia-smi",
    max_util_pct: int | None = None,
    min_free_mib: int | None = None,
) -> tuple[CudaDeviceInfo, ...]:
    """Query local CUDA GPUs via nvidia-smi, returning an empty tuple if unavailable."""
    cmd = [
        nvidia_smi,
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False
        )
    except OSError:
        return ()
    if proc.returncode != 0 or not proc.stdout.strip():
        return ()
    devices = parse_nvidia_smi_csv(proc.stdout)
    filtered = []
    for dev in devices:
        if max_util_pct is not None and dev.utilization_pct > max_util_pct:
            continue
        if min_free_mib is not None and dev.memory_free_mib < min_free_mib:
            continue
        filtered.append(dev)
    return tuple(filtered)


def select_idle_cuda_devices(
    candidates: Sequence[int | str] | None = None,
    *,
    max_util_pct: int = 10,
    min_free_mib: int = 8192,
    limit: int | None = None,
    nvidia_smi: str = "nvidia-smi",
) -> tuple[str, ...]:
    """Select idle CUDA device IDs meeting utilization and free-VRAM thresholds."""
    allowed = set(parse_cuda_devices(candidates)) if candidates is not None else None
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer or None")
    infos = query_cuda_devices(
        nvidia_smi=nvidia_smi, max_util_pct=max_util_pct, min_free_mib=min_free_mib
    )
    selected = [str(info.index) for info in infos if allowed is None or str(info.index) in allowed]
    if limit is not None:
        selected = selected[:limit]
    return tuple(selected)


def patch_gpu_engine_for_cuda13(source: str) -> str:
    """Replace removed cudaDeviceProp.memoryClockRate with cudaDeviceGetAttribute (CUDA 11-13+)."""
    if _NEW_MEM_BW_BLOCK in source:
        return source
    if _OLD_MEM_BW_LINE in source:
        return source.replace(_OLD_MEM_BW_LINE, _NEW_MEM_BW_BLOCK, 1)
    return source


def binary_name(target: PFFDTDTarget) -> str:
    """Return the upstream Makefile binary filename for a PFFDTD C/CUDA target."""
    if target not in PFFDTD_TARGETS:
        raise ValueError(f"target must be one of {PFFDTD_TARGETS}, got {target!r}")
    return f"fdtd_main_{target}.x"


def find_pffdtd_binary(pffdtd_root: str | Path, *, target: PFFDTDTarget = "gpu_double") -> Path:
    """Locate an executable PFFDTD C/CUDA binary under pffdtd_root/c_cuda."""
    path = Path(pffdtd_root).resolve() / "c_cuda" / binary_name(target)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(
            f"executable PFFDTD binary not found at {path}; build it with build_pffdtd_binary()"
        )
    return path


def detect_engine_label(executable: str | Path, precision: Literal["double", "single"]) -> str:
    """Derive a descriptive engine label from a compiled PFFDTD binary name and precision."""
    name = Path(executable).name.lower()
    if "gpu" in name or "cuda" in name:
        return f"PFFDTD CUDA ({precision})"
    if "cpu" in name:
        return f"PFFDTD C-CPU ({precision})"
    return f"PFFDTD compiled ({precision})"


def build_pffdtd_binary(
    pffdtd_root: str | Path,
    *,
    target: PFFDTDTarget = "gpu_double",
    output_dir: str | Path | None = None,
    arch: str = "sm_89",
    hdf5_inc: str | Path = "/usr/include/hdf5/serial",
    hdf5_lib: str | Path = "/usr/lib/x86_64-linux-gnu/hdf5/serial",
    extra_lib_dirs: tuple[str | Path, ...] = (),
    nvcc: str = "nvcc",
    cc: str = "gcc",
    rpath: bool = True,
) -> Path:
    """Compile one PFFDTD C/CUDA binary in a temporary staging directory.

    Applies the CUDA 13 compatibility shim to a staged copy of gpu_engine.h so
    the upstream checkout remains clean. Pass extra_lib_dirs when using a
    user-space HDF5 extraction whose transitive libraries (libsz, libaec) sit
    in a sibling directory.
    """
    name = binary_name(target)
    source_dir = Path(pffdtd_root).resolve() / "c_cuda"
    if not (source_dir / "fdtd_main.c").is_file() or not (source_dir / "gpu_engine.h").is_file():
        raise ValueError(f"pffdtd_root does not contain c_cuda sources: {source_dir}")
    if not isinstance(arch, str) or not arch.startswith(("sm_", "compute_")):
        raise ValueError("arch must look like 'sm_89' or 'compute_89'")

    dest_dir = Path(output_dir).resolve() if output_dir is not None else source_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    is_gpu = target.startswith("gpu_")
    precision_flag = "-DPRECISION=2" if target.endswith("_double") else "-DPRECISION=1"
    cuda_flag = "-DUSING_CUDA=true" if is_gpu else "-DUSING_CUDA=false"

    lib_dirs = [str(Path(hdf5_lib)), *(str(Path(d)) for d in extra_lib_dirs)]
    rpath_str = ":".join(lib_dirs)

    with TemporaryDirectory() as staging:
        stage = Path(staging)
        for src in (*source_dir.glob("*.h"), source_dir / "fdtd_main.c"):
            shutil.copy2(src, stage / src.name)
        gpu_header = stage / "gpu_engine.h"
        gpu_header.write_text(
            patch_gpu_engine_for_cuda13(gpu_header.read_text(encoding="utf-8")),
            encoding="utf-8",
        )
        out_bin = stage / name
        if is_gpu:
            cmd = [
                nvcc,
                "-I.",
                "-O3",
                f"-arch={arch}",
                "-x",
                "cu",
                f"-I{hdf5_inc}",
                "-Xcompiler",
                "-Wall",
                "-Xcompiler",
                "-Wextra",
                "fdtd_main.c",
                "-o",
                str(out_bin),
                precision_flag,
                cuda_flag,
                "-Xcompiler",
                "-fopenmp",
                "-lgomp",
                "-lm",
                *(f"-L{d}" for d in lib_dirs),
                *(
                    ["-Xlinker", "--disable-new-dtags", "-Xlinker", f"-rpath,{rpath_str}"]
                    if rpath
                    else []
                ),
                "-lhdf5",
            ]
        else:
            cmd = [
                cc,
                "-I.",
                "-Wall",
                "-Wextra",
                "-Wundef",
                "-Wpedantic",
                "-std=c99",
                f"-I{hdf5_inc}",
                "-O3",
                "fdtd_main.c",
                "-o",
                str(out_bin),
                precision_flag,
                cuda_flag,
                "-fopenmp",
                "-lgomp",
                "-lm",
                *(f"-L{d}" for d in lib_dirs),
                *(["-Wl,--disable-new-dtags", f"-Wl,-rpath,{rpath_str}"] if rpath else []),
                "-lhdf5",
            ]
        subprocess.run(cmd, cwd=stage, check=True)
        final_path = dest_dir / name
        shutil.copy2(out_bin, final_path)
        return final_path
