"""Fault-tolerant, deterministic multi-GPU parallel RIR batch factory."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..geometry import (
    CabinSpec,
    DeviceSpec,
    front_phone_pose,
    load_cabin_spec,
    pillar_microphones,
    resolve_transducers,
)
from ..geometry.spec import BodyClass
from ..materials import (
    Air,
    MaterialProfile,
    automotive_material_bounds,
    default_automotive_profile,
    load_material_profile,
    sample_material_profile,
)
from . import _pffdtd_cpu as cpu
from ._wave_signal import validate_duration_s
from .early_frequencies import DESIGN_BAND_HZ
from .pffdtd_cuda import PFFDTDPrecision, parse_cuda_devices, resolve_pffdtd_binary
from .rir_tensor import RIRTensor, load_hdf5, save_hdf5

VEHICLE_PRESETS: tuple[BodyClass, ...] = (
    "coupe",
    "hatchback",
    "pickup",
    "sedan",
    "suv",
    "mpv_3row",
)
PhonePlacement = Literal["dashboard", "handheld", "lap"]
ReceiverMode = Literal["installed", "phones", "installed_and_phones", "pillar"]
MaterialMode = Literal["default_automotive", "automotive_bounds", "illustrative", "file"]

_PHONE_PLACEMENTS: tuple[PhonePlacement, ...] = ("dashboard", "handheld", "lap")
_RECEIVER_MODES: tuple[ReceiverMode, ...] = (
    "installed",
    "phones",
    "installed_and_phones",
    "pillar",
)
_MATERIAL_MODES: tuple[MaterialMode, ...] = (
    "default_automotive",
    "automotive_bounds",
    "illustrative",
    "file",
)
_VALID_RATES: tuple[int, ...] = (16000, 48000)
_BATCH_MANIFEST_SCHEMA = "cabinrir.batch_manifest.v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be a nonempty string")
    if "/" in job_id or "\\" in job_id or ".." in job_id or job_id in (".", ".."):
        raise ValueError(f"job_id must be a safe single filename component, got {job_id!r}")
    if any(ord(ch) < 32 or ch in '<>:"|?*' for ch in job_id):
        raise ValueError(f"job_id contains disallowed characters: {job_id!r}")
    return job_id


def _validate_nonneg_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _validate_band(name: str, band: tuple[int, int] | None) -> tuple[int, int] | None:
    if band is None:
        return None
    if (
        not isinstance(band, tuple)
        or len(band) != 2
        or any(type(v) is not int for v in band)
        or band[0] <= 0
        or band[0] >= band[1]
    ):
        raise ValueError(f"{name} must be a (low_hz, high_hz) tuple of increasing positive ints")
    return band


@dataclass(frozen=True, kw_only=True)
class BatchJob:
    """Deterministic specification for one CabinRIR multi-GPU batch simulation job."""

    job_id: str
    vehicle_class: BodyClass
    seed: int
    vehicle_spec_path: Path | None = None
    seats: bool = True
    occupants: bool = True
    occupant_mask: tuple[bool, ...] | None = None
    seat_trim_type: Literal["fabric", "leather"] | None = None
    receiver_mode: ReceiverMode = "installed"
    phone_placements: tuple[PhonePlacement, ...] = ()
    phone_seat_index: int = 0
    sources: tuple[DeviceSpec, ...] | None = None
    receivers: tuple[DeviceSpec, ...] | None = None
    material_mode: MaterialMode = "automotive_bounds"
    material_path: Path | None = None
    material_seed: int | None = None
    sample_rates_hz: tuple[int, ...] = (16000,)
    crossover_hz: int | float = 1500
    duration_s: float = 0.25
    ppw: int = 10
    fcc: bool = False
    all_angles: bool = False
    max_order: int = 2
    max_branches: int = 11
    direction: Literal["auto", "forward", "reciprocal"] = "auto"
    precision: PFFDTDPrecision = "double"
    diffuse_tail: bool = True
    design_band_hz: tuple[int, int] | None = None
    wave_design_band_hz: tuple[int, int] | None = None
    tags: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_job_id(self.job_id)
        if self.vehicle_class not in VEHICLE_PRESETS:
            raise ValueError(f"vehicle_class must be one of {VEHICLE_PRESETS}")
        _validate_nonneg_int("seed", self.seed)
        if self.vehicle_spec_path is not None:
            object.__setattr__(self, "vehicle_spec_path", Path(self.vehicle_spec_path))
        if type(self.seats) is not bool or type(self.occupants) is not bool:
            raise ValueError("seats and occupants must be booleans")
        if self.occupant_mask is not None:
            mask = tuple(self.occupant_mask)
            if not mask or any(type(v) is not bool for v in mask):
                raise ValueError("occupant_mask must be a nonempty tuple of booleans")
            object.__setattr__(self, "occupant_mask", mask)
        if self.seat_trim_type is not None and self.seat_trim_type not in ("fabric", "leather"):
            raise ValueError("seat_trim_type must be 'fabric', 'leather', or None")
        if self.receiver_mode not in _RECEIVER_MODES:
            raise ValueError(f"receiver_mode must be one of {_RECEIVER_MODES}")
        placements = tuple(self.phone_placements)
        if any(p not in _PHONE_PLACEMENTS for p in placements):
            raise ValueError(f"phone_placements must contain only {_PHONE_PLACEMENTS}")
        if len(set(placements)) != len(placements):
            raise ValueError("phone_placements must not contain duplicates")
        object.__setattr__(self, "phone_placements", placements)
        _validate_nonneg_int("phone_seat_index", self.phone_seat_index)
        for name in ("sources", "receivers"):
            devs = getattr(self, name)
            if devs is not None:
                seq = tuple(devs)
                if not seq or any(not isinstance(d, DeviceSpec) for d in seq):
                    raise ValueError(f"{name} must be a nonempty tuple of DeviceSpec")
                object.__setattr__(self, name, seq)
        if self.material_mode not in _MATERIAL_MODES:
            raise ValueError(f"material_mode must be one of {_MATERIAL_MODES}")
        if self.material_mode == "file":
            if self.material_path is None:
                raise ValueError("material_path is required when material_mode='file'")
            object.__setattr__(self, "material_path", Path(self.material_path))
        elif self.material_path is not None:
            raise ValueError("material_path is only valid when material_mode='file'")
        if self.material_seed is not None:
            _validate_nonneg_int("material_seed", self.material_seed)
        rates = tuple(self.sample_rates_hz)
        if (
            not 1 <= len(rates) <= 2
            or any(type(r) is not int or r not in _VALID_RATES for r in rates)
            or len(set(rates)) != len(rates)
        ):
            raise ValueError(
                "sample_rates_hz must contain one or two distinct rates in (16000, 48000)"
            )
        object.__setattr__(self, "sample_rates_hz", rates)
        if type(self.crossover_hz) not in (int, float) or not 1500 <= self.crossover_hz <= 4000:
            raise ValueError("crossover_hz must be between 1500 and 4000 Hz")
        object.__setattr__(self, "duration_s", validate_duration_s(self.duration_s))
        if type(self.ppw) is not int or self.ppw not in cpu.PPW_VALUES:
            raise ValueError(f"ppw must be one of {cpu.PPW_VALUES}")
        for flag_name in ("fcc", "all_angles", "diffuse_tail"):
            if type(getattr(self, flag_name)) is not bool:
                raise ValueError(f"{flag_name} must be a boolean")
        if type(self.max_order) is not int or not 0 <= self.max_order <= 3:
            raise ValueError("max_order must be an integer from 0 to 3")
        if type(self.max_branches) is not int or not 1 <= self.max_branches <= 12:
            raise ValueError("max_branches must be an integer from 1 to 12")
        if self.direction not in ("auto", "forward", "reciprocal"):
            raise ValueError("direction must be 'auto', 'forward', or 'reciprocal'")
        if self.precision not in ("double", "single"):
            raise ValueError("precision must be 'double' or 'single'")
        _validate_band("design_band_hz", self.design_band_hz)
        _validate_band("wave_design_band_hz", self.wave_design_band_hz)
        if not isinstance(self.tags, Mapping):
            raise ValueError("tags must be a JSON-serializable mapping")
        clean_tags = dict(self.tags)
        json.dumps(clean_tags, allow_nan=False, sort_keys=True)
        object.__setattr__(self, "tags", clean_tags)

    def to_dict(self) -> dict[str, Any]:
        """Serialize job parameters to a canonical JSON-compatible dictionary."""
        return {
            "job_id": self.job_id,
            "vehicle_class": self.vehicle_class,
            "vehicle_spec_path": str(self.vehicle_spec_path) if self.vehicle_spec_path else None,
            "seed": self.seed,
            "seats": self.seats,
            "occupants": self.occupants,
            "occupant_mask": list(self.occupant_mask) if self.occupant_mask is not None else None,
            "seat_trim_type": self.seat_trim_type,
            "receiver_mode": self.receiver_mode,
            "phone_placements": list(self.phone_placements),
            "phone_seat_index": self.phone_seat_index,
            "sources": (
                [
                    {"position_m": list(d.position_m), "orientation_deg": list(d.orientation_deg)}
                    for d in self.sources
                ]
                if self.sources is not None
                else None
            ),
            "receivers": (
                [
                    {"position_m": list(d.position_m), "orientation_deg": list(d.orientation_deg)}
                    for d in self.receivers
                ]
                if self.receivers is not None
                else None
            ),
            "material_mode": self.material_mode,
            "material_path": str(self.material_path) if self.material_path else None,
            "material_seed": self.material_seed,
            "sample_rates_hz": list(self.sample_rates_hz),
            "crossover_hz": self.crossover_hz,
            "duration_s": self.duration_s,
            "ppw": self.ppw,
            "fcc": self.fcc,
            "all_angles": self.all_angles,
            "max_order": self.max_order,
            "max_branches": self.max_branches,
            "direction": self.direction,
            "precision": self.precision,
            "diffuse_tail": self.diffuse_tail,
            "design_band_hz": list(self.design_band_hz) if self.design_band_hz else None,
            "wave_design_band_hz": (
                list(self.wave_design_band_hz) if self.wave_design_band_hz else None
            ),
            "tags": dict(self.tags),
        }

    def config_sha256(self) -> str:
        """Stable SHA-256 digest of this job's canonical configuration."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def output_relpath(self, sample_rate_hz: int) -> Path:
        """Relative HDF5 path under the batch output directory for a sample rate."""
        if sample_rate_hz not in self.sample_rates_hz:
            raise ValueError(f"sample_rate_hz {sample_rate_hz} not configured on job {self.job_id}")
        return Path(self.vehicle_class) / f"{self.job_id}_{sample_rate_hz}hz.h5"


@dataclass(frozen=True, kw_only=True)
class SolverRuntimeConfig:
    """Execution paths and GPU worker pool configuration for run_batch()."""

    python_executable: Path | None = None
    pffdtd_root: Path | None = None
    compiled_double: Path | None = None
    compiled_single: Path | None = None
    cuda_devices: tuple[str, ...] = ()
    max_workers: int | None = None
    configs_dir: Path | None = None

    def __post_init__(self) -> None:
        for attr in (
            "python_executable",
            "pffdtd_root",
            "compiled_double",
            "compiled_single",
            "configs_dir",
        ):
            val = getattr(self, attr)
            if val is not None:
                object.__setattr__(self, attr, Path(val))
        if self.cuda_devices:
            object.__setattr__(self, "cuda_devices", parse_cuda_devices(self.cuda_devices))
        if self.max_workers is not None:
            if type(self.max_workers) is not int or self.max_workers < 1:
                raise ValueError("max_workers must be a positive integer")

    @property
    def worker_count(self) -> int:
        if self.max_workers is not None:
            return self.max_workers
        return max(1, len(self.cuda_devices))

    def resolved_configs_dir(self) -> Path:
        if self.configs_dir is not None:
            return self.configs_dir
        return Path(__file__).resolve().parents[3] / "configs"

    def executable_for(self, precision: PFFDTDPrecision) -> Path | None:
        explicit = self.compiled_double if precision == "double" else self.compiled_single
        if explicit is not None:
            return resolve_pffdtd_binary(
                self.pffdtd_root or explicit.parent,
                precision=precision,
                explicit_path=explicit,
            )
        if self.pffdtd_root is not None and self.cuda_devices:
            return resolve_pffdtd_binary(self.pffdtd_root, precision=precision, gpu=True)
        return None


@dataclass(frozen=True, kw_only=True)
class JobResult:
    """Outcome and verified output inventory for a single BatchJob."""

    job_id: str
    status: Literal["completed", "skipped_verified", "failed"]
    cuda_device: str | None
    worker_pid: int
    wall_s: float
    seed: int
    vehicle_class: str
    precision: PFFDTDPrecision
    crossover_hz: int | float
    duration_s: float
    config_sha256: str
    outputs: dict[str, dict[str, Any]]
    started_at_utc: str
    finished_at_utc: str
    error: str | None = None
    tags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, kw_only=True)
class BatchReport:
    """Deterministic manifest summary returned by run_batch() and saved as manifest.json."""

    schema: str
    output_dir: str
    cuda_devices: tuple[str, ...]
    total_jobs: int
    completed_jobs: int
    skipped_jobs: int
    failed_jobs: int
    total_wall_s: float
    sum_job_wall_s: float
    effective_parallel_speedup: float
    jobs: tuple[JobResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "output_dir": self.output_dir,
            "cuda_devices": list(self.cuda_devices),
            "total_jobs": self.total_jobs,
            "completed_jobs": self.completed_jobs,
            "skipped_jobs": self.skipped_jobs,
            "failed_jobs": self.failed_jobs,
            "total_wall_s": round(self.total_wall_s, 4),
            "sum_job_wall_s": round(self.sum_job_wall_s, 4),
            "effective_parallel_speedup": round(self.effective_parallel_speedup, 4),
            "jobs": [job.to_dict() for job in self.jobs],
        }


BatchBackend = Callable[[BatchJob, str | None, SolverRuntimeConfig], dict[int, RIRTensor]]


def resolve_job_spec(
    job: BatchJob, *, configs_dir: Path | None = None
) -> tuple[CabinSpec, tuple[DeviceSpec, ...], tuple[DeviceSpec, ...], MaterialProfile]:
    """Resolve CabinSpec, ordered source/receiver poses, and MaterialProfile for a BatchJob."""
    cfg_root = (
        Path(configs_dir)
        if configs_dir is not None
        else Path(__file__).resolve().parents[3] / "configs"
    )
    spec_path = job.vehicle_spec_path or (cfg_root / "vehicles" / f"{job.vehicle_class}.json")
    spec = load_cabin_spec(spec_path)

    if job.seat_trim_type is not None:
        if spec.interior is None:
            raise ValueError(f"job {job.job_id}: seat_trim_type override requires an interior spec")
        spec = replace(spec, interior=replace(spec.interior, seat_trim_type=job.seat_trim_type))
    if job.occupant_mask is not None:
        if spec.occupants is None:
            raise ValueError(f"job {job.job_id}: occupant_mask override requires an occupants spec")
        spec = replace(spec, occupants=replace(spec.occupants, occupant_mask=job.occupant_mask))

    resolved = resolve_transducers(spec)
    sources = job.sources if job.sources is not None else tuple(resolved.speaker_layout)

    if job.receivers is not None:
        receivers = job.receivers
    else:
        placements = job.phone_placements
        if job.receiver_mode == "phones" and not placements:
            placements = _PHONE_PLACEMENTS
        phones = tuple(
            front_phone_pose(spec, seat_index=job.phone_seat_index, placement=placement)
            for placement in placements
        )
        if job.receiver_mode == "installed":
            receivers = tuple(resolved.mic_array_layout)
        elif job.receiver_mode == "phones":
            receivers = phones
        elif job.receiver_mode == "installed_and_phones":
            receivers = (*resolved.mic_array_layout, *phones)
        else:  # "pillar"
            receivers = (*pillar_microphones(spec), *phones)

    if job.material_mode == "default_automotive":
        profile = default_automotive_profile()
    elif job.material_mode == "automotive_bounds":
        mat_seed = job.seed if job.material_seed is None else job.material_seed
        bounds = automotive_material_bounds(air=Air(c0=cpu.C0))
        profile = sample_material_profile(mat_seed, bounds=bounds)
    elif job.material_mode == "illustrative":
        profile = load_material_profile(cfg_root / "materials/illustrative_cabin.json")
    else:
        assert job.material_path is not None
        profile = load_material_profile(job.material_path)

    return spec, sources, receivers, profile


def _resolved_bands(job: BatchJob) -> tuple[tuple[int, int], tuple[int, int] | None]:
    """Choose default early/wave design bands consistent with sourced automotive materials."""
    is_sourced_auto = job.material_mode in ("default_automotive", "automotive_bounds")
    if job.design_band_hz is not None:
        design_band = job.design_band_hz
    elif is_sourced_auto and job.crossover_hz == 1500:
        design_band = (500, 2000)
    else:
        design_band = DESIGN_BAND_HZ

    if job.wave_design_band_hz is not None:
        wave_band: tuple[int, int] | None = job.wave_design_band_hz
    elif is_sourced_auto and job.crossover_hz == 1500:
        wave_band = (500, 2000)
    else:
        wave_band = None
    return design_band, wave_band


def _inspect_tensor(
    tensor: RIRTensor,
    *,
    expected_rate_hz: int,
    expected_seed: int,
    expected_crossover_hz: int | float,
) -> dict[str, Any]:
    """Validate physical passivity, finiteness, and core RIRTensor metadata."""
    if tensor.sample_rate_hz != expected_rate_hz:
        raise ValueError(
            f"sample_rate_hz mismatch: expected {expected_rate_hz}, got {tensor.sample_rate_hz}"
        )
    if tensor.metadata.get("seed") != expected_seed:
        raise ValueError(
            f"seed mismatch: expected {expected_seed}, got {tensor.metadata.get('seed')}"
        )
    if tensor.metadata.get("crossover_hz") != expected_crossover_hz:
        raise ValueError(
            f"crossover_hz mismatch: expected {expected_crossover_hz}, "
            f"got {tensor.metadata.get('crossover_hz')}"
        )
    rirs = tensor.rirs
    finite_ok = bool(np.isfinite(rirs).all())
    non_silent = bool(np.any(rirs != 0.0))
    if not finite_ok or not non_silent:
        raise ValueError("RIRTensor contains non-finite or all-zero samples")

    wave_meta = tensor.metadata.get("wave")
    mon_max: float | None = None
    eng_max: float | None = None
    passivity_ok = True
    engine = str(tensor.metadata.get("solver_version", "unknown"))
    if isinstance(wave_meta, Mapping):
        engine = str(wave_meta.get("engine", engine))
        mon = wave_meta.get("monitor_energy_fraction")
        if isinstance(mon, list) and mon:
            arr = np.asarray(mon, dtype=np.float64)
            mon_max = float(np.max(arr))
            if not np.all(np.isfinite(arr) & (arr >= 0.0) & (arr < 1.0)):
                passivity_ok = False
        eng = wave_meta.get("energy_fraction")
        if isinstance(eng, list) and eng:
            arr = np.asarray(eng, dtype=np.float64)
            eng_max = float(np.max(arr))
            if not np.all(np.isfinite(arr) & (arr >= 0.0) & (arr < 1.0)):
                passivity_ok = False
    if not passivity_ok:
        raise ValueError("non-passive energy fraction detected in wave metadata")

    return {
        "shape": list(rirs.shape),
        "direction": str(tensor.metadata.get("direction", "unknown")),
        "engine": engine,
        "latency_samples": int(tensor.metadata.get("latency_samples", 0)),
        "monitor_energy_fraction_max": mon_max,
        "energy_fraction_max": eng_max,
        "passivity_ok": passivity_ok,
        "finite_ok": finite_ok,
    }


def atomic_save_hdf5(path: Path, tensor: RIRTensor) -> str:
    """Write a validated RIRTensor atomically via temporary file + os.replace; return SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.h5"
    try:
        save_hdf5(tmp_path, tensor)
        digest = _file_sha256(tmp_path)
        os.replace(tmp_path, path)
        return digest
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def verify_existing_output(
    path: Path,
    *,
    expected_sha256: str,
    expected_rate_hz: int,
    expected_seed: int,
    expected_crossover_hz: int | float,
) -> dict[str, Any] | None:
    """Verify an existing HDF5 output against SHA-256 and RIRTensor integrity checks."""
    if not path.is_file() or not expected_sha256:
        return None
    try:
        actual_sha = _file_sha256(path)
        if actual_sha != expected_sha256:
            return None
        tensor = load_hdf5(path)
        summary = _inspect_tensor(
            tensor,
            expected_rate_hz=expected_rate_hz,
            expected_seed=expected_seed,
            expected_crossover_hz=expected_crossover_hz,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    summary["sha256"] = actual_sha
    summary["bytes"] = path.stat().st_size
    return summary


def default_hybrid_backend(
    job: BatchJob,
    cuda_device: str | None,
    runtime: SolverRuntimeConfig,
) -> dict[int, RIRTensor]:
    """Production CabinRIR GPU/CPU hybrid solver backend for run_batch()."""
    from ..rendering.hybrid_tensor import hybrid_rir_tensors

    if runtime.python_executable is None or runtime.pffdtd_root is None:
        raise ValueError(
            "SolverRuntimeConfig requires python_executable and pffdtd_root for default backend"
        )
    spec, sources, receivers, profile = resolve_job_spec(
        job, configs_dir=runtime.resolved_configs_dir()
    )
    design_band, wave_band = _resolved_bands(job)
    compiled_exe = runtime.executable_for(job.precision)

    return hybrid_rir_tensors(
        spec,
        profile=profile,
        sources=sources,
        receivers=receivers,
        seed=job.seed,
        python_executable=runtime.python_executable,
        pffdtd_root=runtime.pffdtd_root,
        sample_rates_hz=job.sample_rates_hz,
        seats=job.seats,
        occupants=job.occupants,
        direction=job.direction,
        ppw=job.ppw,
        fcc=job.fcc,
        all_angles=job.all_angles,
        max_order=job.max_order,
        design_band_hz=design_band,
        wave_design_band_hz=wave_band,
        compiled_executable=compiled_exe,
        precision=job.precision if compiled_exe is not None else "double",
        cuda_device=cuda_device if compiled_exe is not None else None,
        max_branches=job.max_branches,
        crossover_hz=job.crossover_hz,
        diffuse_tail=job.diffuse_tail,
        duration_s=job.duration_s,
    )


# Worker-local state for spawned ProcessPoolExecutor workers.
_WORKER_DEVICE: str | None = None


def _init_spawn_worker(device_queue: Any) -> None:
    """Claim one CUDA device per worker process and cap host BLAS/Numba threads."""
    global _WORKER_DEVICE
    # Prevent host thread oversubscription when running N parallel workers.
    for env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ.setdefault(env_key, "1")
    try:
        _WORKER_DEVICE = device_queue.get_nowait()
    except Exception:
        _WORKER_DEVICE = None


def _execute_one_job(
    job: BatchJob,
    output_dir: Path,
    runtime: SolverRuntimeConfig,
    cuda_device: str | None,
    backend: BatchBackend | None,
) -> JobResult:
    """Run one BatchJob, validate outputs, and atomically persist HDF5 files."""
    started = _utc_now()
    t0 = time.perf_counter()
    try:
        fn = default_hybrid_backend if backend is None else backend
        tensors = fn(job, cuda_device, runtime)
        if not isinstance(tensors, Mapping):
            raise ValueError("backend must return a dict mapping sample_rate_hz -> RIRTensor")
        outputs: dict[str, dict[str, Any]] = {}
        for rate in job.sample_rates_hz:
            if rate not in tensors:
                raise ValueError(f"backend omitted requested sample_rate_hz={rate}")
            tensor = tensors[rate]
            if not isinstance(tensor, RIRTensor):
                raise ValueError(f"backend returned non-RIRTensor for rate {rate}")
            summary = _inspect_tensor(
                tensor,
                expected_rate_hz=rate,
                expected_seed=job.seed,
                expected_crossover_hz=job.crossover_hz,
            )
            rel_path = job.output_relpath(rate)
            full_path = output_dir / rel_path
            sha = atomic_save_hdf5(full_path, tensor)
            summary["path"] = rel_path.as_posix()
            summary["sha256"] = sha
            summary["bytes"] = full_path.stat().st_size
            outputs[str(rate)] = summary
        wall_s = time.perf_counter() - t0
        return JobResult(
            job_id=job.job_id,
            status="completed",
            cuda_device=cuda_device,
            worker_pid=os.getpid(),
            wall_s=round(wall_s, 4),
            seed=job.seed,
            vehicle_class=job.vehicle_class,
            precision=job.precision,
            crossover_hz=job.crossover_hz,
            duration_s=job.duration_s,
            config_sha256=job.config_sha256(),
            outputs=outputs,
            started_at_utc=started,
            finished_at_utc=_utc_now(),
            error=None,
            tags=dict(job.tags),
        )
    except Exception as exc:
        wall_s = time.perf_counter() - t0
        return JobResult(
            job_id=job.job_id,
            status="failed",
            cuda_device=cuda_device,
            worker_pid=os.getpid(),
            wall_s=round(wall_s, 4),
            seed=job.seed,
            vehicle_class=job.vehicle_class,
            precision=job.precision,
            crossover_hz=job.crossover_hz,
            duration_s=job.duration_s,
            config_sha256=job.config_sha256(),
            outputs={},
            started_at_utc=started,
            finished_at_utc=_utc_now(),
            error=f"{type(exc).__name__}: {exc}",
            tags=dict(job.tags),
        )


def _spawn_worker_entry(
    job: BatchJob, output_dir: Path, runtime: SolverRuntimeConfig, backend: BatchBackend | None
) -> JobResult:
    """Top-level picklable entry point for ProcessPoolExecutor workers."""
    return _execute_one_job(job, output_dir, runtime, _WORKER_DEVICE, backend)


def _load_previous_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """Load prior job entries keyed by job_id from manifest.json if valid."""
    if not manifest_path.is_file():
        return {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict) or raw.get("schema") != _BATCH_MANIFEST_SCHEMA:
        return {}
    entries = raw.get("jobs")
    if not isinstance(entries, list):
        return {}
    by_id: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("job_id"), str):
            by_id[entry["job_id"]] = entry
    return by_id


def _try_resume_job(
    job: BatchJob, output_dir: Path, prior: Mapping[str, Any] | None
) -> JobResult | None:
    """Return a skipped_verified JobResult iff all outputs match prior SHA-256 and pass checks."""
    if prior is None or prior.get("status") not in ("completed", "skipped_verified"):
        return None
    if prior.get("config_sha256") != job.config_sha256():
        return None
    prior_outputs = prior.get("outputs")
    if not isinstance(prior_outputs, Mapping):
        return None
    verified_outputs: dict[str, dict[str, Any]] = {}
    for rate in job.sample_rates_hz:
        entry = prior_outputs.get(str(rate))
        if not isinstance(entry, Mapping):
            return None
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            return None
        rel_path = job.output_relpath(rate)
        verified = verify_existing_output(
            output_dir / rel_path,
            expected_sha256=expected_sha,
            expected_rate_hz=rate,
            expected_seed=job.seed,
            expected_crossover_hz=job.crossover_hz,
        )
        if verified is None:
            return None
        verified["path"] = rel_path.as_posix()
        verified_outputs[str(rate)] = verified
    now = _utc_now()
    return JobResult(
        job_id=job.job_id,
        status="skipped_verified",
        cuda_device=None,
        worker_pid=os.getpid(),
        wall_s=0.0,
        seed=job.seed,
        vehicle_class=job.vehicle_class,
        precision=job.precision,
        crossover_hz=job.crossover_hz,
        duration_s=job.duration_s,
        config_sha256=job.config_sha256(),
        outputs=verified_outputs,
        started_at_utc=now,
        finished_at_utc=now,
        error=None,
        tags=dict(job.tags),
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _append_jsonl(path: Path, event: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line)
        stream.flush()


def _build_report(
    jobs: Sequence[BatchJob],
    results_by_id: Mapping[str, JobResult],
    *,
    output_dir: Path,
    cuda_devices: tuple[str, ...],
    total_wall_s: float,
) -> BatchReport:
    ordered = tuple(results_by_id[job.job_id] for job in jobs if job.job_id in results_by_id)
    completed = sum(1 for r in ordered if r.status == "completed")
    skipped = sum(1 for r in ordered if r.status == "skipped_verified")
    failed = sum(1 for r in ordered if r.status == "failed")
    sum_job_wall = sum(r.wall_s for r in ordered if r.status == "completed")
    speedup = (sum_job_wall / total_wall_s) if total_wall_s > 0 and sum_job_wall > 0 else 1.0
    return BatchReport(
        schema=_BATCH_MANIFEST_SCHEMA,
        output_dir=str(output_dir),
        cuda_devices=cuda_devices,
        total_jobs=len(jobs),
        completed_jobs=completed,
        skipped_jobs=skipped,
        failed_jobs=failed,
        total_wall_s=total_wall_s,
        sum_job_wall_s=sum_job_wall,
        effective_parallel_speedup=speedup,
        jobs=ordered,
    )


def run_batch(
    jobs: Sequence[BatchJob],
    output_dir: str | Path,
    *,
    runtime: SolverRuntimeConfig,
    backend: BatchBackend | None = None,
    resume: bool = True,
    fail_fast: bool = False,
    use_processes: bool = True,
    telemetry_filename: str = "progress.jsonl",
    manifest_filename: str = "manifest.json",
) -> BatchReport:
    """Schedule and execute BatchJobs across CUDA devices with atomic writes and SHA-256 resume.

    Each job receives its own explicit seed and writes validated RIRTensor HDF5 v1 files
    atomically. When resume=True, existing files whose SHA-256 digest and metadata match
    the prior manifest are verified and skipped. Structured telemetry events are appended
    to progress.jsonl and the deterministic manifest is checkpointed atomically after every
    completed job.
    """
    if not isinstance(jobs, Sequence) or not jobs:
        raise ValueError("jobs must be a nonempty sequence of BatchJob instances")
    job_list = tuple(jobs)
    if any(not isinstance(job, BatchJob) for job in job_list):
        raise ValueError("jobs must contain only BatchJob instances")
    seen_ids: set[str] = set()
    for job in job_list:
        if job.job_id in seen_ids:
            raise ValueError(f"duplicate job_id {job.job_id!r}")
        seen_ids.add(job.job_id)
    if not isinstance(runtime, SolverRuntimeConfig):
        raise ValueError("runtime must be a SolverRuntimeConfig")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / telemetry_filename
    manifest_path = out_dir / manifest_filename

    t_batch_start = time.perf_counter()
    prior_map = _load_previous_manifest(manifest_path) if resume else {}
    results_by_id: dict[str, JobResult] = {}
    pending: list[BatchJob] = []

    _append_jsonl(
        telemetry_path,
        {
            "event": "batch_start",
            "timestamp_utc": _utc_now(),
            "total_jobs": len(job_list),
            "cuda_devices": list(runtime.cuda_devices),
            "workers": runtime.worker_count,
            "resume": resume,
        },
    )

    for job in job_list:
        resumed = _try_resume_job(job, out_dir, prior_map.get(job.job_id)) if resume else None
        if resumed is not None:
            results_by_id[job.job_id] = resumed
            _append_jsonl(
                telemetry_path,
                {
                    "event": "job_skipped",
                    "timestamp_utc": resumed.finished_at_utc,
                    "job_id": job.job_id,
                    "vehicle_class": job.vehicle_class,
                    "completed": len(results_by_id),
                    "total": len(job_list),
                },
            )
        else:
            pending.append(job)

    def _record_result(res: JobResult) -> None:
        results_by_id[res.job_id] = res
        elapsed = time.perf_counter() - t_batch_start
        done_count = sum(1 for r in results_by_id.values() if r.status == "completed")
        rate_per_min = (60.0 * done_count / elapsed) if elapsed > 0 and done_count > 0 else 0.0
        _append_jsonl(
            telemetry_path,
            {
                "event": "job_complete" if res.status == "completed" else "job_failed",
                "timestamp_utc": res.finished_at_utc,
                "job_id": res.job_id,
                "vehicle_class": res.vehicle_class,
                "cuda_device": res.cuda_device,
                "worker_pid": res.worker_pid,
                "wall_s": res.wall_s,
                "completed": len(results_by_id),
                "total": len(job_list),
                "throughput_jobs_per_min": round(rate_per_min, 3),
                **({"error": res.error} if res.error else {}),
            },
        )
        checkpoint = _build_report(
            job_list,
            results_by_id,
            output_dir=out_dir,
            cuda_devices=runtime.cuda_devices,
            total_wall_s=elapsed,
        )
        _atomic_write_json(manifest_path, checkpoint.to_dict())

    if pending:
        n_workers = min(runtime.worker_count, len(pending))
        device_slots: list[str | None] = (
            [runtime.cuda_devices[i % len(runtime.cuda_devices)] for i in range(n_workers)]
            if runtime.cuda_devices
            else [None] * n_workers
        )
        # Use spawn ProcessPoolExecutor for production CUDA isolation; ThreadPoolExecutor
        # when caller explicitly disables processes (e.g. non-picklable test closures).
        if use_processes:
            ctx = multiprocessing.get_context("spawn")
            manager = ctx.Manager()
            try:
                dev_queue = manager.Queue()
                for dev in device_slots:
                    dev_queue.put(dev)
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    mp_context=ctx,
                    initializer=_init_spawn_worker,
                    initargs=(dev_queue,),
                ) as pool:
                    futures = {
                        pool.submit(_spawn_worker_entry, job, out_dir, runtime, backend): job
                        for job in pending
                    }
                    for fut in as_completed(futures):
                        res = fut.result()
                        _record_result(res)
                        if fail_fast and res.status == "failed":
                            for other in futures:
                                other.cancel()
                            break
            finally:
                manager.shutdown()
        else:
            import queue

            slot_queue: queue.Queue[str | None] = queue.Queue()
            for dev in device_slots:
                slot_queue.put(dev)

            def _thread_run(job: BatchJob) -> JobResult:
                dev = slot_queue.get()
                try:
                    return _execute_one_job(job, out_dir, runtime, dev, backend)
                finally:
                    slot_queue.put(dev)

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(_thread_run, job): job for job in pending}
                for fut in as_completed(futures):
                    res = fut.result()
                    _record_result(res)
                    if fail_fast and res.status == "failed":
                        for other in futures:
                            other.cancel()
                        break

    total_wall_s = time.perf_counter() - t_batch_start
    report = _build_report(
        job_list,
        results_by_id,
        output_dir=out_dir,
        cuda_devices=runtime.cuda_devices,
        total_wall_s=total_wall_s,
    )
    _atomic_write_json(manifest_path, report.to_dict())
    _append_jsonl(
        telemetry_path,
        {
            "event": "batch_complete",
            "timestamp_utc": _utc_now(),
            "total_jobs": report.total_jobs,
            "completed_jobs": report.completed_jobs,
            "skipped_jobs": report.skipped_jobs,
            "failed_jobs": report.failed_jobs,
            "total_wall_s": round(report.total_wall_s, 4),
            "sum_job_wall_s": round(report.sum_job_wall_s, 4),
            "effective_parallel_speedup": round(report.effective_parallel_speedup, 4),
        },
    )
    return report
