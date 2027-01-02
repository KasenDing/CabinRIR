"""Pure-CPU offline unit tests for multi-GPU RIR batch runner and bench matrix."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.materials import default_automotive_profile
from cabinrir.solvers.batch_runner import (
    VEHICLE_PRESETS,
    BatchJob,
    SolverRuntimeConfig,
    atomic_save_hdf5,
    resolve_job_spec,
    run_batch,
    verify_existing_output,
)
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5

pytestmark = [pytest.mark.solvers_cpu, pytest.mark.solvers_gpu]

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _synthetic_tensor(
    job: BatchJob,
    rate: int,
    *,
    cuda_device: str | None = None,
    n_sources: int = 2,
    n_receivers: int = 2,
    passive: bool = True,
) -> RIRTensor:
    rng = np.random.default_rng(job.seed + rate)
    n_samples = round(job.duration_s * rate)
    t = np.arange(n_samples, dtype=np.float64) / rate
    env = np.exp(-t / 0.03)
    samples = (rng.standard_normal((n_sources, n_receivers, n_samples)) * env).astype(np.float32)
    spec = load_cabin_spec(CONFIGS / f"vehicles/{job.vehicle_class}.json")
    profile = default_automotive_profile()
    metadata = {
        "cabin_spec": spec.to_dict(),
        "material_spec": profile.to_dict(),
        "source_positions": [[0.7, -0.3 + 0.2 * i, 0.6] for i in range(n_sources)],
        "receiver_positions": [[1.2, -0.2 + 0.2 * i, 0.9] for i in range(n_receivers)],
        "direction": "reciprocal",
        "solver_version": "cabinrir.hybrid.experimental.v1",
        "seed": job.seed,
        "c0": 343.2,
        "crossover_hz": job.crossover_hz,
        "latency_samples": round(0.023 * rate),
        "wave": {
            "engine": f"Mock CUDA ({job.precision}) dev={cuda_device}",
            "precision": job.precision,
            "monitor_energy_fraction": [0.04, 0.05] if passive else [1.25, 0.05],
        },
    }
    return RIRTensor(samples, rate, metadata)


def _picklable_mock_backend(
    job: BatchJob, cuda_device: str | None, runtime: SolverRuntimeConfig
) -> dict[int, RIRTensor]:
    del runtime
    time.sleep(0.02)
    return {
        rate: _synthetic_tensor(job, rate, cuda_device=cuda_device) for rate in job.sample_rates_hz
    }


def test_batch_job_validation_and_config_hash() -> None:
    job = BatchJob(
        job_id="hatchback_test_s19",
        vehicle_class="hatchback",
        seed=19,
        sample_rates_hz=(16000, 48000),
        phone_placements=("dashboard", "handheld"),
        receiver_mode="installed_and_phones",
        precision="single",
    )
    assert len(job.config_sha256()) == 64
    assert job.output_relpath(16000) == Path("hatchback/hatchback_test_s19_16000hz.h5")

    # Identical specs produce identical config hashes; changing seed changes hash.
    same = BatchJob(
        job_id="hatchback_test_s19",
        vehicle_class="hatchback",
        seed=19,
        sample_rates_hz=(16000, 48000),
        phone_placements=("dashboard", "handheld"),
        receiver_mode="installed_and_phones",
        precision="single",
    )
    different = BatchJob(
        job_id="hatchback_test_s19",
        vehicle_class="hatchback",
        seed=20,
        sample_rates_hz=(16000, 48000),
        phone_placements=("dashboard", "handheld"),
        receiver_mode="installed_and_phones",
        precision="single",
    )
    assert job.config_sha256() == same.config_sha256()
    assert job.config_sha256() != different.config_sha256()

    with pytest.raises(ValueError, match="safe single filename"):
        BatchJob(job_id="../escape", vehicle_class="sedan", seed=1)
    with pytest.raises(ValueError, match="vehicle_class"):
        BatchJob(job_id="bad_v", vehicle_class="truck", seed=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        BatchJob(job_id="bad_seed", vehicle_class="sedan", seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="crossover_hz"):
        BatchJob(job_id="bad_fc", vehicle_class="sedan", seed=1, crossover_hz=500)
    with pytest.raises(ValueError, match="material_path"):
        BatchJob(job_id="bad_mat", vehicle_class="sedan", seed=1, material_mode="file")
    with pytest.raises(ValueError, match="duplicates"):
        BatchJob(
            job_id="dup_phone",
            vehicle_class="sedan",
            seed=1,
            phone_placements=("lap", "lap"),
        )


def test_resolve_job_spec_across_all_six_presets_and_modes() -> None:
    for idx, vehicle in enumerate(VEHICLE_PRESETS):
        job = BatchJob(
            job_id=f"{vehicle}_phones",
            vehicle_class=vehicle,
            seed=100 + idx,
            seat_trim_type="leather" if idx % 2 else "fabric",
            receiver_mode="phones",
            phone_placements=("dashboard", "handheld", "lap"),
            material_mode="automotive_bounds",
        )
        spec, sources, receivers, profile = resolve_job_spec(job, configs_dir=CONFIGS)
        assert spec.body_class == vehicle
        assert spec.interior is not None
        assert spec.interior.seat_trim_type == ("leather" if idx % 2 else "fabric")
        assert len(sources) >= 4
        assert len(receivers) == 3
        assert len(profile.surfaces) == 9

        # Seeded material draw is deterministic.
        _, _, _, profile_again = resolve_job_spec(job, configs_dir=CONFIGS)
        assert profile.to_dict() == profile_again.to_dict()

    # Pillar + installed_and_phones + explicit override.
    pillar_job = BatchJob(
        job_id="coupe_pillar",
        vehicle_class="coupe",
        seed=7,
        receiver_mode="pillar",
        phone_placements=("dashboard",),
        material_mode="default_automotive",
    )
    _, _, pillar_recs, _ = resolve_job_spec(pillar_job, configs_dir=CONFIGS)
    assert len(pillar_recs) == 3  # 2 A-pillar mics + 1 dashboard phone

    explicit_job = BatchJob(
        job_id="sedan_explicit",
        vehicle_class="sedan",
        seed=8,
        sources=(DeviceSpec(position_m=(0.8, 0.0, 0.7), orientation_deg=(0, 0, 0)),),
        receivers=(DeviceSpec(position_m=(1.2, 0.0, 0.9), orientation_deg=(0, 0, 180)),),
        material_mode="illustrative",
    )
    _, exp_s, exp_r, _ = resolve_job_spec(explicit_job, configs_dir=CONFIGS)
    assert len(exp_s) == 1 and len(exp_r) == 1


def test_atomic_save_and_verify_existing_output(tmp_path: Path) -> None:
    job = BatchJob(job_id="sedan_atomic", vehicle_class="sedan", seed=42, duration_s=0.1)
    tensor = _synthetic_tensor(job, 16000)
    h5_path = tmp_path / "sedan/sedan_atomic_16000hz.h5"

    sha = atomic_save_hdf5(h5_path, tensor)
    assert h5_path.is_file()
    assert sha == hashlib.sha256(h5_path.read_bytes()).hexdigest()
    # No stray temp files left behind.
    assert list(h5_path.parent.glob("*.tmp.h5")) == []

    verified = verify_existing_output(
        h5_path,
        expected_sha256=sha,
        expected_rate_hz=16000,
        expected_seed=42,
        expected_crossover_hz=1500,
    )
    assert verified is not None
    assert verified["passivity_ok"] is True
    assert verified["sha256"] == sha

    # Corrupted bytes or mismatched SHA fails verification cleanly.
    assert (
        verify_existing_output(
            h5_path,
            expected_sha256="0" * 64,
            expected_rate_hz=16000,
            expected_seed=42,
            expected_crossover_hz=1500,
        )
        is None
    )
    h5_path.write_bytes(b"corrupted-hdf5")
    assert (
        verify_existing_output(
            h5_path,
            expected_sha256=sha,
            expected_rate_hz=16000,
            expected_seed=42,
            expected_crossover_hz=1500,
        )
        is None
    )


def test_run_batch_multi_device_resume_corrupt_recovery_and_telemetry(tmp_path: Path) -> None:
    jobs = [
        BatchJob(
            job_id=f"{vehicle}_s{10 + i}",
            vehicle_class=vehicle,
            seed=10 + i,
            sample_rates_hz=(16000, 48000) if i == 0 else (16000,),
            duration_s=0.1,
            precision="single",
        )
        for i, vehicle in enumerate(VEHICLE_PRESETS)
    ]
    calls: list[tuple[str, str | None]] = []

    def mock_backend(
        job: BatchJob, cuda_device: str | None, runtime: SolverRuntimeConfig
    ) -> dict[int, RIRTensor]:
        del runtime
        calls.append((job.job_id, cuda_device))
        time.sleep(0.01)
        return {
            rate: _synthetic_tensor(job, rate, cuda_device=cuda_device)
            for rate in job.sample_rates_hz
        }

    runtime = SolverRuntimeConfig(cuda_devices=("2", "3", "4"), configs_dir=CONFIGS)
    report1 = run_batch(jobs, tmp_path, runtime=runtime, backend=mock_backend, use_processes=False)
    assert report1.total_jobs == 6
    assert report1.completed_jobs == 6
    assert report1.skipped_jobs == 0
    assert report1.failed_jobs == 0
    # Deterministic output order matches input job order regardless of worker completion order.
    assert [r.job_id for r in report1.jobs] == [j.job_id for j in jobs]
    used_devices = {dev for _, dev in calls}
    assert used_devices.issubset({"2", "3", "4"}) and len(used_devices) >= 2

    # Check manifest.json and progress.jsonl telemetry.
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "cabinrir.batch_manifest.v1"
    assert len(manifest["jobs"]) == 6
    events = [
        json.loads(line)
        for line in (tmp_path / "progress.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    event_types = [e["event"] for e in events]
    assert event_types[0] == "batch_start" and event_types[-1] == "batch_complete"
    assert event_types.count("job_complete") == 6

    # Second run with resume=True skips all 6 verified SHA-256 outputs without calling backend.
    calls.clear()
    report2 = run_batch(
        jobs, tmp_path, runtime=runtime, backend=mock_backend, resume=True, use_processes=False
    )
    assert report2.completed_jobs == 0
    assert report2.skipped_jobs == 6
    assert report2.failed_jobs == 0
    assert calls == []

    # Corrupt one HDF5 file -> resume detects SHA mismatch and regenerates ONLY that job!
    target_path = tmp_path / jobs[2].output_relpath(16000)
    target_path.write_bytes(b"broken")
    report3 = run_batch(
        jobs, tmp_path, runtime=runtime, backend=mock_backend, resume=True, use_processes=False
    )
    assert report3.completed_jobs == 1
    assert report3.skipped_jobs == 5
    assert [job_id for job_id, _ in calls] == [jobs[2].job_id]
    reloaded = load_hdf5(target_path)
    assert reloaded.metadata["seed"] == jobs[2].seed


def test_run_batch_fault_isolation_and_non_passive_rejection(tmp_path: Path) -> None:
    jobs = [
        BatchJob(job_id="ok_job", vehicle_class="hatchback", seed=1, duration_s=0.1),
        BatchJob(job_id="nonpassive_job", vehicle_class="sedan", seed=2, duration_s=0.1),
        BatchJob(job_id="crash_job", vehicle_class="suv", seed=3, duration_s=0.1),
    ]

    def faulty_backend(
        job: BatchJob, cuda_device: str | None, runtime: SolverRuntimeConfig
    ) -> dict[int, RIRTensor]:
        del runtime
        if job.job_id == "crash_job":
            raise RuntimeError("simulated CUDA OOM")
        if job.job_id == "nonpassive_job":
            return {16000: _synthetic_tensor(job, 16000, cuda_device=cuda_device, passive=False)}
        return {16000: _synthetic_tensor(job, 16000, cuda_device=cuda_device, passive=True)}

    runtime = SolverRuntimeConfig(cuda_devices=("0", "1"), configs_dir=CONFIGS)
    report = run_batch(jobs, tmp_path, runtime=runtime, backend=faulty_backend, use_processes=False)
    assert report.completed_jobs == 1
    assert report.failed_jobs == 2
    by_id = {r.job_id: r for r in report.jobs}
    assert by_id["ok_job"].status == "completed"
    assert by_id["nonpassive_job"].status == "failed"
    assert "non-passive" in (by_id["nonpassive_job"].error or "")
    assert by_id["crash_job"].status == "failed"
    assert "simulated CUDA OOM" in (by_id["crash_job"].error or "")


def test_run_batch_spawn_process_pool_with_picklable_backend(tmp_path: Path) -> None:
    jobs = [
        BatchJob(job_id=f"proc_{i}", vehicle_class="hatchback", seed=50 + i, duration_s=0.1)
        for i in range(4)
    ]
    runtime = SolverRuntimeConfig(cuda_devices=("0", "2"), configs_dir=CONFIGS)
    report = run_batch(
        jobs,
        tmp_path,
        runtime=runtime,
        backend=_picklable_mock_backend,
        use_processes=True,
    )
    assert report.completed_jobs == 4
    assert report.failed_jobs == 0
    assert {r.cuda_device for r in report.jobs}.issubset({"0", "2"})
    assert [r.job_id for r in report.jobs] == [j.job_id for j in jobs]


def test_build_multivehicle_bench_matrix_covers_all_six_presets() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from build_multivehicle_bench import build_multivehicle_jobs
    finally:
        sys.path.pop(0)

    jobs = build_multivehicle_jobs(variants_per_vehicle=6)
    assert len(jobs) == 36
    assert {j.vehicle_class for j in jobs} == set(VEHICLE_PRESETS)
    assert len({j.job_id for j in jobs}) == 36
    assert len({j.seed for j in jobs}) == 36
    # Verify phone poses, seat trims, occupancy diversity, and bounded material draws are present.
    assert any(j.receiver_mode == "phones" for j in jobs)
    assert any(j.receiver_mode == "installed_and_phones" for j in jobs)
    assert any(j.seat_trim_type == "fabric" for j in jobs)
    assert any(j.seat_trim_type == "leather" for j in jobs)
    assert any(not j.occupants for j in jobs)
    assert any(j.material_mode == "automotive_bounds" for j in jobs)
    # Pickup lap phone jobs automatically use 12 PPW for Cartesian wall clearance.
    pickup_lap = [j for j in jobs if j.vehicle_class == "pickup" and "lap" in j.phone_placements]
    assert pickup_lap and all(j.ppw >= 12 for j in pickup_lap)
    # Coupe uses pillar/phone receivers (never preset overhead mic below 12 PPW wall gap).
    coupe_jobs = [j for j in jobs if j.vehicle_class == "coupe"]
    assert all(j.receiver_mode in ("pillar", "phones") for j in coupe_jobs)
