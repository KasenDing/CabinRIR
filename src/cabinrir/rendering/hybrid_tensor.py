"""Experimental PFFDTD and specular pressure on a shared drive clock."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from ..solvers import _pffdtd_cpu as cpu
from ..solvers._directivity import first_order_patterns, pattern_weights
from ..solvers._wave_signal import OUTPUT_S as WAVE_OUTPUT_S
from ..solvers._wave_signal import passband_hz as wave_passband_hz
from ..solvers._wave_signal import validate_duration_s
from ..solvers.crossover import (
    _aligned_filters,
    combine_bands,
    crossover_continuity,
    crossover_filters,
)
from ..solvers.diffuse_tail import (
    DecayModel,
    first_order_directivity_factor,
    synthesize_diffuse_tail,
)
from ..solvers.early_frequencies import DESIGN_BAND_HZ, passband_hz
from ..solvers.pffdtd_adapter import (
    Precision,
    _use_reciprocity,
    _validate_compiled_options,
    required_clearance_m,
    simulate_wave_band,
)
from ..solvers.rir_tensor import RIRTensor
from ..solvers.wave_gradient import Endpoint, simulate_wave_gradient, simulate_wave_gradient_pair
from .devices import device_axis
from .early import _check_settings
from .early_band import EarlyBandResponse, _PathError, directional_impulses
from .wave_patterns import _first_order_pair_samples, _first_order_samples

_CROSSOVER_HZ = 1500
_OVERLAP_HZ = (1200, 1800)


def _crossover_bounds(crossover_hz: int | float) -> tuple[int, int]:
    if type(crossover_hz) not in (int, float) or not 1500 <= crossover_hz <= 4000:
        raise ValueError("crossover_hz must be between 1500 and 4000 Hz")
    return round(0.8 * crossover_hz), round(1.2 * crossover_hz)


def _default_wave_design_band(crossover_hz: int | float) -> tuple[int, int]:
    if crossover_hz == _CROSSOVER_HZ:
        return cpu.BAND
    _, high_ov = _crossover_bounds(crossover_hz)
    # Reserve 200 Hz upper transition above 1.2 * crossover_hz, rounded up to 100 Hz.
    upper = min(6000, int(np.ceil((high_ov + 200) / 100.0)) * 100)
    return (cpu.BAND[0], upper)


def _axes(devices: Sequence[DeviceSpec]) -> NDArray[np.float64]:
    return np.stack([device_axis(device) for device in devices])


def _gradient_metadata(
    endpoint: Endpoint | Literal["both"], step_m: float
) -> dict[str, str | float]:
    return {
        "gradient_endpoint": endpoint,
        "gradient_step_m": step_m,
        "integration": "adams_moulton_6",
    }


def _require_overlap(
    band: tuple[int, int], name: str, overlap_hz: tuple[int, int] = _OVERLAP_HZ
) -> None:
    start, stop = band
    first, last = overlap_hz
    if not start <= first < last <= stop:
        raise ValueError(
            f"{name} gives a {start}–{stop} Hz passband after transitions, "
            f"which must cover the {first}–{last} Hz crossover region"
        )


def _source_digest(root: Path) -> str:
    """Identify the supplied PFFDTD Python checkout, including local changes."""
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _overlap(
    wave: NDArray[np.float64],
    early: NDArray[np.float64],
    rate: int,
    *,
    crossover_hz: int | float = _CROSSOVER_HZ,
    wave_delay_samples: float = 0.0,
) -> list[list[dict[str, float] | None]]:
    """Minimum coherent fraction per pair, with one pair of spectra in memory."""
    first, last = _crossover_bounds(crossover_hz)
    if wave_delay_samples == 0.0:
        low, high = crossover_filters(sample_rate_hz=rate, crossover_hz=crossover_hz)
        integer = 0
    else:
        low, high, integer = _aligned_filters(
            sample_rate_hz=rate,
            crossover_hz=crossover_hz,
            wave_delay_samples=wave_delay_samples,
        )

    def band(x: NDArray[np.float64]) -> NDArray[np.complex128]:
        return np.fft.rfft(x, n=rate)[first : last + 1]

    lo, hi = band(low), band(high)
    if integer != 0:
        freqs = np.arange(first, last + 1, dtype=np.float64)
        # Match start_low = max(-integer, 0), start_high = max(integer, 0) in combine_bands.
        lo = lo * np.exp(-2j * np.pi * freqs * max(-integer, 0) / rate)
        hi = hi * np.exp(-2j * np.pi * freqs * max(integer, 0) / rate)
    results = []
    for source in range(wave.shape[0]):
        row: list[dict[str, float] | None] = []
        for mic in range(wave.shape[1]):
            a = band(wave[source, mic]) * lo
            b = band(early[source, mic]) * hi
            active = (abs(a) > 0) & (abs(b) > 0)
            if not active.any():
                row.append(None)
                continue
            ratio = abs(a[active] + b[active]) / (abs(a[active]) + abs(b[active]))
            i = int(ratio.argmin())
            row.append(
                {
                    "minimum_ratio": min(float(ratio[i]), 1.0),
                    "frequency_hz": first + int(np.flatnonzero(active)[i]),
                }
            )
        results.append(row)
    return results


def hybrid_rir_tensor(
    spec: CabinSpec,
    *,
    profile: MaterialProfile,
    sources: Sequence[DeviceSpec],
    receivers: Sequence[DeviceSpec],
    sample_rate_hz: int,
    seed: int,
    python_executable: str | Path,
    pffdtd_root: str | Path,
    source_alpha: Sequence[float | None] | None = None,
    receiver_alpha: Sequence[float | None] | None = None,
    seats: bool = False,
    occupants: bool = False,
    direction: Literal["auto", "forward", "reciprocal"] = "auto",
    ppw: int = 10,
    fcc: bool = False,
    all_angles: bool = False,
    max_order: int = 2,
    design_band_hz: tuple[int, int] = DESIGN_BAND_HZ,
    wave_design_band_hz: tuple[int, int] | None = None,
    compiled_executable: str | Path | None = None,
    precision: Precision = "double",
    cuda_device: int | str | None = None,
    max_branches: int = 8,
    crossover_hz: int | float = _CROSSOVER_HZ,
    wave_delay_samples: float = 0.0,
    diffuse_tail: bool = False,
    duration_s: float = WAVE_OUTPUT_S,
    diffuse_decay_model: DecayModel = "eyring",
    diffuse_air_absorption: bool = False,
    source_directivity_q: float | Sequence[float] | NDArray[np.float64] | None = None,
    receiver_directivity_q: float | Sequence[float] | NDArray[np.float64] | None = None,
) -> RIRTensor:
    """Combine a PFFDTD wave solve and phase-preserving high-frequency branch (1.5–4.0 kHz).

    By default crossover_hz=1500, diffuse_tail=False, and wave_delay_samples=0.0.
    For higher crossovers (1500–4000 Hz) the wave grid ceiling fmax_hz scales with
    wave_design_band_hz so both passbands cover [0.8*fc, 1.2*fc]. Enable diffuse_tail
    to add a deterministic seeded octave-band diffuse tail to the high branch while
    preserving coherent early phase and forward/reciprocal invariance.
    """
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    return hybrid_rir_tensors(
        spec,
        profile=profile,
        sources=sources,
        receivers=receivers,
        sample_rates_hz=(sample_rate_hz,),
        seed=seed,
        python_executable=python_executable,
        pffdtd_root=pffdtd_root,
        source_alpha=source_alpha,
        receiver_alpha=receiver_alpha,
        seats=seats,
        occupants=occupants,
        direction=direction,
        ppw=ppw,
        fcc=fcc,
        all_angles=all_angles,
        max_order=max_order,
        design_band_hz=design_band_hz,
        wave_design_band_hz=wave_design_band_hz,
        compiled_executable=compiled_executable,
        precision=precision,
        cuda_device=cuda_device,
        max_branches=max_branches,
        crossover_hz=crossover_hz,
        wave_delay_samples=wave_delay_samples,
        diffuse_tail=diffuse_tail,
        duration_s=duration_s,
        diffuse_decay_model=diffuse_decay_model,
        diffuse_air_absorption=diffuse_air_absorption,
        source_directivity_q=source_directivity_q,
        receiver_directivity_q=receiver_directivity_q,
    )[sample_rate_hz]


def hybrid_rir_tensors(
    spec: CabinSpec,
    *,
    profile: MaterialProfile,
    sources: Sequence[DeviceSpec],
    receivers: Sequence[DeviceSpec],
    seed: int,
    python_executable: str | Path,
    pffdtd_root: str | Path,
    sample_rates_hz: Sequence[int] = (16000, 48000),
    source_alpha: Sequence[float | None] | None = None,
    receiver_alpha: Sequence[float | None] | None = None,
    seats: bool = False,
    occupants: bool = False,
    direction: Literal["auto", "forward", "reciprocal"] = "auto",
    ppw: int = 10,
    fcc: bool = False,
    all_angles: bool = False,
    max_order: int = 2,
    design_band_hz: tuple[int, int] = DESIGN_BAND_HZ,
    wave_design_band_hz: tuple[int, int] | None = None,
    compiled_executable: str | Path | None = None,
    precision: Precision = "double",
    cuda_device: int | str | None = None,
    max_branches: int = 8,
    crossover_hz: int | float = _CROSSOVER_HZ,
    wave_delay_samples: float = 0.0,
    diffuse_tail: bool = False,
    duration_s: float = WAVE_OUTPUT_S,
    diffuse_decay_model: DecayModel = "eyring",
    diffuse_air_absorption: bool = False,
    source_directivity_q: float | Sequence[float] | NDArray[np.float64] | None = None,
    receiver_directivity_q: float | Sequence[float] | NDArray[np.float64] | None = None,
) -> dict[int, RIRTensor]:
    """Render both clocks from one PFFDTD wave batch across 1.5–4.0 kHz crossovers."""
    return hybrid_scattering_sweep(
        spec,
        profiles=(profile,),
        sources=sources,
        receivers=receivers,
        seed=seed,
        python_executable=python_executable,
        pffdtd_root=pffdtd_root,
        sample_rates_hz=sample_rates_hz,
        source_alpha=source_alpha,
        receiver_alpha=receiver_alpha,
        seats=seats,
        occupants=occupants,
        direction=direction,
        ppw=ppw,
        fcc=fcc,
        all_angles=all_angles,
        max_order=max_order,
        design_band_hz=design_band_hz,
        wave_design_band_hz=wave_design_band_hz,
        compiled_executable=compiled_executable,
        precision=precision,
        cuda_device=cuda_device,
        max_branches=max_branches,
        crossover_hz=crossover_hz,
        wave_delay_samples=wave_delay_samples,
        diffuse_tail=diffuse_tail,
        duration_s=duration_s,
        diffuse_decay_model=diffuse_decay_model,
        diffuse_air_absorption=diffuse_air_absorption,
        source_directivity_q=source_directivity_q,
        receiver_directivity_q=receiver_directivity_q,
    )[0]


def _scattering_profiles(profiles: Sequence[MaterialProfile]) -> tuple[MaterialProfile, ...]:
    """The wave solver fits impedance only. Keep the assembly and its evidence fixed."""
    if not isinstance(profiles, Sequence) or not profiles:
        raise ValueError("profiles must be a nonempty sequence of MaterialProfile objects")
    batch = tuple(profiles)
    for i, profile in enumerate(batch):
        if not isinstance(profile, MaterialProfile):
            raise ValueError(f"profiles[{i}] must be a MaterialProfile")
        if i == 0:
            continue
        for tag, base in batch[0].surfaces.items():
            candidate = profile.surfaces[tag]
            ids = base.source_ids(include_scattering=False)
            if (
                candidate.model != base.model
                or candidate.source_ids(include_scattering=False) != ids
                or any(profile.sources[key] != batch[0].sources[key] for key in ids)
            ):
                raise ValueError(f"profiles[{i}] changes {tag} impedance or its sources")
    return batch


def hybrid_scattering_sweep(
    spec: CabinSpec,
    *,
    profiles: Sequence[MaterialProfile],
    sources: Sequence[DeviceSpec],
    receivers: Sequence[DeviceSpec],
    seed: int,
    python_executable: str | Path,
    pffdtd_root: str | Path,
    sample_rates_hz: Sequence[int] = (16000, 48000),
    source_alpha: Sequence[float | None] | None = None,
    receiver_alpha: Sequence[float | None] | None = None,
    seats: bool = False,
    occupants: bool = False,
    direction: Literal["auto", "forward", "reciprocal"] = "auto",
    ppw: int = 10,
    fcc: bool = False,
    all_angles: bool = False,
    max_order: int = 2,
    design_band_hz: tuple[int, int] = DESIGN_BAND_HZ,
    wave_design_band_hz: tuple[int, int] | None = None,
    compiled_executable: str | Path | None = None,
    precision: Precision = "double",
    cuda_device: int | str | None = None,
    max_branches: int = 8,
    crossover_hz: int | float = _CROSSOVER_HZ,
    wave_delay_samples: float = 0.0,
    diffuse_tail: bool = False,
    duration_s: float = WAVE_OUTPUT_S,
    diffuse_decay_model: DecayModel = "eyring",
    diffuse_air_absorption: bool = False,
    source_directivity_q: float | Sequence[float] | NDArray[np.float64] | None = None,
    receiver_directivity_q: float | Sequence[float] | NDArray[np.float64] | None = None,
) -> list[dict[int, RIRTensor]]:
    """Compare scattering profiles with one PFFDTD wave batch across 1.5–4.0 kHz crossovers."""
    from ..geometry.interior import build_cabin
    from ..solvers._cavity import OutsideAirError

    if not isinstance(spec, CabinSpec):
        raise ValueError("expected a CabinSpec")
    profiles = _scattering_profiles(profiles)
    if not isinstance(sample_rates_hz, Sequence) or not 1 <= len(sample_rates_hz) <= 2:
        raise ValueError("sample_rates_hz must contain one or two rates")
    rates = tuple(sample_rates_hz)
    if any(type(rate) is not int or rate not in (16000, 48000) for rate in rates):
        raise ValueError("sample_rates_hz must contain only 16000 or 48000")
    if len(set(rates)) != len(rates):
        raise ValueError("sample_rates_hz must contain distinct rates")
    if type(all_angles) is not bool:
        raise ValueError("all_angles must be a boolean")
    if type(diffuse_tail) is not bool:
        raise ValueError("diffuse_tail must be a boolean")
    if diffuse_decay_model not in ("eyring", "two_zone"):
        raise ValueError("diffuse_decay_model must be 'eyring' or 'two_zone'")
    if type(diffuse_air_absorption) is not bool:
        raise ValueError("diffuse_air_absorption must be a boolean")
    duration_s = validate_duration_s(duration_s)
    if type(wave_delay_samples) not in (int, float) or not np.isfinite(wave_delay_samples):
        raise ValueError("wave_delay_samples must be a finite number")
    overlap_hz = _crossover_bounds(crossover_hz)
    resolved_wave_band = (
        _default_wave_design_band(crossover_hz)
        if wave_design_band_hz is None
        else wave_design_band_hz
    )
    if (
        isinstance(resolved_wave_band, tuple)
        and len(resolved_wave_band) == 2
        and type(resolved_wave_band[1]) is int
        and resolved_wave_band[1] > cpu.FMAX
        and crossover_hz != _CROSSOVER_HZ
    ):
        fmax_hz = resolved_wave_band[1]
    else:
        fmax_hz = cpu.FMAX
    for devices in (sources, receivers):
        if (
            not isinstance(devices, Sequence)
            or not devices
            or any(not isinstance(item, DeviceSpec) for item in devices)
        ):
            raise ValueError("sources and receivers must be nonempty sequences of DeviceSpec poses")

    air = Air(c0=cpu.C0)
    _check_settings(profiles[0], air, max_order, ())
    sources, receivers = tuple(sources), tuple(receivers)
    src = [list(s.position_m) for s in sources]
    mic = [list(r.position_m) for r in receivers]
    required_clearance_m(ppw, fcc=fcc, fmax_hz=fmax_hz)
    exe, device, _ = _validate_compiled_options(
        compiled_executable, precision, cuda_device, max_branches
    )
    src_patterns = first_order_patterns(source_alpha, len(src), "source")
    mic_patterns = first_order_patterns(receiver_alpha, len(mic), "receiver")
    src_weights, mic_weights = pattern_weights(src_patterns), pattern_weights(mic_patterns)
    if fcc and (src_weights is not None or mic_weights is not None):
        raise ValueError("hybrid directivity requires a Cartesian grid")
    reciprocal = _use_reciprocity(
        direction,
        len(src) * (7 if src_weights is not None else 1),
        len(mic) * (7 if mic_weights is not None else 1),
    )
    _require_overlap(passband_hz(design_band_hz), "design_band_hz", overlap_hz)
    expected_wave_passband = wave_passband_hz(
        resolved_wave_band, name="wave_design_band_hz", fmax_hz=fmax_hz
    )
    _require_overlap(expected_wave_passband, "wave_design_band_hz", overlap_hz)
    shell = build_cabin(spec, seed=seed, c0=air.c0, seats=seats, occupants=occupants)
    # Reject uncovered specular material frequencies before the external solve.
    channels = (len(mic), len(src)) if reciprocal else (len(src), len(mic))

    def early_at(profile: MaterialProfile, rate: int) -> EarlyBandResponse:
        early_kwargs: dict[str, Any] = dict(
            spec=spec,
            profile=profile,
            sample_rate_hz=rate,
            sources=receivers if reciprocal else sources,
            receivers=sources if reciprocal else receivers,
            source_patterns=mic_patterns if reciprocal else src_patterns,
            receiver_patterns=src_patterns if reciprocal else mic_patterns,
            air=air,
            max_order=max_order,
            design_band_hz=design_band_hz,
        )
        if duration_s != WAVE_OUTPUT_S:
            early_kwargs["path_duration_s"] = duration_s
        early = directional_impulses(shell, **early_kwargs)
        _require_overlap(early.passband_hz, "early response", overlap_hz)
        if (
            early.sample_rate_hz != rate
            or early.latency_s != 0.015
            or early.path_counts.shape != (*channels, max_order + 1)
            or early.by_order.shape != (*channels, max_order + 1, round(duration_s * rate))
        ):
            raise ValueError(
                f"expected matching early channels and {1000 * duration_s:g} ms records with 15 ms latency"
            )
        return early

    responses: list[dict[int, EarlyBandResponse]] = []
    for i, profile in enumerate(profiles):
        try:
            responses.append({rate: early_at(profile, rate) for rate in rates})
        except OutsideAirError as exc:
            if not reciprocal:
                raise
            # Report the physical endpoint even when a microphone is the excitation.
            role = "receiver" if exc.role == "source" else "source"
            raise OutsideAirError(role, exc.index) from None
        except ValueError as exc:
            error = exc.reversed() if reciprocal and isinstance(exc, _PathError) else exc
            if len(profiles) > 1:
                raise ValueError(f"profiles[{i}]: {error}") from exc
            if error is exc:
                raise
            raise error from None

    settings: dict[str, Any] = dict(
        spec=spec,
        profile=profiles[0],
        source_positions=src,
        receiver_positions=mic,
        python_executable=python_executable,
        pffdtd_root=pffdtd_root,
        direction=direction,
        ppw=ppw,
        all_angles=all_angles,
        design_band_hz=resolved_wave_band,
    )
    if exe is not None:
        settings["compiled_executable"] = exe
        settings["precision"] = precision
        if device is not None:
            settings["cuda_device"] = device
    if max_branches != 8:
        settings["max_branches"] = max_branches
    if fmax_hz != cpu.FMAX:
        settings["fmax_hz"] = fmax_hz
    if duration_s != WAVE_OUTPUT_S:
        settings["duration_s"] = duration_s

    at_rate: Callable[[int], NDArray[np.float64]]
    if src_weights is not None and mic_weights is not None:
        pair = simulate_wave_gradient_pair(shell, **settings)
        wave = pair.pressure
        at_rate = partial(
            _first_order_pair_samples,
            pair,
            _axes(sources),
            _axes(receivers),
            src_weights,
            mic_weights,
        )
        directivity = _gradient_metadata("both", pair.step_m)
    elif src_weights is None and mic_weights is None:
        wave = simulate_wave_band(shell, fcc=fcc, **settings)
        at_rate = wave.at_rate
        directivity = {}
    else:
        endpoint: Endpoint
        if src_weights is not None:
            devices, weights, endpoint = sources, src_weights, "source"
        else:
            assert mic_weights is not None
            devices, weights, endpoint = receivers, mic_weights, "receiver"
        field = simulate_wave_gradient(shell, endpoint=endpoint, **settings)
        wave = field.pressure
        at_rate = partial(_first_order_samples, field, _axes(devices), weights)
        directivity = _gradient_metadata(endpoint, field.step_m)
    if wave.direction != ("reciprocal" if reciprocal else "forward"):
        raise ValueError("wave and early excitation directions disagree")
    _require_overlap(wave.passband_hz, "wave response", overlap_hz)
    if wave.design_band_hz != resolved_wave_band or wave.passband_hz != expected_wave_passband:
        raise ValueError("wave response does not match wave_design_band_hz")

    extended = (
        crossover_hz != _CROSSOVER_HZ
        or diffuse_tail
        or wave_delay_samples != 0.0
        or duration_s != WAVE_OUTPUT_S
    )
    metadata = {
        "source_normalization": "green",
        "solver_version": "cabinrir.hybrid.experimental.v1",
        "direction": wave.direction,
        "cabin_spec": spec.to_dict(),
        "build": {"seats": seats or occupants, "occupants": occupants},
        "air": asdict(air),
        "c0": air.c0,
        "seed": seed,
        "source_positions": src,
        "receiver_positions": mic,
        "source_orientations_deg": [list(s.orientation_deg) for s in sources],
        "receiver_orientations_deg": [list(r.orientation_deg) for r in receivers],
        "directivity": "first_order_local_+X" if directivity else "omnidirectional",
        "max_order": max_order,
        "time_origin": "digital_drive_start",
        "crossover_hz": crossover_hz,
        **({"duration_s": duration_s} if duration_s != WAVE_OUTPUT_S else {}),
        "wave": {
            "engine": getattr(wave, "engine", "PFFDTD CPU"),
            **directivity,
            "python_source_sha256": _source_digest(Path(pffdtd_root) / "python"),
            **(
                {
                    "compiled_executable_sha256": sha256(exe.read_bytes()).hexdigest(),
                    "precision": precision,
                }
                if exe is not None
                else {}
            ),
            "ppw": ppw,
            "fcc": fcc,
            **({"fmax_hz": fmax_hz} if fmax_hz != cpu.FMAX else {}),
            "native_time_step_s": wave.native_time_step_s,
            **(
                {"energy_fraction": wave.energy_fraction.tolist()}
                if wave.energy_fraction is not None
                else {}
            ),
            **(
                {"monitor_energy_fraction": wave.monitor_energy_fraction.tolist()}
                if getattr(wave, "monitor_energy_fraction", None) is not None
                else {}
            ),
            "boundary_fits": {
                tag: {
                    "coefficients": [list(row) for row in fit.coefficients],
                    "max_error": fit.max_error,
                    "max_reflection_error": fit.max_reflection_error,
                    **({"all_angles": True} if fit.all_angles else {}),
                }
                for tag, fit in wave.boundary_fits.items()
            },
            "design_band_hz": list(wave.design_band_hz),
            "passband_hz": list(wave.passband_hz),
        },
        "overlap_hz": list(overlap_hz),
    }
    if src_weights is not None:
        metadata["source_alpha"] = src_weights.tolist()
    if mic_weights is not None:
        metadata["receiver_alpha"] = mic_weights.tolist()
    results: list[dict[int, RIRTensor]] = [{} for _ in profiles]
    for rate in rates:
        low = at_rate(rate)
        for profile, early, output in zip(profiles, responses, results, strict=True):
            meta = deepcopy(metadata)
            meta["material_spec"] = profile.to_dict()
            tail_samples: NDArray[np.float64] | None = None
            tail_meta: dict[str, object] | None = None
            if diffuse_tail:
                resolved_src_q = (
                    source_directivity_q
                    if source_directivity_q is not None
                    else (
                        [first_order_directivity_factor(float(a)) for a in src_weights]
                        if src_weights is not None
                        else None
                    )
                )
                resolved_rec_q = (
                    receiver_directivity_q
                    if receiver_directivity_q is not None
                    else (
                        [first_order_directivity_factor(float(a)) for a in mic_weights]
                        if mic_weights is not None
                        else None
                    )
                )
                tail_samples, tail_meta = synthesize_diffuse_tail(
                    volume_m3=shell.report.volume_m3,
                    area_by_tag_m2=shell.report.area_by_tag_m2,
                    profile=profile,
                    source_positions=src,
                    receiver_positions=mic,
                    sample_rate_hz=rate,
                    duration_s=early[rate].samples.shape[-1] / rate,
                    seed=seed,
                    air=air,
                    latency_s=early[rate].latency_s,
                    max_specular_order=max_order,
                    decay_model=diffuse_decay_model,
                    air_absorption=diffuse_air_absorption,
                    source_directivity_q=resolved_src_q,
                    receiver_directivity_q=resolved_rec_q,
                )
            output[rate] = _combine_at_rate(
                rate,
                low,
                wave.latency_s,
                early[rate],
                meta,
                crossover_hz=crossover_hz,
                wave_delay_samples=wave_delay_samples,
                diffuse_samples=tail_samples,
                diffuse_metadata=tail_meta,
                include_continuity=extended,
            )
    return results


def _combine_at_rate(
    sample_rate_hz: int,
    low: NDArray[np.float64],
    wave_latency_s: float,
    early: EarlyBandResponse,
    metadata: dict[str, Any],
    *,
    crossover_hz: int | float = _CROSSOVER_HZ,
    wave_delay_samples: float = 0.0,
    diffuse_samples: NDArray[np.float64] | None = None,
    diffuse_metadata: dict[str, object] | None = None,
    include_continuity: bool = False,
) -> RIRTensor:
    """Finish one physical array on its output clock, retaining the full latency."""
    # The wave adapter has already put its receivers back in physical order.
    high, counts = early.samples, early.path_counts
    reciprocal = metadata["direction"] == "reciprocal"
    if reciprocal:
        high, counts = high.swapaxes(0, 1), counts.swapaxes(0, 1)
    if wave_latency_s != early.latency_s or low.shape != high.shape:
        raise ValueError("expected matching physical channels and 80 ms records with 15 ms latency")
    if diffuse_samples is not None:
        if diffuse_samples.shape != high.shape:
            raise ValueError("diffuse tail shape must match early response shape")
        high = high + diffuse_samples

    samples, extra = combine_bands(
        low,
        high,
        sample_rate_hz=sample_rate_hz,
        crossover_hz=crossover_hz,
        wave_delay_samples=wave_delay_samples,
    )
    shared = round(early.latency_s * sample_rate_hz)
    metadata["path_counts"] = counts.tolist()
    metadata["surface_path_counts"] = {
        tag: (paths.swapaxes(0, 1) if reciprocal else paths).tolist()
        for tag, paths in early.surface_path_counts.items()
    }
    metadata["latency_samples"] = shared + extra
    metadata["crossover_latency_samples"] = extra
    metadata["wave"]["latency_samples"] = shared
    metadata["early"] = {
        "design_band_hz": list(early.design_band_hz),
        "passband_hz": list(early.passband_hz),
        "latency_samples": shared,
    }
    if diffuse_metadata is not None:
        metadata["diffuse_tail"] = diffuse_metadata
    metadata["overlap"] = _overlap(
        low,
        high,
        sample_rate_hz,
        crossover_hz=crossover_hz,
        wave_delay_samples=wave_delay_samples,
    )
    if include_continuity:
        metadata["crossover_continuity"] = crossover_continuity(
            low,
            high,
            sample_rate_hz=sample_rate_hz,
            crossover_hz=crossover_hz,
            wave_delay_samples=wave_delay_samples,
        )
    return RIRTensor(samples.astype(np.float32), sample_rate_hz, metadata)
