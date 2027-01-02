"""Multi-vehicle synthetic RIR corpus generator for sim-to-real speech ML benchmarks.

Supports matched multi-generator synthesis across identical cabin transducer
coordinates:
  1. ``shoebox_ism``: rectangular pyroomacoustics ShoeBox ISM baseline (no interior).
  2. ``cpu_ga``: CabinRIR geometric ray tracing (``pra_adapter.simulate_rir``) on
     watertight occupied cabin meshes with literature-sourced automotive materials.
  3. ``cabinrir_hybrid``: CabinRIR wave + geometric hybrid solver (``hybrid_rir_tensor``),
     automatically forwarding GPU/compiled execution kwargs when supported.

All generated HDF5 tensors and manifests are written strictly outside Git.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import cos, radians, sin
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cabinrir.geometry import CabinSpec, DeviceSpec, load_cabin_spec, resolve_transducers
from cabinrir.geometry._seat_frame import back_rise, cushion_height, headrest_front
from cabinrir.geometry.spec import _seat_values
from cabinrir.materials import (
    Air,
    MaterialProfile,
    automotive_material_bounds,
    default_automotive_profile,
    sample_material_profile,
)
from cabinrir.solvers.energy_bands import octave_centers, resolve_profile_bands
from cabinrir.solvers.rir_tensor import RIRTensor, save_hdf5

GeneratorName = Literal["shoebox_ism", "cpu_ga", "cabinrir_hybrid"]
GENERATORS: tuple[GeneratorName, ...] = ("shoebox_ism", "cpu_ga", "cabinrir_hybrid")

TRAIN_VEHICLES: tuple[str, ...] = ("hatchback", "sedan", "suv", "coupe", "pickup")
HELD_OUT_VEHICLES: tuple[str, ...] = ("mpv_3row",)
ALL_VEHICLES: tuple[str, ...] = (*TRAIN_VEHICLES, *HELD_OUT_VEHICLES)

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def seat_mouth_poses(
    spec: CabinSpec,
    *,
    occupied_only: bool = False,
    forward_offset_m: float = 0.08,
) -> tuple[DeviceSpec, ...]:
    """Return forward-facing talker mouth poses in cabin air for seats in ``spec``.

    Uses the exact seat-frame coordinates from ``cabinrir.geometry`` and places
    each mouth ``forward_offset_m`` ahead of the occupant face (or headrest front
    when unoccupied) so points stay clear of solid seat and head geometry.
    """
    if not isinstance(spec, CabinSpec) or spec.interior is None:
        raise ValueError("seat_mouth_poses requires a CabinSpec with an interior")
    if isinstance(forward_offset_m, bool) or not 0.02 <= float(forward_offset_m) <= 0.30:
        raise ValueError("forward_offset_m must lie in [0.02, 0.30] m")

    env, layout = spec.envelope, spec.interior
    count = sum(layout.row_sizes)
    slides = _seat_values("seat_fore_aft_offset", layout.seat_fore_aft_offset, count)
    angles = _seat_values("seatback_recline_deg", layout.seatback_recline_deg, count)
    occ = spec.occupants
    if occ is not None:
        statures = _seat_values("occupant_stature", occ.occupant_stature, count)
        yaws = _seat_values("head_yaw_deg", occ.head_yaw_deg, count)
        pitches = _seat_values("head_pitch_deg", occ.head_pitch_deg, count)
        mask = occ.occupant_mask
    else:
        statures = [1.70] * count
        yaws = [0.0] * count
        pitches = [0.0] * count
        mask = tuple(False for _ in range(count))

    cushion = cushion_height(env)
    poses: list[DeviceSpec] = []
    seat_idx = 0
    for row, centers in enumerate(layout.seat_rows_y, start=1):
        ref_x = getattr(layout, f"row{row}_x")
        rise = back_rise(env, ref_x)
        for y in centers:
            is_occ = mask[seat_idx]
            if occupied_only and not is_occ:
                seat_idx += 1
                continue
            x_seat = ref_x + slides[seat_idx]
            recline = angles[seat_idx]
            hr_front = headrest_front(x_seat, rise, recline)
            if is_occ:
                h = statures[seat_idx]
                yaw = radians(yaws[seat_idx])
                pitch = radians(pitches[seat_idx])
                head_cx = hr_front - 0.205
                head_cz = cushion + (0.32 * cos(radians(recline)) + 0.115) * h - 0.095
                # Front of head box is at local u = -0.09; place mouth ahead along -X.
                dist_ahead = 0.09 + forward_offset_m
                mx = head_cx - dist_ahead * cos(pitch) * cos(yaw)
                my = y - dist_ahead * cos(pitch) * sin(yaw)
                mz = head_cz - 0.035 + dist_ahead * sin(pitch)
                raw_yaw = 180.0 + float(yaws[seat_idx])
                wrapped_yaw = ((raw_yaw + 180.0) % 360.0) - 180.0
                if wrapped_yaw == -180.0:
                    wrapped_yaw = 180.0
                orient = (0.0, float(pitches[seat_idx]), wrapped_yaw)
            else:
                mx = hr_front - 0.14 - forward_offset_m
                my = y
                mz = cushion + rise + 0.45 * layout.headrest_height
                orient = (0.0, 0.0, 180.0)
            # Keep safely inside cabin envelope bounds (ADR-0002).
            mx = max(layout.dash_depth + 0.05, min(mx, env.cabin_length - 0.15))
            mz = max(cushion + 0.25, min(mz, env.cabin_height - env.roof_arch_height - 0.12))
            pose = DeviceSpec(position_m=(float(mx), float(my), float(mz)), orientation_deg=orient)
            pose.check_position(env)
            poses.append(pose)
            seat_idx += 1
    if not poses:
        raise ValueError("no eligible seats found for mouth poses")
    return tuple(poses)


def profile_octave_table(
    profile: MaterialProfile,
    tags: Sequence[str],
    sample_rate_hz: int,
    *,
    air: Air = Air(),
    out_of_band: Literal["strict", "clamp"] = "clamp",
) -> tuple[dict[str, dict[str, list[float]]], dict[str, list[int]]]:
    """Resolve a ``MaterialProfile`` to pyroomacoustics octave bands with explicit provenance.

    With ``out_of_band="strict"``, delegates directly to ``resolve_profile_bands`` and
    rejects any octave center outside a tag's declared literature band.
    With ``out_of_band="clamp"``, evaluates each causal model at ``clip(hz, low, high)``
    for centers outside the tag's declared source band and returns the exact list of
    clamped octave frequencies per tag so extrapolation is never silent.
    """
    if out_of_band not in ("strict", "clamp"):
        raise ValueError("out_of_band must be 'strict' or 'clamp'")
    if out_of_band == "strict":
        return resolve_profile_bands(profile, tags, sample_rate_hz, air=air), {}

    centers = octave_centers(sample_rate_hz)
    table: dict[str, dict[str, list[float]]] = {}
    clamped: dict[str, list[int]] = {}
    for tag in profile.exposed_tags(tags):
        surface = profile.surfaces[tag]
        low_hz, high_hz = _declared_band(profile, tag)
        absorption: list[float] = []
        tag_clamped: list[int] = []
        for hz in centers:
            eval_hz = float(hz)
            if low_hz is not None and eval_hz < low_hz:
                eval_hz = low_hz
                tag_clamped.append(hz)
            elif high_hz is not None and eval_hz > high_hz:
                eval_hz = high_hz
                tag_clamped.append(hz)
            value = float(surface.model.absorption([eval_hz], air=air)[0])
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{tag}: nonphysical absorption {value} at {eval_hz} Hz")
            absorption.append(value)
        table[tag] = {"absorption": absorption, "scattering": [surface.scattering] * len(centers)}
        if tag_clamped:
            clamped[tag] = tag_clamped
    return table, clamped


def _declared_band(profile: MaterialProfile, tag: str) -> tuple[float | None, float | None]:
    surface = profile.surfaces[tag]
    lows: list[float] = []
    highs: list[float] = []
    for source_id in surface.source_ids(include_scattering=False):
        band = profile.sources[source_id].frequency_range_hz
        if band is not None:
            lows.append(float(band[0]))
            highs.append(float(band[1]))
    return (max(lows) if lows else None, min(highs) if highs else None)


def _mean_absorption_from_table(table: Mapping[str, Mapping[str, Sequence[float]]]) -> list[float]:
    rows = np.asarray([entry["absorption"] for entry in table.values()], dtype=np.float64)
    return np.clip(rows.mean(axis=0), 0.05, 0.98).tolist()


def shoebox_rir_tensor(
    spec: CabinSpec,
    *,
    sources: Sequence[DeviceSpec],
    receivers: Sequence[DeviceSpec],
    sample_rate_hz: int,
    seed: int,
    c0: float = 343.0,
    duration_s: float = 0.12,
    max_order: int = 8,
    absorption: float | Sequence[float] | None = None,
) -> RIRTensor:
    """Generate a deterministic pyroomacoustics ShoeBox ISM RIRTensor for ``spec``.

    Uses the cabin envelope bounding box ``[cabin_length, cabin_width_shoulder, cabin_height]``
    and the exact same physical source and receiver coordinates (shifted by ``width/2`` on Y).
    Contains no seats, dashboard, console, or occupants—serving as the standard ISM control.
    """
    import pyroomacoustics as pra

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    if not sources or not receivers:
        raise ValueError("sources and receivers must be nonempty")

    env = spec.envelope
    dims = np.array(
        [env.cabin_length, env.cabin_width_shoulder, env.cabin_height], dtype=np.float64
    )
    shift = np.array([0.0, dims[1] / 2.0, 0.0], dtype=np.float64)
    src_xyz = np.asarray([s.position_m for s in sources], dtype=np.float64)
    mic_xyz = np.asarray([r.position_m for r in receivers], dtype=np.float64)

    # Clamp inside the rectangular box strictly away from walls if a door speaker lies near width/2.
    eps = 0.015
    src_box = np.clip(src_xyz + shift, eps, dims - eps)
    mic_box = np.clip(mic_xyz + shift, eps, dims - eps)

    rng = np.random.default_rng(seed)
    if absorption is None:
        alpha = float(rng.uniform(0.25, 0.55))
        material = pra.Material(energy_absorption=alpha)
        alpha_meta: object = alpha
    elif isinstance(absorption, (int, float)):
        alpha = float(absorption)
        material = pra.Material(energy_absorption=alpha)
        alpha_meta = alpha
    else:
        alpha_list = [float(a) for a in absorption]
        centers = octave_centers(sample_rate_hz)
        if len(alpha_list) != len(centers):
            raise ValueError(
                f"expected {len(centers)} octave absorption values for {sample_rate_hz} Hz"
            )
        material = pra.Material(energy_absorption={"coeffs": alpha_list, "center_freqs": centers})
        alpha_meta = alpha_list

    pra.seed(seed)
    room = pra.ShoeBox(
        dims,
        fs=sample_rate_hz,
        max_order=max_order,
        materials=material,
        air_absorption=False,
        ray_tracing=False,
        use_rand_ism=False,
    )
    room.set_sound_speed(float(c0))
    for point in src_box:
        room.add_source(point)
    room.add_microphone_array(mic_box.T)
    room.compute_rir()

    samples = round(duration_s * sample_rate_hz)
    rirs = np.zeros((len(sources), len(receivers), samples), dtype=np.float32)
    for i in range(len(sources)):
        for j in range(len(receivers)):
            trace = np.asarray(room.rir[j][i], dtype=np.float64)
            take = min(samples, len(trace))
            rirs[i, j, :take] = trace[:take].astype(np.float32)

    return RIRTensor(
        rirs=rirs,
        sample_rate_hz=sample_rate_hz,
        metadata={
            "generator": "shoebox_ism",
            "cabin_spec": spec.to_dict(),
            "material_spec": {
                "type": "shoebox_ism_uniform",
                "absorption": alpha_meta,
            },
            "cabin_body_class": spec.body_class,
            "box_dims_m": dims.tolist(),
            "source_positions": src_xyz.tolist(),
            "receiver_positions": mic_xyz.tolist(),
            "max_order": max_order,
            "direction": "forward",
            "source_normalization": "pra",
            "solver_version": f"pyroomacoustics {pra.__version__}",
            "seed": seed,
            "c0": float(c0),
            "crossover_hz": None,
        },
    )


def cpu_ga_rir_tensor(
    spec: CabinSpec,
    *,
    profile: MaterialProfile,
    sources: Sequence[DeviceSpec],
    receivers: Sequence[DeviceSpec],
    sample_rate_hz: int,
    seed: int,
    seats: bool = True,
    occupants: bool = True,
    c0: float = 343.0,
    n_rays: int = 4096,
    duration_s: float = 0.12,
    receiver_radius_m: float | None = None,
    out_of_band: Literal["strict", "clamp"] = "clamp",
) -> RIRTensor:
    """Generate a CabinRIR pure geometric ray-tracing RIRTensor on the built cabin mesh."""
    import trimesh

    from cabinrir.geometry.interior import build_cabin
    from cabinrir.solvers.pra_adapter import simulate_rir

    air = Air(c0=c0)
    shell = build_cabin(spec, seed=seed, c0=c0, seats=seats, occupants=occupants)
    table, clamped = profile_octave_table(
        profile, shell.tags, sample_rate_hz, air=air, out_of_band=out_of_band
    )
    src_xyz = np.asarray([s.position_m for s in sources], dtype=np.float64)
    mic_xyz = np.asarray([r.position_m for r in receivers], dtype=np.float64)
    if receiver_radius_m is None:
        _, gaps, _ = trimesh.proximity.closest_point_naive(shell.mesh, mic_xyz.astype(np.float32))
        min_gap = float(np.min(gaps))
        if min_gap <= 0.005:
            raise ValueError(f"receiver clearance {min_gap:.4f} m too small for ray tracing")
        eff_radius = min(0.05, 0.8 * min_gap)
    else:
        eff_radius = float(receiver_radius_m)

    tensor = simulate_rir(
        shell.mesh.vertices,
        shell.mesh.faces,
        shell.tags,
        table,
        src_xyz,
        mic_xyz,
        seed=seed,
        sample_rate_hz=sample_rate_hz,
        c0=c0,
        n_rays=n_rays,
        duration_s=duration_s,
        receiver_radius_m=eff_radius,
        source_normalization="green",
    )
    meta = dict(tensor.metadata)
    meta["generator"] = "cpu_ga"
    meta["cabin_body_class"] = spec.body_class
    meta["build"] = {"seats": seats or occupants, "occupants": occupants}
    meta["material_profile"] = profile.to_dict()
    meta["out_of_band_mode"] = out_of_band
    meta["clamped_octave_centers_hz"] = clamped
    return RIRTensor(tensor.rirs, tensor.sample_rate_hz, meta)


def complementary_bandpass_filters(
    *,
    sample_rate_hz: int,
    low_hz: float,
    high_hz: float,
    half_width: int = 128,
    beta: float = 8.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(band_fir, complement_fir)`` summing identically to a centered impulse.

    ``band_fir`` passes ``[low_hz, high_hz]``; ``complement_fir = delta - band_fir``
    passes ``[0, low_hz) U (high_hz, Nyquist]`` so full-band speech bandwidth is
    preserved without spectral holes.
    """
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    if not 0.0 < low_hz < high_hz < sample_rate_hz / 2.0:
        raise ValueError("expected 0 < low_hz < high_hz < sample_rate_hz / 2")
    if type(half_width) is not int or half_width < 16:
        raise ValueError("half_width must be an integer >= 16")

    t = np.arange(-half_width, half_width + 1, dtype=np.float64)
    win = np.kaiser(t.size, beta)

    def _lp(fc: float) -> np.ndarray:
        c = fc / sample_rate_hz
        h = 2.0 * c * np.sinc(2.0 * c * t) * win
        return h / h.sum()

    band = _lp(high_hz) - _lp(low_hz)
    comp = -band
    comp[half_width] += 1.0
    return band, comp


def combine_fullband_wave_and_ga(
    wave_rirs: np.ndarray,
    ga_rirs: np.ndarray,
    *,
    sample_rate_hz: int,
    wave_latency_samples: int,
    band_low_hz: float,
    band_high_hz: float,
    half_width: int = 128,
) -> np.ndarray:
    """Stitch band-limited wave RIRs into full-band GA RIRs with zero net latency.

    Both inputs must share physical ``[source, receiver, sample]`` order and
    ``1 / (4 pi r)`` Green normalization. Removes ``wave_latency_samples`` from
    the wave branch and aligns both branches before complementary filtering.
    """
    w = np.asarray(wave_rirs, dtype=np.float64)
    g = np.asarray(ga_rirs, dtype=np.float64)
    if w.ndim != 3 or g.ndim != 3 or w.shape[:2] != g.shape[:2]:
        raise ValueError("wave_rirs and ga_rirs must match on [source, receiver]")
    if type(wave_latency_samples) is not int or wave_latency_samples < 0:
        raise ValueError("wave_latency_samples must be a nonnegative integer")

    out_len = g.shape[-1]
    # Remove known digital drive emission delay from wave response so t=0 matches GA.
    w_aligned = np.zeros_like(g)
    w_causal = w[..., wave_latency_samples:]
    take = min(out_len, w_causal.shape[-1])
    w_aligned[..., :take] = w_causal[..., :take]

    band_fir, comp_fir = complementary_bandpass_filters(
        sample_rate_hz=sample_rate_hz,
        low_hz=band_low_hz,
        high_hz=band_high_hz,
        half_width=half_width,
    )
    out = np.zeros_like(g)
    for i, j in np.ndindex(g.shape[:2]):
        low_mid = np.convolve(w_aligned[i, j], band_fir, mode="same")
        rest = np.convolve(g[i, j], comp_fir, mode="same")
        out[i, j] = low_mid + rest
    if not np.isfinite(out).all():
        raise ValueError("nonfinite samples in full-band hybrid response")
    return out


def cabinrir_hybrid_rir_tensor(
    spec: CabinSpec,
    *,
    profile: MaterialProfile,
    sources: Sequence[DeviceSpec],
    receivers: Sequence[DeviceSpec],
    sample_rate_hz: int,
    seed: int,
    seats: bool = True,
    occupants: bool = True,
    ppw: int = 10,
    max_order: int = 2,
    n_rays: int = 4096,
    duration_s: float = 0.12,
    crossover_hz: int | float = 1500,
    diffuse_tail: bool = True,
    python_executable: str | Path | None = None,
    pffdtd_root: str | Path | None = None,
    compiled_executable: str | Path | None = None,
    precision: Literal["double", "single"] = "double",
    cuda_device: int | None = None,
    max_branches: int | None = 11,
    fmax_hz: int | None = None,
    wave_design_band_hz: tuple[int, int] = (500, 2000),
    design_band_hz: tuple[int, int] = (500, 2000),
    strip_latency: bool = True,
) -> RIRTensor:
    """Generate a CabinRIR v0.3 full-band GPU hybrid RIRTensor (wave + early + diffuse tail).

    Invokes ``cabinrir.rendering.hybrid_tensor.hybrid_rir_tensor`` directly with
    ``diffuse_tail=True`` and ``duration_s`` so the response covers full speech
    bandwidth with coherent 3D wave acoustics below ``crossover_hz`` and
    phase-preserving early reflections plus deterministic reciprocal Eyring
    diffuse reverberation above ``crossover_hz``.
    """
    from cabinrir.rendering.hybrid_tensor import hybrid_rir_tensor

    if python_executable is None or pffdtd_root is None:
        raise ValueError(
            "cabinrir_hybrid requires python_executable and pffdtd_root pointing to PFFDTD"
        )
    del n_rays  # Retained in signature for compatibility with build_vehicle_corpus.
    sig = inspect.signature(hybrid_rir_tensor)
    kwargs: dict[str, Any] = {
        "profile": profile,
        "sources": sources,
        "receivers": receivers,
        "sample_rate_hz": sample_rate_hz,
        "seed": seed,
        "python_executable": python_executable,
        "pffdtd_root": pffdtd_root,
        "seats": seats,
        "occupants": occupants,
        "direction": "auto",
        "ppw": ppw,
        "max_order": max_order,
        "wave_design_band_hz": wave_design_band_hz,
        "design_band_hz": design_band_hz,
    }
    optional_v03: dict[str, Any] = {
        "compiled_executable": compiled_executable,
        "precision": precision,
        "cuda_device": cuda_device,
        "max_branches": max_branches,
        "crossover_hz": crossover_hz,
        "diffuse_tail": diffuse_tail,
        "duration_s": duration_s,
        "fmax_hz": fmax_hz,
    }
    for key, val in optional_v03.items():
        if key in sig.parameters and val is not None:
            kwargs[key] = val

    tensor = hybrid_rir_tensor(spec, **kwargs)
    rirs = tensor.rirs
    meta = dict(tensor.metadata)
    if strip_latency:
        latency = int(meta.get("latency_samples", 0))
        if 0 < latency < rirs.shape[-1]:
            rirs = np.ascontiguousarray(rirs[..., latency:], dtype=np.float32)
            meta["removed_latency_samples"] = latency
            meta["latency_samples"] = 0
            meta["time_origin"] = "causal_emission_aligned"
    meta["generator"] = "cabinrir_hybrid"
    meta["cabin_body_class"] = spec.body_class
    return RIRTensor(rirs, tensor.sample_rate_hz, meta)


@dataclass(frozen=True)
class CorpusEntry:
    """One saved RIR tensor in a multi-vehicle sim-to-real benchmark corpus."""

    entry_id: str
    split: Literal["train", "held_out"]
    vehicle: str
    generator: GeneratorName
    task_role: Literal["echo_speaker_to_mic", "talker_to_mic"]
    seed: int
    sample_rate_hz: int
    shape: tuple[int, int, int]
    relative_path: str
    sha256: str


@dataclass(frozen=True)
class CorpusManifest:
    """Serializable manifest for a reproducible multi-generator RIR corpus."""

    version: str
    sample_rate_hz: int
    train_vehicles: tuple[str, ...]
    held_out_vehicles: tuple[str, ...]
    generators: tuple[GeneratorName, ...]
    entries: tuple[CorpusEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "sample_rate_hz": self.sample_rate_hz,
            "train_vehicles": list(self.train_vehicles),
            "held_out_vehicles": list(self.held_out_vehicles),
            "generators": list(self.generators),
            "entries": [asdict(e) for e in self.entries],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CorpusManifest:
        entries = tuple(
            CorpusEntry(
                entry_id=str(e["entry_id"]),
                split=e["split"],
                vehicle=str(e["vehicle"]),
                generator=e["generator"],
                task_role=e["task_role"],
                seed=int(e["seed"]),
                sample_rate_hz=int(e["sample_rate_hz"]),
                shape=tuple(int(x) for x in e["shape"]),
                relative_path=str(e["relative_path"]),
                sha256=str(e["sha256"]),
            )
            for e in data["entries"]
        )
        return cls(
            version=str(data["version"]),
            sample_rate_hz=int(data["sample_rate_hz"]),
            train_vehicles=tuple(str(v) for v in data["train_vehicles"]),
            held_out_vehicles=tuple(str(v) for v in data["held_out_vehicles"]),
            generators=tuple(data["generators"]),
            entries=entries,
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CorpusManifest:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_vehicle_profile(seed: int, *, use_default_only: bool = False) -> MaterialProfile:
    """Draw a literature-sourced material profile from ``automotive_material_bounds()``."""
    if use_default_only:
        return default_automotive_profile()
    return sample_material_profile(seed, bounds=automotive_material_bounds())


def build_vehicle_corpus(
    output_dir: Path,
    *,
    generators: Sequence[GeneratorName] = ("shoebox_ism", "cpu_ga"),
    train_vehicles: Sequence[str] = TRAIN_VEHICLES,
    held_out_vehicles: Sequence[str] = HELD_OUT_VEHICLES,
    variants_per_vehicle: int = 2,
    sample_rate_hz: int = 16000,
    base_seed: int = 100,
    n_rays: int = 2048,
    ppw: int = 10,
    python_executable: str | Path | None = None,
    pffdtd_root: str | Path | None = None,
    compiled_executable: str | Path | None = None,
    precision: Literal["double", "single"] = "double",
    cuda_device: int | None = None,
    max_branches: int | None = None,
    fmax_hz: int | None = None,
    configs_dir: Path = CONFIGS_DIR,
) -> CorpusManifest:
    """Synthesize matched multi-vehicle HDF5 RIR tensors for each selected generator.

    For every vehicle and variant seed, all generators share the exact same
    transducer coordinates, seated talker mouths, and material draw.
    """
    if set(train_vehicles) & set(held_out_vehicles):
        raise ValueError("train_vehicles and held_out_vehicles must be disjoint")
    if type(variants_per_vehicle) is not int or variants_per_vehicle <= 0:
        raise ValueError("variants_per_vehicle must be a positive integer")
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("base_seed must be a nonnegative integer")
    for gen in generators:
        if gen not in GENERATORS:
            raise ValueError(f"unknown generator {gen!r}; choose from {GENERATORS}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries: list[CorpusEntry] = []

    vehicle_splits: list[tuple[Literal["train", "held_out"], str]] = [
        *[("train", v) for v in train_vehicles],
        *[("held_out", v) for v in held_out_vehicles],
    ]

    for v_idx, (split, vehicle) in enumerate(vehicle_splits):
        spec = load_cabin_spec(configs_dir / "vehicles" / f"{vehicle}.json")
        devices = resolve_transducers(spec)
        speakers = devices.speaker_layout
        mics = devices.mic_array_layout
        assert not isinstance(speakers, str) and not isinstance(mics, str)
        mouths = seat_mouth_poses(spec, occupied_only=False)

        for var in range(variants_per_vehicle):
            seed = base_seed + v_idx * 100 + var
            profile = sample_vehicle_profile(seed, use_default_only=(var == 0))
            table, _ = profile_octave_table(
                profile, tuple(profile.surfaces), sample_rate_hz, out_of_band="clamp"
            )
            mean_alpha = _mean_absorption_from_table(table)

            roles: tuple[
                tuple[Literal["echo_speaker_to_mic", "talker_to_mic"], Sequence[DeviceSpec]], ...
            ] = (
                ("echo_speaker_to_mic", speakers),
                ("talker_to_mic", mouths),
            )
            for gen in generators:
                for role, src_devices in roles:
                    if gen == "shoebox_ism":
                        tensor = shoebox_rir_tensor(
                            spec,
                            sources=src_devices,
                            receivers=mics,
                            sample_rate_hz=sample_rate_hz,
                            seed=seed,
                            absorption=mean_alpha,
                        )
                    elif gen == "cpu_ga":
                        tensor = cpu_ga_rir_tensor(
                            spec,
                            profile=profile,
                            sources=src_devices,
                            receivers=mics,
                            sample_rate_hz=sample_rate_hz,
                            seed=seed,
                            n_rays=n_rays,
                        )
                    else:
                        tensor = cabinrir_hybrid_rir_tensor(
                            spec,
                            profile=profile,
                            sources=src_devices,
                            receivers=mics,
                            sample_rate_hz=sample_rate_hz,
                            seed=seed,
                            ppw=ppw,
                            n_rays=n_rays,
                            python_executable=python_executable,
                            pffdtd_root=pffdtd_root,
                            compiled_executable=compiled_executable,
                            precision=precision,
                            cuda_device=cuda_device,
                            max_branches=max_branches,
                            fmax_hz=fmax_hz,
                        )

                    rel = Path(gen) / split / f"{vehicle}_v{var:02d}_{role}.h5"
                    full = output_dir / rel
                    full.parent.mkdir(parents=True, exist_ok=True)
                    save_hdf5(full, tensor)
                    entries.append(
                        CorpusEntry(
                            entry_id=f"{gen}:{split}:{vehicle}:v{var:02d}:{role}",
                            split=split,
                            vehicle=vehicle,
                            generator=gen,
                            task_role=role,
                            seed=seed,
                            sample_rate_hz=tensor.sample_rate_hz,
                            shape=tuple(int(d) for d in tensor.rirs.shape),
                            relative_path=rel.as_posix(),
                            sha256=file_sha256(full),
                        )
                    )

    manifest = CorpusManifest(
        version="sim2real-corpus.v1",
        sample_rate_hz=sample_rate_hz,
        train_vehicles=tuple(train_vehicles),
        held_out_vehicles=tuple(held_out_vehicles),
        generators=tuple(generators),
        entries=tuple(entries),
    )
    manifest.save(output_dir / "manifest.json")
    return manifest
