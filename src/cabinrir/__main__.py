"""Command-line interface for CabinRIR."""

import argparse
import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .geometry import CabinSpec, DeviceSpec, load_cabin_spec, resolve_transducers
from .surfaces import SURFACE_TAGS

if TYPE_CHECKING:
    from .materials import Air, MaterialBounds, MaterialProfile
    from .materials._report import SweepReference
    from .materials.library import _MaterialRecords
    from .rendering import SofaPhaseCenter
    from .rendering.sofa import RingAxis
    from .solvers.rir_tensor import RIRTensor


def _build_shell(spec: CabinSpec, args: argparse.Namespace) -> None:
    # Keep validate and --help available with only the standard library.
    try:
        from .geometry.interior import build_cabin
        from .geometry.shell import build_shell
    except ImportError as exc:
        raise ValueError(
            f"could not load geometry dependencies ({exc}). "
            'Install them with python -m pip install -e ".[geometry]"'
        ) from exc

    if args.interior or args.seats or args.occupants:
        shell = build_cabin(
            spec, seed=args.seed, c0=args.c0, seats=args.seats, occupants=args.occupants
        )
        parts = ["dashboard", "console"]
        if spec.interior is not None and spec.interior.a_pillar_depth is not None:
            parts.append("A-pillar trim")
        if spec.interior is not None and spec.interior.b_pillar_depth is not None:
            parts.append("B-pillar trim")
        if spec.interior is not None and spec.interior.rear_pillar_depth is not None:
            parts.append("rear pillar trim")
        if args.seats or args.occupants:
            parts.append("seats")
        if args.occupants:
            parts.append("configured occupancy")
        label = f"{spec.body_class} with {', '.join(parts[:-1])} and {parts[-1]}"
    else:
        shell = build_shell(spec, seed=args.seed, c0=args.c0)
        label = f"Empty {spec.body_class}"
    if args.output:
        shell.export_obj(args.output)
    report = shell.report
    print(f"{label} | {report.triangle_count} triangles | air volume {report.volume_m3:.6f} m³")
    print(
        f"Minimum edge {report.minimum_edge_m:.6f} m | altitude {report.minimum_altitude_m:.6f} m"
    )
    for tag, area in report.area_by_tag_m2.items():
        print(f"  {tag:<18} {area:.6f} m²")


def _device_mics(
    devices: tuple[DeviceSpec, ...], entries: list[list[str]], first: int
) -> tuple[tuple[DeviceSpec, ...], list[dict[str, object]]]:
    """Resolve local offsets in CLI order and retain their physical receiver indices."""
    from .rendering import device_positions

    mics = []
    mapping = []
    for receiver, (raw_index, *xyz) in enumerate(entries, start=first):
        try:
            index = int(raw_index)
            offset = [float(value) for value in xyz]
        except ValueError as exc:
            raise ValueError(
                "--device-mic expects an integer index and three offsets in m"
            ) from exc
        if not 0 <= index < len(devices):
            raise ValueError(
                f"--device-mic index {index} is outside arbitrary_devices (size {len(devices)})"
            )
        device = devices[index]
        try:
            point = device_positions(device, [offset])[0]
        except ValueError as exc:
            raise ValueError(f"--device-mic at receiver index {receiver}: {exc}") from exc
        mics.append(replace(device, position_m=tuple(point.tolist())))
        mapping.append({"receiver_index": receiver, "device_index": index, "offset_m": offset})
    return tuple(mics), mapping


def _sofa_options(command: argparse.ArgumentParser, roles: tuple[str, ...]) -> None:
    for role in roles:
        command.add_argument(
            f"--{role}-sofa",
            action="append",
            nargs=2,
            metavar=("INDEX", "FILE"),
            help=f"SOFA pattern for one zero-based {role} index (repeat for other channels, "
            f"incompatible with --{role}-alpha). Device mics follow built-in receivers.",
        )
        command.add_argument(
            f"--{role}-ring-axis",
            action="append",
            nargs=2,
            metavar=("INDEX", "AXIS"),
            help=f"Local pole for one --{role}-sofa index, x for front or z for up "
            "(default z, requires --sofa-max-angle-deg)",
        )
        command.add_argument(
            f"--{role}-phase-center",
            action="append",
            nargs=5,
            metavar=("INDEX", "DX", "DY", "DZ", "C0"),
            help="Local offset in meters and measurement sound speed in m/s for one "
            f"--{role}-sofa index (requires --sofa-max-angle-deg)",
        )
    command.add_argument(
        "--sofa-max-angle-deg",
        type=float,
        metavar="DEG",
        help="Allow angular interpolation within this limit (0 < DEG < 90). "
        "Default requires exact measured bearings.",
    )


def _sofa_channels(
    args: argparse.Namespace, role: str, count: int
) -> tuple[list[Path | None], list["SofaPhaseCenter | None"], list["RingAxis | None"]]:
    """Expand sparse CLI assignments in physical channel order, including device mics."""
    from .rendering import SofaPhaseCenter

    files: list[Path | None] = [None] * count
    centers: list[SofaPhaseCenter | None] = [None] * count
    axes: list[RingAxis | None] = [None] * count
    for kind, channels in (("sofa", files), ("phase_center", centers), ("ring_axis", axes)):
        option = f"--{role}-{kind.replace('_', '-')}"
        for raw, *values in getattr(args, f"{role}_{kind}") or ():
            try:
                index = int(raw)
            except ValueError as exc:
                raise ValueError(f"{option} expects an integer index") from exc
            if not 0 <= index < count:
                raise ValueError(f"{option} index {index} outside {role} array (size {count})")
            if channels[index] is not None:
                raise ValueError(f"duplicate {option} index {index}")
            if kind == "sofa":
                files[index] = Path(values[0])
            elif kind == "ring_axis":
                if values[0] not in ("x", "z"):
                    raise ValueError(f"{option} index {index} expects x or z")
                axes[index] = values[0]
            else:
                try:
                    dx, dy, dz, c0 = map(float, values)
                    centers[index] = SofaPhaseCenter((dx, dy, dz), c0)
                except ValueError as exc:
                    raise ValueError(f"{option} index {index}: {exc}") from exc
    return files, centers, axes


def _array_profile(path: Path) -> "MaterialProfile":
    from .materials import load_material_profile

    try:
        return load_material_profile(path)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _array_responses(
    spec: CabinSpec,
    profile: "MaterialProfile",
    sources: tuple[DeviceSpec, ...],
    receivers: tuple[DeviceSpec, ...],
    args: argparse.Namespace,
) -> "dict[int, RIRTensor]":
    if args.command == "simulate-rays":
        from .geometry.interior import build_cabin
        from .solvers.pra_adapter import simulate_rir

        files, centers, axes = _sofa_channels(args, "source", len(sources))
        cabin = build_cabin(spec, seats=True, occupants=args.occupants, seed=args.seed)
        poses = [list(s.orientation_deg) for s in sources]
        tensor = simulate_rir(
            cabin.mesh.vertices,
            cabin.mesh.faces,
            cabin.tags,
            profile,
            source_positions=[s.position_m for s in sources],
            receiver_positions=[r.position_m for r in receivers],
            source_orientations_deg=poses,
            source_sofa=files,
            source_phase_centers=centers,
            source_ring_axes=axes,
            sofa_max_angle_deg=args.sofa_max_angle_deg,
            sofa_ray_interpolation=args.sofa_ray_interpolation,
            source_alpha=None if args.source_alpha is None else [args.source_alpha] * len(sources),
            seed=args.seed,
            sample_rate_hz=args.sample_rate,
            n_rays=args.n_rays,
            duration_s=args.duration_s,
            path_duration_s=args.path_duration_s,
            receiver_radius_m=args.receiver_radius_m,
            source_normalization="green",
        )
        # Keep the adapter's mesh and energy table along with the input poses.
        tensor.metadata["cabin_spec"].update(
            configuration=spec.to_dict(), seats=True, occupants=args.occupants
        )
        # Preserve the input angles' JSON representation, including integer degrees.
        tensor.metadata.update(
            source_orientations_deg=poses,
            receiver_orientations_deg=[list(r.orientation_deg) for r in receivers],
        )
        return {args.sample_rate: tensor}

    from .solvers.early_frequencies import DESIGN_BAND_HZ

    settings = dict(
        profile=profile,
        sources=sources,
        receivers=receivers,
        max_order=args.max_order,
        design_band_hz=tuple(args.design_band) if args.design_band else DESIGN_BAND_HZ,
        seed=args.seed,
        seats=True,
        occupants=args.occupants,
    )
    if args.source_alpha is not None:
        settings["source_alpha"] = [args.source_alpha] * len(sources)
    if args.receiver_alpha is not None:
        settings["receiver_alpha"] = [args.receiver_alpha] * len(receivers)
    if args.command == "simulate-hybrid":
        from .rendering import hybrid_rir_tensor, hybrid_rir_tensors

        # Only the explicit command-line argument may select executable code.
        python = args.trial / "env/bin/python"
        checkout = args.trial / "pffdtd"
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"--trial requires an executable interpreter at {python}")
        if not (checkout / "python/fdtd/sim_fdtd.py").is_file():
            raise ValueError(f"--trial requires a PFFDTD checkout at {checkout}")
        settings.update(
            python_executable=python,
            pffdtd_root=checkout,
            direction=args.direction,
            ppw=args.ppw,
            all_angles=args.all_angles,
        )
        if args.wave_band:
            settings["wave_design_band_hz"] = tuple(args.wave_band)
        if args.compiled is not None:
            settings["compiled_executable"] = args.compiled
            settings["precision"] = args.precision
            if args.cuda_device is not None:
                settings["cuda_device"] = args.cuda_device
        elif args.precision != "double" or args.cuda_device is not None:
            settings["precision"] = args.precision
            settings["cuda_device"] = args.cuda_device
        if args.max_branches != 8:
            settings["max_branches"] = args.max_branches
        if args.crossover_hz != 1500:
            settings["crossover_hz"] = args.crossover_hz
        if args.wave_delay_samples != 0.0:
            settings["wave_delay_samples"] = args.wave_delay_samples
        if args.diffuse_tail:
            settings["diffuse_tail"] = True
        if args.diffuse_decay_model != "eyring":
            settings["diffuse_decay_model"] = args.diffuse_decay_model
        if args.diffuse_air_absorption:
            settings["diffuse_air_absorption"] = True
        if args.duration_s != 0.08:
            settings["duration_s"] = args.duration_s
        if args.other_rate_output is not None:
            return hybrid_rir_tensors(spec, **settings)
        return {
            args.sample_rate: hybrid_rir_tensor(spec, sample_rate_hz=args.sample_rate, **settings)
        }

    from .rendering import MaterialPatch, early_rir_tensor

    for role, count in (("source", len(sources)), ("receiver", len(receivers))):
        files, centers, axes = _sofa_channels(args, role, count)
        settings[f"{role}_sofa"] = files
        settings[f"{role}_phase_centers"] = centers
        settings[f"{role}_ring_axes"] = axes
    if args.patch_materials is not None and not args.material_patch:
        raise ValueError("--patch-materials requires --material-patch")
    if args.patch_reaction is not None and not args.material_patch:
        raise ValueError("--patch-reaction requires --material-patch")
    if args.material_patch:
        surface, material, *bounds = args.material_patch
        try:
            x0, y0, z0, x1, y1, z1 = map(float, bounds)
        except ValueError as exc:
            raise ValueError("--material-patch requires two numeric XYZ triples in meters") from exc
        patch_profile = None
        if args.patch_materials is not None:
            from .materials.randomizer import _load_patch_profile

            patch_profile = _load_patch_profile(profile, args.patch_materials, material)
        settings["material_patch"] = MaterialPatch(
            surface,
            material,
            (x0, y0, z0),
            (x1, y1, z1),
            profile=patch_profile,
            reaction=args.patch_reaction,
        )
    tensor = early_rir_tensor(
        spec,
        **settings,
        sample_rate_hz=args.sample_rate,
        path_duration_s=args.path_duration_s,
        sofa_max_angle_deg=args.sofa_max_angle_deg,
        air=_air(args),
        extended_reaction_tags=args.extended_reaction or (),
    )
    return {args.sample_rate: tensor}


def _simulate_array(spec: CabinSpec, args: argparse.Namespace) -> None:
    """Render configured microphones followed by any requested device capsules."""
    outputs = {args.sample_rate: args.output}
    if args.command == "simulate-hybrid" and args.other_rate_output is not None:
        other_rate = 48000 if args.sample_rate == 16000 else 16000
        outputs[other_rate] = args.other_rate_output
    for output in outputs.values():
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"choose a new output file: {output}")
        if not output.parent.is_dir():
            raise ValueError(f"output directory does not exist: {output.parent}")
    if len(outputs) == 2 and args.output.resolve() == args.other_rate_output.resolve():
        raise ValueError("choose distinct paths for --output and --other-rate-output")
    devices = resolve_transducers(spec)
    sources, receivers = devices.speaker_layout, devices.mic_array_layout
    assert isinstance(sources, tuple) and isinstance(receivers, tuple)
    try:
        from .solvers.rir_tensor import save_hdf5

        profile = _array_profile(args.materials)
        extra, mapping = _device_mics(
            devices.arbitrary_devices, args.device_mic or [], len(receivers)
        )
        tensors = _array_responses(spec, profile, sources, receivers + extra, args)
    except ImportError as exc:
        extra_name = "solvers-cpu" if args.command == "simulate-rays" else "rendering"
        raise ValueError(
            f'{exc}. Install with python -m pip install -e ".[geometry,{extra_name}]"'
        ) from exc
    except (ArithmeticError, RuntimeError) as exc:
        raise ValueError(f"response calculation failed with {args.materials}: {exc}") from exc
    for rate, output in outputs.items():
        tensor = tensors[rate]
        if mapping:
            tensor = replace(tensor, metadata={**tensor.metadata, "device_mics": mapping})
        save_hdf5(output, tensor)
        _report_array(tensor, args, output)


def _report_array(tensor: "RIRTensor", args: argparse.Namespace, output: Path) -> None:
    meta = tensor.metadata
    shape = f"{tensor.rirs.shape} at {tensor.sample_rate_hz} Hz"
    if args.command == "simulate-rays":
        pattern = "omnidirectional"
        if "source_sofa_sha256" in meta:
            pattern = f"SOFA sources | 400–6000 Hz | filter delay {meta['latency_samples']} samples"
        elif "source_alpha" in meta:
            pattern = f"source alpha {args.source_alpha:g} | omnidirectional receivers"
        print(f"CPU rays | {shape} | forward | {pattern} | green")
        print(f"{args.n_rays} rays per source | radius {args.receiver_radius_m} m | {output}")
        return

    pairs = [counts for row in meta["path_counts"] for counts in row]
    direct = sum(counts[0] for counts in pairs)
    missing = sum(not any(counts) for counts in pairs)
    delay = f"filter delay {meta['latency_samples']} samples"
    paths = f"Direct paths {direct}/{len(pairs)}"

    def report_surfaces(label: str) -> None:
        surfaces = meta["surface_path_counts"]
        tags = sorted(surfaces) if args.show_surfaces else meta.get("extended_reaction_tags", ())
        for tag in tags:
            touched = sum(any(counts) for row in surfaces[tag] for counts in row)
            print(f"{label} on {tag} | {touched}/{len(pairs)} pairs")

    if args.command == "simulate-early":
        low, high = meta["passband_hz"]
        print(f"Early only | {shape} | {low}–{high} Hz | {delay}")
        print(f"{paths} | No path {missing}/{len(pairs)} | {output}")
        report_surfaces("Visible reflections")
        if "material_patch" in meta:
            patch = meta["material_patch"]
            touched = sum(any(counts) for row in meta["patch_path_counts"] for counts in row)
            origin = " from second profile" if "profile" in patch else ""
            print(
                f"Patch on {patch['surface_tag']} using {patch['material_tag']}{origin} | "
                f"{touched}/{len(pairs)} pairs"
            )
            if "reaction" in patch:
                print(f"Patch reaction | {patch['reaction']}")
            if args.show_surfaces:
                print(
                    f"Exposed {patch['surface_tag']} area | "
                    f"{meta['patch_area_m2']:.9g} m² in patch | "
                    f"{meta['patch_surface_area_m2']:.9g} m² total"
                )
        return

    print(
        f"Experimental hybrid | {shape} | {meta['direction']} | "
        f"Cartesian {meta['wave']['ppw']} PPW | {delay}"
    )
    if args.design_band or args.wave_band:
        wave_low, wave_high = meta["wave"]["passband_hz"]
        early_low, early_high = meta["early"]["passband_hz"]
        print(f"Wave {wave_low}–{wave_high} Hz | Early {early_low}–{early_high} Hz")
    if args.all_angles:
        fits = meta["wave"]["boundary_fits"]
        tag = max(fits, key=lambda name: fits[name]["max_error"])
        print(
            f"Wave boundaries | All angles under local reaction | "
            f"Peak sampled reflection error {fits[tag]['max_error']:.6f} on {tag}"
        )
    print(f"{paths} | No specular path {missing}/{len(pairs)} | {output}")
    if args.show_surfaces:
        report_surfaces("Visible early reflections")
    ratios = [
        (entry["minimum_ratio"], i, j, entry["frequency_hz"])
        for i, row in enumerate(meta["overlap"], 1)
        for j, entry in enumerate(row, 1)
        if entry is not None
    ]
    if ratios:
        ratio, source, mic, hz = min(ratios)
        print(f"Minimum overlap ratio {ratio:.6f} at {hz:g} Hz on S{source}/M{mic}")
    else:
        print("Minimum overlap ratio unavailable")


def _verify_early(args: argparse.Namespace) -> None:
    try:
        from .rendering import verify_early_rir_tensor
        from .solvers.rir_tensor import load_hdf5

        tensor = load_hdf5(args.path)
        verify_early_rir_tensor(tensor, sofa_files=args.sofa)
    except ImportError as exc:
        raise ValueError(
            f'{exc}. Install with python -m pip install -e ".[geometry,rendering]"'
        ) from exc
    print(f"Early replay matched | {tensor.rirs.shape} at {tensor.sample_rate_hz} Hz | {args.path}")


def _render_mics(args: argparse.Namespace) -> None:
    try:
        from .rendering._wav import render_wav
    except ImportError as exc:
        raise ValueError(f'{exc}. Install with python -m pip install -e ".[rendering]"') from exc
    count, frames, rate, peak, reference = render_wav(args.path, args.sources, args.output)
    label = "microphone" if count == 1 else "microphones"
    print(
        f"Rendered {count} {label} | {frames} samples at {rate} Hz | peak {peak:.6g} "
        f"| source normalization {reference} | {args.output}"
    )


def _write_profile(path: Path, data: dict[str, object]) -> None:
    import json

    payload = json.dumps(data, allow_nan=False, sort_keys=True, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def _read_combination_tables(paths: list[Path]) -> dict[tuple[str, ...], list[tuple[float, ...]]]:
    import csv
    from math import isfinite

    tables = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            try:
                fields = tuple(key.strip() for key in next(reader, ()))
                if fields in tables:
                    raise ValueError(f"duplicate combination fields {fields}")
                rows = []
                for row in reader:
                    values = tuple(map(float, row))
                    if len(values) != len(fields) or not all(
                        isfinite(x) and x >= 0 for x in values
                    ):
                        raise ValueError("expected a finite nonnegative number per field")
                    rows.append(values)
                if not rows:
                    raise ValueError("expected a header and at least one combination")
            except (ValueError, csv.Error) as exc:
                raise ValueError(f"{path} line {reader.line_num}: {exc}") from exc
            tables[fields] = rows
    return tables


def _comparison_batch(
    paths: list[Path],
    report: Callable[[int, Path], str],
    labels: Sequence[str] | None = None,
    *,
    heading: str | None = None,
) -> str:
    """Buffer all results so a later failure never leaves a partial success on stdout."""
    rows = [heading] if heading else []
    failed = 0
    for i, path in enumerate(paths):
        label = labels[i] if labels is not None else f"Comparison {i + 1}/{len(paths)}"
        rows.append(f"{label} | {path}")
        try:
            rows.append(report(i, path))
        except (OSError, ValueError) as exc:
            failed += 1
            rows.append(str(exc))
    if failed:
        rows.append(f"{failed} of {len(paths)} comparisons failed.")
        raise ValueError("\n".join(rows))
    return "\n".join(rows)


def _candidate_checks(
    args: argparse.Namespace, bounds: "MaterialBounds", profile_digests: Sequence[str]
) -> str:
    """Pair one measurement with each eligible construction in original input order."""
    paths = args.compare_impedance or args.compare_absorption
    _check_sweep_options(args)
    if not paths:
        if (
            args.response
            or args.air
            or args.air_transport
            or args.max_reflection_error is not None
            or args.candidate_pairs
        ):
            raise ValueError("candidate checks require --compare-impedance or --compare-absorption")
        return ""
    if not args.response or not args.air or args.max_reflection_error is None:
        raise ValueError("candidate checks require --response, --air and --max-reflection-error")
    indices = bounds.profile_indices(args.response)
    if len(paths) != len(indices):
        raise ValueError(
            f"expected one CSV per profile in order, got {len(paths)} for {len(indices)} "
            f"eligible profiles for {args.response}"
        )
    from .materials._acquisitions import read_candidate_pairs
    from .materials._report import response_report

    pairs = (
        read_candidate_pairs(args.candidate_pairs, args.response, len(indices))
        if args.candidate_pairs
        else None
    )
    plane = _sweep_reference(args)

    def report(i: int, path: Path) -> str:
        return response_report(
            bounds.profiles[indices[i]],
            args.response,
            plane,
            frequencies=None,
            sweep=path if args.compare_impedance else None,
            absorption=path if args.compare_absorption else None,
            budget=args.max_reflection_error,
            check_digest=partial(pairs.check, i, profile_digests[indices[i]]) if pairs else None,
        )

    labels = [f"profiles[{i}] {args.profiles[i]}" for i in indices]
    return _comparison_batch(paths, report, labels, heading=pairs.description if pairs else None)


def _export_materials(args: argparse.Namespace) -> None:
    """Write a fixed composition or a seeded draw after checking its grid."""
    from hashlib import sha256

    try:
        from .materials import (
            MaterialBounds,
            MaterialProfile,
            compose_material_profile,
            sample_material_profile,
        )
        from .materials.library import _parse_records
        from .solvers.early_frequencies import frequencies_hz
        from .solvers.energy_bands import octave_centers
    except ImportError as exc:
        raise ValueError(
            f'could not load materials ({exc}). Install with python -m pip install -e ".[materials]"'
        ) from exc

    compose = args.command == "compose-materials"
    if not compose and args.seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    grid = args.frequencies
    if args.design_band:
        grid = frequencies_hz(tuple(args.design_band))
    elif args.ray_rate:
        grid = octave_centers(args.ray_rate)

    profiles = []
    profile_digests = []
    paths = (args.base,) if compose else args.profiles
    for path in paths:
        try:
            payload = path.read_bytes()
            profiles.append(_parse_records(payload, MaterialProfile))
            if not compose and args.candidate_pairs:
                profile_digests.append(sha256(payload).hexdigest())
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    if compose:
        additional = []
        replaced = list(args.zones)
        for path, *zones in args.add_donor:
            if not zones:
                raise ValueError("--add-donor requires a file and at least one zone")
            additional.append((Path(path), zones))
            replaced.extend(zones)
        profile = compose_material_profile(
            profiles[0],
            args.donor,
            zones=args.zones,
            frequencies_hz=grid,
            additional_donors=additional,
        )
        _write_profile(args.output, profile.to_dict())
        print(f"Replaced {', '.join(replaced)} | {len(grid)} frequencies | {args.output}")
        return

    limits = {}
    for field, low, high in args.limit:
        if field in limits:
            raise ValueError(f"duplicate limit for {field}")
        try:
            limits[field] = (float(low), float(high))
        except ValueError as exc:
            raise ValueError(f"expected numeric limits for {field}") from exc
    selections = {}
    for zone, *indices in args.zone_candidates:
        if zone in selections:
            raise ValueError(f"duplicate --zone-candidates for {zone}")
        try:
            selections[zone] = tuple(map(int, indices))
        except ValueError as exc:
            raise ValueError(f"expected integer profile indices for {zone}") from exc
    bounds = MaterialBounds(
        profiles=profiles,
        frequencies_hz=grid,
        limits=limits,
        linked_zones=args.link_zones,
        zone_candidates=selections,
        allowed_combinations=_read_combination_tables(args.allowed_combinations),
    )
    checks = _candidate_checks(args, bounds, profile_digests)
    draw = sample_material_profile(args.seed, bounds=bounds)
    _write_profile(args.output, draw.to_dict())
    if checks:
        print(checks)
    print(f"Seed {args.seed} | {len(profiles)} profiles | {len(grid)} frequencies | {args.output}")


def _air(args: argparse.Namespace) -> "Air":
    """Share the ambient conditions between material checks and early rendering."""
    from .materials import Air

    transport = getattr(args, "air_transport", None)
    if args.air is None:
        if transport is not None:
            raise ValueError("--air-transport requires --air RHO0 C0")
        return Air()
    rho0, c0 = args.air
    if transport is None:
        return Air(rho0=rho0, c0=c0)
    viscosity, prandtl, gamma = transport
    return Air(rho0=rho0, c0=c0, viscosity=viscosity, prandtl=prandtl, gamma=gamma)


def _sweep_reference(args: argparse.Namespace) -> "SweepReference":
    """Use one input convention and one front air path for all files."""
    from .materials._report import SweepReference

    air = _air(args)
    if args.tube_transfer_m is not None:
        if args.front_air_m is not None:
            raise ValueError("--tube-transfer-m already specifies the --front-air-m distance")
        spacing, near = args.tube_transfer_m
        return SweepReference(air, "tube-transfer", front_air_m=near, tube_spacing_m=spacing)
    return SweepReference(air, args.sweep_format, args.front_air_m or 0.0)


def _verify_fitted_profile(path: Path, fitted: "_MaterialRecords") -> None:
    """Compare validated records, independent of JSON formatting and file locations."""
    from .materials.library import _load_donor

    try:
        saved = _load_donor(path, set(fitted.surfaces))
    except ValueError as exc:
        raise ValueError(f"{path}: invalid saved profile ({exc})") from exc

    differences = []
    for section, original, replay in (
        ("surfaces", saved.surfaces, fitted.surfaces),
        ("sources", saved.sources, fitted.sources),
    ):
        for key in sorted(original.keys() | replay.keys()):
            if original.get(key) != replay.get(key):
                differences.append(f"{section}.{key}")
    if differences:
        raise ValueError(f"{path}: fit replay differs at {', '.join(differences)}")


def _fit_impedance(args: argparse.Namespace) -> None:
    """Replace one whole assembly and leave scattering and other boundaries intact."""
    try:
        from .calibration.impedance import fit_impedance
        from .materials import MaterialSource
        from .materials._acquisitions import read_log
        from .materials._measurements import read_probe
        from .materials._report import fit_check_report, plane_tolerance
        from .materials.randomizer import _load_for_surface
    except ImportError as exc:
        raise ValueError(f'{exc}. Install with python -m pip install -e ".[calibration]"') from exc

    if args.output is not None and (args.output.exists() or args.output.is_symlink()):
        raise FileExistsError(f"choose a new output file: {args.output}")
    profile = _load_for_surface(args.path, args.tag)
    if args.source_id in profile.sources:
        raise ValueError(f"source ID {args.source_id!r} already exists")
    source = MaterialSource(kind=args.kind, reference=args.reference, conditions=args.conditions)
    plane = _sweep_reference(args)
    probe_record = ""
    if args.probe_reference is not None:
        if plane.sweep_format != "pressure-velocity":
            raise ValueError("--probe-reference requires --pressure-velocity")
        path, distance, limit = args.probe_reference
        try:
            probe = read_probe(Path(path), plane.air, float(distance))
            probe_record = probe.fit_record(float(limit))
        except ValueError as exc:
            raise ValueError(f"--probe-reference: {exc}") from exc
        plane = replace(plane, probe=probe)
    tolerance = plane_tolerance(args.plane_tolerance_m, all_angles=args.all_angles)
    log = read_log(args.acquisition_log, 1 + len(args.repeat or []))
    primary = plane.read_sweep(args.csv)
    f, digest = primary.grid, primary.digest
    if log:
        log.check(1, digest)
    units = plane.describe()
    scope = (
        "Normal-incidence input. Errors cover all angles assuming local reaction. "
        if args.all_angles
        else ""
    )
    try:
        fit = fit_impedance(
            f,
            primary.impedance,
            air=plane.air,
            max_branches=args.max_branches,
            max_reflection_error=args.max_reflection_error,
            all_angles=args.all_angles,
        )
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{args.csv}: {scope}{exc}") from exc

    checks = ""
    if args.repeat or tolerance:
        try:
            checks = fit_check_report(
                args.repeat or [],
                primary,
                fit.model,
                plane,
                args.max_reflection_error,
                all_angles=fit.all_angles,
                tolerance=tolerance,
                log=log,
            )
        except ValueError as exc:
            stage = "Fit" if tolerance else "Repeat"
            raise ValueError(
                f"{stage} validation failed. Primary CSV SHA-256 {digest}. "
                f"{scope}Peak limit {args.max_reflection_error}.\n{exc}"
            ) from exc
    records = [text for text in (probe_record, log.description if log else "", checks) if text]
    source = replace(
        source,
        frequency_range_hz=fit.model.frequency_range_hz,
        conditions=(
            f"{source.conditions}\nCSV SHA-256 {digest}. {units} "
            f"{scope or 'Normal incidence, '}exp(+jωt), {len(f)} points. "
            f"Air {plane.air.rho0} kg/m³, {plane.air.c0} m/s. "
            f"max_branches={args.max_branches}, max_reflection_error={args.max_reflection_error}. "
            f"Fit error {fit.fit_error}, validation error {fit.validation_error}."
            + "".join(f"\n{record}" for record in records)
        ),
    )
    surface = replace(
        profile.surfaces[args.tag],
        model=fit.model,
        model_source=args.source_id,
        backing_source=None,
    )
    fitted = replace(
        profile,
        sources={**profile.sources, args.source_id: source},
        surfaces={**profile.surfaces, args.tag: surface},
    )
    if args.verify is not None:
        _verify_fitted_profile(args.verify, fitted)
        result = f"Fit replay matched | {args.verify}"
    else:
        _write_profile(args.output, fitted.to_dict())
        result = str(args.output)
    print(f"{args.tag} | Branches {len(fit.model.branches)} | {f[0]}–{f[-1]} Hz | {result}")
    if scope:
        print(scope.rstrip())
    print(f"Fit error {fit.fit_error:.9g} | Validation error {fit.validation_error:.9g}")
    print(units)
    print(f"SHA-256 | {digest}")
    for record in records:
        print(record)


def _compare_sweeps(args: argparse.Namespace) -> None:
    try:
        from .materials._acquisitions import read_log
        from .materials._report import sweep_report
    except ImportError as exc:
        raise ValueError(
            f'could not load materials ({exc}). Install with python -m pip install -e ".[materials]"'
        ) from exc

    if args.absorption:
        for flag, value in (
            (f"--{args.sweep_format}", args.sweep_format),
            ("--tube-transfer-m", args.tube_transfer_m),
            ("--front-air-m", args.front_air_m),
        ):
            if value is not None:
                raise ValueError(f"--absorption cannot be combined with {flag}")
        plane = None
    else:
        plane = _sweep_reference(args)
    log = read_log(args.acquisition_log, len(args.csv))
    print(
        sweep_report(
            args.csv,
            plane,
            args.max_reflection_error,
            all_angles=args.all_angles,
            log=log,
            relative_plane_m=args.relative_plane_m,
        )
    )


def _check_probe(args: argparse.Namespace) -> None:
    try:
        from .materials._measurements import probe_report
    except ImportError as exc:
        raise ValueError(
            f'could not load materials ({exc}). Install with python -m pip install -e ".[materials]"'
        ) from exc

    print(probe_report(args.csv, _air(args), args.distance_m, args.max_deviation))


def _check_scattering(args: argparse.Namespace) -> None:
    try:
        from .materials._scattering import scattering_report
        from .materials.randomizer import _load_for_surface
    except ImportError as exc:
        raise ValueError(
            f'could not load materials ({exc}). Install with python -m pip install -e ".[materials]"'
        ) from exc

    profile = _load_for_surface(args.path, args.tag)
    print(scattering_report(profile, args.tag, args.csv, args.max_specular_error))


def _check_sweep_options(args: argparse.Namespace) -> None:
    if args.compare_impedance is None or args.air is None:
        for flag, used in (
            (f"--{args.sweep_format}", args.sweep_format),
            ("--tube-transfer-m", args.tube_transfer_m),
            ("--front-air-m", args.front_air_m is not None),
        ):
            if used:
                raise ValueError(f"{flag} requires --compare-impedance CSV and --air RHO0 C0")


def _check_response_options(args: argparse.Namespace) -> None:
    """Keep phase-dependent operations exclusive to complex measurements."""
    comparing = args.compare_impedance is not None or args.compare_absorption is not None
    if args.absorption_band:
        if args.response is None or (args.frequencies is None and not args.compare_absorption):
            raise ValueError(
                "--absorption-band requires --response TAG and --frequencies or --compare-absorption"
            )
        if args.max_reflection_error is not None:
            raise ValueError(
                "--max-reflection-error requires pointwise data without --absorption-band"
            )
        if args.gap_range_m is not None:
            raise ValueError("--gap-range-m requires pointwise data without --absorption-band")
    if args.gap_range_m is not None and args.fixed_layers is None:
        raise ValueError("--gap-range-m requires --fixed-layers N")
    if args.response is None and comparing:
        raise ValueError("--compare-impedance and --compare-absorption require --response TAG")
    if args.coefficients and args.frequencies is None and args.ray_rate is None:
        raise ValueError("--coefficients requires --frequencies or --ray-rate")
    if args.air is not None and args.response is None and not args.coefficients:
        raise ValueError("--air requires --response TAG or --coefficients")
    if not comparing:
        if args.fixed_layers is not None and not args.absorption_band:
            raise ValueError(
                "--fixed-layers requires --response TAG and --compare-impedance, "
                "--compare-absorption or --absorption-band"
            )
        if args.gap_range_m is not None:
            raise ValueError("--gap-range-m requires --compare-impedance or --compare-absorption")
        for flag, value in (
            ("--acquisition-log", args.acquisition_log),
            ("--max-reflection-error", args.max_reflection_error),
        ):
            if value is not None:
                raise ValueError(
                    f"{flag} requires --response TAG and --compare-impedance or --compare-absorption"
                )
        if args.response is not None and args.frequencies is None:
            raise ValueError(
                "--response requires --frequencies, --compare-impedance or --compare-absorption"
            )
    if args.all_angles and args.compare_impedance is None:
        raise ValueError("--all-angles requires --response TAG and --compare-impedance CSV")
    _check_sweep_options(args)
    if args.plane_tolerance_m is not None and (args.compare_impedance is None or args.air is None):
        raise ValueError("--plane-tolerance-m requires --compare-impedance CSV and --air RHO0 C0")
    if args.air is None and args.max_reflection_error is not None:
        raise ValueError("--max-reflection-error requires --air RHO0 C0")


def _check_materials(args: argparse.Namespace) -> None:
    """Check the complete library or inspect the response of a single surface."""
    try:
        from .materials import load_material_profile
        from .materials._acquisitions import read_log
        from .materials._report import frequency_limits_report, response_report
        from .materials.library import _frequency_grid, _hz
        from .materials.randomizer import _load_for_surface
        from .solvers.energy_bands import octave_centers
    except ImportError as exc:
        raise ValueError(
            f'could not load materials ({exc}). Install with python -m pip install -e ".[materials]"'
        ) from exc

    _check_response_options(args)
    plane = _sweep_reference(args)
    if args.response is not None:
        records = _load_for_surface(args.path, args.response)
        paths = args.compare_impedance or args.compare_absorption or []
        log = read_log(args.acquisition_log, len(paths))

        def report(index: int, path: Path | None) -> str:
            return response_report(
                records,
                args.response,
                plane,
                args.frequencies,
                path if args.compare_impedance else None,
                absorption=path if args.compare_absorption else None,
                absorption_band=tuple(args.absorption_band) if args.absorption_band else None,
                fixed_layers=args.fixed_layers,
                gap_range_m=tuple(args.gap_range_m) if args.gap_range_m is not None else None,
                all_angles=args.all_angles,
                plane_tolerance_m=args.plane_tolerance_m,
                budget=args.max_reflection_error,
                check_digest=partial(log.check, index + 1) if log else None,
            )

        if not log and len(paths) <= 1:
            print(report(0, paths[0] if paths else None))
            return

        heading = f"Comparison inputs | {log.description}" if log else None
        print(_comparison_batch(paths, report, heading=heading))
        return
    profile = load_material_profile(args.path)
    requested = octave_centers(args.ray_rate) if args.ray_rate else args.frequencies
    grid = [] if requested is None else _frequency_grid(requested).tolist()
    air = plane.air
    coefficients: dict[str, list[str]] = {}
    problems = []
    users: dict[str, list[str]] = {}
    print("Surface | Model source | Backing source | Scattering source")
    for tag, surface in sorted(profile.surfaces.items()):
        print(
            f"{tag} | {surface.model_source} | {surface.backing_source or '—'} "
            f"| {surface.scattering_source}"
        )
        for key in set(surface.source_ids()):
            users.setdefault(key, []).append(tag)
        # Keep equation failures visible even when the citation also excludes this point.
        for hz in grid:
            try:
                alpha = surface.model.absorption([hz], air=air)[0]
                if not 0 <= alpha <= 1:
                    raise ValueError("absorption must be finite and in [0, 1]")
                if args.coefficients:
                    diffuse = surface.diffuse_absorption([hz], air=air)[0]
                    if not 0 <= diffuse <= 1:
                        raise ValueError("diffuse absorption must be finite and in [0, 1]")
                    coefficients.setdefault(tag, []).append(
                        f"{tag} | {_hz(hz)} | {alpha:.9g} | {diffuse:.9g} | {surface.scattering}"
                    )
            except (ArithmeticError, ValueError) as exc:
                problems.append(f"{tag} model at {_hz(hz)} Hz ({exc})")

    print("\nSource | Kind | Declared band (Hz)")
    for key, source in sorted(profile.sources.items()):
        band = "unknown"
        if source.frequency_range_hz is not None:
            low, high = source.frequency_range_hz
            band = f"[{_hz(low)}, {_hz(high)}]"
            outside = [_hz(hz) for hz in grid if not low <= hz <= high]
            if outside and key in users:
                problems.append(
                    f"{', '.join(users[key])} source {key!r} excludes {', '.join(outside)} Hz"
                )
        print(f"{key} | {source.kind} | {band}")

    if problems:
        raise ValueError("Unsupported material bands\n" + "\n".join(problems))
    if args.coefficients:
        from .materials.randomizer import _ZONES

        print(f"\nLocal reaction | {plane.air_description()} | Absorption before scattering")
        print("Zone | Surface | Hz | Normal α | Diffuse α | Scattering s")
        for zone, tags in _ZONES.items():
            for tag in tags:
                for row in coefficients[tag]:
                    print(f"{zone} | {row}")
    if grid:
        print(f"Checked all surfaces at {', '.join(map(_hz, grid))} Hz.")
    else:
        print(f"\n{frequency_limits_report(profile)}")
        print("Profile structure checked. No frequencies requested.")
    print("Unknown bands are unchecked. Verify source conditions and mounting separately.")


class _StoreOnce(argparse.Action):
    """Store ordinary arguments, rejecting a second assignment to an option."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        if option_string is not None:
            # Track explicit uses separately from defaults, including 0 and 16000 Hz.
            seen = vars(namespace).setdefault("_seen_options", set())
            if self.dest in seen:
                raise argparse.ArgumentError(self, "specify this option only once")
            seen.add(self.dest)
        setattr(namespace, self.dest, values)


class _Command(argparse.ArgumentParser):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Only replace the default action. Flags and explicit append/extend lists
        # retain argparse's behavior, including inside mutually exclusive groups.
        self.register("action", None, _StoreOnce)


def _air_options(command: argparse.ArgumentParser, scope: str) -> None:
    command.add_argument(
        "--air",
        nargs=2,
        type=float,
        metavar=("RHO0", "C0"),
        help=f"Density (kg/m³) and sound speed (m/s) for {scope}",
    )
    command.add_argument(
        "--air-transport",
        nargs=3,
        type=float,
        metavar=("VISCOSITY", "PRANDTL", "GAMMA"),
        help="Dynamic viscosity (Pa·s), Prandtl number and heat capacity ratio for JCA and "
        "JCAL (default 1.81e-5 0.71 1.4). Requires --air.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cabinrir",
        epilog="Supply each option with a value once unless its help allows repeats.",
    )
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Command)
    validate = commands.add_parser("validate", help="Check a JSON or YAML cabin specification")
    validate.add_argument("path", type=Path)
    materials = commands.add_parser(
        "check-materials", help="Inspect material sources and frequency coverage (materials extra)"
    )
    materials.add_argument(
        "path", type=Path, help="JSON material profile or, with --response, one complete zone"
    )
    view = materials.add_mutually_exclusive_group()
    view.add_argument(
        "--response",
        choices=sorted(SURFACE_TAGS),
        metavar="TAG",
        help="Inspect one surface before scattering (default normal incidence)",
    )
    materials.add_argument(
        "--absorption-band",
        nargs=2,
        metavar=("WIDTH", "INCIDENCE"),
        help="Sample absorption across each band. Choose octave or third-octave and normal, "
        "diffuse (local), extended-diffuse or local-range (all angles, local reaction). "
        "With local-range, compare intervals to find the minimum angle limit from normal. "
        "With --response TAG, supply the band centers "
        "in Hz through --frequencies or a --compare-absorption CSV.",
    )
    view.add_argument(
        "--coefficients",
        action="store_true",
        help="Show normal and diffuse absorption and scattering for every surface by sampling "
        "zone. Requires --frequencies or --ray-rate.",
    )
    _air_options(materials, "--response or --coefficients (default 1.204 343)")
    scattering = commands.add_parser(
        "check-scattering",
        help="Test one scattering fraction against paired energy measurements (materials extra)",
        description="Check one scattering fraction across random-incidence loss tables "
        "for the same specimen and mounting. Use measured absorption in each row.",
    )
    scattering.add_argument(
        "path", type=Path, metavar="PROFILE", help="JSON material profile or one complete zone"
    )
    scattering.add_argument("tag", choices=sorted(SURFACE_TAGS), metavar="TAG")
    scattering.add_argument(
        "csv",
        type=Path,
        nargs="+",
        metavar="CSV",
        help="One or more headerless files of Hz, total absorption, specular loss",
    )
    scattering.add_argument(
        "--max-specular-error",
        required=True,
        metavar="FRACTION",
        help="Maximum absolute error in specular energy as a fraction of incident energy",
    )
    fit = commands.add_parser(
        "fit-impedance",
        help="Fit a complete assembly or verify a previous fit (calibration extra)",
        description="Fit a passive boundary to normal specific impedance, exp(+jωt). "
        "Keep the existing scattering estimate. Check that it applies to this assembly.",
    )
    sweeps = commands.add_parser(
        "compare-sweeps",
        help="Compare repeat measurements before fitting a boundary (materials extra)",
        description="Bound the common peak reflection error across all normal-incidence "
        "sweeps at one mounting and reference plane. No profile or fitting required.",
    )
    sweeps.add_argument(
        "csv",
        nargs="+",
        type=Path,
        metavar="CSV",
        help="Default is headerless Hz, Re Z, Im Z (Pa·s/m)",
    )
    sweeps.add_argument(
        "--max-reflection-error", type=float, help="Rule out an incompatible common error limit"
    )
    sweeps.add_argument(
        "--all-angles",
        action="store_true",
        help="Also check all runs together at oblique angles assuming local reaction",
    )
    sweeps.add_argument(
        "--relative-plane-m",
        type=float,
        metavar="E",
        help="Test one relative reference-plane shift within ±E metres across all frequencies "
        "of each pair. Normal incidence only. The limit still applies at the reported planes.",
    )
    inputs = sweeps.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--absorption",
        action="store_true",
        help="Check normal absorption intervals with header Hz,alpha_min,alpha_max. "
        "Use instead of --air. No phase, reference-plane correction or angular prediction.",
    )
    probe = commands.add_parser(
        "check-probe",
        help="Check a free-field pressure and velocity reference (materials extra)",
        description="Compare co-located channels with an outgoing monopole in free air. "
        "Use exp(+jωt) and velocity positive away from the source. "
        "C is measured p/u divided by the predicted free-field p/u.",
    )
    probe.add_argument(
        "csv", type=Path, metavar="CSV", help="Headerless Hz, Re p, Im p, Re u, Im u (Pa and m/s)"
    )
    probe.add_argument(
        "--distance-m", type=float, required=True, help="Source-to-probe distance in meters"
    )
    probe.add_argument(
        "--max-deviation", type=float, help="Reject a peak |C - 1| above this dimensionless limit"
    )
    for command in (fit, inputs, probe):
        command.add_argument(
            "--air",
            nargs=2,
            type=float,
            required=command is not inputs,
            metavar=("RHO0", "C0"),
            help="Measurement air density (kg/m³) and sound speed (m/s)",
        )
    for command in (fit, sweeps, materials):
        command.add_argument(
            "--acquisition-log",
            type=Path,
            metavar="CSV",
            help="Check run,specimen,mounting,site,setup,sha256 against every sweep in input "
            "order. Use one row per input file after the header.",
        )
    sample = commands.add_parser(
        "sample-materials", help="Draw one profile from supplied candidates (materials extra)"
    )
    sample.add_argument("profiles", type=Path, nargs="+", help="Ordered JSON material profiles")
    sample.add_argument("--seed", type=int, required=True, help="Nonnegative sampling seed")
    compose = commands.add_parser(
        "compose-materials", help="Replace whole zones from JSON files (materials extra)"
    )
    compose.add_argument("base", type=Path, help="Base JSON material profile")
    compose.add_argument(
        "donor",
        type=Path,
        help="Complete profile or just the selected zones with their own sources",
    )
    compose.add_argument(
        "--zones",
        required=True,
        nargs="+",
        metavar="ZONE",
        help="Take these zones from the donor, including their scattering and sources. "
        "Choose from glass, seats, headliner, carpet, dashboard_trim, door_panel and occupant.",
    )
    compose.add_argument(
        "--add-donor",
        action="append",
        default=[],
        nargs="+",
        metavar=("FILE ZONE", "ZONE"),
        help="Take one or more other zones from FILE. Repeat for additional donors. "
        "Each zone may be assigned only once. The grid applies to the finished profile.",
    )
    for command in (compose, sample):
        command.add_argument("--output", type=Path, required=True, help="New JSON material profile")
    for parser_with_sweep in (materials, fit, sweeps, sample):
        formats = parser_with_sweep.add_mutually_exclusive_group()
        formats.add_argument(
            "--normalized",
            dest="sweep_format",
            action="store_const",
            const="normalized",
            help="Read all impedance CSVs as Z/(ρ₀c₀) using explicit --air. Default is Z in Pa·s/m.",
        )
        formats.add_argument(
            "--reflection",
            dest="sweep_format",
            action="store_const",
            const="reflection",
            help="Read all CSVs as Hz, Re R, Im R for complex pressure reflection (|R| < 1). "
            "Requires --air.",
        )
        formats.add_argument(
            "--pressure-velocity",
            dest="sweep_format",
            action="store_const",
            const="pressure-velocity",
            help="Read all CSVs as Hz, Re p, Im p, Re u, Im u for simultaneous pressure (Pa) "
            "and normal particle velocity into the material (m/s). Requires --air.",
        )
        formats.add_argument(
            "--tube-transfer-m",
            type=float,
            nargs=2,
            metavar=("SPACING", "NEAR"),
            help="Read Hz, Re H, Im H for calibrated H = p_near/p_far. Give microphone spacing "
            "and near distance to specimen in metres. Use 0.05 < f*spacing/c0 < 0.4. "
            "Requires --air and replaces --front-air-m.",
        )
        parser_with_sweep.add_argument(
            "--front-air-m",
            type=float,
            metavar="D",
            help="Remove D metres of lossless air between the CSV reference plane and specimen "
            "face for all sweeps. Requires --air. Default is the specimen face.",
        )
    fit.add_argument(
        "path", type=Path, metavar="PROFILE", help="Base JSON material profile or one complete zone"
    )
    fit.add_argument("tag", choices=sorted(SURFACE_TAGS), metavar="TAG", help="Surface to replace")
    fit.add_argument(
        "csv", type=Path, metavar="CSV", help="Headerless Hz, Re Z, Im Z (default Pa·s/m)"
    )
    fit.add_argument(
        "--probe-reference",
        nargs=3,
        metavar=("CSV", "DISTANCE_M", "MAX_DEVIATION"),
        help="With --pressure-velocity, require an independent free-field CSV covering all "
        "sweep frequencies. Give source-to-probe distance in meters and a limit on |C - 1|. "
        "Check the reference without correcting the channels.",
    )
    fit.add_argument(
        "--repeat",
        type=Path,
        action="append",
        metavar="CSV",
        help="Check another run at the same frequencies, air, reference plane and mounting. "
        "Repeat for each run. Only the primary CSV is fitted. All repeats must pass.",
    )
    fit.add_argument("--source-id", required=True, help="Unused source ID in the new profile")
    fit.add_argument("--kind", required=True, choices=("measurement", "literature", "illustrative"))
    fit.add_argument("--reference", required=True, help="Record ID or publication and locator")
    fit.add_argument("--conditions", required=True, help="Specimen, method, mounting and backing")
    fit.add_argument(
        "--max-reflection-error", type=float, required=True, help="Absolute complex error budget"
    )
    fit.add_argument(
        "--all-angles",
        action="store_true",
        help="Check the fit, withheld rows and every repeat over all incidence angles "
        "assuming local reaction. Input sweeps remain at normal incidence.",
    )
    fit.add_argument(
        "--plane-tolerance-m",
        type=float,
        metavar="E",
        help="Before export, check the frozen fit over ±E metres of residual reference-plane "
        "error on every primary and repeat row. Normal incidence only.",
    )
    fit.add_argument("--max-branches", type=int, default=8, help="Branch limit, 1–12 (default 8)")
    destination = fit.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="New JSON file with the same surfaces")
    destination.add_argument(
        "--verify",
        type=Path,
        metavar="PROFILE",
        help="Replay the fit and check every saved surface and source without writing a file",
    )
    sample.add_argument(
        "--link-zones",
        nargs="+",
        action="append",
        default=[],
        metavar="ZONE",
        help="Take two or more zones from the same candidate. Choose from glass, seats, "
        "headliner, carpet, dashboard_trim, door_panel and occupant. Repeat for disjoint groups.",
    )
    sample.add_argument(
        "--zone-candidates",
        nargs="+",
        action="append",
        default=[],
        metavar="ITEM",
        help="Restrict a zone or linked group to zero-based input indices, e.g. "
        "--zone-candidates carpet 0 2. Repeat for other zones. Input order is preserved.",
    )
    sample.add_argument(
        "--limit",
        nargs=3,
        action="append",
        default=[],
        metavar=("FIELD", "LOW", "HIGH"),
        help="SI limits for every eligible candidate, e.g. seat_fabric.model.thickness 0.04 0.08. "
        "Repeat for other fields.",
    )
    sample.add_argument(
        "--allowed-combinations",
        type=Path,
        action="append",
        default=[],
        metavar="CSV",
        help="Require every eligible candidate to match an exact SI row. Header names two or more "
        "fields drawn together, using --limit paths. Repeat for other field groups.",
    )
    sample.add_argument(
        "--response",
        choices=sorted(SURFACE_TAGS),
        metavar="TAG",
        help="Check one normal-incidence CSV per eligible profile for this surface in input order",
    )
    _air_options(sample, "candidate measurements only")
    sample.add_argument(
        "--candidate-pairs",
        type=Path,
        metavar="CSV",
        help="Verify tag,profile_sha256,sweep_sha256 for each eligible profile and its "
        "comparison CSV in input order before sampling.",
    )
    sample.add_argument(
        "--max-reflection-error",
        type=float,
        metavar="B",
        help="Reject the entire set if a candidate exceeds this peak reflection error. "
        "Absorption alone tests only a lower bound.",
    )
    comparisons = sample.add_mutually_exclusive_group()
    for option, description in (
        ("--compare-impedance", "Complex sweeps (default Hz, Re Z, Im Z in Pa·s/m)."),
        ("--compare-absorption", "Normal absorption intervals with header Hz,alpha_min,alpha_max."),
    ):
        comparisons.add_argument(
            option,
            type=Path,
            action="append",
            metavar="CSV",
            help=f"{description} Repeat once per eligible profile in input order. "
            "Requires --response, --air and --max-reflection-error.",
        )
    export_grids = [cmd.add_mutually_exclusive_group(required=True) for cmd in (sample, compose)]
    check_grid = materials.add_mutually_exclusive_group()
    materials.add_argument(
        "--max-reflection-error",
        type=float,
        metavar="B",
        help="Require --air and reject the saved model if peak complex reflection error "
        "exceeds B. Absorption alone tests only a lower bound.",
    )
    materials.add_argument(
        "--all-angles",
        action="store_true",
        help="With --compare-impedance, check the peak over all angles assuming local reaction. "
        "The input sweep remains at normal incidence.",
    )
    materials.add_argument(
        "--plane-tolerance-m",
        type=float,
        metavar="E",
        help="Check the saved model over ±E metres of residual reference-plane error after "
        "any front-air correction. Bound the best peak for one shift and apply the limit to "
        "the worst peak. With --fixed-layers also bound the best peak over passive backings. "
        "Requires --compare-impedance and --air. Normal incidence only.",
    )
    materials.add_argument(
        "--fixed-layers",
        type=int,
        metavar="N",
        help="Allow any passive load behind the first N layers. Count a stationary resistive "
        "facing first if present, then porous layers, internal air and sheets. "
        "Bound absorption with --absorption-band or reflection errors with a sweep. "
        "Complex sweeps also test a lossless air gap against a rigid wall.",
    )
    materials.add_argument(
        "--gap-range-m",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="With --fixed-layers, check one rigid-backed air gap across all frequencies "
        "at the nominal plane. Give the inclusive depth range in metres. The limit still applies "
        "to the saved model.",
    )
    check_grid.add_argument(
        "--compare-impedance",
        type=Path,
        action="append",
        metavar="CSV",
        help="Compare --response with rows of Hz, resistance and reactance (default Pa·s/m). "
        "Repeat to check each file with the same settings.",
    )
    check_grid.add_argument(
        "--compare-absorption",
        type=Path,
        action="append",
        metavar="CSV",
        help="Check normal absorption intervals at individual frequencies or use "
        "--absorption-band to compare band readings with sampled absorption ranges. "
        "Requires the header Hz,alpha_min,alpha_max. Repeat for more files. No phase or fitting.",
    )
    for grid in (check_grid, *export_grids):
        grid.add_argument(
            "--frequencies",
            nargs="+",
            action="extend",
            type=float,
            metavar="HZ",
            help="Check these frequencies in Hz. Repeat to append more points in order.",
        )
        grid.add_argument(
            "--ray-rate",
            type=int,
            choices=(16000, 48000),
            help="Check native CPU ray centers at one sample rate in Hz (specify once)",
        )
    for grid in export_grids:
        grid.add_argument(
            "--design-band",
            type=int,
            nargs=2,
            metavar=("LOW", "HIGH"),
            help="Check each integer Hz of one early design interval including transitions "
            "(specify once)",
        )
    build = commands.add_parser("build-shell", help="Build and verify a cabin on CPU")
    build.add_argument("path", type=Path)
    build.add_argument(
        "--interior",
        action="store_true",
        help="Include dashboard, console and any configured pillar trim (requires interior)",
    )
    build.add_argument(
        "--seats",
        action="store_true",
        help="Include separate seats without occupants (implies --interior)",
    )
    build.add_argument(
        "--occupants",
        action="store_true",
        help="Fit torsos and heads according to the occupancy mask (implies --seats)",
    )
    build.add_argument("--seed", type=int, default=0, help="Reproducibility seed (default 0)")
    build.add_argument("--c0", type=float, default=343.0, help="Sound speed in m/s (default 343)")
    build.add_argument("--output", type=Path, help="Write a new grouped .obj file")
    early = commands.add_parser(
        "simulate-early",
        help="Write early array responses to HDF5 (geometry and rendering extras)",
        description="Simulate speakers and microphones with seats installed. "
        "All points are omnidirectional by default. "
        "Early sound only, without low-frequency modes or a diffuse tail.",
    )
    _air_options(early, "the cabin and early paths (default 1.204 343)")
    _sofa_options(early, ("source", "receiver"))
    hybrid = commands.add_parser(
        "simulate-hybrid",
        help="Write experimental hybrid responses with an external CPU trial",
        description="Combine wave and specular pressure at 1500 Hz. "
        "Set first-order directivity on either or both sides (omnidirectional by default). "
        "Both passbands must cover 1200–1800 Hz. "
        "Seats are installed. Requires geometry and rendering extras and a trusted CPU trial.",
    )
    rays = commands.add_parser(
        "simulate-rays",
        help="Write CPU ray array responses to HDF5 (geometry and solvers-cpu extras)",
        description="Trace forward from the configured speakers with seats installed. "
        "First-order or SOFA sources, omnidirectional receivers, 1/(4πr) on axis, default 120 ms capture. "
        "Using SOFA gives every channel a 400–6000 Hz passband and 15 ms filter delay. "
        "Exposed materials must cover every native octave center.",
    )
    _sofa_options(rays, ("source",))
    rays.add_argument(
        "--sofa-ray-interpolation",
        choices=("pressure", "magnitude"),
        default="pressure",
        help="Interpolate complex pressure (default) or magnitude before squaring for reflected "
        "SOFA rays. Magnitude requires --sofa-max-angle-deg. Direct pressure keeps phase.",
    )
    for command in (early, rays):
        command.add_argument(
            "--path-duration-s",
            type=float,
            default=0.08,
            help="Filtered pressure record from drive start in seconds (default 0.08, below 0.5). "
            "For rays this applies to direct sound with SOFA sources only.",
        )
    rays.add_argument(
        "--duration-s",
        type=float,
        default=0.12,
        help="Total ray capture in seconds (default 0.12). Must cover the SOFA direct record.",
    )
    rays.add_argument(
        "--n-rays", type=int, default=8192, help="Rays per source (default %(default)s)"
    )
    rays.add_argument(
        "--receiver-radius-m",
        type=float,
        default=0.03,
        help="Collection radius in meters, within each microphone's clearance (default %(default)s)",
    )
    for command in (early, hybrid, rays):
        command.add_argument(
            "path", type=Path, help="Vehicle configuration with an interior and array"
        )
        command.add_argument("--materials", type=Path, required=True, help="JSON material profile")
        command.add_argument(
            "--device-mic",
            action="append",
            nargs=4,
            metavar=("INDEX", "DX", "DY", "DZ"),
            help="Append a microphone at a local XYZ offset in meters from a zero-based "
            "arbitrary_devices index (repeat in channel order)",
        )
        command.add_argument("--output", type=Path, required=True, help="New HDF5 file")
        command.add_argument("--seed", type=int, required=True, help="Reproducibility seed")
        command.add_argument(
            "--occupants", action="store_true", help="Apply the configured occupancy mask"
        )
        command.add_argument(
            "--sample-rate",
            type=int,
            choices=(16000, 48000),
            default=16000,
            help="Hz (default 16000)",
        )
        command.add_argument(
            "--source-alpha",
            type=float,
            metavar="ALPHA",
            help="First-order pressure weight for all speakers "
            "(0 dipole, 0.5 cardioid, 1 omnidirectional)",
        )
    for command in (early, hybrid):
        command.add_argument(
            "--show-surfaces",
            action="store_true",
            help="Count pairs with visible early reflections per material"
            + (" and show patch areas in m²" if command is early else " (excludes wave response)"),
        )
        command.add_argument(
            "--max-order",
            type=int,
            choices=(0, 1, 2, 3),
            default=1 if command is early else 2,
            help="Maximum early reflection order (0 for direct only, default %(default)s)",
        )
        command.add_argument(
            "--design-band",
            type=int,
            nargs=2,
            metavar=("LOW", "HIGH"),
            help="Early frequency limits in Hz including transitions (specify once, default 200 7000)",
        )
        command.add_argument(
            "--receiver-alpha",
            type=float,
            metavar="ALPHA",
            help="First-order pressure weight for all microphones including device mics "
            "(0 dipole, 0.5 cardioid, 1 omnidirectional)",
        )
    hybrid.add_argument(
        "--trial",
        type=Path,
        required=True,
        help="Trusted CPU trial directory containing env/bin/python and pffdtd",
    )
    hybrid.add_argument(
        "--other-rate-output",
        type=Path,
        metavar="HDF5",
        help="Also write the other rate (16000 or 48000 Hz) from the same wave solve",
    )
    hybrid.add_argument(
        "--wave-band",
        type=int,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="Wave fit and drive limits in Hz including transitions "
        "(LOW from 200 to 1000, HIGH 2000, default 200 2000)",
    )
    hybrid.add_argument(
        "--ppw",
        type=int,
        choices=(8, 10, 12),
        default=10,
        help="Cartesian points per wavelength at 2 kHz (default 10)",
    )
    hybrid.add_argument(
        "--all-angles",
        action="store_true",
        help="Check wave boundary fits over all incidence angles assuming local reaction "
        "(default normal incidence). Early reflections are unchanged.",
    )
    hybrid.add_argument(
        "--direction",
        choices=("auto", "forward", "reciprocal"),
        default="auto",
        help="Excitation order (default auto uses the smaller group after counting "
        "seven probes per device on each side with directivity)",
    )
    hybrid.add_argument(
        "--compiled",
        type=Path,
        metavar="EXE",
        help="Optional trusted compiled PFFDTD CUDA/C executable (e.g. fdtd_main_gpu_double.x)",
    )
    hybrid.add_argument(
        "--precision",
        choices=("double", "single"),
        default="double",
        help="Precision mode for --compiled (default double)",
    )
    hybrid.add_argument(
        "--cuda-device",
        type=str,
        metavar="ID",
        help="Optional CUDA_VISIBLE_DEVICES ID(s) for --compiled (e.g. 2)",
    )
    hybrid.add_argument(
        "--max-branches",
        type=int,
        default=8,
        help="Maximum passive DEF branches per surface, 1–12 (default 8; use 11 for 11-band fits)",
    )
    hybrid.add_argument(
        "--crossover-hz",
        type=float,
        default=1500,
        help="Hybrid crossover frequency in Hz within 1500–4000 (default 1500)",
    )
    hybrid.add_argument(
        "--wave-delay-samples",
        type=float,
        default=0.0,
        help="Optional common sub-sample wave delay correction in samples (default 0)",
    )
    hybrid.add_argument(
        "--diffuse-tail",
        action="store_true",
        help="Add a deterministic seeded octave-band diffuse tail to the high-frequency branch",
    )
    hybrid.add_argument(
        "--diffuse-decay-model",
        choices=("eyring", "two_zone"),
        default="eyring",
        help="Diffuse decay model: uniform Eyring (default) or coupled two-zone upper/lower cabin",
    )
    hybrid.add_argument(
        "--diffuse-air-absorption",
        action="store_true",
        help="Include ISO 9613-1 atmospheric air attenuation in the octave-band diffuse tail",
    )
    hybrid.add_argument(
        "--duration-s",
        type=float,
        default=0.08,
        help="Hybrid pressure record duration in seconds from drive start (0.08 to <0.5, default 0.08)",
    )
    early.add_argument(
        "--material-patch",
        nargs=8,
        metavar=("SURFACE", "MATERIAL", "XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        help="Use MATERIAL at hits on SURFACE inside one cabin-frame box in meters",
    )
    early.add_argument(
        "--patch-materials",
        type=Path,
        metavar="JSON",
        help="Read MATERIAL for --material-patch from a second profile or its complete zone. "
        "Allows the same tag inside and outside the box.",
    )
    early.add_argument(
        "--patch-reaction",
        choices=("local", "extended"),
        help="Override the material tag's reaction only at hits inside --material-patch",
    )
    early.add_argument(
        "--extended-reaction",
        action="append",
        metavar="TAG",
        help="Use oblique waves for porous layers, single or double panels and thin plates (repeat per tag)",
    )
    verify = commands.add_parser(
        "verify-early", help="Recompute a saved early array and check every sample"
    )
    verify.add_argument("path", type=Path, help="Early HDF5 RIR tensor")
    verify.add_argument(
        "--sofa",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="Original directivity file, matched by checksum (repeat for each distinct file)",
    )
    render = commands.add_parser(
        "render-mics",
        help="Render synchronized WAV sources through an HDF5 array (rendering extra)",
    )
    render.add_argument("path", type=Path, help="HDF5 RIR tensor")
    render.add_argument("sources", type=Path, help="One WAV channel per source at the tensor rate")
    render.add_argument("--output", type=Path, required=True, help="New float32 microphone WAV")
    args = parser.parse_args()

    try:
        if args.command == "verify-early":
            _verify_early(args)
            return
        if args.command == "render-mics":
            _render_mics(args)
            return
        if args.command == "fit-impedance":
            _fit_impedance(args)
            return
        if args.command == "compare-sweeps":
            _compare_sweeps(args)
            return
        if args.command == "check-probe":
            _check_probe(args)
            return
        if args.command in ("sample-materials", "compose-materials"):
            _export_materials(args)
            return
        if args.command == "check-materials":
            _check_materials(args)
            return
        if args.command == "check-scattering":
            _check_scattering(args)
            return
        spec = load_cabin_spec(args.path)
        if args.command in ("simulate-early", "simulate-hybrid", "simulate-rays"):
            _simulate_array(spec, args)
            return
        if args.command == "build-shell":
            _build_shell(spec, args)
            return
        size = spec.minimum_feature_size_m()
    except OSError as exc:
        commands.choices[args.command].error(str(exc))
    except ValueError as exc:
        context = f"{args.path}: " if hasattr(args, "path") else ""
        commands.choices[args.command].error(f"{context}{exc}")

    subject = "envelope" if spec.interior is None and spec.transducers is None else "configuration"
    print(
        f"Valid {spec.body_class} {subject} | {spec.target_transition_hz:g} Hz | "
        f"minimum feature size {size:.4g} m"
    )


if __name__ == "__main__":
    main()
