"""Trace fixed point arrays while sliding seats in the synthetic three-row MPV."""

from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from download_mcvampire import CREDIT, verify_archive

from cabinrir.calibration.mcvampire import iter_responses
from cabinrir.geometry import CabinSpec, load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.solvers._cavity import verify_points
from cabinrir.solvers._specular import trace, trace_pairs
from cabinrir.solvers.pffdtd_adapter import C0

_CONTROLS = {"Row 2 +24 mm": 0.024, "Row 2 +25 mm": 0.025}


def _cases(spec: CabinSpec) -> dict[str, CabinSpec]:
    """Hold row 1, the console and device positions fixed as the other rows slide."""
    layout = spec.interior
    if (
        layout is None
        or layout.row_sizes != (2, 3, 3)
        or layout.row3_x is None
        or np.any(layout.seat_fore_aft_offset)
    ):
        raise ValueError("expected the 2/3/3 MPV with zero seat slides")

    def slide(second: float, third: float) -> CabinSpec:
        offsets = (0.0,) * 2 + (second,) * 3 + (third,) * 3
        return replace(spec, interior=replace(layout, seat_fore_aft_offset=offsets))

    # GM ANC32358.9, nominal H-point X from the front axle in mm.
    second = (2418.0 - 1493.0) / 1000 - (layout.row2_x - layout.row1_x)
    cases = {"Preset": spec}
    for name, x_mm in (("CK10706", 3252.0), ("CK10906", 3302.0)):
        third = (x_mm - 1493.0) / 1000 - (layout.row3_x - layout.row1_x)
        cases[name] = slide(second, third)
    cases.update({name: slide(offset, 0.0) for name, offset in _CONTROLS.items()})
    return cases


def _counts(
    spec: CabinSpec,
    sources: np.ndarray,
    microphones: np.ndarray,
    *,
    occupants: bool,
    direct_only: bool = False,
) -> tuple[float, np.ndarray]:
    """Air volume and forward path counts in source, microphone, order sequence."""
    shell = build_cabin(spec, seats=True, occupants=occupants, seed=19, c0=C0)
    src, rec = verify_points(shell, spec, sources, microphones, C0)
    counts = np.zeros((len(src), len(rec), 1 if direct_only else 3), dtype=int)
    for i, j in np.ndindex(counts.shape[:2]):
        args = (shell.mesh, shell.tags, src[i], rec[j])
        direct, first = trace(*args, direct_only=direct_only)
        counts[i, j, 0] = direct
        if not direct_only:
            counts[i, j, 1:] = len(first), len(trace_pairs(*args))
    return shell.report.volume_m3, counts


def _changes(before: np.ndarray, after: np.ndarray) -> tuple[str, str]:
    """List channels with a new or lost connection, ignoring count changes within a channel."""

    def labels(mask: np.ndarray) -> str:
        return ", ".join(f"S{i + 1}→M{j + 1}" for i, j in np.argwhere(mask)) or "—"

    return labels((before == 0) & (after > 0)), labels((before > 0) & (after == 0))


def row_spacing_report(archive: Path) -> str:
    """Compare both GM spacings with the preset at fixed device and survey positions."""
    verify_archive(archive)
    with ZipFile(archive) as z:
        mouths = [r for r in iter_responses(z) if r.mouth_angle_deg == 0]
    if len(mouths) != 8 or mouths[0].microphones_m.shape != (14, 3):
        raise ValueError("expected eight forward mouths and fourteen microphones")
    spec = load_cabin_spec(Path(__file__).resolve().parents[1] / "configs/vehicles/mpv_3row.json")
    cases = _cases(spec)
    # Fix M1 at the wave placement. Never register again against displaced seats.
    shift = np.array([0.635, -0.420, 1.21])
    devices = resolve_transducers(spec)
    speakers = np.array([p.position_m for p in devices.speaker_layout])
    mics = np.array([p.position_m for p in devices.mic_array_layout])
    if (len(speakers), len(mics)) != (12, 8):
        raise ValueError("expected the 12 × 8 MPV array")
    arrays = [
        ("Occupied", True, speakers, mics),
        (
            "Mouths",
            False,
            np.stack([r.source_m for r in mouths]) + shift,
            mouths[0].microphones_m + shift,
        ),
    ]
    rows = [
        f"Positions derived from In-Car McVAMPIRE V1.0 by {CREDIT}",
        "https://creativecommons.org/licenses/by/4.0/",
        "",
        "The GM cases match longitudinal H-point spacings in 2021 GM drawing ANC32358.9. "
        "The occupied MPV uses its 12 × 8 array. The unoccupied MPV retains the seats "
        "and uses 8 forward mouth positions and 14 microphones "
        f"with M1 at ({shift[0]:.3f}, {shift[1]:.3f}, {shift[2]:.3f}) m.",
        "",
        "Synthetic forward path counts at fixed points. The two row 2 controls trace "
        "direct paths only.",
        "",
        "| Array | Spacing | Air (m³) | Direct | First | Second |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    changes = [
        "Channel changes relative to each preset. Through order 2 means at least one "
        "direct, first-order or second-order path.",
        "",
        "| Array | Spacing | Direct gained | Direct lost | Gained through order 2 | Lost through order 2 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, occupied, sources, receivers in arrays:
        for name, case in cases.items():
            control = name in _CONTROLS
            if occupied and control:
                continue
            volume, counts = _counts(
                case, sources, receivers, occupants=occupied, direct_only=control
            )
            totals = " | ".join(map(str, counts.sum(axis=(0, 1))))
            if control:
                totals += " | n/a | n/a"
            rows.append(f"| {label} | {name} | {volume:.6f} | {totals} |")
            if name == "Preset":
                baseline, previous = volume, counts
                continue
            if not np.isclose(volume, baseline, rtol=0, atol=1e-9):
                raise ValueError("sliding seats changed the air volume")
            direct = _changes(previous[..., 0], counts[..., 0])
            any_path = ("n/a", "n/a") if control else _changes(previous.sum(2), counts.sum(2))
            changes.append(f"| {label} | {name} | " + " | ".join(direct + any_path) + " |")
    return "\n".join(rows + [""] + changes)
