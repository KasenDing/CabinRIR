"""Compare six carpet mountings in the occupied hatchback with geometry and rendering."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Spectrum = NDArray[np.complex128]

GAPS = (0.0, 0.030)
SEED = 19


def passband(samples: NDArray[np.float32], rate: int) -> Spectrum:
    """Use the full 80 ms digital response with no level, phase or delay adjustment."""
    import numpy as np

    n = round(rate * 0.080)
    if samples.shape[-1] != n:
        raise ValueError("expected 80 ms records")
    f = np.fft.rfftfreq(n, 1 / rate)
    return np.fft.rfft(samples.astype(np.float64))[..., (1700 <= f) & (f <= 3800)]


def difference(x: Spectrum, y: Spectrum, touched: NDArray[np.bool_]) -> float:
    """Check the affected pairs, then take one relative norm across the entire array."""
    import numpy as np

    if not np.array_equal(np.any(x != y, axis=-1), touched):
        raise ValueError("changed channels disagree with the carpet reflections")
    norm = np.linalg.norm(x)
    if not norm:
        raise ValueError("silent reference array")
    return float(np.linalg.norm(y - x) / norm)


def compare(rate: int) -> str:
    import numpy as np

    from cabinrir.geometry import load_cabin_spec, resolve_transducers
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.materials import load_material_profile
    from cabinrir.rendering import directional_impulses, early_response
    from scripts.check_material_evidence import CARPETS, EXAMPLE, carpet_bounds, seat_cutouts

    spec = load_cabin_spec(EXAMPLE.parents[1] / "vehicles/hatchback.json")
    devices = resolve_transducers(spec)
    sources, mics = devices.speaker_layout, devices.mic_array_layout
    if not isinstance(sources, tuple) or not isinstance(mics, tuple):
        raise ValueError("expected resolved device poses")
    shell = build_cabin(spec, seed=SEED, seats=True, occupants=True)
    base = seat_cutouts(load_material_profile(EXAMPLE))
    names = [name for name, _ in CARPETS]
    cases = {
        (name, gap): profile
        for gap in GAPS
        for name, profile in zip(names, carpet_bounds(base, gap).profiles, strict=True)
    }

    # A single frequency suffices to identify the reflection tags on the common mesh.
    counts = np.zeros((len(sources), len(mics), 3), dtype=int)
    touched = np.zeros(counts.shape[:2], dtype=bool)
    sequences: Counter[tuple[str, ...]] = Counter()
    for i, source in enumerate(sources):
        for j, mic in enumerate(mics):
            trace = early_response(
                shell,
                spec=spec,
                profile=cases[names[0], GAPS[0]],
                source=source,
                receiver=mic,
                frequencies_hz=[2000],
                max_order=2,
            )
            for path in trace.paths:
                tags = tuple(hit.tag for hit in path.reflections)
                counts[i, j, len(tags)] += 1
                if "carpet" in tags:
                    sequences[tags] += 1
                    touched[i, j] = True
    if not sequences or any(len(tags) != 2 for tags in sequences):
        raise ValueError("expected carpet reflections only at second order")

    first = None
    spectra = {}
    for key, profile in cases.items():
        response = directional_impulses(
            shell,
            spec=spec,
            sources=sources,
            receivers=mics,
            profile=profile,
            design_band_hz=(1500, 4000),
            sample_rate_hz=rate,
            max_order=2,
        )
        if not np.array_equal(counts, response.path_counts):
            raise ValueError("path counts changed between the trace and array simulation")
        control = response.by_order[:, :, :2]
        if first is None:
            first = control
        if not np.array_equal(first, control):
            raise ValueError("direct or first-order responses changed")
        if response.passband_hz != (1700, 3800):
            raise ValueError("unexpected usable band")
        # Match early_rir_tensor's stored precision after summing all orders.
        spectra[key] = passband(response.samples.astype(np.float32), rate)

    channels = ", ".join(f"S{i + 1}M{j + 1}" for i, j in np.argwhere(touched))
    lines = [
        f"{rate} Hz output, 1700–3800 Hz, direct and first-order responses unchanged",
        "Direct / first / second paths  " + " / ".join(map(str, counts.sum(axis=(0, 1)))),
        "Carpet reflections  " + ", ".join(f"{n} {' → '.join(t)}" for t, n in sequences.items()),
        f"Changed channels  {channels}",
        "",
        "| Reference X | Variant Y | ‖Y − X‖₂ / ‖X‖₂ |",
        "| --- | --- | ---: |",
    ]
    pairs = [((name, GAPS[0]), (name, GAPS[1])) for name in names]
    pairs += [((names[0], gap), (name, gap)) for gap in GAPS for name in names[1:]]
    for x, y in pairs:
        delta = difference(spectra[x], spectra[y], touched)
        lines.append(f"| {x[0]} {x[1]:.3f} m | {y[0]} {y[1]:.3f} m | {delta:.5f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=int, choices=(16000, 48000), default=16000)
    args = parser.parse_args()
    if not __package__:
        # Direct file execution puts only scripts/archive on the search path.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    print(compare(args.rate))
