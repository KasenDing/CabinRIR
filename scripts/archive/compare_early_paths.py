"""Compare empty and occupied hatchback responses in the 1200–1800 Hz overlap."""

import argparse
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import Air, load_material_profile
from cabinrir.rendering import early_impulses
from cabinrir.solvers.pffdtd_adapter import simulate_wave_band

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SOURCE = (0.785, -0.55, 0.90)
MONITORS = {
    "center": (0.785, 0, 0.90),
    "rear": (1.32, -0.55, 0.90),
    "far": (0.785, 0.55, 0.90),
}
Spectrum = NDArray[np.complex128]


def overlap(samples: NDArray[np.float64], rate: int) -> Spectrum:
    """One source, all monitors. Keep the original clock and full 80 ms window."""
    n = round(rate * 0.080)
    if samples.shape != (1, len(MONITORS), n) or not np.isfinite(samples).all():
        raise ValueError("expected 80 ms of finite samples for each monitor")
    f = np.fft.rfftfreq(n, 1 / rate)
    return np.fft.rfft(samples[0])[:, (1200 <= f) & (f <= 1800)]


def change_db(empty: Spectrum, driver: Spectrum) -> str:
    """Leave the ratio undefined if either spectrum is silent."""
    a, b = np.linalg.norm(empty), np.linalg.norm(driver)
    return f"{20 * np.log10(b / a):+.2f}" if a and b else "silent"


def residual(early: Spectrum, wave: Spectrum) -> str:
    """Relative complex error without delay, level or phase adjustment."""
    norm = np.linalg.norm(wave)
    return f"{np.linalg.norm(early - wave) / norm:.4f}" if norm else "undefined"


def compare(rate: int, trial: Path | None = None) -> str:
    spec = load_cabin_spec(CONFIGS / "vehicles/hatchback.json")
    profile = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")
    air = Air(c0=343.2)
    settings = dict(
        spec=spec,
        profile=profile,
        source_positions=[SOURCE],
        receiver_positions=list(MONITORS.values()),
    )
    grids = {"Cartesian": False, "FCC": True} if trial is not None else {}
    spectra: dict[str, list[Spectrum]] = {"up to 1": [], "up to 2": []}
    counts = []
    for driver in (False, True):
        shell = build_cabin(spec, seats=True, occupants=driver, c0=air.c0)
        early = early_impulses(shell, **settings, air=air, sample_rate_hz=rate, max_order=2)
        counts.append(early.path_counts[0])
        spectra["up to 1"].append(overlap(early.by_order[:, :, :2].sum(axis=2), rate))
        spectra["up to 2"].append(overlap(early.samples, rate))
        if trial is None:
            continue
        for label, fcc in grids.items():
            wave = simulate_wave_band(
                shell,
                **settings,
                python_executable=trial / "env/bin/python",
                pffdtd_root=trial / "pffdtd",
                direction="forward",
                fcc=fcc,
                ppw=8,
            )
            if wave.latency_s != early.latency_s or any(
                lo > 1200 or hi < 1800 for lo, hi in (early.passband_hz, wave.passband_hz)
            ):
                raise ValueError("need matching latency and full overlap coverage")
            spectra.setdefault(label, []).append(overlap(wave.at_rate(rate), rate))

    lines = [
        f"{rate} Hz output, 1200–1800 Hz, driver / empty (dB)",
        "Counts show direct / first / second paths",
        "",
        "| Monitor | Empty | Driver | " + " | ".join(spectra) + " |",
        "| --- | --- | --- |" + " ---: |" * len(spectra),
    ]
    for i, name in enumerate(MONITORS):
        paths = ["/".join(map(str, c[i])) for c in counts]
        levels = [change_db(a[i], b[i]) for a, b in spectra.values()]
        lines.append("| " + " | ".join([name, *paths, *levels]) + " |")

    if grids:
        lines.extend(
            [
                "",
                "Relative complex residual against each wave grid (8 PPW)",
                "",
                "| Grid | Seat | Monitor | up to 1 | up to 2 |",
                "| --- | --- | --- | ---: | ---: |",
            ]
        )
        for label in grids:
            for j, seat in enumerate(("empty", "driver")):
                for i, name in enumerate(MONITORS):
                    wave_ref = spectra[label][j][i]
                    errors = [
                        residual(spectra[key][j][i], wave_ref) for key in ("up to 1", "up to 2")
                    ]
                    lines.append("| " + " | ".join([label, seat, name, *errors]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=int, choices=[16000, 48000], default=16000)
    parser.add_argument("--wave", action="store_true", help="also run the external PFFDTD checkout")
    args = parser.parse_args()
    trial_dir = os.environ.get("CABINRIR_PFFDTD_TRIAL")
    if args.wave and not trial_dir:
        parser.error("set CABINRIR_PFFDTD_TRIAL to the trusted CPU experiment directory")
    print(compare(args.rate, Path(trial_dir) if args.wave else None))
