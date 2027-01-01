"""Inspect the occupied hatchback S4/M1 dip without changing the emission clock."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from cabinrir.rendering import EarlyBandResponse
    from cabinrir.solvers.pffdtd_adapter import WaveBandResponse

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
RATE = 48000


def simulate(trial: Path, ppw: int) -> tuple[WaveBandResponse, WaveBandResponse, EarlyBandResponse]:
    """Use the same mesh, profile, source and microphone for both excitation orders."""
    from cabinrir.geometry import load_cabin_spec, resolve_transducers
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.materials import Air, load_material_profile
    from cabinrir.rendering import directional_impulses
    from cabinrir.solvers.pffdtd_adapter import C0, simulate_wave_band

    spec = load_cabin_spec(CONFIGS / "vehicles/hatchback.json")
    devices = resolve_transducers(spec)
    assert isinstance(devices.speaker_layout, tuple)
    assert isinstance(devices.mic_array_layout, tuple)
    source, mic = devices.speaker_layout[3], devices.mic_array_layout[0]
    shell = build_cabin(spec, occupants=True, c0=C0, seed=19)
    profile = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")
    # The full array excites the two microphones. Keep that order for the path sum.
    early = directional_impulses(
        shell,
        spec=spec,
        profile=profile,
        air=Air(c0=C0),
        sources=[mic],
        receivers=[source],
        sample_rate_hz=RATE,
        max_order=3,
    )
    counts = early.path_counts.tolist()
    if counts != [[[1, 2, 7, 12]]]:
        raise ValueError(f"expected S4/M1 path counts [1, 2, 7, 12] for orders 0–3, got {counts}")
    settings = dict(
        spec=spec,
        profile=profile,
        source_positions=[source.position_m],
        receiver_positions=[mic.position_m],
        ppw=ppw,
        fcc=False,
        python_executable=trial / "env/bin/python",
        pffdtd_root=trial / "pffdtd",
    )
    reverse = simulate_wave_band(shell, direction="reciprocal", **settings)
    forward = simulate_wave_band(shell, direction="forward", **settings)
    return reverse, forward, early


def components(wave: np.ndarray, early: EarlyBandResponse) -> np.ndarray:
    """Return complex wave and order 0/1/2/3 pressures on the 1200–1800 Hz grid."""
    import numpy as np

    from cabinrir.solvers.crossover import combine_bands, crossover_filters

    if (
        wave.shape != (1, 1, 3840)
        or early.by_order.shape != (1, 1, 4, 3840)
        or early.sample_rate_hz != RATE
        or early.latency_s != 0.015
    ):
        raise ValueError("expected one 80 ms path at 48 kHz with orders 0–3 and 15 ms delay")
    combined, latency = combine_bands(
        wave, early.samples, sample_rate_hz=RATE, crossover_hz=1500, wave_delay_samples=0
    )
    low, high = crossover_filters(sample_rate_hz=RATE, crossover_hz=1500)
    terms = [np.convolve(wave[0, 0], low)]
    terms.extend(np.convolve(order, high) for order in early.by_order[0, 0])
    if latency != 384 or not np.allclose(
        np.sum(terms, axis=0), combined[0, 0], rtol=1e-12, atol=1e-14
    ):
        raise ValueError("order sum or crossover clock disagrees with hybrid rendering")
    return np.fft.rfft(terms, n=RATE)[:, 1200:1801]


def report(ppw: int, terms: np.ndarray) -> None:
    """Hold the comparison frequency fixed even when the minimum moves."""
    import numpy as np

    index = 1524 - 1200
    wave = terms[0]
    print(f"{ppw} PPW, 1524 Hz, complex pressure (1/m) relative to the digital drive")
    names = ("Wave", "Direct", "First", "Second", "Third")
    for name, value in zip(names, terms[:, index], strict=True):
        print(f"{name} {value:.8f}")
    print("Max order | Wave | Early | Early − wave (deg) | Sum | Ratio | Min ratio | Hz")
    for order, early in enumerate(np.cumsum(terms[1:], axis=0)):
        active = (abs(wave) > 0) & (abs(early) > 0)
        if not active[index]:
            raise ValueError("both filtered branches must be active at 1524 Hz")
        magnitude = abs(wave + early)
        ratio = np.full_like(magnitude, np.inf)
        ratio[active] = magnitude[active] / (abs(wave[active]) + abs(early[active]))
        minimum = int(ratio.argmin())
        phase = np.angle(early[index] * wave[index].conjugate(), deg=True)
        print(
            f"{order} | {abs(wave[index]):.6f} | {abs(early[index]):.6f} | {phase:+.2f} | "
            f"{magnitude[index]:.6f} | {ratio[index]:.6f} | {ratio[minimum]:.6f} | {1200 + minimum}"
        )


def analyze(
    reverse: WaveBandResponse, forward: WaveBandResponse, early: EarlyBandResponse
) -> np.ndarray:
    """Check point reciprocity of the wave branch before inspecting the reciprocal sum."""
    import numpy as np

    if (reverse.direction, forward.direction) != ("reciprocal", "forward") or (
        reverse.native_time_step_s != forward.native_time_step_s
        or forward.latency_s != early.latency_s
    ):
        raise ValueError("expected opposite directions on a shared clock")
    a, b = reverse.at_rate(RATE), forward.at_rate(RATE)
    norm = np.linalg.norm(b)
    if a.shape != b.shape or not norm or not np.linalg.norm(a - b) < 0.01 * norm:
        raise ValueError("wave reciprocity failed")
    print(f"Wave relative L2 at 48 kHz {np.linalg.norm(a - b) / norm:.3g}")
    print(
        f"Final energy fractions {reverse.energy_fraction.item():.6g} (M1), {forward.energy_fraction.item():.6g} (S4)"
    )
    return components(a, early)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Set CABINRIR_PFFDTD_TRIAL to the trusted CPU experiment directory. "
            "Running without arguments starts four PFFDTD excitations on the "
            "10 and 12 points per wavelength grids."
        ),
    )
    parser.parse_args()
    trial = os.environ.get("CABINRIR_PFFDTD_TRIAL")
    if not trial:
        raise SystemExit("set CABINRIR_PFFDTD_TRIAL to the trusted CPU experiment directory")

    import numpy as np

    grids = []
    for ppw in (10, 12):
        terms = analyze(*simulate(Path(trial), ppw))
        report(ppw, terms)
        grids.append(terms)
    coarse, fine = grids
    if not np.allclose(coarse[1:], fine[1:], rtol=1e-10, atol=1e-12):
        raise ValueError("specular paths changed across grids")
    difference = fine[0] - coarse[0]
    print(f"Wave change at 1524 Hz {abs(difference[1524 - 1200]):.6f} 1/m")
    print(
        f"Filtered wave change over overlap relative to 10 PPW {np.linalg.norm(difference) / np.linalg.norm(coarse[0]):.5f}"
    )


if __name__ == "__main__":
    main()
