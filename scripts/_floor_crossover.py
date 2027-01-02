"""Cross the complete pressure on the two front probes of the floor experiment."""

import numpy as np
from _resistive_floor import image_response
from archive import check_free_field as free

from cabinrir.solvers import _pffdtd_cpu as cpu
from cabinrir.solvers.crossover import combine_bands, estimate_delay_samples


def compare_clocks(
    t: np.ndarray,
    source: np.ndarray,
    receivers: np.ndarray,
    air: np.ndarray,
    box: np.ndarray,
    reverse: np.ndarray,
    admittance: float,
) -> list[str]:
    """Keep the known clock and try one common lag measured in free air at R1."""
    direct = np.linalg.norm(receivers - source, axis=1)
    height = receivers[:, 2] + source[2]
    offset = np.linalg.norm(receivers[:, :2] - source[:2], axis=1)
    image = np.hypot(offset, height)
    finite, plane = np.stack(
        [image_response(t, a, h, admittance) for a, h in zip(offset, height, strict=True)],
        axis=1,
    )
    distance = direct[:, None]
    dry = free.gaussian(t - distance / cpu.C0) / (4 * np.pi * distance * free.gaussian(t).sum())
    omega = 2j * np.pi * free.FREQUENCIES
    kernel = np.exp(-t[:, None] * omega)
    reference = (dry + finite) @ kernel
    if not np.all(abs(reference) > 0.4 * abs(dry @ kernel)):
        raise ValueError("reference near a null")

    mu = height / image
    rows = []
    for rate in (16_000, 48_000):
        # Synthesize the geometric branch separately. Its single image has no tail.
        ray, mirror = free.geometric_pulses(np.stack((direct, image)), rate)
        high = ray + ((mu - admittance) / (mu + admittance))[:, None] * mirror
        records = free.wave_pulses(t, np.stack((air, box, reverse)), rate)
        padding = high.shape[-1] - records.shape[-1]
        padded = np.pad(records, ((0, 0), (0, 0), (0, padding)))
        if rate == 16_000:
            lag_s = (
                estimate_delay_samples(padded[0, 0], ray[0], sample_rate_hz=rate, crossover_hz=1500)
                / rate
            )
        emission = np.exp(omega * 0.015)
        for samples, native in ((high, dry + plane), (padded[1], box)):
            difference = free.spectrum(samples, rate) * emission - native @ kernel
            if not np.max(abs(difference / reference)) < 0.00025:
                raise ValueError("filter or clock error")

        for label, delay in (("clock", 0.0), ("R1", lag_s)):
            # Leading axis holds the two propagation directions in physical order.
            mix, latency = combine_bands(
                padded[1:],
                np.stack((high, high)),
                sample_rate_hz=rate,
                crossover_hz=1500,
                wave_delay_samples=delay * rate,
            )
            spectrum = free.spectrum(mix[0], rate) * emission * np.exp(omega * latency / rate)
            ratio = (spectrum / reference)[:, free.FREQUENCIES >= 1200]
            metrics = check_overlap(ratio, mix)
            for i, values in enumerate(metrics, 1):
                error, level, phase, db_step, phase_step, reciprocal = values
                rows.append(
                    f"{rate} | {label} | {delay * 1e6:+.4f} | R{i} | {error:.6f} | "
                    f"{level:.5f} | {phase:.6f} | {db_step:.5f} | {phase_step:.6f} | {reciprocal:.2e} |"
                )
    return rows


def check_overlap(ratio: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """Measure error and adjacent steps relative to the gated continuum pressure."""
    front, back = mix
    if not np.all(abs(ratio) > 0):
        raise ValueError("missing pressure through the overlap")
    step = ratio[:, 1:] / ratio[:, :-1]
    reciprocal = np.linalg.norm(front - back, axis=1) / np.linalg.norm(front, axis=1)
    if not np.all(reciprocal < 0.01):
        raise ValueError("crossover reciprocity error reached -40 dB")
    values = np.column_stack(
        (
            abs(ratio - 1).max(axis=1),
            abs(20 * np.log10(abs(ratio))).max(axis=1),
            abs(np.angle(ratio)).max(axis=1),
            abs(20 * np.log10(abs(step))).max(axis=1),
            abs(np.angle(step)).max(axis=1),
            reciprocal,
        )
    )
    if not np.all(values[:, :3] < [0.25, 2.1, 0.18]):
        raise ValueError("level or phase outside the floor crossover envelope")
    if not np.all(values[:, 3:5] < [0.2, 0.015]):
        raise ValueError("abrupt level or phase step in the floor crossover")
    return values
