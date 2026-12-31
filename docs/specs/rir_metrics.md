# Impulse response metrics

[`evaluate_rirs`](../../src/cabinrir/calibration/metrics.py) compares synchronized responses from one source to one or more microphones. Use one source slice of the [RIR tensor](../ARCHITECTURE.md#33-rirtensor-simulation-output) at 16 or 48 kHz or the [McVAMPIRE measurements](../context/IN_CAR_MCVAMPIRE.md#evaluate-the-measurements) at their published 24 kHz. The input shape is `(channels, samples)`. The additional analysis rate leaves the solver and HDF5 format unchanged. Samples must be finite real numbers. The function copies them into float64 and preserves channel order.

## Reproduce a short decay

Install with `python -m pip install -e ".[dev,calibration]"` and run `python -m pytest tests/test_calibration_metrics.py`. This example uses a synthetic 2 kHz tone with a 100 ms decay time.

```python
import json

import numpy as np

from cabinrir.calibration.metrics import evaluate_rirs

fs = 16000
t = np.arange(fs // 4) / fs
x = 10 ** (-3 * t / 0.1) * np.cos(2 * np.pi * 2000 * t)
report = evaluate_rirs([x, -0.5 * x], fs)
print(report["channels"][0]["octaves"]["2000"]["t60_s"])  # about 0.1 s
print(report["msc"]["pairs"][0]["values"][32])  # about 1 at 2 kHz
payload = json.dumps(report, allow_nan=False)
```

## Timing and broadband energy ratios

Use a common clock. By default each channel's onset is the first sample whose absolute amplitude reaches 10% of its peak (−20 dB). A strong reflection or pre-arrival noise can mislead this detector. For known direct arrivals pass `onsets=[n0, n1, ...]`, one zero-based integer sample index per channel. Samples before each onset are zeroed **without shifting the channels**. Each non-silent channel is scaled by its own remaining absolute peak for numerical stability.

The report records `fs`, `direct_window_samples`, `channels` and `msc`. Each channel has an `onset_sample`, two broadband ratios, a `broadband` decay estimate and an `octaves` dictionary keyed by center frequency in Hz as a string. Missing results are `None` (JSON `null`), including the onset of a silent channel.

Both ratios use 10 log₁₀(early energy / late energy). Early energy sums squared samples from the onset up to but excluding the split. Late energy starts at the split and includes the remaining recording. A zero-energy numerator or denominator makes the ratio undefined.

| Field | Split after onset | Interpretation |
| --- | --- | --- |
| `drr_db` | `direct_window_s` rounded to the nearest sample, default 2.5 ms | Direct-to-reverberant ratio with a fixed direct gate |
| `c50_db` | 50 ms | Speech clarity |

Early reflections inside the direct gate count toward direct energy. These ratios include any residual noise. Keep recording length, background noise, direct gate and onset convention comparable across measurements.

## Decay fits and frequency resolution

For each channel and band, form the Schroeder curve by summing squared samples backward from the end. For remaining energy E at time t, the loss is 10 log₁₀(E(0) / E(t)). Fit this loss against seconds with an intercept by least squares. Return 60 divided by the slope in dB/s. Each field is a **60 dB extrapolation in seconds**.

| Field | Fitted loss | Minimum energy margin over estimated noise |
| --- | --- | --- |
| `edt_s` | 0 to 10 dB | 20 dB |
| `t20_s` | 5 to 25 dB | 35 dB |
| `t30_s` | 5 to 35 dB | 45 dB |
| `t60_s` | Prefer T30, then T20 | Same as the chosen fit |

Each full octave from 125 Hz through 4 kHz at 16 kHz sampling, 8 kHz at 24 kHz sampling or 16 kHz at 48 kHz sampling, uses cutoffs at the center divided and multiplied by √2. The symmetric FIR uses a Kaiser window (β = 8) and extends four center periods on each side. Centered convolution with zero extension removes group delay. The analysis retains the original interval from onset through the last nonzero input sample. No filter tail is appended.

The following conservative checks are specific to this estimator.

- Exclude exact trailing zero padding before filtering. Use the higher of the mean squared levels in the final two 10% blocks of each broadband or filtered response, multiplied by the active length, to estimate stationary noise energy. Exclude both blocks from the fit and require 10 dB clearance at its lower-energy endpoint. Supply unwindowed tails. Checking two blocks helps with a terminal fade, but a longer taper can still hide noise. Residual signal in a short capture can also cause rejection.
- Require a span of at least eight sample intervals and, in bands, at least one FIR half-width. For example, the 125 Hz half-width is 32 ms, longer than a 25 ms T30 fit on a 50 ms decay. Such a fit is unresolved.
- Both crossings must be present with no more than 1 dB overshoot. Require a positive slope and R² ≥ 0.90. Steps, sparse echoes and curved decays may lack a usable estimate.

These checks protect against filter ringing and poor dynamic range. They cannot guarantee a diffuse field, detect every form of noise or separate overlapping modes. The [tests](../../tests/test_calibration_metrics.py) use analytical signals and seeded noise. See the [measured results](../context/IN_CAR_MCVAMPIRE.md#measured-results) for examples of selection bias in short recordings.

## Inter-microphone coherence

`msc.frequency_hz` gives a one-sided 62.5 Hz grid from DC to Nyquist. Each entry of `msc.pairs` contains zero-based `channels=[i, j]` with i < j and a `values` array on that grid. A single channel or a recording shorter than 24 ms yields no pairs.

Compute Welch magnitude-squared coherence using periodic Hann windows of 16 ms, an 8 ms hop and no detrending. Center the first window at sample zero and zero-pad the edges. For each frequency, with X and Y the complex spectra of successive frames, compute

```text
MSC = |sum(X conj(Y))|² / (sum(|X|²) sum(|Y|²))
```

Require nonzero power and at least two non-overlapping windows per channel contributing more than 10⁻¹² of that channel's bin power each. Otherwise the bin is undefined. A single pulse alone cannot establish coherence.

The statistic describes the windowed transient and depends on the shared time origin, window and hop. Finite averaging biases MSC upward even for independent signals. A few strong early frames can dominate short RIRs, so the number of effectively independent observations may be small even in a long recording. The two-window check excludes trivial single observations but does not correct this bias. Compare results using the same recording and window conventions.

## Pressure patterns across sources

The [minivan peak check](../context/IN_CAR_MCVAMPIRE.md#do-the-peaks-share-a-pressure-pattern) compares whole microphone arrays across sources. Run it separately from `evaluate_rirs`. At each frequency form one complex array vector per source. Divide each microphone by the square root of the number of microphones at its site, then scale each source vector to unit norm. Reject a zero norm, including after omitting a site.

- **Single-pattern share.** Stack the unit vectors of one family as columns of X. The largest squared singular value divided by the number of columns is the greatest mean squared projection onto one unit vector. Each family can choose its own pattern.
- **Overlap.** For every built-in speaker vector *u* and mouth vector *v*, compute the squared magnitude of their Hermitian inner product. Average over all such pairs. Two families can each score 1 on share and 0 on overlap if their patterns are orthogonal. If both use the same two orthogonal patterns equally often, all three scores are 0.5.

Average each score over frequency last. The best pattern can change with frequency. The scores are invariant to a nonzero complex gain per source and to a microphone phase change applied to every source. Unequal microphone sensitivities can change the result. The [offline controls](../../tests/test_measured_peaks.py) exercise these calculations without vehicle data.

## References

- M. R. Schroeder (1965), [New Method of Measuring Reverberation Time](https://doi.org/10.1121/1.1909343).
- P. D. Welch (1967), [The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms](https://doi.org/10.1109/TAU.1967.1161901).
