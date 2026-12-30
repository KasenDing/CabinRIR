# Coherent crossover and delay alignment

The [NumPy functions](../../src/cabinrir/solvers/crossover.py) combine two pressure responses on a shared sample clock. Use the [same physical source and receiver order](rir_tensor.md#file-layout), gain, polarity, sound speed and emission time. Resolve directivity and any reciprocal transpose before calling. See [ADR-0004](../adr/0004-coherent-crossover.md) for the design.

**Scope.** This is an offline signal processing step. The stochastic tail from the [CPU ray tracer](cpu_ray_tracing.md#timing-and-reproducibility) lacks coherent reflection phase. The [band-limited wave experiment](pffdtd_scene.md#run-a-band-limited-impulse) covers the overlap for a 1500 Hz crossover, but omits the low modes below 400 Hz. Its synthetic clock checks cannot establish broadband calibration or phase agreement between the physical solvers. The [three-monitor experiment](early_reflections.md#compare-three-monitors-with-both-wave-grids) checks that interval against coherent early impulses. It finds substantial residuals even on paths with similar relative levels. A physical hybrid run still requires validated solver responses, a common clock and a check of dispersion and level agreement for every path.

## Reproduce a known offset

From the project root, install `python -m pip install -e ".[dev,rir]"` and run `python -m pytest tests/test_crossover.py`. The functions require only NumPy. This synthetic example uses two microphones separated in arrival time by eight samples. The wave branch has an additional 2.25-sample delay on both paths.

```python
import numpy as np
from cabinrir.solvers.crossover import combine_bands, estimate_delay_samples

settings = {"sample_rate_hz": 16000, "crossover_hz": 2000}
offsets = np.arange(2048) - np.array([[[800], [808]]])
ray = (offsets == 0).astype(float)
t = offsets - 2.25
wave = np.sinc(t) * np.where(abs(t) < 384, np.cos(np.pi * t / 768) ** 4, 0)
lag = estimate_delay_samples(wave[0, 0], ray[0, 0], **settings)
samples, latency = combine_bands(wave, ray, wave_delay_samples=lag, **settings)

assert abs(lag - 2.25) < 1e-8
assert latency == 130
assert (samples.argmax(axis=-1) - latency).tolist() == [[800, 808]]
```

## Estimate a common delay

Supply two isolated 1-D broadband references of equal length with the same time origin. A positive result means the wave reference arrives later. The estimator evaluates the cross-spectrum `W · conj(R)` in 0.8–1.2 times the crossover frequency. For a pure delay *d* samples the unwrapped phase has slope −*d* against angular frequency in radians per sample. A least-squares line gives the estimate. Scaling each reference to unit peak before the FFT protects the phase calculation at extreme input levels.

Two checks guard the fit. Each reference must exceed 1% of its peak spectral magnitude throughout that band. After compensating the delay, the absolute phase residual must stay within 0.05 radians on every fitted bin. These are numerical screening choices. An overlapping echo, a notch or a polarity error can invalidate a reference. Inspect any rejected reference and establish timing independently before combining the branches. The estimator cannot distinguish a solver offset from a real change in propagation distance.

## Filter, align and retain latency

For 16 or 48 kHz sampling choose *f*<sub>c</sub> from 1500 through 4000 Hz. Both inputs need usable bandwidth through the overlap. The FIRs have finite stopband rejection. Check the actual input spectra outside the overlap as well.

- `crossover_filters` uses a Kaiser-windowed sinc (β = 8.6) normalized to unit DC gain. With *M* = ceil(12 · sample rate / crossover frequency), the filters have 2*M* + 1 taps. The high-pass response is the delayed unit impulse at *M* minus the low-pass. Their coherent sum is a pure delay, including at the crossover.
- `combine_bands` takes equal, finite arrays of shape `[sources, receivers, samples]`. For delay *d*, let *k* be the nearest integer. Delay the ray branch by max(*k*, 0) and the wave branch by max(−*k*, 0). For a residual *d* − *k* larger than 10⁻¹⁰ samples in magnitude, advance the wave branch by that signed residual with a 65-tap Kaiser-windowed sinc. Match its 32-sample center delay on the ray branch.
- The returned integer latency, measured from the original ray time zero, is *M* + max(*k*, 0) plus 32 when the fractional filter is active. The full linear convolution retains leading and trailing samples. Verify the common time origin, filter pre-ringing and any energy lost to cropping before writing an emission-aligned RIR. No gain or per-microphone shift is fitted.

[Offline tests](../../tests/test_crossover.py) cover spectral leakage, impulse reconstruction, known signed delays, complex errors through the crossover and reciprocal channel ordering on synthetic signals. These checks leave vehicle accuracy and actual solver reciprocity to the respective validation experiments.
