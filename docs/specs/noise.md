# Mix microphone noise at a specified SNR

Use [`mix_noise`](../../src/cabinrir/augmentation/noise.py) after [linear rendering](rendering.md). Supply a synchronized recording of road, wind or HVAC noise for the driving condition you want to reproduce. The mixer uses NumPy, included in `python -m pip install -e ".[rendering]"`. No recordings are bundled.

## Channel order and calibration

Pass finite real `microphones` of shape `[R, N]` and `noise` of shape `[R, M]`, with `M >= N > 0`. Use the same physical receivers in the same order, including a channel axis for mono. Both sample rates must be equal positive integers in Hz. The mixer neither resamples nor repeats the recording.

With a nonnegative integer `seed`, a local `numpy.random.default_rng` draws one start uniformly from 0 through `M - N` inclusive. All channels share that offset and one positive gain. This preserves inter-microphone timing and relative noise levels. For clean samples X and the selected noise segment B, RMS includes every channel and sample, including pauses, DC and the full reverberation tail.

```text
RMS(A) = sqrt(sum(A ** 2) / (R * N))
gain = RMS(X) / RMS(B) * 10 ** (-snr_db / 20)
samples = X + gain * B
```

The target compares the clean and scaled noise components before addition. Individual channels may have different SNRs. Silent channels are valid. If the complete clean signal or selected segment is silent, the function raises `ValueError` without redrawing. It also rejects overflow and noise lost entirely to float64 rounding.

## Reproduce a mix

This synthetic example checks calibration. Replace `mics` with the output of `render_microphones` and `noise` with a recording from the matching array.

```python
import numpy as np

from cabinrir.augmentation import mix_noise

rng = np.random.default_rng(13)
mics = rng.standard_normal((2, 16000))
noise = rng.standard_normal((2, 24000))
result = mix_noise(
    mics, noise, sample_rate_hz=16000, noise_sample_rate_hz=16000, snr_db=10, seed=42
)
start = result.offset_samples
added = result.gain * noise[:, start : start + mics.shape[1]]
np.testing.assert_array_equal(result.samples, mics + added)
assert np.isclose(10 * np.log10(np.sum(mics**2) / np.sum(added**2)), 10)
```

`NoiseMix.samples` is a new float64 array of shape `[R, N]`. There is no clipping or normalization, so samples may exceed ±1. For exact replay, keep both inputs, the rate, SNR, seed, NumPy version, `offset_samples` and linear `gain`. Convert integer inputs to float64 before replaying the arithmetic. Run the [offline tests](../../tests/test_noise.py) with `python -m pytest tests/test_noise.py` after installing the development extra.
