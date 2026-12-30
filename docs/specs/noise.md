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

## Replay a measured driving condition

Install `python -m pip install -e ".[calibration]"` and follow the [opt-in archive instructions](../context/IN_CAR_MCVAMPIRE.md#download-and-inspect). Run from the repository root. The [V1.0 reader](../../src/cabinrir/calibration/mcvampire.py) accepts a verified open ZIP and a speed in km/h. Choose 0 for engine idle, or 30 through 150 in steps of 10. It checks the unique file name, exact V1.0 PCM header and size before decoding. The output is float64 in PCM full-scale units, shape (14, 720000), preserving the 14 microphone channels at 24 kHz.

Use the first forward-facing mouth sweep (driver) with the corresponding measured array. Convolve a one-second white probe with each measured response at its native clock and mix one synchronized noise segment at 0 dB array SNR. This checks the mixer and channel mapping. The probe is synthetic.

```python
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import fftconvolve
from scripts.download_mcvampire import ARCHIVE, verify_archive

from cabinrir.augmentation import mix_noise
from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, iter_responses, read_driving_noise

path = Path("data/mcvampire") / ARCHIVE
verify_archive(path)
with ZipFile(path) as archive:
    driver = next(r for r in iter_responses(archive) if r.mouth_angle_deg == 0)
    noise = read_driving_noise(archive, speed_kph=100)

rate = SAMPLE_RATE_HZ
probe = np.random.default_rng(37).standard_normal(rate)
clean = fftconvolve(driver.rirs, probe[None, :], axes=-1)
mix = mix_noise(clean, noise, sample_rate_hz=rate, noise_sample_rate_hz=rate, snr_db=0.0, seed=42)
start = mix.offset_samples
added = noise[:, start : start + clean.shape[1]] * mix.gain
np.testing.assert_array_equal(mix.samples, clean + added)
assert np.isclose(np.sum(added**2), np.sum(clean**2))
print(mix.samples.shape, start, mix.gain)
```

With the verified archive, the result has shape (14, 26039), starts the noise at sample 61936 and uses gain 30.08375. The authors report about 0 dB for in-car speech at 100 km/h in Section 1.3. The explicit setting here does not calibrate the probe to speech or predict an SNR at other speeds.

Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example selects a sweep and noise excerpt, convolves, scales and mixes them in memory. See the [reuse notes](../context/IN_CAR_MCVAMPIRE.md#attribution-and-reuse) and [comparison over all speeds](../context/BEAMFORMING.md#driving-noise).
