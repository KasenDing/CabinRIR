# Playback distortion for AEC

Use the [playback functions](../../src/cabinrir/augmentation/playback.py) after generating the linear RIRs and before [rendering microphone signals](rendering.md). Install `python -m pip install -e ".[rendering]"`. Both functions are optional and deterministic. They take finite real arrays of shape `[sources, samples]` and return new float64 arrays in the same source order. Integer samples keep their numerical scale.

The [echo cancellation comparison](../context/ECHO_REPLAY.md) tests a linear, single-talk baseline. It uses the same dry signal for playback and as the adaptive filter reference. To [score a steered array](../context/ECHO_REPLAY.md#does-cancellation-improve-after-steering), retain the full echo and residual on every microphone and combine the complex channels before measuring power.

## Signal chain

Keep a copy of the original playback for the echo canceller. To model amplifier saturation followed by loudspeaker distortion, clip the playback tracks first, then apply a memory polynomial to each loudspeaker. Render the resulting tracks through the linear paths. Add [microphone noise](noise.md) after rendering.

```python
import numpy as np

from cabinrir.augmentation import clip_playback, memory_polynomial

dry = np.array([[1.0, 0.0, -1.0], [0.0, 0.5, 0.0]])
drive = clip_playback(dry, mode="hard", threshold=0.8)
bank = np.zeros((2, 3, 2))
bank[:, 0, 0] = 1.0
bank[0, 2, 1] = -0.1  # One sample of delay on the first speaker's cubic term.
playback = memory_polynomial(drive, coefficients=bank)
np.testing.assert_allclose(playback, [[0.8, -0.0512, -0.8, 0.0512], [0, 0.5, 0, 0]])
```

Pass `playback` to `render_microphones` at the tensor's sample rate. If the tensor also contains talkers, process just the loudspeaker rows and pad the dry talker rows with trailing zeros before restoring physical source order.

## Model and limits

For positive threshold T in sample units, hard clipping clamps to [−T, T]. Soft clipping computes T tanh(x/T), with unit slope at zero. Both preserve track length. The threshold bounds only the clipping stage.

For a coefficient bank of shape `[S, P, K]`, each source has its own causal filter for each integer power from 1 to P.

```text
y[s, n] = Σ_{p=1}^P Σ_{k=0}^{K−1} coefficients[s, p−1, k] · x[s, n−k]^p
```

Samples outside the input are zero. An N-sample track yields N + K − 1 samples, including any zero tail. Delays are in samples. Choose taps for the playback rate and coefficients for the input scale. Even powers can introduce DC. The model has no interactions between sources or products across delays.

Nonlinear stages generate harmonics that can alias above Nyquist. Neither function oversamples or filters out aliases. For wider bandwidths, process at a higher rate and low-pass before downsampling. The [tests](../../tests/test_playback.py) check clipping and total harmonic distortion at 16 and 48 kHz with a 1 kHz cosine. The synthetic cubic example uses a third harmonic below both Nyquist limits. It provides no calibration for a particular loudspeaker.

## Synchronized AEC and beamforming mixtures

For reproducible speech ML training and evaluation without mutating linear `RIRTensor` objects, use [`synthesize_aec_mixture`](../../src/cabinrir/augmentation/mixtures.py) and [`synthesize_beamforming_mixture`](../../src/cabinrir/augmentation/mixtures.py). Both helpers keep [`NonlinearPlaybackConfig`](../../src/cabinrir/augmentation/mixtures.py) strictly before linear convolution on far-end playback while preserving the dry `farend_ref`, calibrate exact array-wide SER/SIR and SNR with deterministic integer seeds, and return exact additive ground-truth components (`mic_mix == nearend_mic + echo_mic + noise_mic` or `target_mic + interferer_mic + noise_mic`). Run `python -m pytest tests/test_mixtures.py` to check these invariants offline.
