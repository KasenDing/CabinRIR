# Linear microphone rendering

Use [`render_microphones`](../../src/cabinrir/rendering/linear.py) to generate one signal per receiver from synchronized source tracks and a [stored impulse response](rir_tensor.md). Install `python -m pip install -e ".[rendering]"` for NumPy, SciPy and h5py. The [quickstart](../../README.md#render-microphone-signals) uses the two-microphone hatchback.

## Channel and time conventions

| Array | Shape | Meaning |
| --- | --- | --- |
| `tensor.rirs` | `[S, R, L]` | Response of length L from each physical source to each receiver |
| `signals` | `[S, N]` | One finite real track of length N per source in `metadata["source_positions"]` order |
| Return value | `[R, N + L - 1]` | Float64 microphone signals in `metadata["receiver_positions"]` order |

For microphone *r*, sum the full linear convolutions of each track *x*ₛ with its response *h*ₛᵣ.

```text
y[r, n] = Σ_s Σ_k h[s, r, k] x[s, n − k]     0 ≤ k < L
```

Input samples outside the track are zero. All tracks start at the same instant. Insert leading zeros to delay a source and trailing zeros to match track lengths. Even a single source needs a row of shape `[1, N]`. Pass the actual track rate as `sample_rate_hz`. It must equal the tensor's integer rate of 16000 or 48000 Hz. Convert mismatched sources before rendering.

The renderer uses SciPy's [overlap-add convolution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.oaconvolve.html), accumulating one path at a time. It preserves the full response and input scale. Integer values retain their numerical amplitude. Float samples may exceed ±1. Choose a common output gain before encoding audio if needed.

## Two sources, three microphones

This synthetic example needs no simulation. At the first microphone the two sources arrive together with opposite polarity. At the second, the last input sample contributes to the very last output sample.

```python
import numpy as np

from cabinrir.rendering import render_microphones
from cabinrir.solvers.rir_tensor import RIRTensor

paths = np.zeros((2, 3, 4), dtype=np.float32)
paths[0, 0, 1], paths[1, 0, 0] = 2, -0.5
paths[1, 1, 3], paths[0, 2, 0] = -0.25, -1
metadata = {
    "cabin_spec": {"fixture": "synthetic"},
    "material_spec": {"fixture": "synthetic"},
    "source_positions": [[0.7, 0.4, 0.5], [0.7, -0.4, 0.5]],
    "receiver_positions": [[1.2, 0, 1], [1.2, 0.2, 1], [1.2, -0.2, 1]],
    "direction": "reciprocal",
    "solver_version": "render-example 1",
    "seed": 13,
    "c0": 343.0,
    "crossover_hz": None,
}
tensor = RIRTensor(paths, 48000, metadata)
dry = [[3, 0, 0], [0, 4, 2]]
mics = render_microphones(tensor, dry, sample_rate_hz=48000)
np.testing.assert_allclose(
    mics, [[0, 4, -1, 0, 0, 0], [0, 0, 0, 0, -1, -0.5], [-3, 0, 0, 0, 0, 0]], atol=1e-13
)
```

## Scope

As specified in [ADR-0003](../adr/0003-rir-tensor-hdf5.md), reciprocal files already have physical source and receiver axes. Do not transpose them again. The renderer uses each supplied path as stored. A scalar response alone lacks the arrival and departure directions needed to apply arbitrary directional patterns. To add road, wind or HVAC recordings after convolution, [mix synchronized microphone noise](noise.md). For [amplifier clipping or loudspeaker distortion](playback.md), process the playback tracks before convolution. Device poses and SOFA directivity remain separate work in [#13](https://github.com/KasenDing/CabinRIR/issues/13).

Run the [offline tests](../../tests/test_rendering.py) with `python -m pytest tests/test_rendering.py` after installing the development and rendering extras.
