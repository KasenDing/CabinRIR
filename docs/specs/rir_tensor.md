# RIRTensor HDF5 v1

Install with `python -m pip install ".[rir]"`. The [reader and writer](../../src/cabinrir/solvers/rir_tensor.py)
use NumPy and h5py. Each file contains one set of linear impulse responses with
a common sample rate and length.

## File layout

| Location | Type | Meaning |
| --- | --- | --- |
| Root attribute `schema` | UTF-8 string | `cabinrir.rir.v1` |
| Root attribute `sample_rate_hz` | Integer | 16000 or 48000 |
| Dataset `/rirs` | Float32, shape `[S, R, T]` | Finite samples, with all three dimensions positive |
| Dataset `/metadata` | Scalar UTF-8 string | JSON object described below |

`rirs[s, r, t]` is the response from physical source `s` to physical receiver
`r` at sample `t`, starting at zero. The sample interval is `1 / sample_rate_hz`
seconds. A reciprocal solver excites receivers and records at sources. Its
adapter must restore the physical axis order and handle any directional
responses before saving. See [ADR-0003](../adr/0003-rir-tensor-hdf5.md).

## Metadata

Use a Python dictionary containing JSON values. All object keys must be unique
strings, arrays must be lists and numbers must be finite. The following fields
are required.

| Field | Contract |
| --- | --- |
| `cabin_spec` | Nonempty object with the complete geometry input, e.g. `CabinSpec.to_dict()` |
| `material_spec` | Nonempty object with the material inputs, e.g. `MaterialProfile.to_dict()` |
| `source_positions` | `S` ordered `[x, y, z]` positions in meters |
| `receiver_positions` | `R` ordered `[x, y, z]` positions in meters |
| `direction` | `"forward"` or `"reciprocal"` |
| `solver_version` | Nonempty string identifying the solver and version |
| `seed` | Integer used by the solver |
| `c0` | Positive speed of sound in m/s |
| `crossover_hz` | Frequency strictly between zero and half the sample rate, or `null` for a single-band solver |

Positions follow [ADR-0002](../adr/0002-cabin-coordinate-frame.md). The file
reader checks channel counts, coordinates and JSON structure. Input loaders
and solver adapters validate the contents of the two configuration snapshots
and check placement against the geometry.

An optional `descriptors` object can hold computed values such as T60 and EDT
in seconds or DRR and C50 in dB. Additional JSON fields are preserved. Include
the settings and conventions needed to reproduce the specific solver pass.

## Python example

This storage example runs from the project root and places synthetic impulses
in two channels. It makes no acoustic predictions.

```python
import numpy as np

from cabinrir.geometry import load_cabin_spec
from cabinrir.materials import load_material_profile
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5, save_hdf5

metadata = {
    "cabin_spec": load_cabin_spec("configs/vehicles/sedan.json").to_dict(),
    "material_spec": load_material_profile("configs/materials/illustrative_cabin.json").to_dict(),
    "source_positions": [[0.7, -0.4, 0.5]],
    "receiver_positions": [[1.2, -0.2, 1.0], [1.2, 0.2, 1.0]],
    "direction": "forward",
    "solver_version": "storage-example 1",
    "seed": 42,
    "c0": 343.0,
    "crossover_hz": None,
}
samples = np.zeros((1, 2, 128), dtype=np.float32)
samples[0, 0, 32] = 1.0
samples[0, 1, 40] = 0.5
save_hdf5("example.h5", RIRTensor(samples, 16000, metadata))
restored = load_hdf5("example.h5")
assert restored.rirs.tobytes() == samples.tobytes()
assert restored.metadata == metadata
```

`save_hdf5` checks the current arrays and metadata before creating a file.
It raises `FileExistsError` if the path already exists. `load_hdf5` reads
the full tensor into memory and rejects unknown schema versions.
