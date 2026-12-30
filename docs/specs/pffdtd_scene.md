# Cabin geometry for PFFDTD

[`export_scene`](../../src/cabinrir/solvers/pffdtd_scene.py) writes a JSON scene for the [PFFDTD RoomGeo reader](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/common/room_geo.py#L66-L152). It needs only the `geometry` extra. A complete simulation also requires passive impedance files, voxelization, excitation, time stepping and signal processing. Those stages remain open in [#12](https://github.com/KasenDing/CabinRIR/issues/12).

## Write a scene

From the repository root, install `python -m pip install -e ".[geometry]"` and run the example in Python. The exporter requires a new file.

```python
from pathlib import Path

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.solvers.pffdtd_scene import export_scene

spec = load_cabin_spec("configs/vehicles/hatchback.json")
shell = build_cabin(spec, occupants=True)
path = Path("outputs/hatchback.json")
path.parent.mkdir(exist_ok=True)
export_scene(
    path,
    shell,
    spec=spec,
    source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80]],
    receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
)
print(shell.report.triangle_count, shell.report.volume_m3)  # 410, about 2.509 m³
```

Supply the same specification and sound speed used to build the shell. The exporter repeats the [mesh checks](parametric_cabin_spec.md#5-automated-watertightness-verification-gate), compares the report with the original and rejects faces below the reader's default 10⁻⁶ m² area threshold.

- Positions are XYZ rows in [cabin coordinates](../adr/0002-cabin-coordinate-frame.md), in meters. The file preserves physical source order and receiver order. Each entry carries one `xyz` array. Directivity and execution direction are outside this file.
- A point inside the bounding box may lie in a seat or an occupant. We exclude points within 10⁻⁹ m of a triangle and require the sum of signed solid angles to be −4π for the inward mesh. Source and receiver positions must be distinct. A future grid check must also test the interpolation stencils against voxelized boundaries.
- Each exposed surface tag is a key in `mats_hash`. Its `tris` use zero-based indices into its own `pts`. Adjacent materials share coordinates along their seam. The original winding is preserved. [Side 2](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/voxelizer/vox_scene.py#L393-L409) applies the material to the front of each triangle, facing the air. The gray display color has no acoustic meaning.

## Check interoperability

Run `python -m pytest tests/test_pffdtd_scene.py` with the development and geometry extras. These [offline tests](../../tests/test_pffdtd_scene.py) reconstruct the triangles by material and check orientation, volume and channel order.

For an optional upstream check use the [MIT-licensed PFFDTD revision aa319f6](https://github.com/bsxfun/pffdtd/tree/aa319f6c86517cb95aabfae8656277da62c3ead5) in a **separate environment**. The [upstream helper](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/common/myfuncs.py#L29) uses `np.float`, which NumPy removed in 1.24. We checked the reader with Python 3.10, NumPy 1.23.5 and SciPy 1.10.1. Keep CabinRIR on its supported NumPy versions. Set `PYTHONPATH` to that checkout's `python` directory for the reader process only, and run this from the same working directory.

```python
import numpy as np
from common.room_geo import RoomGeo

room = RoomGeo("outputs/hatchback.json")
assert room.tris.shape == (410, 3)
assert room.Nmat == 8 and np.all(room.mat_side == 2)
np.testing.assert_allclose(-room.vol, 2.5086570407994855)
np.testing.assert_array_equal(room.Sxyz[0], [0.81, -0.05, 0.77])
np.testing.assert_array_equal(room.Rxyz[1], [1.15, -0.035, 0.70])
```

The reader reports a negative signed volume for inward triangles. Compare its magnitude with the enclosed air volume. In a local check the reader retained the triangle counts, tagged areas, volumes and channel coordinates of all six empty presets and all five available layouts with fixed trim, seats and occupants (21 scenes in total).

## Limits before time stepping

The JSON does not store the grid or sound speed. The pinned [SimConsts](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/fdtd/sim_consts.py#L20-L50) computes speed using a ratio of temperatures in Celsius. At 10 °C this gives about 242.68 m/s. Do not rely on this conversion. A wave adapter must verify the actual propagation speed, spacing, time step and stability limit against the intended medium before simulation. Reading a scene alone cannot verify acoustic reciprocity, diffraction or crossover accuracy.
