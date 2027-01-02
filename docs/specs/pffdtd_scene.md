# Cabin geometry for PFFDTD

[`export_scene`](../../src/cabinrir/solvers/pffdtd_scene.py) writes a JSON scene for the [PFFDTD RoomGeo reader](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/common/room_geo.py#L66-L152). It needs only the `geometry` extra. The [point adapter](#run-omnidirectional-point-batches) runs a short CPU experiment on a verified shell. A separate [CPU reference experiment](#run-the-cpu-reference) checks one occupied hatchback with synthetic resistors or a [fitted material profile](#run-with-a-fitted-profile). The [experimental crossover](crossover.md#render-an-experimental-hybrid-array) uses the 400–1800 Hz point response. A separate [140–160 Hz site comparison](../context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site) uses a bipolar drive. GPU execution and full-band calibration remain open in [#12](https://github.com/KasenDing/CabinRIR/issues/12).

## Write a scene

From the repository root, install `python -m pip install -e ".[geometry]"` and run the example in Python. The exporter requires a new file.

```python
from pathlib import Path

import trimesh

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.solvers.pffdtd_scene import export_scene

spec = load_cabin_spec("configs/vehicles/hatchback.json")
c0 = 343.2  # Match the pinned solver at 20 °C.
shell = build_cabin(spec, occupants=True, c0=c0)
sources = [[0.81, -0.05, 0.77], [0.855, 0.05, 0.80]]
receivers = [[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]]
_, distances, _ = trimesh.proximity.closest_point_naive(shell.mesh, sources + receivers)
assert distances.min() > 0.105  # Clearance for this experiment only.
path = Path("outputs/hatchback.json")
path.parent.mkdir(exist_ok=True)
export_scene(
    path,
    shell,
    spec=spec,
    c0=c0,
    source_positions=sources,
    receiver_positions=receivers,
)
print(shell.report.triangle_count, shell.report.volume_m3)  # 410, about 2.509 m³
```

Supply the same specification and sound speed used to build the shell. The exporter repeats the [mesh checks](parametric_cabin_spec.md#5-automated-watertightness-verification-gate), compares the report with the original and rejects faces below the reader's default 10⁻⁶ m² area threshold.

- Positions are XYZ rows in [cabin coordinates](../adr/0002-cabin-coordinate-frame.md), in meters. The file preserves physical source order and receiver order. Each entry carries one `xyz` array. Directivity and execution direction are outside this file.
- A point inside the bounding box may lie in a seat or an occupant. We exclude points within 10⁻⁹ m of a triangle and require the sum of signed solid angles to be −4π for the inward mesh. Source and receiver positions must be distinct. Voxelization requires additional clearance for the interpolation nodes.
- Each exposed surface tag is a key in `mats_hash`. Its `tris` use zero-based indices into its own `pts`. Adjacent materials share coordinates along their seam. The original winding is preserved. [Side 2](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/voxelizer/vox_scene.py#L393-L409) applies the material to the front of each triangle, facing the air. The gray display color has no acoustic meaning.

## Check interoperability

Run `python -m pytest tests/test_pffdtd_scene.py` with the development and geometry extras. These [offline tests](../../tests/test_pffdtd_scene.py) reconstruct the triangles by material and check orientation, volume and channel order.

For an optional upstream check use the [MIT-licensed PFFDTD revision aa319f6](https://github.com/bsxfun/pffdtd/tree/aa319f6c86517cb95aabfae8656277da62c3ead5) in a **separate environment**. The [upstream helper](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/common/myfuncs.py#L29) uses `np.float`, which NumPy removed in 1.24. We checked the reader with Python 3.10, NumPy 1.21.6 and SciPy 1.10.1. Keep CabinRIR on its supported NumPy versions. Set `PYTHONPATH` to that checkout's `python` directory for the reader process only, and run this from the same working directory.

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

The reader reports a negative signed volume for inward triangles. Compare its magnitude with the enclosed air volume. In a local check the reader retained the triangle counts, tagged areas, volumes and channel coordinates for all six presets at each [build step](../context/VEHICLE_CHECKS.md#synthetic-air-volumes) (24 scenes in total).

## Sound speed and grid spacing

The JSON does not store the grid or sound speed. The pinned [SimConsts](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/fdtd/sim_consts.py#L20-L50) computes speed using a ratio of temperatures in Celsius. At 10 °C this gives about 242.68 m/s. Do not rely on this conversion. A wave adapter must verify the actual propagation speed, spacing, time step and stability limit against the intended medium before simulation. Reading a scene alone cannot verify acoustic reciprocity, diffraction or crossover accuracy.

Use the [plane-wave check](wave_grid.md) to separate numerical dispersion from endpoint interpolation without a cabin or external engine.

## Run the CPU reference

First write the occupied hatchback scene above in the CabinRIR environment. The [check script](../../scripts/check_pffdtd.py) exercises just this fixture. Use a freshly exported file. It checks the example's channels, area side, triangle count and volume, and relies on the exporter for geometric validation.

Use a **separate Python 3.10 environment** for PFFDTD. The following commands were tested on Linux. Run them from the CabinRIR repository root. Only the upstream Python code and license are checked out. No dataset or GPU is required. NumPy 1.23.5 worked for reading JSON but raised `BufferError` during voxelizer shared-memory cleanup here. Keep the older dependencies confined to the external experiment.

```bash
trial=$(mktemp -d)
git init -q "$trial/pffdtd"
git -C "$trial/pffdtd" fetch --depth 1 --filter=blob:none https://github.com/bsxfun/pffdtd.git aa319f6c86517cb95aabfae8656277da62c3ead5
git -C "$trial/pffdtd" checkout FETCH_HEAD -- LICENSE python
python3.10 -m venv "$trial/env"
"$trial/env/bin/python" -m pip install --only-binary=:all: numpy==1.21.6 scipy==1.10.1 numba==0.57.1 h5py==3.10.0 matplotlib==3.7.5 memory-profiler==0.61.0 psutil==7.2.2 tqdm==4.70.2
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B scripts/check_pffdtd.py outputs/hatchback.json --ppw 8 10 12
```

The reference script now shares the [CPU worker](../../src/cabinrir/solvers/_pffdtd_cpu.py) with the [point adapter](#run-omnidirectional-point-batches). Include `$PWD/src` in the script’s `PYTHONPATH` as shown above. The worker imports only NumPy, the standard library and upstream dependencies. Omit `--ppw 8 10 12` for just the first pair of grids. Keep Python assertions enabled. The script gives each run a fresh working directory because the upstream voxelizer clears files in `mmap_dat/` and replaces its HDF5 outputs. The `Reference` and `Refinement` lines summarize the results. The [offline tests](../../tests/test_pffdtd_reference.py) exercise the checks with NumPy alone.

### What the experiment checks

- At 2 kHz and 8, 10 or 12 points per wavelength (PPW), use spacing *h* = 343.2 / (2000 × PPW) along each Cartesian axis. The Courant number *c*₀ Δ*t* / *h* is 0.999 / √3 on the Cartesian grid or 0.999 on the face-centered cubic (FCC) subgrid. Check the constants before voxelization and after the engine loads them from disk.
- The largest tested spacing is 0.02145 m. Even the FCC interpolation corners and their nearest neighbors are within (2√3 + √2) *h* < 0.105 m of each point. Check clearance when building the fixture, then verify the eight corner indices, weights, boundary exclusions and both directions of every blocked grid link.
- In sorted tag order, assign each tag *i* starting at zero a synthetic resistance of 1000 + 100*i* Pa·s/m. Divide by 1.204 kg/m³ × 343.2 m/s for the normalized resistance of a single passive branch. The results have no measured material calibration.
- Drive each of the four omnidirectional endpoints in turn with a 1 kHz sine multiplied by sin⁴(π*t* / 0.006) for the first 6 ms. Preserve the solver's source scaling. Record the two opposite endpoints for 26 ms including excitation. A [single-sample impulse](https://github.com/KasenDing/CabinRIR/issues/12#issuecomment-8223362547) excites different out-of-band grid modes at different time steps.
- Each pair must satisfy 20 log₁₀(‖forward − reverse‖₂ / ‖forward‖₂) < −40 dB without shifting or normalizing the traces independently. The engine's global discrete energy must fall after the drive stops. Allow a positive step up to 10⁻⁹ of the first post-drive energy for roundoff. The absolute energy balance residual must stay within 10⁻⁸ of total input work. This diagnostic includes exterior losses and cannot prove acoustic closure.

### Grid sensitivity

Compare complex spectra of the forward signals at *k* / 0.026 Hz for *k* = 19 through 36, within the octave centered on 1 kHz. Each Fourier sum uses the native time step as its integration weight and a cosine-squared taper over the final 6 ms. The reported difference for a pair is ‖A − B‖₂ / √((‖A‖₂² + ‖B‖₂²) / 2) on successive grids of the same type. Rows are sources and columns are receivers in the original order.

In a local run of the pinned CPU engine, all 24 excitations passed the energy checks. The worst reciprocal pair on each grid was below −270 dB in binary64. Those very small errors measure numerical symmetry. The response still changed appreciably with resolution.

| Grid and refinement | S1 → R1 | S1 → R2 | S2 → R1 | S2 → R2 |
| --- | ---: | ---: | ---: | ---: |
| Cartesian, 8 to 10 PPW | 0.22226 | 0.06746 | 0.12968 | 0.07572 |
| Cartesian, 10 to 12 PPW | 0.13516 | 0.05128 | 0.08126 | 0.07045 |
| FCC, 8 to 10 PPW | 0.24760 | 0.11979 | 0.16650 | 0.09968 |
| FCC, 10 to 12 PPW | 0.13437 | 0.04587 | 0.08607 | 0.08660 |

Differences decreased for all four pairs within both grid families. The largest remaining difference exceeds 13%. This single burst and fixture cannot establish convergence, broadband accuracy or agreement with a vehicle. The experiment produces no full-band RIR or GPU benchmark.

## Run with a fitted profile

Use the same freshly exported scene and separate PFFDTD environment as above. Keep `$trial` set in the shell. The first command installs the fitting dependencies into the **CabinRIR** environment. The second fits only the eight surfaces exposed in the occupied hatchback. The last runs the pinned CPU engine.

```bash
python -m pip install -e ".[calibration,rir]"
python scripts/check_pffdtd.py outputs/hatchback.json --fit configs/materials/illustrative_cabin.json outputs/fits --ppw 8 10 12
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B scripts/check_pffdtd.py outputs/hatchback.json --materials outputs/fits --ppw 8 10 12
```

Omit both `--ppw` lists to check just 8 PPW. Each fit needs a new directory. A run without `--materials` retains the synthetic resistor experiment. An explicit but missing or incompatible fit fails.

- The [boundary fitter](pffdtd_boundary.md#exposed-surfaces) uses 343.2 m/s, 1.204 kg/m³, the time step for each grid and a 0.02 absolute complex reflection error budget over 200–2000 Hz. The lower limit respects the exposed Miki layers. The band limits refer to the fit. The finite burst has spectral tails outside it.
- Each grid gets its own HDF5 files. The last file written, `manifest.json`, records the original profile with sources, air parameters and file checksums. Keep this working directory together for the experiment. Use a fresh export if the scene or profile changes.
- The reader checks the exposed tags, file contents, air, time step, model, fitted interval, error budget and passive coefficients before calling upstream SimMats. For each excitation it checks the branch counts and coefficients loaded into the engine in RoomGeo order. The same interpolation, energy and reciprocity checks apply to both experiments.

### Grid sensitivity with fitted surfaces

The same 24 excitations passed on the six grids. Across the 48 fits the largest sampled reflection error was 0.00675, for fabric on the 12 PPW Cartesian grid. The worst reciprocal error in binary64 was −276.14 dB. The table uses the same 1 kHz octave comparison and channel order as the [resistor experiment](#grid-sensitivity).

| Grid and refinement | S1 → R1 | S1 → R2 | S2 → R1 | S2 → R2 |
| --- | ---: | ---: | ---: | ---: |
| Cartesian, 8 to 10 PPW | 0.32359 | 0.14717 | 0.31899 | 0.11908 |
| Cartesian, 10 to 12 PPW | 0.26228 | 0.10385 | 0.21624 | 0.08782 |
| FCC, 8 to 10 PPW | 0.41410 | 0.21375 | 0.35867 | 0.13064 |
| FCC, 10 to 12 PPW | 0.23664 | 0.12302 | 0.22196 | 0.10680 |

Every pair changed less in the last refinement. The largest change still reached 26.23%, compared with 13.52% for the synthetic resistors. This comparison includes refitting at each new time step and changes in the discretized geometry. It cannot isolate either contribution. Small boundary fit errors and excellent reciprocity alone do not establish grid convergence.

## Compare the compiled CPU engine

Use the occupied hatchback, `$trial` and `outputs/fits` above. Build the [upstream MIT program](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/c_cuda/Makefile) outside CabinRIR. The `cpu_double` target needs Make, GCC with OpenMP and the HDF5 development files (`libhdf5-dev` on Debian). Override `HDF5_INC` and `HDF5_LIB` on the make command line if your installation differs. Supply only a trusted executable to `--compiled`.

```bash
git -C "$trial/pffdtd" checkout aa319f6c86517cb95aabfae8656277da62c3ead5 -- c_cuda
make -C "$trial/pffdtd/c_cuda" cpu_double
exe="$trial/pffdtd/c_cuda/fdtd_main_cpu_double.x"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B scripts/check_pffdtd.py outputs/hatchback.json --ppw 8 10 --compiled "$exe"
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B scripts/check_pffdtd.py outputs/hatchback.json --ppw 8 10 --compiled "$exe" --materials outputs/fits
```

For each forward and reverse excitation, the [comparison](../../scripts/_compiled_wave.py) copies the four Python inputs into a fresh directory, rotates the grid, folds FCC only and sorts the indices once. The [C writer](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/c_cuda/fdtd_data.h#L926-L955) already restores physical corner order. Apply `out_reorder` only to the Python traces. Compare all eight corners per receiver, including zero-weight corners, then combine each group with `out_alpha` and compare both microphones. Require ‖C − Python‖₂ / ‖Python‖₂ < 10⁻⁹ on every native record without fitting time or gain. Check reciprocity separately in each engine.

With GCC 14.2 and HDF5 1.14.5, the 32 paired excitations gave these maxima over both resolutions and both grids. The last two columns report the worst reciprocal pair in dB.

| Boundaries | Relative corner error | Relative microphone error | C | Python |
| --- | ---: | ---: | ---: | ---: |
| Synthetic resistors | 2.566 × 10⁻¹⁴ | 2.459 × 10⁻¹⁴ | −280.85 | −277.82 |
| Fitted profile | 3.804 × 10⁻¹⁴ | 3.595 × 10⁻¹⁴ | −278.54 | −276.14 |

All Python runs passed energy balance and decay checks. The compiled program exports no global energy history. These results check double-precision CPU agreement on one fixture. Grid sensitivity still applies.

## Run on CUDA GPU (`solvers-gpu`)

Install the host dependencies with `python -m pip install -e ".[geometry,solvers-gpu]"` (plus `rendering` for hybrid HDF5 export). The CUDA wave engine is the MIT-licensed upstream PFFDTD C/CUDA binary compiled outside CabinRIR; CPU-only tests remain completely independent of CUDA.

Upstream `c_cuda/gpu_engine.h` accesses `cudaDeviceProp.memoryClockRate`, which CUDA 13.0 removed, and upstream `Makefile` targets `-arch=sm_35`. [`build_pffdtd_binary`](../../src/cabinrir/solvers/pffdtd_cuda.py) stages `c_cuda/` into a temporary directory (leaving the upstream checkout untouched), replaces `prop.memoryClockRate` with `cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, i)`, and compiles `fdtd_main_gpu_double.x` (or `gpu_single`, `cpu_double`, `cpu_single`) for the target GPU architecture (e.g. `sm_89` for RTX 4090).

Pass `compiled_executable`, optional `cuda_device` (sets `CUDA_VISIBLE_DEVICES` for the child binary only), optional `precision` (`"double"` default, or `"single"` which applies `SimComms.diff_source()` and its exact trapezoidal inverse after simulation), and optional `max_branches` (1–12, e.g. `11` for 11-band passive boundaries) to `simulate_burst`, `simulate_wave_band`, `simulate_wave_gradient`, `simulate_wave_gradient_pair`, `hybrid_rir_tensor`, `hybrid_rir_tensors`, or `python -m cabinrir simulate-hybrid --compiled ...`.

Because the compiled binary does not export the global 3D grid Hamiltonian `H_tot`, compiled responses set `energy_fraction = None` and instead compute and verify `monitor_energy_fraction` (post-drive tail-quarter to early-quarter mean-square monitor energy ratio, required to lie in `[0, 1)`).

### Verified RTX 4090 CUDA 13.0 results

On an NVIDIA GeForce RTX 4090 (`sm_89`, CUDA 13.0 `V13.0.48`, GCC 11.4, HDF5 1.10.7) using the occupied hatchback fixture (410 triangles, 2.508657 m³, seed 19, `configs/materials/illustrative_cabin.json`, `max_branches=11`, two interior sources and two receivers, 80 ms band-limited impulse at 16 and 48 kHz):

```bash
python scripts/check_pffdtd_gpu.py \
    --python "$trial/env/bin/python" --pffdtd-root "$trial/pffdtd" \
    --gpu-double "$trial/pffdtd/c_cuda/fdtd_main_gpu_double.x" \
    --gpu-single "$trial/pffdtd/c_cuda/fdtd_main_gpu_single.x" \
    --cuda-device 2 --ppw 8 10 12
```

| Grid | PPW | CPU wall (s) | GPU double wall (s) | End-to-end speedup | GPU vs CPU (16 / 48 kHz) | GPU reciprocity (16 / 48 kHz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | 53.97 | 13.04 | 4.14× | 3.359 × 10⁻¹⁴ | −273.18 dB |
| FCC | 8 | 38.60 | 9.74 | 3.96× | 1.640 × 10⁻¹⁴ | −274.39 dB |
| Cartesian | 10 | 98.40 | 14.67 | 6.71× | 5.526 × 10⁻¹⁴ | −276.42 dB |
| FCC | 10 | 60.91 | 17.74 | 3.43× | 1.819 × 10⁻¹⁴ | −283.55 dB |
| Cartesian | 12 | 185.29 | 27.88 | 6.65× | 7.885 × 10⁻¹⁴ | −282.38 dB |
| FCC | 12 | 97.05 | 19.40 | 5.00× | 2.685 × 10⁻¹⁴ | −281.75 dB |

Wall-clock times include host-side Python voxelization, material fitting, and resampling (which remain on CPU for both columns). All six CPU baselines passed the global Hamiltonian energy balance and monotonic decay checks (remaining grid energy `4.45 × 10⁻⁵` to `8.36 × 10⁻⁵`), and GPU double matched every 16 and 48 kHz waveform to `< 8 × 10⁻¹⁴`.

Additional RTX 4090 checks on the same occupied hatchback:

- **Single precision (`fdtd_main_gpu_single.x`, 8 PPW burst, `diff_source` + trapezoidal integration)**: agreed with GPU double to `1.005 × 10⁻⁴` (Cartesian, reciprocity `−76.39 dB`) and `6.766 × 10⁻⁵` (FCC, reciprocity `−88.00 dB`).
- **Pressure gradients (`simulate_wave_gradient`, 8 PPW, 16 & 48 kHz)**: reciprocity `−273.18 dB` (pressure) and `−276.63 dB` (gradient).
- **Paired mixed gradients (`simulate_wave_gradient_pair`, 8 PPW)**: mixed-derivative reciprocity `−284.91 dB`.
- **Hybrid array (`hybrid_rir_tensors`, 8 PPW, 11-branch passive boundaries, 16 & 48 kHz)**: forward and reciprocal float32 `RIRTensor` outputs agreed identically (`−inf dB` reciprocity error; shapes `(2, 1, 1536)` and `(2, 1, 4608)`).
- **Opt-in GPU test suite**: run `CABINRIR_PFFDTD_TRIAL="$trial" CABINRIR_PFFDTD_GPU_BIN="$trial/pffdtd/c_cuda/fdtd_main_gpu_double.x" CABINRIR_CUDA_DEVICE=2 python -m pytest -qs tests/test_pffdtd_gpu_external.py`.

### Single-precision vs double-precision hybrid Pareto verification

To determine when `precision="single"` (`fdtd_main_gpu_single.x`, using `SimComms.diff_source()` plus its exact trapezoidal inverse) is acoustically lossless for full-band hybrid RIR generation (`diffuse_tail=True`, `max_branches=11`, 16 and 48 kHz), run the 27-cell RTX 4090 Pareto benchmark in [`scripts/build_multivehicle_bench.py`](../../scripts/build_multivehicle_bench.py):

```bash
python scripts/build_multivehicle_bench.py --mode pareto \
    --python "$trial/env/bin/python" --pffdtd-root "$trial/pffdtd" \
    --cuda-devices 0,2,3,4 --duration-s 0.25 \
    --json-out outputs/pareto_single_vs_double_v1.json
```

#### Track A: Sourced 7-zone automotive materials (`default_automotive_materials.json`, 1.5 kHz crossover, 250 ms)

`default_automotive_materials.json` declares a 500–2000 Hz shared literature evidence band (`andra_headliner` and `camry_door_trim` cap at 2000 Hz), so `crossover_hz=1500` with `design_band_hz=(500, 2000)` and `wave_design_band_hz=(500, 2000)` tests all three occupied vehicles (`hatchback`, `sedan`, `mpv_3row`) across 8, 10, and 12 PPW (installed door speakers require ≥ 10 PPW at `fmax=2000 Hz`; interior hatchback points cover 8, 10, and 12 PPW):

| Vehicle & layout | PPW | Double / Single wall (s) | RMS err 16 / 48 kHz (dB) | Single reciprocity (dB) | Max \|ΔEDT\| (ms) | Max \|ΔT60@1k\| (ms) | Max \|ΔDRR\| (dB) | Max \|ΔC50\| (dB) | Max \|ΔMSC@1k\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hatchback` (interior) | 8 | 94.18 / 33.56 | −77.29 / −80.26 | −76.09 | 0.00024 | 0.00028 | 0.00003 | 0.00284 | 0.00002 |
| `hatchback` (interior) | 10 | 126.89 / 39.02 | −75.17 / −78.14 | −73.06 | 0.00036 | 0.00051 | 0.00006 | 0.00712 | 0.00002 |
| `hatchback` (interior) | 12 | 91.92 / 23.80 | −73.66 / −76.56 | −68.11 | 0.00043 | 0.00044 | 0.00009 | 0.00767 | 0.00004 |
| `hatchback` (installed) | 10 | 107.66 / 34.27 | −69.60 / −74.31 | −67.73 | 0.00029 | 0.00047 | 0.00021 | 0.02577 | 0.00004 |
| `hatchback` (installed) | 12 | 42.01 / 38.09 | −73.40 / −78.06 | −71.92 | 0.00043 | 0.00035 | 0.00037 | 0.00046 | 0.00008 |
| `sedan` (installed) | 10 | 52.80 / 66.43 | −74.01 / −77.90 | −74.42 | 0.00035 | 0.00093 | 0.00050 | 0.00578 | 0.00009 |
| `sedan` (installed) | 12 | 85.50 / 70.43 | −71.09 / −74.91 | −68.74 | 0.00061 | 0.00816 | 0.00072 | 0.01554 | 0.00014 |
| `mpv_3row` (installed) | 10 | 140.72 / 114.14 | −71.11 / −74.06 | −64.46 | 0.00097 | 0.10547 | 0.00042 | 0.01308 | 0.00021 |
| `mpv_3row` (installed) | 12 | 191.95 / 145.92 | −68.04 / −71.00 | — | 0.14207 | 0.07100 | 0.00073 | 0.05867 | 0.00026 |

Across all 9 sourced automotive cells, `double` reciprocity stayed below `−222.3 dB` and `single` reciprocity stayed between `−64.46` and `−76.09 dB` (well below CabinRIR's `−40 dB` gate). Every acoustic descriptor matched `double` within `0.14 ms` (EDT/T60), `0.0008 dB` (DRR), `0.06 dB` (C50), and `0.0003` (MSC).

#### Track B: Multi-crossover sweep (`illustrative_cabin.json`, 1.5 / 2.5 / 4.0 kHz) and DC-integrator failure mode

Testing higher crossovers (2.5 and 4.0 kHz, requiring wave grids up to `fmax=3200` and `5000 Hz`) with `illustrative_cabin.json` (18 cells across occupied `hatchback`, `sedan`, and `mpv_3row` at 8, 10, and 12 PPW, `duration_s=0.25` s at 1.5/2.5 kHz and `0.16` s at 4.0 kHz) exposed an important numerical limitation of `precision="single"`:

- **Measured discrepancy on `illustrative_cabin.json`**: Full-band RMS error vs `double` degraded to `−39.91` to `−54.34 dB`, single-precision reciprocity degraded to `−39.93 dB` (`1.5 kHz`), `−31.75 dB` (`2.5 kHz`), and `−27.82 dB` (`4.0 kHz`, failing `< −40 dB`), and `C50` shifted by `2.24` to `22.11 dB` (even while `DRR` stayed within `0.098 dB` and 1 kHz `T60` within `0.62 ms`).
- **Root cause verified by spectral decomposition**: `99.60%` of the `illustrative_cabin.json` single-precision error power lies **below 50 Hz** (`99.85%` below 200 Hz); in-band (`≥ 200 Hz`) RMS error remains `−64.40 dB` (compared with `−76.72 dB` in-band on `default_automotive_materials.json`). Because `illustrative_cabin.json` models glazing, doors, and dashboard as nearly rigid DC resistors (`25–41 kPa·s/m`, `R(0) ≈ +0.98`), `float32` roundoff accumulates in the zero-frequency bulk mode over 10k–26k steps and is amplified by the unit-pole trapezoidal integrator `1 / (1 − z⁻¹)` used to invert `SimComms.diff_source()`. That sub-50 Hz ramp passes through the hybrid low-pass branch into the `> 50 ms` tail and biases `C50`. By contrast, `default_automotive_materials.json` (and every `automotive_material_bounds()` draw) models glazing and dashboard as `MassLawPanel` (`Z(0) = Z₀`), which naturally damps DC drift.
- **GPU kernel vs end-to-end speedup**: On isolated RTX 4090 kernel runs (excluding single-threaded Python CadQuery/voxelization/fitting overhead), `fdtd_main_gpu_single.x` achieved `1.88×–3.54×` kernel speedup on 1.0–7.4M-voxel grids (`hatchback` 1.5 kHz `18.53 -> 5.23 s`, `3.54×`; `mpv_3row` 1.5 kHz `6.91 -> 3.67 s`, `1.88×`; `hatchback` 4.0 kHz `13.70 -> 6.60 s`, `2.08×`), whereas end-to-end hybrid wall-clock speedup on small/medium grids is typically `1.1×–1.7×` (up to `3.1×–3.9×` when JIT/cache-warmed or GPU-bound) because host Python voxelization (`5.7–36.1 s`) dominates Amdahl's law. At `fmax=3200 Hz` on `0.25 s` `illustrative_cabin.json` grids, `float32` subnormal decay without `-ftz=true` also slowed single-precision kernels below `double` (`0.35×–0.63×`), reinforcing the recommendation below.

#### Engineering guidance: `single` vs `double` precision

| Use case | Recommended precision | Rationale |
| --- | --- | --- |
| Multi-vehicle speech-ML corpus generation with `default_automotive_materials.json` or `automotive_material_bounds()` at `1.5 kHz` (`≤ 0.25 s`) | `"single"` | Acoustically lossless (`−68` to `−80 dB` RMS, `< −64 dB` reciprocity, `≤ 0.14 ms` T60/EDT, `≤ 0.0008 dB` DRR, `≤ 0.06 dB` C50), `1.9×–3.5×` faster GPU kernels, half VRAM bandwidth. |
| High-Q / nearly-rigid-at-DC resistive profiles (e.g. `illustrative_cabin.json`), crossovers `≥ 2.5 kHz`, physical reciprocity/calibration anchors, or gradient-pair solves | `"double"` | Eliminates `< 50 Hz` trapezoidal-integrator random walk and subnormal stalls; preserves `< −220 dB` reciprocity and exact `C50` across arbitrary durations and boundary models. |

### Multi-GPU parallel RIR factory

[`src/cabinrir/solvers/batch_runner.py`](../../src/cabinrir/solvers/batch_runner.py) and [`scripts/build_multivehicle_bench.py`](../../scripts/build_multivehicle_bench.py) provide a deterministic, fault-tolerant multi-GPU batch scheduler built on [`parse_cuda_devices`](../../src/cabinrir/solvers/pffdtd_cuda.py), [`resolve_pffdtd_binary`](../../src/cabinrir/solvers/pffdtd_cuda.py), and [`select_idle_cuda_devices`](../../src/cabinrir/solvers/pffdtd_cuda.py):

- **Deterministic jobs (`BatchJob`)**: Supports all 6 vehicle presets (`coupe`, `hatchback`, `pickup`, `sedan`, `suv`, `mpv_3row`), custom occupancy masks, fabric/leather seat trim overrides, installed arrays, A-pillar microphones, smartphone poses (`dashboard`, `handheld`, `lap`), and bounded literature material draws via `automotive_material_bounds()`, each driven by an explicit integer `seed`.
- **Parallel GPU scheduling & isolation**: Spawns one isolated worker process per CUDA device (`multiprocessing.get_context("spawn")`), caps host BLAS/OpenMP/Numba threads (`= 1`) to avoid CPU oversubscription, and dispatches jobs dynamically across workers as GPUs finish.
- **Fault tolerance & integrity**: Writes every HDF5 `RIRTensor` atomically (`tmp` + `os.replace`), verifies finiteness and passive energy decay (`0 <= monitor_energy_fraction < 1`), appends structured UTC telemetry events to `progress.jsonl`, checkpoints `manifest.json` atomically after each job, and automatically skips SHA-256-verified outputs on resume (regenerating only missing or corrupted files).
- **Offline CPU unit tests**: [`tests/test_batch_runner.py`](../../tests/test_batch_runner.py) exercises job validation, 6-preset resolution, atomic HDF5 persistence, SHA-256 resume, corrupt-file recovery, non-passive rejection, fault isolation, and `spawn` process-pool scheduling with zero CUDA dependency.

Example multi-GPU corpus build (generates 36 full-band 16 kHz hybrid RIRs across all 6 vehicle presets):

```bash
python scripts/build_multivehicle_bench.py --mode bench \
    --python "$trial/env/bin/python" --pffdtd-root "$trial/pffdtd" \
    --cuda-devices 0,5,6,7 --precision single \
    --variants-per-vehicle 6 --sample-rates 16000 \
    --crossover-hz 1500 --duration-s 0.25 --ppw 10 \
    --scaling-check --output-dir outputs/multivehicle_bench_v1
```

Verified 4× RTX 4090 build (`CabinRIR-MultiVehicle-Bench`, 36 jobs = 1,112 source–receiver paths across all 6 vehicle classes, 16 kHz, 250 ms, `precision="single"`, `diffuse_tail=True`, 19.29 MiB total HDF5):

| Metric | Measured result |
| --- | --- |
| Jobs completed / failed | `36 / 36` completed (`0` failed, `0` non-passive; worst `monitor_energy_fraction = 5.79 × 10⁻⁴`) |
| 36-job 4-GPU wall-clock vs sum of job times | `555.93 s` wall vs `1,981.64 s` cumulative (`3.56×` effective parallel speedup, `89.1%` efficiency) |
| 6-job (1 per vehicle) head-to-head scaling check | `362.84 s` (1 GPU) → `155.90 s` (4 GPUs), `2.33×` speedup (bounded by single `mpv_3row` job latency) |
| Full SHA-256 verified resume rerun | `36 / 36` skipped and verified in `4.25 s` |

## Check point clearance offline

Checking that a point is inside the cabin is only the first step. The interpolation corners and their neighbors need space too. With the `geometry` extra, inspect the [configured array](parametric_cabin_spec.md#resolve-channel-counts) before installing the external engine or fitting any materials. Use the CPU experiment's sound speed when building the mesh.

```python
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.solvers.pffdtd_adapter import required_clearance_m, wave_clearance

spec = load_cabin_spec("configs/vehicles/mpv_3row.json")
shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
devices = resolve_transducers(spec)
points = wave_clearance(
    shell,
    spec=spec,
    source_positions=[s.position_m for s in devices.speaker_layout],
    receiver_positions=[r.position_m for r in devices.mic_array_layout],
)
for point in points:
    print(
        point.role,
        point.index,
        round(point.gap_m, 5),
        point.supported_ppw(fcc=False),
        point.supported_ppw(fcc=True),
    )
for fcc in (False, True):
    for ppw in (8, 10, 12):
        threshold = required_clearance_m(ppw, fcc=fcc)
        passed = sum(point.gap_m > threshold for point in points)
        print(fcc, ppw, round(threshold, 6), passed)
```

[`wave_clearance`](../../src/cabinrir/solvers/pffdtd_adapter.py) rechecks the shell and points, then reports the shortest distance in meters to any surface, including occupants and seats. Results list physical sources first and receivers second. Each group starts at index zero. A reciprocal run retains those labels. The adapter reports all insufficient gaps for the requested grid before it launches the worker.

For measured coordinates, [check all mouth orientations and 14 microphone positions](../context/VEHICLE_CHECKS.md#check-all-mouth-positions-against-the-wave-grid) using the three assumed MPV placements. The offline check needs no external solver.

For *h* = 343.2 / (2000 × PPW) m, each distance must **exceed** √6 *h* on Cartesian or (2√3 + √2) *h* on FCC. A [Cartesian link](../adr/0019-cartesian-clearance.md) can extend only one coordinate of an interpolation corner, giving a worst-case offset of (2, 1, 1) grid steps up to permutation and sign. The FCC check uses the full two-step cube diagonal plus one diagonal link. Compare unrounded values. In the occupied MPV the source at index zero is 0.050 m from the door, passing the Cartesian wall check at 10 and 12 PPW. Its FCC tuple is empty.

| Grid | PPW | Required gap (m, rounded) | Speakers passing | Microphones passing |
| --- | ---: | ---: | ---: | ---: |
| Cartesian | 8 | 0.052542 | 4 / 12 | 8 / 8 |
| Cartesian | 10 | 0.042033 | 12 / 12 | 8 / 8 |
| Cartesian | 12 | 0.035028 | 12 / 12 | 8 / 8 |
| FCC | 8 | 0.104640 | 0 / 12 | 6 / 8 |
| FCC | 10 | 0.083712 | 0 / 12 | 8 / 8 |
| FCC | 12 | 0.069760 | 4 / 12 | 8 / 8 |

A batch needs a common resolution across **all** devices. This check never moves points, drops channels or switches grids. The external worker still needs to check the actual voxelization, boundary nodes and any shared interpolation nodes. The [earlier point checks](https://github.com/KasenDing/CabinRIR/issues/76) used the more conservative (√3 + 1) *h* on Cartesian. For [gradient probes](#check-the-configured-gradient-probes), the offset positions change with the resolution.

## Run omnidirectional point batches

Use [`simulate_burst`](../../src/cabinrir/solvers/pffdtd_adapter.py) to check a verified shell with arbitrary **omnidirectional** point sources and monitors. Install `python -m pip install -e ".[geometry,calibration,rir]"` in the CabinRIR environment. Prepare the external Python 3.10 environment and pinned checkout as in [the CPU reference](#run-the-cpu-reference), through the dependency installation. Run `export CABINRIR_PFFDTD_TRIAL="$trial"` in the same shell. Supply only an interpreter and checkout you trust. The adapter runs their code in a child process.

Run this example from the repository root in the CabinRIR environment. No previous scene or fit files are needed.

```python
import os
from pathlib import Path

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import load_material_profile
from cabinrir.solvers.pffdtd_adapter import simulate_burst

trial = Path(os.environ["CABINRIR_PFFDTD_TRIAL"])
spec = load_cabin_spec("configs/vehicles/hatchback.json")
shell = build_cabin(spec, occupants=True, c0=343.2)
result = simulate_burst(
    shell,
    spec=spec,
    profile=load_material_profile("configs/materials/illustrative_cabin.json"),
    source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80], [0.95, -0.03, 0.81]],
    receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
    python_executable=trial / "env/bin/python",
    pffdtd_root=trial / "pffdtd",
)
print(result.direction, result.samples.shape)  # reciprocal (3, 2, 722)
print(result.time_step_s, result.energy_fraction)  # one energy ratio per excitation
```

- `direction="auto"` excites the smaller set of points, choosing the sources on ties. Select `"forward"` to drive each source or `"reciprocal"` to drive each receiver. Each excitation records all points on the opposite side. Samples always have axes **physical source, physical receiver, time**, including square arrays. Energy ratios are in excitation order. The adapter does not apply device orientation or directivity.
- The grid and burst use the [reference settings](#what-the-experiment-checks). Select `ppw=8`, `10` or `12` and `fcc=False` (Cartesian) or `True`. The adapter rechecks the shell at 343.2 m/s and fits only the exposed surfaces on that clock over 200–2000 Hz. It runs in temporary directories and leaves the parent working directory and Python path unchanged.
- Set `all_angles=True` in `simulate_burst`, `simulate_wave_band`, `simulate_wave_gradient`, `simulate_wave_gradient_pair` or [the hybrid renderer](crossover.md#check-wave-boundaries-at-oblique-incidence) to [check local plane-wave reflection at all incidence cosines](pffdtd_boundary.md#check-oblique-incidence) against the 0.02 budget before starting the worker. The default checks normal incidence. Inspect `boundary_fits` on the wave-band response for the actual coefficients and acceptance scope.
- Each point must pass the [wall clearance check](#check-point-clearance-offline). A source and receiver may not share a nonzero interpolation node. The worker checks for nonzero exterior boundary values in the final two states in addition to checking global energy. This can detect some leaks. It cannot prove closure.
- Each trace begins at time zero, with native sample period `time_step_s` in seconds. It includes a 6 ms drive and stops after approximately 26 ms. The amplitude follows the solver's scalar source convention. Do not label this burst an impulse response, use it as calibrated pressure in Pa or pass it to the full-band crossover.

### Run a band-limited impulse

Use [`simulate_wave_band`](../../src/cabinrir/solvers/pffdtd_adapter.py) with the same shell, trial directory, positions and optional grid controls as `simulate_burst`. One native simulation supplies both output rates. This example uses the first source and both receivers from the point batch.

```python
from cabinrir.solvers.pffdtd_adapter import simulate_wave_band

band = simulate_wave_band(
    shell,
    spec=spec,
    profile=load_material_profile("configs/materials/illustrative_cabin.json"),
    source_positions=[[0.81, -0.05, 0.77]],
    receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
    python_executable=trial / "env/bin/python",
    pffdtd_root=trial / "pffdtd",
)
assert band.direction == "forward"
assert band.passband_hz == (400, 1800) and band.latency_s == 0.015
assert band.at_rate(16000).shape == (1, 2, 1280)
assert band.at_rate(48000).shape == (1, 2, 3840)
```

**Time and level.** The [drive](../../src/cabinrir/solvers/_wave_signal.py) is a 30 ms digital filter with a 15 ms delay. By default, subtract two unit-DC low-pass filters at 1900 and 300 Hz, both Kaiser-windowed with β = 8.6. Evaluate the center at exactly 15 ms even when it falls between native ticks. The resulting impulse has approximately unit magnitude from 400 to 1800 Hz and suppresses excitation outside the 200–2000 Hz boundary fit. Preserve the [upstream source weights](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/fdtd/sim_comms.py#L63-L104), including interpolation and cell volume. For a free path of length *r* the target in that band is the [point transfer](rendering.md#check-a-direct-path) in 1/m multiplied by exp(−2πi *f* × 0.015). There is no microphone sensitivity or Pa calibration.

**Output clock.** `native_samples` includes 1.5 ms of extra simulation after 80 ms. `native_time_step_s` gives the native sample spacing. A symmetric 4 kHz windowed sinc uses that lookahead and zero field before launch. Each output phase has unit interpolation gain. Digital impulse weights also include their sampling interval, so multiply interpolated values by Δ*t*<sub>out</sub> / Δ*t*<sub>native</sub>. The 16 kHz samples equal three times the 48 kHz weights at common instants. A unit peak normalization would change relative levels across paths.

**Limits.** Each 80 ms result includes the drive latency (240 or 720 samples), physical travel time and part of the decay. `energy_fraction` compares final grid energy including the lookahead with the first post-drive value. A short capture can truncate late energy. The default passband covers the 1200–1800 Hz alignment interval of a [1500 Hz crossover](crossover.md). It does not resolve low cabin modes below 400 Hz. Keep the latency explicit and the samples separate from emission-aligned, full-band HDF5 output.

The [offline tests](../../tests/test_wave_signal.py) use all six native clocks. They compare the complex drive with a pure delay and check rejection outside the fit on a 131072-point FFT grid. Six synthetic direct paths per clock preserve gain and fractional output delay to within 10⁻⁴ relative complex error at the passband bins. A separate synthetic impulse pair exercises alignment and coherent reconstruction in the crossover interval at both rates. These checks isolate the filters from grid dispersion.

### Choose a shared material band

Pass `design_band_hz=(500, 2000)` to `simulate_wave_band` above when the exposed materials cover that interval. Check `band.design_band_hz` for the fit and `band.passband_hz` for the usable **700–1800 Hz** response. The isolated worker checks the band stored in each material file. An unsupported surface stops the batch before propagation.

Use a pair of integer frequencies within 200–2000 Hz, more than 400 Hz apart. Each transition uses 200 Hz, with the cutoff halfway through it. Narrowed bands use Kaiser β = 9.4. The grid still resolves 2 kHz and the delay stays at 15 ms. Use one interval for both directions and every condition being compared. The same option applies to all probes of `simulate_wave_gradient` and `simulate_wave_gradient_pair`. The [hybrid renderer](crossover.md#use-a-limited-material-band) calls it `wave_design_band_hz` and also requires crossover coverage.

To repeat the [seven-zone comparison](material_impedance_spec.md#combine-several-contributions), use the CPU trial above with the `dev` extra. The [test](../../tests/test_pffdtd_external.py) uses the same seven files, including cloth C-2 over 20 mm of air. It checks the first point pair from the example on the occupied hatchback (seed 19), both directions, 8 PPW Cartesian and FCC.

```bash
CABINRIR_PFFDTD_TRIAL="$trial" python -m pytest -qs tests/test_pffdtd_external.py -k seven_zone_impulse
```

In a local binary64 run, relative waveform error between directions stayed below 2 × 10⁻¹⁵ at 16 and 48 kHz. Final energy fractions ranged from 0.00018 to 0.0223 across the four excitations. Reciprocity checks numerical consistency on this pair. Grid convergence and the installed materials still need independent checks.

### Check the effect of a boundary refit

With the `dev` extra and the CPU environment above, compare the same occupied hatchback (seed 19) before and after enabling the angular check. Use leather seats, one source, two receivers and the FCC grid at 8 PPW. Drive both receivers separately to check reciprocity with the refitted boundaries.

```bash
CABINRIR_PFFDTD_TRIAL="$trial" python -m pytest -qs tests/test_pffdtd_external.py -k all_angles_on_leather
```

Only the leather coefficients changed in a local CPU run. The two traces changed by 0.535–0.538% in relative L2 norm across the native, 16 and 48 kHz clocks, using the original trace as denominator. The refitted forward and reciprocal traces agreed within 2.2 × 10⁻¹⁴ relative to the refitted forward trace. Each final energy fraction was below 0.00226. These comparisons show sensitivity to the fit and consistency between drive directions. They cannot establish which trace is closer to a vehicle measurement.

### Record a pressure gradient

Use the same `shell`, `spec` and `trial` as in the [point batch](#run-omnidirectional-point-batches). The [Cartesian adapter](../../src/cabinrir/solvers/wave_gradient.py) records center pressure and a derivative at **one** physical endpoint.

```python
from cabinrir.solvers.wave_gradient import simulate_wave_gradient

field = simulate_wave_gradient(
    shell,
    spec=spec,
    profile=load_material_profile("configs/materials/illustrative_cabin.json"),
    source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80], [0.95, -0.03, 0.81]],
    receiver_positions=[[1.24, 0.045, 0.86]],
    python_executable=trial / "env/bin/python",
    pffdtd_root=trial / "pffdtd",
    endpoint="receiver",
    ppw=8,
)
p = field.pressure.at_rate(16000)  # (3, 1, 1280)
g = field.gradient_at_rate(16000)  # (3, 1, 3, 1280)
print(field.pressure.direction, field.step_m)  # forward 0.02145
```

- For each chosen point **x**, record the center, +X, −X, +Y, −Y, +Z, −Z in that order. A clearance error at expanded index `j` refers to physical point `j // 7` and offset `j % 7`. Each offset must pass the [wall and interpolation checks](#check-point-clearance-offline). Check again after changing PPW, since the offsets also move.
- For each positive cabin axis **e**, compute `[p(x + h e) − p(x − h e)] / (2 h)` with *h* = 343.2 / (2000 × PPW) m. The step is 21.45, 17.16 or 14.30 mm at 8, 10 or 12 PPW. The last two axes of `native_gradient` and `gradient_at_rate` are XYZ and time. Units are scalar response per meter. The 400–1800 Hz band, 15 ms latency, scaling and 80 ms outputs at 16 and 48 kHz match the center. To apply an ideal microphone or source pattern, [project the gradient in the frequency domain](rendering.md#rotate-a-first-order-wave-pattern).
- For *S* sources and *M* receivers, auto uses min(*S*, 7*M*) excitations at `endpoint="receiver"` and min(7*S*, *M*) at `endpoint="source"`. Ties run forward. `pressure.energy_fraction` keeps the actual excitation sequence. The [derivative](../adr/0013-wave-gradients.md) stays at the requested point when reversing excitation. A derivative on the other side of a reflected path can have a different direction.

Run two independent checks with the [pinned trial](#run-the-cpu-reference).

```bash
PYTHONPATH="$PWD/src:$trial/pffdtd/python" "$trial/env/bin/python" -B scripts/archive/check_wave_gradients.py
CABINRIR_PFFDTD_TRIAL="$trial" python -m pytest -qs tests/test_pffdtd_external.py -k wave_gradient
```

The first command records five free-space paths, including off-grid endpoints, with one Gaussian drive per grid. The 3.5 ms records end before any numerical return from the grid faces. Divide by the complex drive spectrum at 113 frequencies from 400 to 1800 Hz. For distance *r*, wavenumber *k* and unit source-to-receiver vector **u**, the receiver gradient of *G* = exp(−i*k r*) / (4π*r*) is −(1/*r* + i*k*) *G* **u**. Retain the amplitude derivative even at short distances.

Each column gives a separate maximum over paths and frequencies, normalized by the exact gradient magnitude. Compare the simulated vector with the exact derivative, repeat with exact pressures at the six offsets, measure the simulated component transverse to **u**, then measure the change from removing the last 0.35 ms.

| PPW | Vector error | Exact-pressure difference error | Transverse fraction | Tail sensitivity |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.149913 | 0.080074 | 0.004626 | 7.68e-07 |
| 10 | 0.094949 | 0.051682 | 0.002112 | 1.34e-09 |
| 12 | 0.065562 | 0.036055 | 0.000401 | 3.77e-09 |

The second command repeats the three-source example on an occupied hatchback with seed 19. At 8 PPW it makes three forward drives and seven reciprocal drives. For each physical pair, divide the L2 norm of the difference by the forward norm over time, combining XYZ for the gradient. Over all three pairs and all three clocks the largest relative errors were below 1.08 × 10⁻¹⁴ for center pressure and 2.03 × 10⁻¹⁴ for the gradient. The largest final energy fraction was 4.46 × 10⁻⁵. These results check symmetry and energy on one grid. Only the free-space experiment above measures spatial accuracy against an analytical gradient.

### Record gradients at both endpoints

For [two directional devices](rendering.md#rotate-the-source-and-microphone-together), use the same occupied hatchback and trial as above. This example keeps the three interior sources and one microphone. Use the positions as given to leave room for **all** offsets at 8 PPW. The [preset door sources](#check-the-configured-gradient-probes) need a finer grid.

```python
from cabinrir.solvers.wave_gradient import simulate_wave_gradient_pair

pair = simulate_wave_gradient_pair(
    shell,
    spec=spec,
    profile=load_material_profile("configs/materials/illustrative_cabin.json"),
    source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80], [0.95, -0.03, 0.81]],
    receiver_positions=[[1.24, 0.045, 0.86]],
    python_executable=trial / "env/bin/python",
    pffdtd_root=trial / "pffdtd",
    ppw=8,
)
assert pair.pressure.direction == "reciprocal"
assert pair.pressure.energy_fraction.shape == (7,)
assert pair.native_mixed_gradient.shape[:-1] == (3, 1, 3, 3)
```

The [paired capture](../adr/0018-paired-wave-gradients.md) costs seven drives here, compared with three for a directional microphone alone. Each drive records all 21 probes on the opposite side. Reversing excitation leaves the physical source index first. All traces share the native clock and the center pressure retains the boundary fits and per-drive diagnostics.

| Field | Axes | Units relative to the scalar response |
| --- | --- | --- |
| `pressure.native_samples` | source, receiver, time | 1 |
| `native_source_gradient` | source, receiver, source XYZ, time | m⁻¹ |
| `native_receiver_gradient` | source, receiver, receiver XYZ, time | m⁻¹ |
| `native_mixed_gradient` | source, receiver, source XYZ, receiver XYZ, time | m⁻² |

For each mixed component, move both points. Take the four pressure traces at offsets (++), (+−), (−+) and (−−) along the selected source and receiver axes. Combine with signs +, −, −, + and divide by 4*h*². The [offline test](../../tests/test_pffdtd_adapter.py) uses nine distinct coefficients so exchanging the axes changes the result.

Run `CABINRIR_PFFDTD_TRIAL="$trial" python -m pytest -qs tests/test_pffdtd_external.py -k wave_gradient_pair` to repeat the first pair with seven drives in each direction. At 8 PPW and seed 19, the largest final energy fraction was 4.61 × 10⁻⁵ or less. The relative L₂ difference between excitation orders was 7.30 × 10⁻¹⁵ or less across the nine native mixed traces. With axes +X at the source and −Y at the microphone, the largest relative complex spectrum difference over both output rates was below 6.80 × 10⁻¹⁵ for dipoles and 1.42 × 10⁻¹⁵ for cardioids. These checks test reciprocity. See the [isolated near-field comparison](rendering.md#check-the-paired-near-field) for spatial error.

### Check the configured gradient probes

Run `python -m pytest -q tests/test_pffdtd_adapter.py -k gradient_probe_clearance` with the geometry extra. The [test](../../tests/test_pffdtd_adapter.py) uses seed 19 and the configured occupancy masks. Recompute the six offsets at every resolution. A device passes only if its center and all six probes pass the Cartesian wall check on that grid.

| Preset | Speakers passing at 8 / 10 / 12 PPW | Microphones passing at every resolution |
| --- | --- | --- |
| Coupe | 0 / 0 / 4 | 0 of 2 |
| Hatchback | 0 / 0 / 4 | 2 of 2 |
| Pickup | 2 / 2 / 6 | 4 of 4 |
| Sedan | 2 / 2 / 6 | 4 of 4 |
| SUV | 2 / 2 / 8 | 6 of 6 |
| Three-row MPV | 4 / 4 / 12 | 8 of 8 |

The door speaker centers are 50 mm from the wall. At 12 PPW the outward probe leaves 35.7 mm, about 0.67 mm above the strict threshold. At 10 PPW it leaves 32.84 mm and fails. The coupe's microphone centers have only 34.82 mm of clearance even before adding offsets. Five complete layouts pass the geometric screen at 12 PPW.

For the worker check run `CABINRIR_PFFDTD_TRIAL="$trial" python -m pytest -qs tests/test_pffdtd_external.py -k door_probe_clearance`. In the occupied hatchback at 12 PPW, drive S1's outward probe and monitor all 14 microphone probes. Then drive M1's center and monitor all 28 speaker probes. The two [burst](#run-omnidirectional-point-batches) runs passed the voxelized stencil and energy checks. On the one shared path the relative waveform difference was below 9.28 × 10⁻¹⁵. This exercises every point in the layout with two drives. A complete paired capture would need 14 drives.

### Reproduce the physical checks

With the same environment variable set and the `dev` extra installed, run `python -m pytest -qs tests/test_pffdtd_external.py`. By default the [external checks](../../tests/test_pffdtd_external.py) are skipped. The [offline tests](../../tests/test_pffdtd_adapter.py) use a synthetic worker output to exercise direction selection and reject malformed responses.

In the occupied hatchback example at 8 PPW, two reciprocal excitations reproduced all six forward paths. The worst relative waveform error in binary64 was −279.48 dB on Cartesian and −276.14 dB on FCC. All ten excitations across the two directions and grids passed the energy checks. The test compares unshifted, unscaled traces.

To check the propagation independently of reciprocity, the second test uses one source and two receivers in an empty sedan. For source distance *r*, compare with the scalar free-field solution *pulse*(*t* − *r* / *c*₀) / (4π*r*) at the native sample times. The window starts at the analytical arrival and lasts 1.15 ms. There is no gain or delay fit. A numerical update travels at most one grid link per step. Even after allowing for the interpolation corners and boundary links, the first possible boundary contribution is later than 1.83 ms from emission. Both windows end before 1.76 ms.

| Grid | Relative L2 error at 0.1304 m | Relative L2 error at 0.2090 m |
| --- | ---: | ---: |
| Cartesian, 8 PPW | 2.27% | 4.69% |
| Cartesian, 10 PPW | 3.24% | 3.58% |
| Cartesian, 12 PPW | 1.88% | 2.51% |
| FCC, 8 PPW | 17.30% | 14.96% |
| FCC, 10 PPW | 8.82% | 4.83% |
| FCC, 12 PPW | 4.03% | 5.63% |

These errors describe only the leading part of this burst at these points. They include source and monitor interpolation as well as propagation. The regression values track the pinned implementation. Both paths improved from 8 to 12 PPW on both grids. The shorter Cartesian path worsened at 10 PPW, and the longer FCC path worsened from 10 to 12 PPW. These checks do not establish convergence or phase accuracy for a hybrid crossover.

For the band-limited impulse, run just `python -m pytest -qs tests/test_pffdtd_external.py -k wave_band` with the external environment configured. The occupied hatchback example above uses 8 PPW. For each grid, drive the source once and the receivers separately, then repeat the forward run with the 1 kHz burst. Use the first 26 ms of both convolutions to check that changing the drive preserves the same linear system. Convolve the band response with the burst drive, and the burst response with the band drive. Compare without a scale or time fit.

| Grid | Largest relative reciprocal error at 16 and 48 kHz | Largest relative convolution difference | Largest post-drive energy fraction for the band |
| --- | ---: | ---: | ---: |
| Cartesian | 1.93 × 10⁻¹⁴ | 8.34 × 10⁻¹⁶ | 5.18 × 10⁻⁵ |
| FCC | 1.60 × 10⁻¹⁴ | 1.20 × 10⁻¹⁵ | 1.35 × 10⁻⁴ |

These binary64 results test numerical symmetry and agreement with the burst on the same grid. A shared level error or grid dispersion can survive both checks. The [grid sensitivity](#grid-sensitivity) and direct-arrival comparisons still apply.
