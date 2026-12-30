"""Compare one PFFDTD double-precision executable run with the Python reference."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np


def _worst(reference: np.ndarray, actual: np.ndarray) -> float:
    norm = np.linalg.norm(reference, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("silent or nonfinite reference")
    errors = np.linalg.norm(actual - reference, axis=1) / norm
    if not np.all(errors < 1e-9):
        raise ValueError(f"compiled waveform disagrees with Python (worst {errors.max():.3e})")
    return float(errors.max())


def compare_output(
    path: Path, reference: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Check raw corners before interpolating each physical receiver exactly once."""
    if (
        reference.ndim != 2
        or not reference.size
        or weights.ndim != 2
        or weights.shape[1] != 8
        or weights.size != len(reference)
    ):
        raise ValueError("expected eight corners per receiver")
    with h5py.File(path, "r") as file:
        data = file.get("u_out")
        if (
            not isinstance(data, h5py.Dataset)
            or data.shape != reference.shape
            or data.dtype != np.float64
        ):
            raise ValueError("expected float64 u_out matching the Python corner records")
        # The upstream writer already applied out_reorder to the sorted monitors.
        actual = data[...]
    corner_error = _worst(reference, actual)

    def microphones(corners: np.ndarray) -> np.ndarray:
        return np.einsum("ri,rit->rt", weights, corners.reshape(len(weights), 8, -1))

    result = microphones(actual)
    return result, corner_error, _worst(microphones(reference), result)


def run(executable: Path, engine: Any) -> tuple[np.ndarray, float, float]:
    """Prepare compiled inputs on private copies before the next source overwrites comms."""
    from fdtd.rotate_sim_data import fold_fcc_sim_data, rotate_sim_data, sort_sim_data

    with TemporaryDirectory() as name:
        folder = Path(name)
        for filename in ("sim_consts.h5", "vox_out.h5", "sim_mats.h5", "comms_out.h5"):
            shutil.copyfile(filename, folder / filename)
        rotate_sim_data(folder)
        if engine.fcc:
            fold_fcc_sim_data(folder)
        sort_sim_data(folder)
        with h5py.File(folder / "sim_consts.h5", "r") as constants:
            if constants["fcc_flag"][()] != (2 if engine.fcc else 0):
                raise ValueError("expected Cartesian or folded FCC data")
        subprocess.run([executable], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        return compare_output(
            folder / "sim_outs.h5", engine.u_out[engine.out_reorder], engine.out_alpha
        )
