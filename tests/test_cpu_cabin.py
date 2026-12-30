"""Exercise a generated cabin, the CPU solver, RIR metrics and HDF5 together."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("pyroomacoustics", minversion="0.11.1")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.solvers.pra_adapter import simulate_rir
from cabinrir.solvers.rir_tensor import load_hdf5

ROOT = Path(__file__).resolve().parents[1]


def test_driver_blocks_only_the_cross_cabin_direct_path() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    responses = []
    for driver in (False, True):
        cabin = build_cabin(spec, seats=True, occupants=driver)
        # Suppress reflections for an independent check of line of sight.
        materials = {tag: {"absorption": [1.0] * 7, "scattering": 0.2} for tag in set(cabin.tags)}
        result = simulate_rir(
            cabin.mesh.vertices,
            cabin.mesh.faces,
            cabin.tags,
            materials,
            source_positions=[[0.785, -0.55, 0.90]],
            receiver_positions=[[0.785, 0.0, 0.90], [1.32, -0.55, 0.90]],
            seed=37,
        )
        responses.append(result.rirs[0])
    vacant, occupied = responses
    assert vacant[0].any() and not occupied[0].any()
    assert occupied[1].any()
    np.testing.assert_allclose(occupied[1], vacant[1], atol=1e-6)


def test_hatchback_example(tmp_path: Path) -> None:
    output = tmp_path / "driver.h5"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/simulate_hatchback.py"),
            "--driver",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        check=True,
    )
    result = load_hdf5(output)
    assert result.rirs.shape == (1, 2, 1920)
    assert np.all(np.sum(result.rirs**2, axis=-1) > 0)
    scene = result.metadata["cabin_spec"]
    assert scene["occupants"] and "occupant" in scene["tags"]
    assert scene["configuration"]["body_class"] == "hatchback"
    assert len(result.metadata["descriptors"]["channels"]) == 2
    assert result.metadata["descriptors"]["msc"]["pairs"][0]["channels"] == [0, 1]
