"""Exercise a generated cabin, the CPU solver, RIR metrics and HDF5 together."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("pyroomacoustics", minversion="0.11.1")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.rendering import device_positions, render_microphones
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


def test_rotated_device_cannot_place_a_microphone_inside_the_driver() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    cabin = build_cabin(spec, occupants=True)
    device = DeviceSpec(position_m=(0.785, -0.25, 0.90), orientation_deg=(0, 0, 90))
    # The second microphone rotates toward -Y into the occupied head.
    receivers = device_positions(device, [[0.06, 0, 0], [-0.105, 0, 0]])
    materials = {tag: {"absorption": [0.3] * 7, "scattering": 0.2} for tag in set(cabin.tags)}
    with pytest.raises(ValueError, match="strictly inside"):
        simulate_rir(
            cabin.mesh.vertices,
            cabin.mesh.faces,
            cabin.tags,
            materials,
            source_positions=[[1.32, 0, 0.90]],
            receiver_positions=receivers,
            seed=37,
        )


@pytest.mark.parametrize("device_mics", [False, True])
def test_hatchback_example(tmp_path: Path, device_mics: bool) -> None:
    output = tmp_path / "driver.h5"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/simulate_hatchback.py"),
            "--driver",
            *(["--device-mics"] if device_mics else []),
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
    if device_mics:
        assert scene["receiver_device"] == {
            "arbitrary_device_index": 0,
            "offsets_m": [[-0.06, 0, 0], [0.06, 0, 0]],
        }
        positions = [[0.46, -0.22, 0.85], [0.58, -0.22, 0.85]]
    else:
        assert "receiver_device" not in scene
        positions = [[0.785, 0.0, 0.90], [1.32, -0.55, 0.90]]
    np.testing.assert_allclose(result.metadata["receiver_positions"], positions, atol=1e-14)
    rendered = render_microphones(result, [[1.0]], sample_rate_hz=16000)
    np.testing.assert_allclose(rendered, result.rirs[0], atol=1e-14)
    assert scene["occupants"] and "occupant" in scene["tags"]
    assert scene["configuration"]["body_class"] == "hatchback"
    assert len(result.metadata["descriptors"]["channels"]) == 2
    assert result.metadata["descriptors"]["msc"]["pairs"][0]["channels"] == [0, 1]
