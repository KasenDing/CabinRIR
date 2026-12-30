"""Storage fixtures only. These samples are independent of any acoustic solver."""

import json
from pathlib import Path
from typing import Any

import pytest

from cabinrir.geometry import load_cabin_spec

pytest.importorskip("h5py")
import h5py
import numpy as np

from cabinrir.materials import load_material_profile
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5, save_hdf5

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def metadata() -> dict[str, Any]:
    return {
        "cabin_spec": load_cabin_spec(CONFIGS / "examples/sedan_envelope.json").to_dict(),
        "material_spec": load_material_profile(
            CONFIGS / "materials/illustrative_cabin.json"
        ).to_dict(),
        "solver_version": "storage-fixture 1.0",
        "direction": "forward",
        "seed": 42,
        "crossover_hz": None,
        "c0": 343.0,
        "source_positions": [[0.7, -0.4, 0.5], [0.7, 0.4, 0.5]],
        "receiver_positions": [[1.2, -0.2, 1], [1.2, 0, 1], [1.2, 0.2, 1]],
    }


@pytest.fixture
def samples() -> np.ndarray:
    data = np.arange(2 * 3 * 31, dtype=np.float32).reshape(2, 3, 31) / 13
    data[1, 2, :3] = [-0.0, -0.125, np.finfo(np.float32).smallest_subnormal]
    return data


@pytest.mark.parametrize(("rate", "direction"), [(16000, "forward"), (48000, "reciprocal")])
def test_round_trip(
    tmp_path: Path, metadata: dict[str, Any], samples: np.ndarray, rate: int, direction: str
) -> None:
    metadata["direction"] = direction
    if direction == "reciprocal":
        metadata["crossover_hz"] = 2400.5
        metadata["descriptors"] = {"T60_s": [[0.3, 0.4, 0.2], [0.4, 0.5, 0.2]]}
        metadata["extra"] = {"labels": ["左", "右"], "settings": [True, None, 17]}
    path = tmp_path / "output.h5"
    tensor = RIRTensor(samples, rate, metadata)
    save_hdf5(path, tensor)
    with h5py.File(path) as file:
        assert file.attrs["schema"] == "cabinrir.rir.v1"
        assert file.attrs["sample_rate_hz"] == rate
        assert file["rirs"].shape == (2, 3, 31)
        assert file["rirs"].dtype == np.float32
        assert json.loads(file["metadata"].asstr()[()]) == metadata
    loaded = load_hdf5(path)
    assert loaded.sample_rate_hz == rate and loaded.metadata == metadata
    assert loaded.rirs.dtype == np.float32
    assert loaded.rirs.shape == samples.shape
    assert loaded.rirs.tobytes() == samples.tobytes()
    with pytest.raises(FileExistsError):
        save_hdf5(path, RIRTensor(-samples, rate, metadata))
    assert load_hdf5(path).rirs.tobytes() == samples.tobytes()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("cabin_spec", {}),
        ("material_spec", "file.json"),
        ("solver_version", " "),
        ("seed", True),
        ("seed", 1.5),
        ("direction", "reverse"),
        ("crossover_hz", 8000),
        ("crossover_hz", -1),
        ("c0", 0),
        ("c0", float("inf")),
        ("source_positions", [[1, 2, 3]]),
        ("source_positions", [[1, 2, 3], [1, 2, 3, 4]]),
        ("receiver_positions", [[1, True, 3]] * 3),
        ("receiver_positions", [[1, 2, float("nan")]] * 3),
        ("descriptors", []),
    ],
)
def test_invalid_metadata(
    metadata: dict[str, Any], samples: np.ndarray, key: str, value: Any
) -> None:
    with pytest.raises(ValueError, match=key):
        RIRTensor(samples, 16000, {**metadata, key: value})


def test_required_fields(metadata: dict[str, Any], samples: np.ndarray) -> None:
    for field in metadata:
        incomplete = metadata.copy()
        del incomplete[field]
        with pytest.raises(ValueError, match=field):
            RIRTensor(samples, 16000, incomplete)


@pytest.mark.parametrize("value", [float("nan"), float("-inf"), (1, 2), {1: "x"}, object()])
def test_lossy_json(metadata: dict[str, Any], samples: np.ndarray, value: Any) -> None:
    metadata["descriptors"] = {"nested": [value]}
    with pytest.raises(ValueError, match="JSON"):
        RIRTensor(samples, 16000, metadata)


def test_invalid_tensor(metadata: dict[str, Any], samples: np.ndarray) -> None:
    for rate in (44100, 16000.0, True):
        with pytest.raises(ValueError, match="sample_rate_hz"):
            RIRTensor(samples, rate, metadata)
    for invalid in (
        samples[0],
        samples[:0],
        samples[:, :0],
        samples[:, :, :0],
        samples.astype(np.float64),
        np.ma.masked_less(samples, 0),
    ):
        with pytest.raises(ValueError, match="rirs"):
            RIRTensor(invalid, 16000, metadata)


def test_revalidate_before_save(
    tmp_path: Path, metadata: dict[str, Any], samples: np.ndarray
) -> None:
    path = tmp_path / "invalid.h5"
    tensor = RIRTensor(samples, 16000, metadata)
    samples[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite samples"):
        save_hdf5(path, tensor)
    samples[0, 0, 0] = 0
    metadata["source_positions"].pop()
    with pytest.raises(ValueError, match="source_positions"):
        save_hdf5(path, tensor)
    assert not path.exists()


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("schema", None, "schema"),
        ("sample_rate_hz", None, "sample_rate_hz"),
        ("rirs", None, "rirs"),
        ("metadata", None, "metadata"),
        ("schema", "cabinrir.rir.v2", "schema"),
        ("sample_rate_hz", 48000.5, "sample_rate_hz"),
        ("sample_rate_hz", 8000, "sample_rate_hz"),
        ("rirs", np.zeros((2, 3, 1), dtype=np.float64), "float32"),
        ("rirs", np.full((2, 3, 1), np.inf, dtype=np.float32), "finite samples"),
        ("rirs", np.zeros((3, 2, 1), dtype=np.float32), "source_positions"),
        ("rirs", np.zeros((2, 3), dtype=np.float32), "rirs"),
        ("metadata", 11, "UTF-8"),
        ("metadata", ["{}"], "scalar"),
        ("metadata", "{", "UTF-8 JSON"),
        ("metadata", '{"seed":1,"seed":2}', "duplicate"),
        ("metadata", "[]", "metadata"),
    ],
)
def test_invalid_file(
    tmp_path: Path,
    metadata: dict[str, Any],
    samples: np.ndarray,
    field: str,
    bad_value: Any,
    message: str,
) -> None:
    path = tmp_path / "bad.h5"
    save_hdf5(path, RIRTensor(samples, 16000, metadata))
    with h5py.File(path, "r+") as file:
        target = file.attrs if field in file.attrs else file
        del target[field]
        if bad_value is not None:
            target[field] = bad_value
    with pytest.raises(ValueError, match=message):
        load_hdf5(path)
