"""Synthetic SOFA TF subsets with netCDF dimension scales and no measured data."""

from pathlib import Path

import pytest

from cabinrir.geometry import DeviceSpec

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import h5py
import numpy as np

from cabinrir.rendering import DirectPath, load_sofa_directivity

FREQ = np.array([500.0, 1000.0, 2000.0])
DIRECTIONS = [[90, 0, 1], [0, 0, 1], [180, 0, 1], [270, 30, 1]]
GAIN = np.array([[0.5j, 0.2, 0.3 - 0.1j], [1, 1, 1], [-0.1j, 0.3j, 0.4], [0, 0.7j, 0.6]])


def _sofa(folder: Path, role: str) -> Path:
    source = role == "source"
    path = folder / f"{role}.sofa"
    data = GAIN * [2 + 1j, -3j, -1 + 2j]  # Complex reference in the second direction.
    data = data[None, :, :] if source else data[:, None, :]
    with h5py.File(path, "w") as f:
        f.attrs.update(
            Conventions=np.bytes_("SOFA"),
            Version="2.1",
            DataType="TF",
            RoomType="free field",
            SOFAConventions="FreeFieldDirectivityTF" if source else "GeneralTF",
            SOFAConventionsVersion="1.1" if source else "2.0",
        )
        for key, size in zip("ICEMRN", (1, 3, 1, *data.shape)):
            f.create_dataset(key, data=FREQ if key == "N" else np.zeros(size)).make_scale(key)
        f["N"].attrs.update(LongName="frequency", Units=np.bytes_("hertz"))

        def field(name: str, dims: str, values: object) -> None:
            var = f.create_dataset(name, data=values, dtype="f8")
            for axis, dim in enumerate(dims):
                var.dims[axis].attach_scale(f[dim])
            if values is DIRECTIONS:
                var.attrs.update(Type="spherical", Units=np.bytes_("degree, degree, metre"))
            elif name.endswith(("Position", "View")):
                var.attrs.update(Type="cartesian", Units="metre")

        origin = [[0, 0, 0]]
        field("ListenerPosition", "IC", origin)
        field("EmitterPosition", "EC", origin)
        field("SourcePosition", "IC" if source else "MC", origin if source else DIRECTIONS)
        field("ReceiverPosition", "RC" if source else "IC", DIRECTIONS if source else origin)
        if source:
            for label in ("Source", "Listener"):
                field(label + "View", "IC", [[1, 0, 0]])
                field(label + "Up", "IC", [[0, 0, 1]])
        field("Data.Real", "MRN", data.real)
        field("Data.Imag", "MRN", data.imag)
    return path


@pytest.mark.parametrize("role", ["source", "receiver"])
def test_lookup_normalizes_complex_reference_and_preserves_order(tmp_path: Path, role: str) -> None:
    path = _sofa(tmp_path, role)
    pattern = load_sofa_directivity(path, role=role)
    assert pattern.role == role
    np.testing.assert_array_equal(pattern.frequencies_hz, FREQ)
    np.testing.assert_allclose(pattern.gain([1, 0, 0], FREQ), np.ones(3))
    indices = [2, 0, 2, 1]
    gain = pattern.gain([0, -np.sqrt(3) / 2, 0.5], FREQ[indices])
    np.testing.assert_allclose(gain, GAIN[3, indices], atol=1e-14)
    with pytest.raises(ValueError):
        load_sofa_directivity(path, role="receiver" if role == "source" else "source")


def test_direct_transfer_uses_local_bearings_and_one_propagation(tmp_path: Path) -> None:
    source = load_sofa_directivity(_sofa(tmp_path, "source"), role="source")
    mic = load_sofa_directivity(_sofa(tmp_path, "receiver"), role="receiver")
    path = DirectPath(
        DeviceSpec(position_m=(0.2, 0, 0.8), orientation_deg=(0, 0, -90)),
        DeviceSpec(position_m=(2.2, 0, 0.8), orientation_deg=(0, 0, 0)),
    )
    response = path.transfer(
        FREQ,
        source_gain=source.gain(path.departure_xyz, FREQ),
        receiver_gain=mic.gain(path.arrival_xyz, FREQ),
    )
    expected = GAIN[0] * GAIN[2] * np.exp(-2j * np.pi * FREQ * 2 / 343) / (8 * np.pi)
    np.testing.assert_allclose(response, expected, atol=1e-14)


def test_requires_sampled_frequencies_and_unit_bearings(tmp_path: Path) -> None:
    pattern = load_sofa_directivity(_sofa(tmp_path, "receiver"), role="receiver")
    for bearing in ([0, 0, 1], [2, 0, 0], [0, 0, 0], [np.nan, 0, 1], [1, 0]):
        with pytest.raises(ValueError):
            pattern.gain(bearing, FREQ)
    for frequencies in ([500, 750], [], [np.inf], [[500]]):
        with pytest.raises(ValueError):
            pattern.gain([1, 0, 0], frequencies)


@pytest.mark.parametrize(
    ("field", "key", "value"),
    [
        ("/", "SOFAConventionsVersion", "1.0"),
        ("/", "RoomType", "reverberant"),
        ("N", "Units", "kilohertz"),
        ("N", 0, 0),
        ("N", 1, 500),
        ("N", 2, np.inf),
        ("SourceView", 0, [0, 1, 0]),
        ("ListenerUp", 0, [0, 0, -1]),
        ("EmitterPosition", 0, [0.1, 0, 0]),
        ("ReceiverPosition", "Units", "radian, radian, metre"),
        ("ReceiverPosition", 0, [90, 0, 0]),
        ("ReceiverPosition", 0, [90, 0, 2]),
        ("ReceiverPosition", 0, [np.nan, 0, 1]),
        ("ReceiverPosition", 1, [45, 0, 1]),  # No on-axis measurement.
        ("ReceiverPosition", 2, DIRECTIONS[1]),
        ("ReceiverPosition", 2, DIRECTIONS[0]),
        ("Data.Imag", (0, 1, 1), 0),  # Zero reference at 1 kHz.
        ("Data.Real", (0, 3, 1), np.nan),
        ("Data.Real", (0, 3, 1), 9.969209968386869e36),
        ("Data.Imag", "_FillValue", -3.0),
        ("Data.Real", "scale_factor", 0.01),
    ],
)
def test_rejects_invalid_file(tmp_path: Path, field: str, key: object, value: object) -> None:
    path = _sofa(tmp_path, "source")
    with h5py.File(path, "r+") as f:
        if isinstance(key, str):
            f[field].attrs[key] = value
        else:
            f[field][key] = value
    with pytest.raises(ValueError):
        load_sofa_directivity(path, role="source")


def test_rejects_wrong_tf_shape(tmp_path: Path) -> None:
    path = _sofa(tmp_path, "receiver")
    with h5py.File(path, "r+") as f:
        del f["Data.Imag"]
        f["Data.Imag"] = np.zeros((1, 4, 3))
    with pytest.raises(ValueError):
        load_sofa_directivity(path, role="receiver")


def test_rejects_wrong_scale_with_matching_length(tmp_path: Path) -> None:
    path = _sofa(tmp_path, "source")
    with h5py.File(path, "r+") as f:
        dim = f["Data.Real"].dims[2]
        dim.detach_scale(f["N"])
        dim.attach_scale(f["C"])
    with pytest.raises(ValueError, match="dimension"):
        load_sofa_directivity(path, role="source")


@pytest.mark.parametrize("role", ["source", "receiver"])
def test_sofar_interoperability(tmp_path: Path, role: str) -> None:
    """Optional round trip with an independent SOFA writer and validator."""
    sf = pytest.importorskip("sofar", minversion="1.3.1")
    path = tmp_path / "synthetic.sofa"
    if role == "source":
        sofa = sf.Sofa("FreeFieldDirectivityTF", version="1.1", mandatory=True)
        sofa.GLOBAL_DatabaseName = "Synthetic"
        sofa.GLOBAL_SourceType = "Synthetic point source"
        sofa.GLOBAL_SourceManufacturer = "None"
        sofa.SourcePosition_Reference = "Acoustic center at the emitter"
        sofa.SourceView_Reference = "Forward acoustic axis (+X)"
        sofa.SourceUp_Reference = "Top of source (+Z)"
        sofa.ReceiverPosition = np.asarray(DIRECTIONS, dtype=float)
        response = GAIN[None, :, :]
    else:
        sofa = sf.Sofa("GeneralTF", version="2.0", mandatory=True)
        sofa.SourcePosition = np.asarray(DIRECTIONS, dtype=float)
        response = GAIN[:, None, :]
    sofa.GLOBAL_Title = "Synthetic free-field response"
    sofa.N = FREQ
    sofa.Data_Real, sofa.Data_Imag = response.real, response.imag
    sf.write_sofa(str(path), sofa)
    sf.read_sofa(str(path), verify=True)
    pattern = load_sofa_directivity(path, role=role)
    np.testing.assert_allclose(pattern.gain([0, 1, 0], FREQ), GAIN[0])
