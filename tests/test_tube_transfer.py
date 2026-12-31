"""Recover face impedance from two synthetic tube microphone pressures."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import Air
from cabinrir.materials._report import SweepReference


@pytest.fixture
def tube() -> SweepReference:
    air = Air(rho0=1.25, c0=300)
    return SweepReference(air, "tube-transfer", front_air_m=0.075, tube_spacing_m=0.05)


def test_recover_face_from_two_pressure_waves(tube: SweepReference, tmp_path: Path) -> None:
    # The microphone spacing is a quarter wavelength at 1.5 kHz.
    hz = np.array([500, 1000, 1500, 2000])
    reflection = np.array([0, 0.2 + 0.4j, 0.5, 0.5])

    def pressure(x: float) -> np.ndarray:
        # x increases toward the source with exp(+jωt).
        incident = np.exp(2j * np.pi * hz * x / 300)
        return incident + reflection * incident.conj()

    h = pressure(0.075) / pressure(0.125)
    assert abs(h[-1]) > 1
    path = tmp_path / "tube.csv"
    np.savetxt(path, np.column_stack((hz, h.real, h.imag)), delimiter=",")
    sweep = tube.read_sweep(path)
    np.testing.assert_array_equal(sweep.grid, hz)
    expected = 375 * (1 + reflection) / (1 - reflection)
    np.testing.assert_allclose(sweep.impedance, expected, rtol=1e-13)
    np.testing.assert_array_equal(sweep.ratio, h)
    assert sweep.digest == sha256(path.read_bytes()).hexdigest()

    # Without the air correction, the same H gives R at the near microphone.
    # Its 75 mm offset reverses the sign at 1 kHz (quarter wavelength each way).
    _, near, _ = replace(tube, front_air_m=0).read(path)
    r_near = (near - 375) / (near + 375)
    np.testing.assert_allclose(r_near, reflection * [-1j, -1, 1j, 1], rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("c0", "spacing", "hz"),
    [(300, 0.05, 300), (300, 0.05, 2400), (343, 0.0343, 4000), (343.4, 0.01, 1717)],
)
def test_open_spacing_band(tmp_path: Path, c0: float, spacing: float, hz: int) -> None:
    tube = SweepReference(Air(c0=c0), "tube-transfer", tube_spacing_m=spacing)
    path = tmp_path / "edge.csv"
    path.write_text(f"{hz},0,-1\n")
    with pytest.raises(ValueError, match="line 1.*spacing"):
        tube.read(path)


@pytest.mark.parametrize(
    "row",
    [
        "1500,0.8,0.6",  # Reversed microphone ratio for the 1.5 kHz case above.
        "1500,0.2,0",  # Lossless even if complex division rounds |R| below one.
        "1500,1,-1e-16",  # Active power too small to distinguish |R| from one.
        "1500,1e16,-1",  # Near a pressure node in the denominator.
        "nan,0,-1",
        "1500,nan,-1",
        "1500,0,-inf",
        "1500,0",
        "1500,0,-1,0",
    ],
)
def test_reject_invalid_transfer_at_its_line(
    tube: SweepReference, tmp_path: Path, row: str
) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(f"500,0,-1\n{row}\n")
    with pytest.raises(ValueError, match="line 2: expected Hz, Re H, Im H"):
        tube.read(path)
