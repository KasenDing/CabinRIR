"""Check the axial probe against the original propagating and evanescent spectra."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import Air, load_material_profile
from cabinrir.materials._report import SweepReference

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts/archive"))
    import check_surface_probe

    return check_surface_probe


def _field(k: float, y: complex, s: float, length: float) -> tuple[complex, complex]:
    """Integrate on the original contour from -j infinity through 0 to 1."""
    x, weight = np.polynomial.legendre.leggauss(32)
    # Short uniform panels resolve the narrow peak near -y. For these cases
    # kL >= 2.8, so the evanescent amplitude at -20j is below exp(-56).
    evanescent = -1j * (np.arange(400)[:, None] + (x + 1) / 2) / 20
    w = np.concatenate(((x + 1) / 2, evanescent.ravel()))
    dw = np.concatenate((weight / 2, np.tile(1j * weight / 40, 400)))
    dp = -1j * k / (4 * np.pi) * np.exp(-1j * k * length * w) * (w - y) / (w + y) * dw
    direct = np.exp(-1j * k * s) / (4 * np.pi * s)
    return direct + dp.sum(), direct * (1 + 1 / (1j * k * s)) - (w * dp).sum()


@pytest.mark.parametrize("tag", ["headliner", "carpet"])
def test_compare_with_paired_csv(probe: ModuleType, tmp_path: Path, tag: str) -> None:
    air = Air()
    model = (
        load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
        .surfaces[tag]
        .model
    )
    f = np.array([500, 1000])
    ks = 2 * np.pi * f / air.c0
    ys = air.z0 / model.surface_impedance(f, air=air)
    source, height = 0.30, 0.010
    s, length = source - height, source + height
    p, q = np.array([_field(k, y, s, length) for k, y in zip(ks, ys, strict=True)]).T

    path = tmp_path / "paired.csv"
    u = q / air.z0
    np.savetxt(path, np.column_stack((f, p.real, p.imag, u.real, u.imag)), delimiter=",")
    _, z, _ = SweepReference(air, "pressure-velocity", front_air_m=height).read(path)
    plane = (z - air.z0) / (z + air.z0)

    # Solve for the two source strengths directly using spherical spreading.
    def wave(distance: float) -> np.ndarray:
        g = np.exp(-1j * ks * distance) / (4 * np.pi * distance)
        return np.column_stack((g, g * (1 + 1 / (1j * ks * distance))))

    reflected = wave(length)
    reflected[:, 1] *= -1
    matrix = np.stack((wave(s), reflected), axis=-1)
    amplitudes = np.linalg.solve(matrix, np.stack((p, q), axis=1)[..., None])[..., 0]
    image = amplitudes[:, 1] / amplitudes[:, 0]
    assert abs(image[0]) > 1  # Keep apparent negative absorption visible.
    estimates = [probe.apparent(k, y, source, height) for k, y in zip(ks, ys, strict=True)]
    np.testing.assert_allclose(estimates, np.column_stack((plane, image)), rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [0.1, 10, 1000])
def test_face_boundary_and_rigid_image(probe: ModuleType, k: float) -> None:
    for y in (0, 1, 0.35 + 0.4j, 0.1 - 1.2j):
        plane, _ = probe.apparent(k, y, 0.30, 0)
        assert abs(plane - (1 - y) / (1 + y)) < 1e-12
    _, image = probe.apparent(k, 0, 0.3, 0.02)
    assert abs(image - 1) < 1e-12


def test_normal_match_still_reflects_a_nearby_source(probe: ModuleType) -> None:
    near = probe.apparent(10, 1, 0.30, 0.01)
    far = probe.apparent(10, 1, 1e5, 0.01)
    for a, b in zip(near, far, strict=True):
        assert abs(a) > 0.01
        assert abs(b) < 1e-6


def test_unresolved_or_active_boundary(probe: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    for y in (-1, 1j, np.nan):
        with pytest.raises(ValueError, match="conductance"):
            probe.apparent(10, y, 0.3, 0.01)
    monkeypatch.setattr(probe, "_reflected", lambda kl, y, order: (1 / order, 0))
    with pytest.raises(ValueError, match="unresolved"):
        probe.apparent(10, 1, 0.3, 0.01)
