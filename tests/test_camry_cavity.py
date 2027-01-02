"""Offline synthetic tests for Camry surface closure and closed-cavity volume checks."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def cavity(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import _camry_cavity

    return _camry_cavity


def _box_shells(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    floor_hole: tuple[float, float, float, float] | None = None,
):
    """Build quad shell faces of a box, optionally omitting a rectangular floor cutout."""
    import numpy as np

    faces = [
        # Top (z1), Front (x0), Rear (x1), Left (y0), Right (y1)
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)],
    ]
    if floor_hole is None:
        faces.append([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)])
    else:
        hx0, hx1, hy0, hy1 = floor_hole
        # Four strips around the rectangular opening in the bottom (z = z0) sheet.
        for ax, bx, ay, by in (
            (x0, hx0, y0, y1),
            (hx1, x1, y0, y1),
            (hx0, hx1, y0, hy0),
            (hx0, hx1, hy1, y1),
        ):
            faces.append([(ax, ay, z0), (bx, ay, z0), (bx, by, z0), (ax, by, z0)])
    return np.asarray(faces, dtype=np.float32)


def test_hex_gauss_volume_exact_on_brick_wedge_pyramid_and_tet(cavity: ModuleType) -> None:
    pytest.importorskip("numpy")
    import numpy as np

    cube = [
        (0, 0, 0),
        (2, 0, 0),
        (2, 3, 0),
        (0, 3, 0),
        (0, 0, 4),
        (2, 0, 4),
        (2, 3, 4),
        (0, 3, 4),
    ]
    assert cavity._hex_gauss_volume(np.array([cube])) == pytest.approx(24.0)

    # Collapsed wedge (triangular prism): half the cube volume.
    wedge = [cube[0], cube[1], cube[2], cube[3], cube[4], cube[4], cube[7], cube[7]]
    assert cavity._hex_gauss_volume(np.array([wedge])) == pytest.approx(12.0)

    # Pyramid (top 4 corners collapsed to apex): one-third the base * height.
    apex = (1, 1.5, 4)
    pyramid = [cube[0], cube[1], cube[2], cube[3], apex, apex, apex, apex]
    assert cavity._hex_gauss_volume(np.array([pyramid])) == pytest.approx(8.0)

    # Degenerate tetrahedron (LS-DYNA convention: n4=n3, n5=n6=n7=n8=apex).
    tet = [cube[0], cube[1], cube[2], cube[2], cube[4], cube[4], cube[4], cube[4]]
    assert cavity._hex_gauss_volume(np.array([tet])) == pytest.approx(4.0)

    # Inverted element must raise.
    inverted = [cube[0], cube[3], cube[2], cube[1], cube[4], cube[7], cube[6], cube[5]]
    with pytest.raises(ValueError, match="negative Jacobian"):
        cavity._hex_gauss_volume(np.array([inverted]))


def test_closed_box_recovers_exact_volume_and_blocks_floor_cutout(cavity: ModuleType) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    import numpy as np

    bounds = ((-0.2, 2.2), (-0.2, 1.7), (-0.2, 1.4))
    seed = (1.0, 0.75, 0.6)
    exact_vol = 2.0 * 1.5 * 1.2  # 3.60 m³

    # 1. Open floor hole (0.4 x 0.4 m) must fail closure at small seal radius.
    open_faces = _box_shells(0.0, 2.0, 0.0, 1.5, 0.0, 1.2, floor_hole=(0.8, 1.2, 0.55, 0.95))
    h = 0.05
    occ_open = cavity._voxelize_shells_and_solids(open_faces, None, bounds, h)
    with pytest.raises(ValueError, match="not closed"):
        cavity._closed_cavity_volume(
            occ_open,
            label="open",
            comparable_step=None,
            bounds=bounds,
            h=h,
            seed_m=seed,
            seal_radius_m=0.05,
        )

    # 2. Explicit 2D XY hole-filling on the floor panel seals the opening and recovers volume.
    floor_only = open_faces[5:]
    floor_occ = cavity._voxelize_shells_and_solids(floor_only, None, bounds, h)
    floor_patch = cavity._fill_projected_holes(floor_occ, axis=2)
    assert floor_patch.sum() > 0

    # Check the opening center column is now blocked by floor_patch.
    ix_c = int(round((1.0 - bounds[0][0]) / h))
    iy_c = int(round((0.75 - bounds[1][0]) / h))
    assert floor_patch[ix_c, iy_c, :].any()

    est = cavity._closed_cavity_volume(
        occ_open | floor_patch,
        label="patched",
        comparable_step="empty",
        bounds=bounds,
        h=h,
        seed_m=seed,
        seal_radius_m=0.0,
    )
    assert est.sealed
    assert est.free_volume_m3 < exact_vol < est.free_volume_m3 + 2.0 * est.half_boundary_m3
    assert abs(est.volume_m3 - exact_vol) < est.half_boundary_m3

    # 3. Adding an interior solid block (0.5 x 0.5 x 0.5 m = 0.125 m³) reduces volume accordingly.
    block = np.array(
        [
            [
                (0.3, 0.3, 0.3),
                (0.8, 0.3, 0.3),
                (0.8, 0.8, 0.3),
                (0.3, 0.8, 0.3),
                (0.3, 0.3, 0.8),
                (0.8, 0.3, 0.8),
                (0.8, 0.8, 0.8),
                (0.3, 0.8, 0.8),
            ]
        ],
        dtype=np.float32,
    )
    occ_block = cavity._voxelize_shells_and_solids(open_faces, block, bounds, h) | floor_patch
    est_block = cavity._closed_cavity_volume(
        occ_block,
        label="with_block",
        comparable_step="seats",
        bounds=bounds,
        h=h,
        seed_m=seed,
        seal_radius_m=0.0,
    )
    assert est_block.volume_m3 == pytest.approx(exact_vol - 0.125, abs=est_block.half_boundary_m3)


def test_parse_added_masses_reads_trim_and_dummy_lumped_masses(cavity: ModuleType) -> None:
    lines = [
        b"*ELEMENT_MASS_PART\n",
        b"$ Roof\n",
        b" 2000222    1.5000000E-2             0.0\n",
        b"$ Floor front\n",
        b" 2000125   11.0000000E-3             0.0\n",
        b"$---Rear Pay load\n",
        b" 2000204&M3_1\n",
        b"*PARAMETER\n",
        b"R DUM_1         78.5\n",
        b"R DUM_2         62.2\n",
    ]
    added, dummies = cavity._parse_added_masses(lines)
    assert added == (
        ("Roof outer (missing headliner)", 2000222, pytest.approx(15.0)),
        ("Front floor (missing carpet)", 2000125, pytest.approx(11.0)),
    )
    assert dummies == (
        ("Driver dummy HIII 50th (lumped mass)", pytest.approx(78.5)),
        ("Passenger dummy HIII 5th (lumped mass)", pytest.approx(62.2)),
    )


def test_cavity_cli_requires_camry_and_verifies_sha384(tmp_path: Path) -> None:
    res_missing = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_vehicle_evidence.py"), "--cavity"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert res_missing.returncode == 2
    assert "--cavity requires --camry ZIP" in res_missing.stderr
    assert not res_missing.stdout

    bad = tmp_path / "wrong.zip"
    bad.write_bytes(b"invalid")
    res_bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "check_vehicle_evidence.py"),
            "--camry",
            str(bad),
            "--cavity",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert res_bad.returncode == 2
    assert "SHA-384" in res_bad.stderr
    assert not res_bad.stdout
