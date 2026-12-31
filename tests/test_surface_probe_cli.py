"""Check the surface-probe report with local material profiles."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import Air, load_material_profile

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "configs/materials"
CABIN = PROFILES / "illustrative_cabin.json"


def _run(monkeypatch: pytest.MonkeyPatch, args: str, profile: Path = CABIN) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_surface_probe

    monkeypatch.setattr(sys, "argv", ["check_surface_probe.py", str(profile), *args.split()])
    check_surface_probe.main()


@pytest.mark.parametrize(
    "args, air",
    [
        ("headliner --heights-m 0.30 0.010 --frequencies 500 1000", Air()),
        (
            "door_panel --heights-m 0.30 0 --frequencies 500 --frequencies 1000 --air 1.25 300",
            Air(rho0=1.25, c0=300),
        ),
    ],
)
def test_probe_report_uses_material_and_air(
    args: str, air: Air, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(monkeypatch, args)
    result = capsys.readouterr()
    assert not result.err and "Simulation only" in result.out
    header = (
        "Hz | Re R | Im R | Re plane | Im plane | Plane error | Re image | Im image | Image error"
    )
    rows = result.out.split(header + "\n")[1].splitlines()
    table = np.array([row.split(" | ") for row in rows], dtype=float)
    assert table.shape == (2, 9) and np.isfinite(table).all()
    np.testing.assert_array_equal(table[:, 0], [500, 1000])
    model = load_material_profile(CABIN).surfaces[args.split()[0]].model
    z = model.surface_impedance(table[:, 0], air=air)
    target = (z - air.z0) / (z + air.z0)
    np.testing.assert_allclose(table[:, 1] + 1j * table[:, 2], target, atol=1e-8)
    for i in (3, 6):
        estimate = table[:, i] + 1j * table[:, i + 1]
        np.testing.assert_allclose(table[:, i + 2], abs(estimate - target), atol=1e-8)


def test_bad_inputs_leave_no_table(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def reject(args: str, profile: Path = CABIN) -> str:
        with pytest.raises(SystemExit) as exc:
            _run(monkeypatch, args, profile)
        result = capsys.readouterr()
        assert exc.value.code == 2 and not result.out and "error:" in result.err
        return result.err

    for options in (
        "0 0",
        "0.01 0.01",
        "0.01 0.02",
        "0.30 -0.01",
        "nan 0",
        "0.30 inf",
        "0.30 0 --air 1.25 nan",
        "0.30 0 --frequencies inf",
        "0.30 0 --heights-m 0.40 0.01",
        "0.30 0 --air 1.25 300 --air 1.204 343",
    ):
        reject(f"headliner --frequencies 500 --heights-m {options}")

    assert "Miki" in reject("headliner --heights-m 0.3 0.01 --frequencies 500 16000")
    assert "lupescu" in reject(
        "carpet --heights-m 0.3 0.01 --frequencies 1000 1500", PROFILES / "trim_comparison.json"
    )
