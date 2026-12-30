"""Opt-in CPU checks with the external PFFDTD environment in the scene guide."""

import os
from pathlib import Path

import pytest

if "CABINRIR_PFFDTD_TRIAL" not in os.environ:
    pytest.skip(
        "set CABINRIR_PFFDTD_TRIAL to the isolated experiment directory", allow_module_level=True
    )

import numpy as np
import trimesh

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import build_shell
from cabinrir.materials import load_material_profile
from cabinrir.solvers.pffdtd_adapter import simulate_burst

ROOT = Path(__file__).resolve().parents[1]
TRIAL = Path(os.environ["CABINRIR_PFFDTD_TRIAL"])
SETTINGS = {
    "python_executable": TRIAL / "env/bin/python",
    "pffdtd_root": TRIAL / "pffdtd",
    "profile": load_material_profile(ROOT / "configs/materials/illustrative_cabin.json"),
}


@pytest.mark.parametrize("fcc", [False, True])
def test_occupied_hatchback(fcc: bool) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, c0=343.2)
    points = dict(
        source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80], [0.95, -0.03, 0.81]],
        receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
    )
    reverse = simulate_burst(shell, spec=spec, fcc=fcc, **points, **SETTINGS)
    forward = simulate_burst(shell, spec=spec, fcc=fcc, direction="forward", **points, **SETTINGS)
    assert reverse.direction == "reciprocal" and reverse.energy_fraction.shape == (2,)
    assert forward.direction == "forward" and forward.energy_fraction.shape == (3,)
    assert forward.time_step_s == reverse.time_step_s
    assert forward.samples.shape[:2] == (3, 2)
    error = np.linalg.norm(forward.samples - reverse.samples, axis=-1)
    relative = error / np.linalg.norm(forward.samples, axis=-1)
    print(f"Maximum relative error {relative.max():.6g}")
    assert relative.max() < 0.01


@pytest.mark.parametrize(
    ("ppw", "fcc", "expected"),
    [
        (8, False, [0.02267, 0.04694]),
        (8, True, [0.17298, 0.14962]),
        (10, False, [0.03243, 0.03582]),
        (10, True, [0.08821, 0.04829]),
        (12, False, [0.01876, 0.02509]),
        (12, True, [0.04031, 0.05627]),
    ],
)
def test_direct_burst_before_reflections(ppw: int, fcc: bool, expected: list[float]) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec, c0=343.2)
    source = [1.20, -0.01, 0.61]
    receivers = [[1.32, 0.04, 0.60], [1.00, -0.07, 0.60]]
    result = simulate_burst(
        shell,
        spec=spec,
        fcc=fcc,
        ppw=ppw,
        source_positions=[source],
        receiver_positions=receivers,
        **SETTINGS,
    )
    assert result.direction == "forward" and result.energy_fraction.shape == (1,)
    # Bound numerical propagation by one stencil link per step, even for high frequencies.
    h = 343.2 / (ppw * 2000)
    step = np.sqrt(2) * h if fcc else h
    radius = (2 if fcc else 1) * np.sqrt(3) * h + step
    _, gaps, _ = trimesh.proximity.closest_point_naive(shell.mesh, [source, *receivers])
    earliest = (gaps[0] + min(gaps[1:]) - 2 * radius) * result.time_step_s / step
    t = np.arange(result.samples.shape[-1]) * result.time_step_s
    distances = np.linalg.norm(np.asarray(receivers) - source, axis=1)
    errors = []
    for r, trace in zip(distances, result.samples[0], strict=True):
        tau = r / 343.2
        assert tau + 0.00115 < earliest
        gate = (t >= tau) & (t < tau + 0.00115)
        s = t[gate] - tau
        reference = np.sin(np.pi * s / 0.006) ** 4 * np.sin(2000 * np.pi * s) / (4 * np.pi * r)
        errors.append(np.linalg.norm(trace[gate] - reference) / np.linalg.norm(reference))
    # Regression values on these grids, not an acoustic accuracy requirement.
    np.testing.assert_allclose(errors, expected, rtol=0, atol=1e-4)
