"""Offline checks of the PFFDTD experiment on analytic inputs."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu

SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_pffdtd.py"))


@pytest.mark.parametrize(("ppw", "fcc"), [(8, False), (10, True)])
def test_grid_clock(ppw: int, fcc: bool) -> None:
    courant = 0.999 if fcc else 0.999 / np.sqrt(3)
    h = 343.2 / (2000 * ppw)
    sim = SimpleNamespace(c=343.2, h=h, Ts=h * courant / 343.2, l=courant, l2=courant**2, fcc=fcc)
    check = cpu.check_clock
    check(sim, ppw, fcc)
    for key in ("c", "h", "Ts", "l", "l2"):
        bad = SimpleNamespace(**{**vars(sim), key: 1.001 * getattr(sim, key)})
        with pytest.raises(ValueError):
            check(bad, ppw, fcc)
    sim.fcc = not fcc
    with pytest.raises(ValueError):
        check(sim, ppw, fcc)


def test_blocked_links_require_reverse_and_cannot_wrap() -> None:
    check = cpu.check_links
    shape = (4, 5, 6)
    directions = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    nodes = np.array([37, 38])
    adjacent = np.ones((2, 6), dtype=bool)
    adjacent[0, 4] = adjacent[1, 5] = False
    check(shape, nodes, adjacent, directions)
    with pytest.raises(ValueError):  # Flat indices 41 and 42 cross a row boundary.
        check(shape, np.array([41, 42]), adjacent, directions)
    with pytest.raises(ValueError):
        check(shape, nodes[:1], adjacent[:1], directions)
    adjacent[1, 5] = True
    with pytest.raises(ValueError):
        check(shape, nodes, adjacent, directions)


@pytest.mark.parametrize("fcc", [False, True])
def test_stencil_requires_trilinear_weights(fcc: bool) -> None:
    axis = np.arange(10) * 0.02
    grid = SimpleNamespace(Nxyz=(10, 10, 10), h=0.02, xv=axis, yv=axis, zv=axis)
    corners = 2 + (2 if fcc else 1) * np.indices((2, 2, 2)).reshape(3, -1)
    nodes = np.ravel_multi_index(corners, grid.Nxyz)
    center = axis[corners].mean(axis=1)
    check = cpu.check_stencil
    check(grid, fcc, center, nodes, np.full(8, 0.125))
    with pytest.raises(ValueError):
        check(grid, fcc, center, nodes, np.full((1, 8), 0.125))
    # Two opposite corners also reproduce the center but change the source spectrum.
    with pytest.raises(ValueError):
        check(grid, fcc, center, nodes, np.array([0.5, 0, 0, 0, 0, 0, 0, 0.5]))


def test_energy_before_update_and_decay_after_source_stops() -> None:
    check = cpu.check_energy
    energy = np.array([0.0, 8, 10, 7.5, 2.5])
    losses = np.array([0.0, 0, 0, 2.5, 7.5, 8])
    work = np.array([0.0, 8, 10, 10, 10, 10])
    assert check(energy, losses, work, 2) == pytest.approx(0.25)
    for bad in (-0.01, np.nan, 2.51):
        with pytest.raises(ValueError):
            check(np.r_[energy[:-1], bad], losses, work, 2)
    with pytest.raises(ValueError):
        check(energy, losses[:-1], work, 2)
    with pytest.raises(ValueError):  # A balanced plateau still has no net decay.
        check(work[:-1], np.zeros_like(losses), work, 2)
    with pytest.raises(ValueError):
        check(energy, losses, np.r_[work[:-1], 0.0], 2)
    with pytest.raises(ValueError):
        check(energy, np.r_[losses[:-1], 1.0], work, 2)
    with pytest.raises(ValueError):
        check(energy, losses, np.r_[work[:-1], 11.0], 2)
    losses[3] = 0
    energy[3] = 10 + 2e-8  # Within the balance tolerance, outside the step tolerance.
    with pytest.raises(ValueError):
        check(energy, losses, work, 2)


def test_reciprocity_uses_worst_pair_in_physical_order() -> None:
    check = SCRIPT["reciprocity_db"]
    forward = np.arange(1, 7, dtype=float).reshape(2, 3, 1) * np.array([100.0, 0.0])
    reverse = forward.transpose(1, 0, 2).copy()
    reverse[0, 0, 1] = 0.1
    assert check(forward, reverse) == pytest.approx(-60.0)
    with pytest.raises(ValueError):
        check(forward, forward)
    for error in (1.0, np.nan):  # Exactly −40 dB on one pair must fail.
        reverse[0, 0, 1] = error
        with pytest.raises(ValueError):
            check(forward, reverse)
    forward[0, 0] = reverse[0, 0] = 0
    with pytest.raises(ValueError):
        check(forward, reverse)


def test_octave_spectrum_preserves_phase_and_continuous_time_scale() -> None:
    spectrum = SCRIPT["octave_spectrum"]
    results = []
    for dt in (0.999 / (16000 * np.sqrt(3)), 0.999 / 20000):
        t = np.arange(0.0, 0.026, dt)
        window = np.where(t < 0.006, np.sin(np.pi * t / 0.006) ** 4, 0.0)
        pulse = window * np.sin(2000 * np.pi * t)
        result = spectrum(pulse[None, None, :], dt)
        assert result.shape == (1, 1, 18)
        assert result[0, 0, 7] == pytest.approx(-0.001125j, abs=1e-12)
        results.append(result)
    np.testing.assert_allclose(*results, atol=1e-12)

    # A pulse halfway through the final 6 ms taper has half weight in every bin.
    impulse = np.zeros((1, 1, 520))
    impulse[0, 0, 460] = 1
    expected = 0.5 / 20000 * np.exp(-2j * np.pi * np.arange(19, 37) * 23 / 26)
    np.testing.assert_allclose(spectrum(impulse, 1 / 20000)[0, 0], expected, atol=1e-15)


def test_refinement_preserves_gain_and_phase_differences() -> None:
    difference = SCRIPT["relative_difference"]
    a = np.array([[[1, 1j], [1, 2]]])
    b = a * np.array([[[1j], [2]]])
    np.testing.assert_allclose(difference(a, b), [[np.sqrt(2), 1 / np.sqrt(2.5)]])
    np.testing.assert_allclose(difference(a, b), difference(b, a))
    with pytest.raises(ValueError):
        difference(a * 0, b * 0)


@pytest.mark.parametrize("with_binary", [False, True])
def test_upstream_failure_is_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_binary: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    scene = tmp_path / "scene.json"
    scene.touch()
    previous = tmp_path / "mmap_dat"
    previous.mkdir()
    sentinel = previous / "keep"
    sentinel.write_text("keep", encoding="utf-8")

    binary = Path("cpu double.x") if with_binary else None
    if binary:
        binary.touch()

    def fail(
        path: Path, ppw: int, fcc: bool, materials: Path | None, compiled: Path | None
    ) -> None:
        assert materials is None
        assert compiled == (tmp_path / binary if binary else None)
        assert path == scene and Path.cwd() != tmp_path
        assert not Path("mmap_dat").exists()
        Path("sim_consts.h5").touch()
        raise RuntimeError("upstream failure")

    run = SCRIPT["run_grid"]
    monkeypatch.setitem(run.__globals__, "_run_in_scratch", fail)
    with pytest.raises(RuntimeError, match="upstream failure"):
        run(Path("scene.json"), 8, False, compiled=binary)
    assert Path.cwd() == tmp_path
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "sim_consts.h5").exists()


def test_engine_materials_follow_room_order_and_active_branch_counts() -> None:
    check = cpu.check_loaded_materials
    tags = ["door_panel", "seat_fabric"]
    rows = np.zeros((2, 12, 3))
    rows[0, 0] = [0, 3, 0]
    rows[1, :2] = [[0.01, 3, 0.05], [0.02, 4, 0.06]]
    expected = {tags[0]: rows[0, :1].copy(), tags[1]: rows[1, :2].copy()}
    eng = SimpleNamespace(Nm=2, Mb=np.array([1, 2]), DEF=rows)
    check(eng, tags, expected)
    with pytest.raises(ValueError, match="order"):
        check(eng, tags[::-1], expected)
    eng.Mb[1] = 1
    with pytest.raises(ValueError, match="seat_fabric"):
        check(eng, tags, expected)
    eng.Mb[1] = 2
    eng.DEF[0, 0, 1] += 1e-10
    with pytest.raises(ValueError, match="door_panel"):
        check(eng, tags, expected)


def test_fitted_material_handoff(tmp_path: Path) -> None:
    import json

    pytest.importorskip("scipy")
    h5py = pytest.importorskip("h5py")
    profile = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
    root = tmp_path / "fits"
    scene = tmp_path / "scene.json"
    tags = ["dashboard_trim", "glass_windshield"]
    scene.write_text(json.dumps({"mats_hash": dict.fromkeys(reversed(tags), {})}), encoding="utf-8")
    prepare = SCRIPT["prepare_materials"]
    read = cpu.read_materials
    prepare(scene, profile, root, [8])
    with pytest.raises(FileExistsError):
        prepare(scene, profile, root, [8])
    manifest = root / "manifest.json"
    original = manifest.read_text(encoding="utf-8")
    saved = json.loads(original)
    assert saved["profile"] == json.loads(profile.read_text(encoding="utf-8"))
    assert len(saved["sha256"]) == 4
    for fcc in (True, False):
        dt = 0.999 / (16000 * (1 if fcc else np.sqrt(3)))
        sim = SimpleNamespace(fcc=fcc, c=343.2, Ts=dt)
        fits = read(root, 8, sim, tags)
        assert list(fits) == tags
        for tag, resistance in zip(tags, [30000, 41000]):
            assert fits[tag].tolist() == [[0.0, resistance / (1.204 * sim.c), 0.0]]
        for field, value in (("Ts", dt * 1.001), ("c", 343.0)):
            wrong = SimpleNamespace(**{**vars(sim), field: value})
            with pytest.raises(ValueError, match="dashboard_trim"):
                read(root, 8, wrong, tags)
    with pytest.raises(ValueError, match="tags"):
        read(root, 8, sim, tags[:1])
    with pytest.raises(ValueError, match="tags"):
        read(root, 10, sim, tags)
    saved["profile"]["surfaces"][tags[0]]["model"]["resistance"] += 1
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="dashboard_trim"):
        read(root, 8, sim, tags)
    manifest.write_text(original, encoding="utf-8")
    with h5py.File(root / "8-cartesian/dashboard_trim.h5", "r+") as file:
        file["DEF"][0, 1] += 1
    with pytest.raises(ValueError, match="file changed"):
        read(root, 8, sim, tags)


def test_prepare_refuses_unsupported_tag_before_creating_files(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    profile = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
    scene = tmp_path / "scene.json"
    scene.write_text('{"mats_hash":{"carpet":{},"not_a_surface":{}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="not_a_surface"):
        SCRIPT["prepare_materials"](scene, profile, tmp_path / "fits", [8])
    assert not (tmp_path / "fits").exists()
