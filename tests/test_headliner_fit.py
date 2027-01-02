"""Check the roof grid without downloading any measurements."""

from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.calibration.mcvampire import MeasuredResponse
from cabinrir.calibration.spatial import fit_candidate, spatial_loss
from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.materials import MaterialSource, MikiModel
from cabinrir.rendering import early_response

pytestmark = pytest.mark.solvers_cpu

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts/archive"))
    import fit_headliner

    return fit_headliner


def test_recover_known_layer_from_independently_retraced_paths(cli: ModuleType) -> None:
    mpv = cli.seated_mpv()
    original = mpv.profile.to_dict()
    sources = np.array([[0.84, -0.38, 1.04], [1.74, 0.44, 1.04]])
    mics = np.array([[0.635, -0.42, 1.21], [0.8, 0.24, 1.24]])
    paths = cli.transfers(mpv, sources, mics)
    trials = paths.direct + paths.other + paths.roof
    assert mpv.profile.to_dict() == original
    assert paths.direct.shape == paths.other.shape == (2, 2, 321)
    assert paths.roof.shape == (14, 2, 2, 321)
    np.testing.assert_array_equal(cli.HZ, np.arange(800, 4001, 10))
    roof = mpv.profile.surfaces["headliner"]
    layer = replace(roof, model=MikiModel(14989, 0.019), model_source="synthetic")
    source = MaterialSource(kind="illustrative", reference="offline test", conditions="rigid")
    profile = replace(
        mpv.profile,
        surfaces={**mpv.profile.surfaces, "headliner": layer},
        sources={**mpv.profile.sources, "synthetic": source},
    )
    target = np.empty_like(paths.direct)
    mixed_hits = set()
    for i, a in enumerate(sources):
        for j, b in enumerate(mics):
            args = dict(
                spec=mpv.spec,
                source=DeviceSpec(position_m=tuple(a.tolist()), orientation_deg=(0, 0, 0)),
                receiver=DeviceSpec(position_m=tuple(b.tolist()), orientation_deg=(0, 0, 0)),
                frequencies_hz=cli.HZ,
                air=mpv.air,
            )
            direct = early_response(mpv.shell, profile=mpv.profile, max_order=0, **args)
            full = early_response(mpv.shell, profile=mpv.profile, max_order=2, **args)
            np.testing.assert_allclose(paths.direct[i, j], direct.total, atol=1e-14, rtol=0)
            np.testing.assert_allclose(trials[0, i, j], full.total, atol=1e-14, rtol=0)
            roof_only = np.zeros_like(full.total)
            for path in full.paths:
                tags = [hit.tag for hit in path.reflections]
                if "headliner" in tags:
                    roof_only += path.transfer
                    if len(set(tags)) == 2:
                        mixed_hits.add(tags.index("headliner"))
            np.testing.assert_allclose(paths.roof[0, i, j], roof_only, atol=1e-14, rtol=0)
            target[i, j] = early_response(mpv.shell, profile=profile, max_order=2, **args).total
    assert mixed_hits == {0, 1}

    # One unknown delay and level per source. No per-microphone alignment.
    target_filter = np.array([[0.5], [2.0]]) * np.exp(-2j * np.pi * cli.HZ * [[0.003], [0.011]])
    losses = np.stack([spatial_loss(t, target * target_filter[:, None, :]) for t in trials])
    selected = fit_candidate(losses, training_seats=[0])
    assert cli.THICKNESS_M[selected] == 0.019
    np.testing.assert_allclose(trials[selected], target, atol=1e-14, rtol=0)
    assert losses[selected].max() < 1e-14 and losses[0].min() > 1e-4


def test_fixed_split_heights_and_signed_changes(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json")
    mics = np.arange(14)[:, None] * [0.10, 0.035, -0.003]
    mouths = []
    for seat, x in enumerate(np.repeat([0.91, 1.81, 2.66], [2, 3, 3])):
        samples = np.zeros((14, 2040))
        samples[seat, 3] = 1
        center = np.array([x - 0.635, 0.05 * seat, -0.25])
        mouths.append(MeasuredResponse(str(seat), center, np.array([-1.0, 0, 0]), mics, 0, samples))

    def predict(mpv, sources, microphones):
        z = microphones[0, 2]
        np.testing.assert_allclose(microphones, mics + [0.635, -0.42, z], atol=1e-14)
        np.testing.assert_allclose(
            sources, np.stack([m.source_m for m in mouths]) + [0.635, -0.42, z]
        )
        match = np.broadcast_to(np.eye(8, 14)[..., None], (8, 14, 321))
        miss = np.roll(match, 1, axis=1)
        # Even seats prefer the original. Training seats favor only the upper bound.
        guesses = np.tile(miss, (14, 1, 1, 1))
        guesses[0, 1::2] = match[1::2]
        guesses[-1, ::2] = match[::2]
        return cli.PathGroups(direct=match, roof=guesses - match, other=np.zeros_like(match))

    monkeypatch.setattr(cli, "seated_mpv", lambda: SimpleNamespace(spec=spec))
    monkeypatch.setattr(cli, "transfers", predict)
    report = cli.compare([replace(mouths[0], mouth_angle_deg=15), *mouths])
    for z in (1.27, 1.24, 1.21):
        assert f"Mic 1 Z {z} m, selected 25.00 mm, upper bound" in report
    assert report.count("Selected minus original +1.000000") == 3
    assert report.count("Selected minus direct +1.000000") == 3


def test_roof_controls_keep_the_full_pressure_selection(cli: ModuleType) -> None:
    # Direct + roof favors the original. Full pressure favors 25 mm on all training seats.
    match = np.tile([[[1.0], [0.0]]], (8, 1, 1))
    miss = match[:, ::-1]
    roof = np.zeros((14, *match.shape))
    roof[-1] = match - miss
    roof[0, 1::2] = -roof[-1, 1::2]
    roof[-1, 3::4] = 0  # The selected roof has no effect on seats 4 and 8.
    paths = cli.PathGroups(direct=match, roof=roof, other=miss - match)
    report = cli.summarize(1.27, paths, match)
    assert "selected 25.00 mm, upper bound" in report
    assert (
        "Test without roof 1.000000, direct + roof original 1.000000, selected 0.100000" in report
    )
    direct = "Roof added to direct"
    full = direct + " + other reflections"
    assert f"{direct}, original +1.000000" in report
    assert f"{full}, original -0.200000" in report
    assert f"{direct}, selected +0.100000 (+0.200000, +0.000000, +0.200000, +0.000000)" in report
    assert f"{full}, selected -0.500000 (-1.000000, +0.000000, -1.000000, +0.000000)" in report


def test_flat_training_grid_keeps_original(cli: ModuleType) -> None:
    direct = np.tile([[[1.0], [0.0]]], (8, 1, 1))
    paths = cli.PathGroups(direct, np.zeros((14, *direct.shape)), np.zeros_like(direct))
    report = cli.summarize(1.27, paths, direct[:, ::-1])
    assert "selected 14.27 mm" in report and "candidates at minimum 14" in report


def test_reject_unverified_file(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "fake.zip"
    archive.write_bytes(b"invalid")
    for flags in ([], ["--arrivals"]):
        with pytest.raises(SystemExit):
            cli.main([str(archive), *flags])
        assert "wrong size" in capsys.readouterr().err
