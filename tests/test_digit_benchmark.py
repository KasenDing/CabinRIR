"""Speaker splits, paired decisions and cabin paths without external recordings."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("pyroomacoustics", minversion="0.11.1")
pytest.importorskip("h5py")
import numpy as np

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import benchmark_digits

    return benchmark_digits


@pytest.mark.parametrize("paths", [1, 8])
def test_other_speakers_only(cli: ModuleType, paths: int) -> None:
    rng = np.random.default_rng(142)
    train = rng.normal(size=(4, 3, 6, paths, 7))
    train[..., 0] = 5  # Constant training feature
    test = rng.normal(size=(4, 3, 2, 8, 7))
    predicted = cli.recognize(train, test)
    for i in range(4):
        # Solve augmented least squares directly with explicit one-hot labels.
        x = np.delete(train, i, axis=0).reshape(-1, 7)
        y = np.repeat(np.tile(np.eye(3), (3, 1)), 6 * paths, axis=0)
        center, scale = x.mean(0), x.std(0)
        scale[0] = 1
        design = np.vstack(((x - center) / scale, np.sqrt(0.1 * len(x)) * np.eye(7)))
        weights = np.linalg.lstsq(design, np.pad(y, ((0, 7), (0, 0))), rcond=None)[0]
        scores = ((test[i] - center) / scale) @ weights
        np.testing.assert_array_equal(predicted[i], scores.argmax(-1))
        altered = train.copy()
        altered[i] *= -1e4
        np.testing.assert_array_equal(cli.recognize(altered, test)[i], predicted[i])
    with pytest.raises(ValueError, match="finite"):
        cli.recognize(train[:1], test[:1])
    test[0, 0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        cli.recognize(train, test)


def test_split_and_pairing(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    clips = np.arange(6 * 10 * 50).reshape(6, 10, 50)
    models = {name: np.array([i]) for i, name in enumerate(cli.MODELS)}
    measured = np.array([-1])

    def examples(data: np.ndarray, paths: np.ndarray) -> np.ndarray:
        if paths is measured:
            np.testing.assert_array_equal(data, clips[:, :, :5])
        else:
            np.testing.assert_array_equal(data, clips[:, :, 5:])
        return paths

    def recognize(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        assert test is measured
        predicted = np.broadcast_to(np.arange(10)[None, :, None, None], (6, 10, 5, 8)).copy()
        predicted[0, 0, 0, train[0] :] = 1
        predicted[1, 0, 0, train[0]] = 2
        return predicted

    monkeypatch.setattr(cli, "examples", examples)
    monkeypatch.setattr(cli, "recognize", recognize)
    correct = cli.score(clips, models, measured)
    report = cli.report(correct)
    assert "| MPV 3 | 2395/2400 | 99.79% | 3 | 1 |" in report
    assert "| george | 392 | 393 | 394 | 395 | 396 |" in report
    with pytest.raises(ValueError, match="boolean"):
        cli.report({**correct, "Box": correct["Box"][:, :, :, :7]})
    with pytest.raises(ValueError, match="boolean"):
        cli.report({**correct, "Dry": correct["Dry"].astype(float)})


def test_paths_and_latency(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    mouths = [
        SimpleNamespace(
            member=f"ir/ir_mouth_pos{i}_0.wav",
            source_m=np.array([i, 0, 1]),
            microphones_m=np.arange(42).reshape(14, 3),
            rirs=np.zeros((14, 2040)),
        )
        for i in range(1, 9)
    ]
    for i, mouth in enumerate(mouths):
        mouth.rirs[12, 90] = i + 1
    env = SimpleNamespace(cabin_length=4, cabin_width_shoulder=2, cabin_height=1.5)
    scene = SimpleNamespace(spec=SimpleNamespace(envelope=env), profile=None, shell=None)
    monkeypatch.setattr(cli, "seated_mpv", lambda: scene)
    monkeypatch.setattr(cli, "_translation", lambda *_: np.array([0, 1, 0]))
    box = np.ones((8, 1, 3))
    monkeypatch.setattr(cli, "impulses", lambda *_: (box, 2 * box))
    orders = np.broadcast_to(np.arange(1, 5)[None, None, :, None], (8, 1, 4, 4))
    counts = np.ones((8, 1, 4))
    early = Mock(
        return_value=SimpleNamespace(by_order=orders, samples=orders.sum(2), path_counts=counts)
    )
    monkeypatch.setattr(cli, "early_impulses", early)
    models, test = cli.responses(mouths)
    assert early.call_args.kwargs["max_order"] == 3
    np.testing.assert_array_equal(early.call_args.kwargs["receiver_positions"], [[36, 38, 38]])
    np.testing.assert_array_equal(early.call_args.kwargs["source_positions"][:, 0], np.arange(1, 9))
    assert test.shape == (8, 1840)
    np.testing.assert_array_equal(abs(test).argmax(1), 60 + 240)
    np.testing.assert_allclose(test[:, 300], test[0, 300] * np.arange(1, 9))
    assert models["Dry"].shape == (1, 1840)
    assert abs(models["Dry"][0]).argmax() == 240
    for name, gain, length in (("Free", 1, 3), ("Box", 2, 3), ("MPV 2", 6, 4), ("MPV 3", 10, 4)):
        assert models[name].shape == test.shape
        np.testing.assert_array_equal(models[name][:, :length], gain)
        assert not models[name][:, length:].any()
    counts[-1, 0, 0] = 0
    with pytest.raises(ValueError, match="direct"):
        cli.responses(mouths)
    with pytest.raises(ValueError, match="seat order"):
        cli.responses(mouths[::-1])


def test_invalid_archive_before_render(
    cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"bad")
    render = Mock()
    monkeypatch.setattr(cli, "seated_mpv", render)
    with pytest.raises(SystemExit) as err:
        cli.main([str(bad), "--vehicle", str(bad)])
    assert err.value.code == 2
    render.assert_not_called()
