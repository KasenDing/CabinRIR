"""Offline comparison of compiled and Python pressure traces in physical order."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
import h5py
import numpy as np


@pytest.fixture
def experiment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _compiled_wave import compare_output

    reference = np.arange(1, 17)[:, None] * np.array([1.0, 0.0, 0.0])
    weights = np.array([[0.125] * 8, [0.25, 0.75, 0, 0, 0, 0, 0, 0]])
    path = tmp_path / "sim_outs.h5"

    def compare(samples: np.ndarray | None) -> tuple[np.ndarray, float, float]:
        with h5py.File(path, "w") as file:
            if samples is not None:
                file["u_out"] = samples
        return compare_output(path, reference, weights)

    return compare, reference


def test_physical_order_and_distinct_worst_rows(experiment: tuple) -> None:
    compare, reference = experiment
    output = reference.copy()
    output[0, 1:] = [3e-10, 4e-10]
    output[9, 2] = 2e-9
    signals, corner, mic = compare(output)
    np.testing.assert_allclose(signals, [[4.5, 3e-10 / 8, 4e-10 / 8], [9.75, 0, 1.5e-9]])
    assert corner == pytest.approx(5e-10, abs=1e-20)
    assert mic == pytest.approx(1.5e-9 / 9.75, abs=1e-20)


def test_check_each_corner_even_at_zero_weight(experiment: tuple) -> None:
    compare, reference = experiment
    swapped = reference.copy()
    swapped[[14, 15]] = swapped[[15, 14]]
    with pytest.raises(ValueError):
        compare(swapped)
    limit = reference.copy()
    limit[0, 1] = 1e-9
    with pytest.raises(ValueError):
        compare(limit)
    reference[15] = 0
    with pytest.raises(ValueError):
        compare(reference)


@pytest.mark.parametrize("residual", [0.0, 1 / 64])
def test_cancellation_reveals_mic_error(experiment: tuple, residual: float) -> None:
    compare, reference = experiment
    # The second microphone sees (3 + residual)/4 - 3/4.
    reference[8:10, 0] = [3 + residual, -1]
    output = reference.copy()
    output[8, 1] = residual * 1e-9
    with pytest.raises(ValueError):
        compare(output)


def test_malformed_compiled_output(experiment: tuple) -> None:
    compare, reference = experiment
    invalid = reference.copy()
    invalid[15, 2] = np.nan
    for samples in (None, reference.T, reference.astype(np.float32), invalid):
        with pytest.raises(ValueError):
            compare(samples)


@pytest.mark.parametrize("fcc", [False, True])
def test_prepare_private_copy_and_apply_receiver_order_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fcc: bool
) -> None:
    import sys
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _compiled_wave as compiled

    monkeypatch.chdir(tmp_path)
    inputs = {"sim_consts.h5", "vox_out.h5", "sim_mats.h5", "comms_out.h5"}
    with h5py.File("sim_consts.h5", "w") as file:
        file["fcc_flag"] = int(fcc)
    for filename in inputs - {"sim_consts.h5"}:
        Path(filename).write_text("original")
    calls = []

    def rotate(folder):
        assert {path.name for path in folder.iterdir()} == inputs
        (folder / "vox_out.h5").write_text("rotated")
        calls.append("rotate")

    def fold(folder):
        with h5py.File(folder / "sim_consts.h5", "r+") as file:
            assert file["fcc_flag"][()] == 1
            file["fcc_flag"][()] = 2
        calls.append("fold")

    def sort(folder):
        assert (folder / "comms_out.h5").read_text() == "original"
        (folder / "comms_out.h5").write_text("sorted")
        calls.append("sort")

    order = np.roll(np.arange(16), 1)
    physical = np.arange(1.0, 17.0)[:, None]
    engine = SimpleNamespace(
        fcc=fcc, u_out=physical[np.argsort(order)], out_reorder=order, out_alpha=np.eye(2, 8)
    )
    binary = tmp_path / "trusted executable"

    def execute(command, *, cwd, check, stdout):
        assert command == [binary] and check
        assert (cwd / "comms_out.h5").read_text() == "sorted"
        assert (cwd / "vox_out.h5").read_text() == "rotated"
        with h5py.File(cwd / "sim_outs.h5", "x") as file:
            file["u_out"] = physical
        calls.append("execute")

    monkeypatch.setitem(
        sys.modules,
        "fdtd.rotate_sim_data",
        SimpleNamespace(
            rotate_sim_data=rotate,
            fold_fcc_sim_data=fold,
            sort_sim_data=sort,
        ),
    )
    monkeypatch.setattr(compiled.subprocess, "run", execute)
    for _ in range(2):
        result, raw, mic = compiled.run(binary, engine)
        np.testing.assert_array_equal(result, [[1.0], [10.0]])
        assert raw == mic == 0
    assert (
        calls
        == (["rotate", "fold", "sort", "execute"] if fcc else ["rotate", "sort", "execute"]) * 2
    )
    assert {path.name for path in tmp_path.iterdir()} == inputs
    assert Path("comms_out.h5").read_text() == Path("vox_out.h5").read_text() == "original"
    with h5py.File("sim_consts.h5") as file:
        assert file["fcc_flag"][()] == int(fcc)
