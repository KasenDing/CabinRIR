"""Check the joint benchmark's modes and publication with no recordings or solver."""

from pathlib import Path
from subprocess import CompletedProcess
from types import ModuleType
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("pyroomacoustics", minversion="0.11.1")
pytest.importorskip("h5py")
import numpy as np

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_speech_ml

    return benchmark_speech_ml


@pytest.mark.parametrize("grid", [None, 10, 12])
def test_same_mode_for_both_tasks(
    cli: ModuleType, grid: int | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive = tmp_path / "test.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("test", b"data")
    report = tmp_path / "out.md"
    args = [str(archive), "--libritts-dir", str(tmp_path), "--output", str(report)]
    trial = tmp_path / "trial"
    monkeypatch.setenv("CABINRIR_PFFDTD_TRIAL", str(trial))
    if grid:
        args += ["--hybrid-ppw", str(grid)]
        engine = trial / "pffdtd/python/fdtd/sim_fdtd.py"
        engine.parent.mkdir(parents=True)
        engine.write_text("# synthetic")
    probe = Mock(return_value=CompletedProcess([], 0, "3.10 1.21 0.57", ""))
    monkeypatch.setattr(cli.subprocess, "run", probe)
    verify = Mock()
    monkeypatch.setattr(cli, "verify_archive", verify)
    read = Mock(side_effect=lambda folder, key: key)
    monkeypatch.setattr(cli.compare_echo, "read_speech", read)
    monkeypatch.setattr(cli, "iter_responses", lambda z: z.read("test"))
    layout = Mock(return_value="layout")
    monkeypatch.setattr(cli, "experiment", layout)
    early, hybrid = Mock(return_value="early table"), Mock(return_value="hybrid table")
    monkeypatch.setattr(cli.compare_beamforming, "compare", early)
    monkeypatch.setattr(cli.compare_wave_steering, "compare", hybrid)
    plant = np.zeros((28, 1968 if grid else 1840))
    prepare = Mock(return_value=(plant, {}))
    replay = Mock(return_value="echo table")
    monkeypatch.setattr(cli.compare_echo, "prepare", prepare)
    monkeypatch.setattr(cli.compare_echo, "compare", replay)
    cli.main(args)
    verify.assert_called_once_with(archive)
    speech = cli.compare_echo.LIBRITTS
    assert [c.args for c in read.call_args_list] == [(tmp_path, k) for k in speech]
    prepare.assert_called_once_with(b"data", hybrid=(trial, grid) if grid else None)
    replay.assert_called_once_with(
        plant, {}, {k: k for k in speech}, pilot_ms=1000, show_fallbacks=True
    )
    text = report.read_text(encoding="utf-8")
    assert "echo table" in text and cli.MD5 in text and "CC BY 4.0" in text
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    assert f"Benchmark scripts source SHA-256 `{cli._source_digest(scripts)}`" in text
    assert all(digest in text for digest in speech.values()) and "mpv_3row.json" in text
    if grid:
        assert not early.called and not layout.called
        assert hybrid.call_args.args[1:] == (trial, [grid])
        assert hybrid.call_args.kwargs == {"hybrid": True}
        assert "hybrid table" in text and "23 ms" in text and "1968 taps" in text
        assert probe.call_args.args[0][0] == str(trial / "env/bin/python")
        assert probe.call_args.kwargs["env"]["PYTHONPATH"] == str(trial / "pffdtd/python")
    else:
        assert not hybrid.called and not probe.called
        layout.assert_called_once_with(b"data", drops_m=(0.0,))
        early.assert_called_once_with("layout")
        assert "early table" in text and "15 ms" in text and "1840 taps" in text


def test_preflight_stops_before_simulation(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    args = [str(tmp_path / "bad.zip"), "--output", str(tmp_path / "out.md")]
    monkeypatch.delenv("CABINRIR_PFFDTD_TRIAL", raising=False)
    read, simulate = Mock(side_effect=ValueError("unverified clip")), Mock()
    monkeypatch.setattr(cli.compare_echo, "read_speech", read)
    monkeypatch.setattr(cli, "experiment", simulate)
    with pytest.raises(SystemExit):
        cli.main([*args, "--hybrid-ppw", "10"])
    with pytest.raises(SystemExit):
        cli.main(args)
    assert not read.called
    monkeypatch.setattr(cli, "verify_archive", lambda path: None)
    with pytest.raises(SystemExit):
        cli.main(args)
    assert read.called and not simulate.called and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="pffdtd"):
        cli._wave_environment(tmp_path)


def test_publish_never_overwrites_a_concurrent_report(
    cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "report.md"

    def race(*args):
        path.write_text("other run")
        return "this run"

    run = Mock(side_effect=race)
    monkeypatch.setattr(cli, "benchmark", run)
    for _ in range(2):
        with pytest.raises(SystemExit):
            cli.main(["--output", str(path)])
        assert path.read_text() == "other run" and list(tmp_path.iterdir()) == [path]
    assert run.call_count == 1
