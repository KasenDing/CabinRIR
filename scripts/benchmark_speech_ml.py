"""Write one paired steering and single-talk echo report from verified local recordings."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import compare_beamforming
import compare_echo
import compare_wave_steering
from compare_measured_early import AIR, CONFIGS, experiment
from download_mcvampire import ARCHIVE, CREDIT, MD5, verify_archive

import cabinrir
from cabinrir.calibration.mcvampire import iter_responses
from cabinrir.rendering.hybrid_tensor import _source_digest
from cabinrir.solvers.pffdtd_adapter import C0

PILOT_MS = 1000


def _wave_environment(trial: Path) -> str:
    """Check the trusted interpreter and upstream imports before either simulation."""
    upstream = trial.resolve() / "pffdtd/python"
    engine = upstream / "fdtd/sim_fdtd.py"
    if not engine.is_file():
        raise ValueError("expected pffdtd/python/fdtd/sim_fdtd.py in CABINRIR_PFFDTD_TRIAL")
    # As in the adapter, preserve the virtual environment's interpreter symlink.
    result = subprocess.run(
        [
            str(trial.absolute() / "env/bin/python"),
            "-B",
            "-c",
            "from fdtd.sim_fdtd import SimEngine; from voxelizer.vox_scene import VoxScene; "
            "import platform, numpy, numba; "
            "print(platform.python_version(), numpy.__version__, numba.__version__)",
        ],
        env={**os.environ, "PYTHONPATH": str(upstream)},
        cwd=trial,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(f"cannot import the external CPU solver. {result.stderr.strip()}")
    return (
        f"External Python, NumPy and Numba versions: {result.stdout.strip()}. "
        f"PFFDTD Python source SHA-256 `{_source_digest(upstream)}`."
    )


def _inputs() -> str:
    packages = ("cabinrir", "numpy", "scipy", "h5py", "cadquery", "trimesh", "pyroomacoustics")
    versions = ", ".join(f"{package} {version(package)}" for package in packages)
    configs = ("vehicles/mpv_3row.json", "materials/illustrative_cabin.json")
    files = {name: sha256((CONFIGS / name).read_bytes()).hexdigest() for name in configs}
    files.update({f"{name}.wav": digest for name, digest in compare_echo.LIBRITTS.items()})
    return "\n".join(
        [
            f"Python {platform.python_version()}, {versions}.",
            "",
            f"CabinRIR package source SHA-256 `{_source_digest(Path(cabinrir.__file__).parent)}`.",
            "",
            f"Benchmark scripts source SHA-256 `{_source_digest(Path(__file__).resolve().parent)}`.",
            "",
            f"In-Car McVAMPIRE V1.0, verified archive MD5 `{MD5}`.",
            "",
            "| Input | SHA-256 |",
            "| --- | --- |",
            *(f"| `{name}` | `{digest}` |" for name, digest in files.items()),
            "",
            f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}. "
            "Translated the array, scored steering and filtered the measured paths for replay.",
            "",
            "Resampled five original [LibriTTS](https://www.openslr.org/60/) clips "
            "by Zen et al. (2019) from [Koizumi et al. (2023)]"
            "(https://google.github.io/df-conformer/librittsr/). "
            "Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
        ]
    )


def benchmark(archive: Path, clips: Path, hybrid: tuple[Path, int] | None) -> str:
    """Use one mode for both tasks. Never subtract scores from different placements."""
    verify_archive(archive)
    speech = {key: compare_echo.read_speech(clips, key) for key in compare_echo.LIBRITTS}
    inputs = _inputs()
    if hybrid is None:
        mode = "Early reflections"
        clock = f"{AIR.c0} m/s. Early impulse latency 15 ms."
    else:
        trial, ppw = hybrid
        inputs += "\n\n" + _wave_environment(trial)
        mode = f"Cartesian hybrid at {ppw} PPW"
        clock = (
            f"{C0} m/s. Crossover at 1500 Hz. Hybrid latency 23 ms. "
            "Echo controls and measured paths include the same additional 8 ms delay."
        )

    with ZipFile(archive) as data:
        print("Evaluating 56 ordered seat pairs", file=sys.stderr)
        if hybrid is None:
            layout = experiment(iter_responses(data), drops_m=(0.0,))
            steering = compare_beamforming.compare(layout)
        else:
            steering = compare_wave_steering.compare(data, trial, [ppw], hybrid=True)
        print("Preparing 28 measured echo paths", file=sys.stderr)
        plant, priors = compare_echo.prepare(iter_responses(data), hybrid=hybrid)
    echo = compare_echo.compare(plant, priors, speech, pilot_ms=PILOT_MS, show_fallbacks=True)
    return (
        "\n\n".join(
            [
                f"# CabinRIR speech benchmark — {mode}",
                "Seated MPV without occupants. Both tasks use the microphone 1 height in the "
                f"steering section and {clock} Box uses pyroomacoustics images. MPV uses direct "
                "and up to two specular reflections with illustrative materials. "
                "Compare methods within this run. A positive paired difference favors the first method.",
                "## Beamforming",
                "Eight forward-facing mouths, 14 microphones and 56 ordered seat pairs. "
                "ΔSIR is relative to mean microphone power over 500–4000 Hz in 10 Hz steps.",
                steering,
                "## Single-talk echo replay",
                f"LS5 and LS6 to all 14 microphones, 16 kHz, 400–6000 Hz, {plant.shape[1]} taps. "
                f"Adapt once on the first {PILOT_MS} ms of each of clips 1–3. Freeze the filter "
                "and evaluate clips 4 and 5 separately from rest including the echo tail. "
                "Higher ERLE is better. All 28 paths enter the main comparison.",
                echo,
                "## Inputs and credits",
                inputs,
            ]
        )
        + "\n"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument("--libritts-dir", type=Path, default=Path("data/libritts"))
    parser.add_argument("--output", type=Path, required=True, help="New Markdown report")
    parser.add_argument(
        "--hybrid-ppw",
        type=int,
        choices=(10, 12),
        help="Use the shifted array and trusted CABINRIR_PFFDTD_TRIAL for both tasks",
    )
    args = parser.parse_args(argv)
    output = args.output
    if output.exists() or output.is_symlink():
        parser.error("choose a new output file")
    hybrid = None
    if args.hybrid_ppw is not None:
        trial = os.environ.get("CABINRIR_PFFDTD_TRIAL")
        if not trial:
            parser.error("set CABINRIR_PFFDTD_TRIAL to the trusted CPU experiment directory")
        hybrid = Path(trial), args.hybrid_ppw
    try:
        # Stage on the output filesystem. A concurrent run must never replace a report.
        with TemporaryDirectory(dir=output.parent) as folder:
            report = benchmark(args.archive, args.libritts_dir, hybrid)
            temp = Path(folder) / "report.md"
            temp.write_text(report, encoding="utf-8")
            output.hardlink_to(temp)
    except (OSError, ValueError, BadZipFile, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
