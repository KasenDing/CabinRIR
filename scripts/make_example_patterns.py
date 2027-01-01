"""Generate two synthetic SOFA files for the directional HDF5 example."""

import argparse
from pathlib import Path

import numpy as np
import sofar as sf


def write_examples(folder: Path, *, ray_source: bool = False) -> None:
    """Create a new folder with local +X reference, +Y delay and −X null."""
    folder.mkdir(parents=True)
    for name, gain, delay_s in (("source", 0.6, 0.00011), ("mic", 0.5, 0.00005)):
        f = np.arange(200.0, 7001.0)
        angles = np.array([[0.0, 0, 1], [90.0, 0, 1], [180.0, 0, 1]])
        if ray_source and name == "source":
            f = np.r_[125, f, 8000, 16000]
            angles = np.array(
                [(az, el, 1.0) for el in range(-60, 61, 30) for az in range(0, 360, 30)]
                + [(0, -90, 1.0), (0, 90, 1.0)]
            )
        side = gain * np.exp(-2j * np.pi * f * delay_s)
        # Blend the front, side and back pressures by the local +X projection.
        x = np.prod(np.cos(np.deg2rad(angles[:, :2])), axis=1)[:, None]
        x[abs(x) < 1e-15] = 0
        ratios = np.maximum(x, 0) + (1 - abs(x)) * side
        if name == "source":
            sofa = sf.Sofa("FreeFieldDirectivityTF", version="1.1", mandatory=True)
            sofa.GLOBAL_DatabaseName = "Synthetic"
            sofa.GLOBAL_SourceType = "Synthetic point source"
            sofa.GLOBAL_SourceManufacturer = "None"
            sofa.SourcePosition_Reference = "Acoustic center at the emitter"
            sofa.SourceView_Reference = "Forward acoustic axis (+X)"
            sofa.SourceUp_Reference = "Top of source (+Z)"
            sofa.ReceiverPosition = angles
            response = ratios[None, :, :]
        else:
            sofa = sf.Sofa("GeneralTF", version="2.0", mandatory=True)
            sofa.SourcePosition = angles
            response = ratios[:, None, :]
        sofa.GLOBAL_Title = "Synthetic free-field response"
        sofa.N = f
        sofa.Data_Real, sofa.Data_Imag = response.real, response.imag
        path = str(folder / f"{name}.sofa")
        sf.write_sofa(path, sofa)
        sf.read_sofa(path, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new output directory")
    parser.add_argument(
        "--ray-source", action="store_true", help="Cover all directions and CPU ray octaves"
    )
    args = parser.parse_args()
    try:
        write_examples(args.folder, ray_source=args.ray_source)
    except FileExistsError:
        parser.error("choose a new directory for the example patterns")
