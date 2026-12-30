"""Generate two synthetic SOFA files for the directional HDF5 example."""

import argparse
from pathlib import Path

import numpy as np
import sofar as sf


def write_examples(folder: Path) -> None:
    """Create a new folder with local +X reference, +Y delay and −X null."""
    f = np.arange(200.0, 7001.0)
    angles = np.array([[0.0, 0, 1], [90.0, 0, 1], [180.0, 0, 1]])
    folder.mkdir(parents=True)
    for name, gain, delay_s in (("source", 0.6, 0.00011), ("mic", 0.5, 0.00005)):
        side = gain * np.exp(-2j * np.pi * f * delay_s)
        ratios = np.stack([np.ones_like(f), side, np.zeros_like(f)])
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
    args = parser.parse_args()
    try:
        write_examples(args.folder)
    except FileExistsError:
        parser.error("choose a new directory for the example patterns")
