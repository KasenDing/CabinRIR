# In-Car McVAMPIRE measurements

[In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684) contains impulse responses measured in an eight-seat minivan with 14 overhead microphones. The authors measured a mouth simulator in 11 orientations at each of eight seats and six built-in loudspeakers. The record also includes driving noise at several speeds.

## Download and inspect

Run the [standalone script](../../scripts/download_mcvampire.py) from the repository root with Python 3.10 or newer. It uses the standard library. The first command displays the destination, size, checksum and attribution offline. The second requests the archive from Zenodo if needed.

```bash
python scripts/download_mcvampire.py --dry-run
python scripts/download_mcvampire.py
```

[Zenodo record 12806684](https://zenodo.org/api/records/12806684) publishes a single file, `In-Car_McVAMPIRE_V1.0.zip` (256,172,199 bytes, MD5 `187b2d91cb8a3b0ea0ae397a3de8afe0`). The script pins this version and checks both the size and Zenodo's transfer checksum. Individual recordings cannot be selected for download from this record.

The default destination is `data/mcvampire/`. Use `--output-dir PATH` to choose another directory. Run the same command after an interruption to resume the `.part` file. If the server sends the full archive again, the script compares the saved bytes before appending. It publishes the verified file using a hard link so an existing archive cannot be overwritten. Choose a local filesystem that supports hard links. If an existing archive or partial file fails verification, inspect it and move it aside before retrying.

To inspect a subset, run either command below against the local ZIP. The optional case-sensitive glob matches full member paths. These commands verify the archive and print names without network access or extraction.

```bash
python scripts/download_mcvampire.py --list-members
python scripts/download_mcvampire.py --list-members "*.wav"
```

## Attribution and reuse

Kaspar Müller and Tobias Wolff (Cerence GmbH), 2024. *In-Car McVAMPIRE – In-Car Multichannel Varying Mouth Position Impulse Response Dataset*, V1.0. Zenodo. [doi:10.5281/zenodo.12806684](https://doi.org/10.5281/zenodo.12806684).

The dataset is licensed under [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/). When sharing the data or adaptations, credit the authors, link to the source and license, and indicate changes. Keep all downloaded files and recordings out of Git. CabinRIR's MIT license applies to the downloader.

The [offline tests](../../tests/test_download_mcvampire.py) use a synthetic ZIP and simulated responses. Run them with `python -m pytest tests/test_download_mcvampire.py`.
