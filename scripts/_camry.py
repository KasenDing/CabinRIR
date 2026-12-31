"""Projected Y spans in the CCSA 2012 Camry detailed v5a release only."""

from collections.abc import Iterable
from hashlib import sha384
from io import BufferedReader
from pathlib import Path
from zipfile import ZipFile

# CCSA at George Mason University and FHWA. Release and usage notes in VEHICLE_CHECKS.md.
# https://www.ccsa.gmu.edu/models/2012-toyota-camry/
SHA384 = (
    "ab781414ef68e424b2ccf1560a2ed9d43f558ae98fe0d10c"
    "3ea849ff6f4fdedae9716912005b45375bbc2e8bcf0dfc38"
)
VEHICLE = "2012-toyota-camry-detailed-v5a/camry-detailed-v5a.key"
LEFT, RIGHT = 2005052, 2001053  # foam solids, excluding the support bars
Spans = tuple[tuple[float, float], tuple[float, float]]


def _headrest_spans(lines: Iterable[bytes]) -> Spans:
    # In this release the solid connectivity precedes the nodes. Only retain
    # the two parts' node IDs and their lateral coordinates.
    parts: dict[int, set[int]] = {LEFT: set(), RIGHT: set()}
    wanted: set[int] = set()
    lateral: dict[int, float] = {}
    card = b""
    for row in lines:
        if row.startswith(b"*"):
            card = row.strip()
            if card == b"*NODE":
                wanted = parts[LEFT] | parts[RIGHT]
        elif row.startswith(b"$"):
            continue
        elif card == b"*ELEMENT_SOLID":
            part = int(row[8:16])
            if part in parts:
                parts[part].update(int(row[i : i + 8]) for i in range(16, 80, 8))
        elif card == b"*NODE":
            node = int(row[:8])
            if node in wanted:
                # FE +Y points left. No translation is needed for differences.
                lateral[node] = -float(row[24:40]) / 1000

    if not all(parts.values()) or lateral.keys() != wanted:
        raise ValueError("incomplete Camry headrest parts or nodes")

    def span(part: int) -> tuple[float, float]:
        values = [lateral[node] for node in parts[part]]
        return min(values), max(values)

    return span(LEFT), span(RIGHT)


def camry_headrests(path: Path) -> Spans:
    """Verify the official archive before interpreting revision-specific part IDs."""
    with path.open("rb") as source:
        digest = sha384()
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != SHA384:
            raise ValueError("SHA-384 mismatch for the 2012 Camry detailed v5a ZIP")
        source.seek(0)
        with ZipFile(source) as archive, archive.open(VEHICLE) as vehicle:
            return _headrest_spans(BufferedReader(vehicle))
