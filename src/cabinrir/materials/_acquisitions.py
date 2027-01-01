"""Match an ordered set of sweeps to one declared acquisition setup."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from string import hexdigits

_HEADER = ["run", "specimen", "mounting", "site", "setup", "sha256"]


@dataclass(frozen=True)
class AcquisitionLog:
    runs: tuple[tuple[str, str], ...]
    description: str

    def check(self, number: int, digest: str) -> None:
        """Use the digest of the bytes actually parsed by the sweep reader."""
        run, expected = self.runs[number - 1]
        if digest != expected:
            raise ValueError(
                f"sweep {number} does not match acquisition {run}: "
                f"expected SHA-256 {expected}, read {digest}"
            )


def read_log(path: Path | None, count: int) -> AcquisitionLog | None:
    if path is None:
        return None
    raw = path.read_bytes()
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    runs: dict[str, str] = {}
    setup: list[str] = []
    try:
        if next(reader, None) != _HEADER:
            raise ValueError(f"expected header {','.join(_HEADER)}")
        for row in reader:
            if len(row) != len(_HEADER):
                raise ValueError("expected six columns")
            for field, value in zip(_HEADER[:-1], row[:-1], strict=True):
                if not value or any(not (c.isalnum() or c in "._-") for c in value):
                    raise ValueError(f"expected {field} ID using letters, digits, '.', '_' or '-'")
            run, digest = row[0], row[-1].lower()
            if run in runs:
                raise ValueError(f"duplicate run ID {run}")
            if len(digest) != 64 or any(c not in hexdigits for c in digest):
                raise ValueError(f"invalid SHA-256 for run {run}")
            if digest in runs.values():
                raise ValueError(f"duplicate sweep digest for run {run}")
            if not setup:
                setup = row[1:-1]
            for field, first, current in zip(_HEADER[1:-1], setup, row[1:-1], strict=True):
                if first != current:
                    raise ValueError(f"run {run} changed {field} from {first} to {current}")
            runs[run] = digest
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{path} line {reader.line_num}: invalid acquisition log ({exc})") from exc
    if len(runs) != count:
        raise ValueError(f"{path}: acquisition log lists {len(runs)} runs for {count} sweeps")
    conditions = ", ".join(f"{k}={v}" for k, v in zip(_HEADER[1:-1], setup, strict=True))
    description = (
        f"Acquisition log SHA-256 {sha256(raw).hexdigest()}. "
        f"Declared {conditions}. Input order {', '.join(runs)}."
    )
    return AcquisitionLog(tuple(runs.items()), description)
