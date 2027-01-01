"""Check sweep identity for repeat acquisitions and material candidates."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from string import hexdigits

_HEADER = ["run", "specimen", "mounting", "site", "setup", "sha256"]
_PAIR_HEADER = ["tag", "profile_sha256", "sweep_sha256"]


def _is_digest(value: str) -> bool:
    return len(value) == 64 and all(c in hexdigits for c in value)


@dataclass(frozen=True)
class CandidatePairs:
    pairs: tuple[tuple[str, str], ...]
    description: str

    def check(self, index: int, profile: str, sweep: str) -> None:
        """Use digests from the parsers, including for an unselected candidate."""
        expected_profile, expected_sweep = self.pairs[index]
        if profile != expected_profile:
            raise ValueError(
                f"pair {index + 1} expected profile SHA-256 {expected_profile}, read {profile}"
            )
        if sweep != expected_sweep:
            raise ValueError(
                f"pair {index + 1} expected sweep SHA-256 {expected_sweep}, read {sweep}"
            )


def read_candidate_pairs(path: Path, tag: str, count: int) -> CandidatePairs:
    """Preserve input order and any explicit repetitions in the sampling population."""
    raw = path.read_bytes()
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    pairs = []
    try:
        if next(reader, None) != _PAIR_HEADER:
            raise ValueError(f"expected header {','.join(_PAIR_HEADER)}")
        for row in reader:
            if len(row) != len(_PAIR_HEADER):
                raise ValueError("expected three columns")
            surface, profile, sweep = row
            if surface != tag:
                raise ValueError(f"expected tag {tag}, got {surface!r}")
            if not _is_digest(profile) or not _is_digest(sweep):
                raise ValueError("invalid SHA-256 for profile or sweep")
            pairs.append((profile.lower(), sweep.lower()))
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{path} line {reader.line_num}: invalid candidate pairs ({exc})") from exc
    if len(pairs) != count:
        raise ValueError(f"{path}: {len(pairs)} pairs for {count} eligible profiles")
    return CandidatePairs(tuple(pairs), f"Candidate pairs SHA-256 {sha256(raw).hexdigest()}")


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
            if not _is_digest(digest):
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
