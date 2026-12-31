"""Check the Camry comparison with synthetic fixed-width records only."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def camry(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import _camry

    return _camry


def _records() -> list[bytes]:
    # Right first, with unrelated nodes outside both headrests. Full-width
    # node IDs can touch the preceding field without intervening whitespace.
    solids = [b"*ELEMENT_SOLID\n", b"$ eid, pid, eight nodes\n"]
    nodes = [b"*NODE\n"]
    for eid, (part, y) in enumerate(((2001053, -510), (123, 2000), (2005052, 280)), 1):
        start = 10_000_000 + eid * 8
        ids = range(start, start + 8)
        solids.append(("".join(f"{n:8d}" for n in (eid, part, *ids)) + "\n").encode())
        for i, nid in enumerate(ids):
            x = -1200 + 100 * (i % 4 in (1, 2))
            side = y + 210 * (i % 4 >= 2)
            z = 900 + 200 * (i // 4)
            nodes.append(f"{nid:8d}{x:16.4f}{side:16.4f}{z:16.4f}\n".encode())
    return [*solids, *nodes]


def test_lateral_limits_in_cabin_meters(camry: ModuleType) -> None:
    left, right = camry._headrest_spans(iter(_records()))
    assert left == pytest.approx((-0.490, -0.280))
    assert right == pytest.approx((0.300, 0.510))


def test_missing_part_or_referenced_node(camry: ModuleType) -> None:
    records = _records()
    with pytest.raises(ValueError):
        camry._headrest_spans(records[:-1])
    # Leave all the coordinates in place but remove the right-hand solid.
    with pytest.raises(ValueError):
        camry._headrest_spans([line for line in records if line[8:16].strip() != b"2001053"])


def test_reject_unverified_archive_before_parsing(tmp_path: Path) -> None:
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"invalid")
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_vehicle_evidence.py"), "--camry", str(archive)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "SHA-384" in result.stderr
    assert not result.stdout
