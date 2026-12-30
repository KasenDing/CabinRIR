"""Exercise the opt-in downloader with a synthetic ZIP and no network access."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.error import URLError
from zipfile import ZipFile

import pytest

# The standalone downloader is deliberately outside the installed package.
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/download_mcvampire.py"
spec = spec_from_file_location("download_mcvampire", SCRIPT)
assert spec is not None and spec.loader is not None
download = module_from_spec(spec)
spec.loader.exec_module(download)

TARGET = Path("data/mcvampire") / download.ARCHIVE
PART = TARGET.with_name(TARGET.name + ".part")


class Response(BytesIO):
    def __init__(self, data: bytes, content_range: str | None = None) -> None:
        super().__init__(data)
        self.status = 206 if content_range else 200
        self.headers = {"Content-Range": content_range, "Content-Length": str(len(data))}


@pytest.fixture(autouse=True)
def network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.chdir(tmp_path)
    request = Mock(side_effect=AssertionError("unexpected network request"))
    monkeypatch.setattr(download, "urlopen", request)
    return request


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> bytes:
    stream = BytesIO()
    with ZipFile(stream, "w") as fixture:
        fixture.writestr("sample/channel.txt", "Synthetic")
        fixture.writestr("other.txt", "Other")
        fixture.writestr("../outside.txt", "Never extract this")
    data = stream.getvalue()
    monkeypatch.setattr(download, "SIZE", len(data))
    monkeypatch.setattr(download, "MD5", hashlib.md5(data, usedforsecurity=False).hexdigest())
    monkeypatch.setattr(download, "CHUNK", 16)
    return data


def test_help_and_dry_run_are_offline(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as done:
        download.main(["--help"])
    assert done.value.code == 0
    help_text = capsys.readouterr().out
    assert "Cerence GmbH" in help_text and "CC-BY-4.0" in help_text
    assert download.main(["--dry-run"]) == 0
    plan = capsys.readouterr().out
    assert "https://zenodo.org/api/records/12806684/files/In-Car_McVAMPIRE_V1.0.zip/content" in plan
    assert "256172199 bytes" in plan and "md5:187b2d91cb8a3b0ea0ae397a3de8afe0" in plan
    assert not TARGET.parent.exists()


def test_local_subset_and_verified_skip(
    archive: bytes, network: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--output-dir", "local"]
    listing = [*args, "--list-members", "sample/*"]
    assert download.main(listing) == 1
    assert not Path("local").exists()
    network.side_effect = [Response(archive)]
    assert download.main(args) == 0
    assert download.main(args) == 0
    capsys.readouterr()
    assert download.main(listing) == 0
    assert capsys.readouterr().out.splitlines() == ["sample/channel.txt"]
    assert list(Path("local").iterdir()) == [Path("local") / download.ARCHIVE]
    assert not Path("outside.txt").exists()
    assert network.call_count == 1


@pytest.mark.parametrize("range_supported", [True, False])
def test_resumes_short_transfer(archive: bytes, network: Mock, range_supported: bool) -> None:
    start, end = 21, len(archive)
    resumed = (
        Response(archive[start:], f"bytes {start}-{end - 1}/{end}")
        if range_supported
        else Response(archive)
    )
    interrupted = Response(archive[:start])
    interrupted.headers["Content-Length"] = str(end)
    network.side_effect = [interrupted, resumed]
    assert download.main([]) == 1
    assert PART.read_bytes() == archive[:start] and not TARGET.exists()
    assert download.main([]) == 0
    assert network.call_args.args[0].get_header("Range") == f"bytes={start}-"
    assert TARGET.read_bytes() == archive and not PART.exists()


@pytest.mark.parametrize("response", ["wrong_range", "wrong_prefix", "too_large", "offline"])
def test_bad_transfer_preserves_prefix(archive: bytes, network: Mock, response: str) -> None:
    PART.parent.mkdir(parents=True)
    PART.write_bytes(archive[:5])
    network.side_effect = [
        {
            "wrong_range": Response(archive[5:], f"bytes 4-{len(archive) - 2}/{len(archive)}"),
            "wrong_prefix": Response(b"bad!!" + archive[5:]),
            "too_large": Response(archive + b"!"),
            "offline": URLError("offline"),
        }[response]
    ]
    assert download.main([]) == 1
    assert PART.read_bytes() == archive[:5] and not TARGET.exists()


def test_bad_checksum_never_published(
    archive: bytes, network: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    network.side_effect = [Response(bytes(len(archive)))]
    assert download.main([]) == 1
    assert "MD5 mismatch" in capsys.readouterr().err
    assert not TARGET.exists()


def test_completed_partial_file_needs_no_network(archive: bytes) -> None:
    PART.parent.mkdir(parents=True)
    PART.write_bytes(archive)
    assert download.main([]) == 0
    assert TARGET.read_bytes() == archive and not PART.exists()


def test_conflicting_archive_is_untouched(archive: bytes) -> None:
    TARGET.parent.mkdir(parents=True)
    TARGET.write_bytes(bytes(len(archive)))
    assert download.main([]) == 1
    assert TARGET.read_bytes() == bytes(len(archive))


@pytest.mark.parametrize("path", [TARGET, PART])
def test_refuse_symlink(path: Path, tmp_path: Path) -> None:
    unrelated = tmp_path / "unrelated"
    unrelated.write_bytes(b"keep")
    path.parent.mkdir(parents=True)
    try:
        path.symlink_to(unrelated)
    except OSError:
        pytest.skip("symlinks unavailable")
    assert download.main([]) == 1
    assert path.is_symlink() and unrelated.read_bytes() == b"keep"


def test_target_appears_during_transfer(archive: bytes, network: Mock) -> None:
    def concurrent_write(*args: object, **kwargs: object) -> Response:
        TARGET.write_bytes(b"keep")
        return Response(archive)

    network.side_effect = concurrent_write
    assert download.main([]) == 1
    assert TARGET.read_bytes() == b"keep"
    assert PART.read_bytes() == archive


def test_linked_partial_is_untouched(tmp_path: Path) -> None:
    original = tmp_path / "keep"
    original.write_bytes(b"unrelated")
    PART.parent.mkdir(parents=True)
    PART.hardlink_to(original)
    assert download.main([]) == 1
    assert original.read_bytes() == b"unrelated"
