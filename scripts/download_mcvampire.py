#!/usr/bin/env python3
"""Fetch the single In-Car McVAMPIRE V1.0 ZIP. Rerun to resume or verify the MD5 checksum."""

import argparse
import hashlib
import os
import sys
from fnmatch import fnmatchcase
from http.client import HTTPException
from pathlib import Path
from typing import BinaryIO
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

# Pinned from https://zenodo.org/api/records/12806684 so inspection can run offline.
ARCHIVE = "In-Car_McVAMPIRE_V1.0.zip"
SIZE = 256_172_199
MD5 = "187b2d91cb8a3b0ea0ae397a3de8afe0"
URL = f"https://zenodo.org/api/records/12806684/files/{ARCHIVE}/content"
CREDIT = (
    "Kaspar Müller and Tobias Wolff (Cerence GmbH), Zenodo (2024), "
    "https://doi.org/10.5281/zenodo.12806684, CC-BY-4.0"
)
CHUNK = 1024 * 1024


def verify_archive(path: Path) -> None:
    """Check a local V1.0 ZIP against Zenodo before reading any members."""
    if path.stat().st_size != SIZE:
        raise ValueError(f"wrong size for {path}. Expected {SIZE} bytes. Move it aside to retry.")
    digest = hashlib.md5(usedforsecurity=False)  # Zenodo's transfer checksum
    with path.open("rb") as source:
        while chunk := source.read(CHUNK):
            digest.update(chunk)
    if digest.hexdigest() != MD5:
        raise ValueError(f"MD5 mismatch for {path}. Move it aside before retrying.")


def _transfer(part: BinaryIO, offset: int) -> None:
    request = Request(
        URL, headers={"User-Agent": "CabinRIR/0.1 (+https://github.com/KasenDing/CabinRIR)"}
    )
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urlopen(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
        expected_length = SIZE - offset if response.status == 206 else SIZE
        if length is not None and length != str(expected_length):
            raise ValueError(f"unexpected Content-Length from Zenodo, expected {expected_length}")
        if response.status == 206:
            expected = f"bytes {offset}-{SIZE - 1}/{SIZE}"
            if response.headers.get("Content-Range") != expected:
                raise ValueError("unexpected Content-Range from Zenodo")
        elif response.status == 200:
            # A server may ignore Range. Check the prefix before appending any data.
            part.seek(0)
            while prefix := part.read(CHUNK):
                if response.read(len(prefix)) != prefix:
                    raise ValueError(
                        "existing .part differs from Zenodo. Move it aside to restart."
                    )
        else:
            raise ValueError(f"unexpected HTTP status {response.status}")

        while chunk := response.read(CHUNK):
            if offset + len(chunk) > SIZE:
                raise ValueError("response exceeds the published archive size")
            part.write(chunk)
            offset += len(chunk)
        if offset < SIZE:
            raise ValueError(f"short transfer ({offset}/{SIZE} bytes). Run again to resume.")


def _download(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if part.is_symlink() or (part.exists() and not part.is_file()):
        raise ValueError(f"expected a regular partial file at {part}")
    with part.open("a+b") as stream:
        info = os.fstat(stream.fileno())
        if info.st_nlink != 1 or info.st_size > SIZE:
            raise ValueError(f"refusing to append to linked or oversized {part}")
        if info.st_size < SIZE:
            print(f"Downloading {target} from byte {info.st_size}", flush=True)
            _transfer(stream, info.st_size)
    verify_archive(part)
    # Atomic publication with no overwrite, including if a target appeared during transfer.
    target.hardlink_to(part)
    part.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog=CREDIT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/mcvampire"),
        help="local directory (default: data/mcvampire)",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--dry-run",
        action="store_true",
        help="show the pinned archive details without network or writes",
    )
    modes.add_argument(
        "--list-members",
        nargs="?",
        const="*",
        metavar="GLOB",
        help="list matching paths in a verified local ZIP without downloading or extracting",
    )
    args = parser.parse_args(argv)
    target = args.output_dir / ARCHIVE
    if args.dry_run:
        print(f"{CREDIT}\n{URL}\n{target} ({SIZE} bytes, md5:{MD5})")
        return 0
    try:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"expected a regular archive at {target}")
        if target.exists():
            verify_archive(target)
        elif args.list_members is not None:
            raise ValueError(f"missing {target}. Run without --list-members to download.")
        else:
            _download(target)
        if args.list_members is None:
            print(f"Verified {target}\n{CREDIT}")
        else:
            with ZipFile(target) as archive:
                for member in archive.infolist():
                    if not member.is_dir() and fnmatchcase(member.filename, args.list_members):
                        print(member.filename)
    except (OSError, HTTPException, ValueError, BadZipFile) as exc:
        print(f"McVAMPIRE: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Run again to resume.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
