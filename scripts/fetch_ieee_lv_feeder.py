#!/usr/bin/env python3
"""Download the public IEEE European LV OpenDSS test case from GitHub.

The script uses only the Python standard library and recursively mirrors the
upstream LVTestCase directory. Third-party files remain untracked by this repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

API_ROOT = (
    "https://api.github.com/repos/tshort/OpenDSS/contents/"
    "Distrib/IEEETestCases/LVTestCase"
)
USER_AGENT = "pce-surrogate-powerflow/0.1"


def _read_json(url: str):
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    with urlopen(request) as response:  # noqa: S310 - fixed trusted host
        return json.load(response)


def _read_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request) as response:  # noqa: S310 - URLs come from GitHub API response
        return response.read()


def mirror_directory(api_url: str, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    entries = _read_json(api_url)
    downloaded = 0

    for entry in entries:
        path = destination / entry["name"]
        if entry["type"] == "dir":
            downloaded += mirror_directory(entry["url"], path)
        elif entry["type"] == "file":
            path.write_bytes(_read_bytes(entry["download_url"]))
            downloaded += 1
            print(f"downloaded: {path}")
    return downloaded


def write_snapshot_master(destination: Path) -> Path:
    """Write a lightweight master file for one-shot snapshot calculations."""
    content = """clear
Set DefaultBaseFrequency=50
New circuit.LVTest
Edit Vsource.Source BasekV=11 pu=1.05 ISC3=3000 ISC1=5
Redirect LineCode.txt
Redirect LoadShapes.txt
batchedit loadshape..* useactual=no
Redirect Lines.txt
Redirect Transformers.txt
Redirect Loads.txt
New energymeter.m1 LINE.LINE1 1
Set voltagebases=[11 .416]
Calcvoltagebases
buscoords Buscoords.txt
Set mode=snapshot
Solve
"""
    path = destination / "Master_snapshot.dss"
    path.write_text(content, encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("data/European_LV_Test_Feeder"),
        help="Destination directory (default: data/European_LV_Test_Feeder)",
    )
    args = parser.parse_args()

    count = mirror_directory(API_ROOT, args.destination)
    source_note = args.destination / "SOURCE.txt"
    source_note.write_text(
        "Source: https://github.com/tshort/OpenDSS/tree/master/Distrib/IEEETestCases/LVTestCase\n",
        encoding="utf-8",
    )
    snapshot_master = write_snapshot_master(args.destination)
    print(f"created: {snapshot_master}")
    print(f"\nDownloaded {count} upstream files to {args.destination}")


if __name__ == "__main__":
    main()
