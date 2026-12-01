#!/usr/bin/env python3
"""Download the minimal IEEE European LV files required for snapshot studies.

The upstream test case includes 100 daily time-series profiles. They are useful
for time-series studies but unnecessary for the deterministic snapshot and
surrogate-modelling workflow used here. This script therefore downloads only
the network-definition files we need and generates a snapshot load file with
the Yearly=... references removed.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RAW_ROOT = (
    "https://raw.githubusercontent.com/tshort/OpenDSS/master/"
    "Distrib/IEEETestCases/LVTestCase"
)
REQUIRED_FILES = (
    "Buscoords.txt",
    "LineCode.txt",
    "Lines.txt",
    "Loads.txt",
    "Transformers.txt",
)
USER_AGENT = "pce-surrogate-powerflow/0.1"


def _read_bytes(url: str, *, attempts: int = 4, timeout: int = 30) -> bytes:
    """Download a small public file with simple retry/backoff handling."""
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed trusted host
                return response.read()
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            if attempt == attempts:
                break
            wait_s = 2 ** (attempt - 1)
            print(f"download attempt {attempt} failed; retrying in {wait_s}s: {exc}")
            time.sleep(wait_s)

    raise RuntimeError(f"Could not download {url}") from last_error


def download_required_files(destination: Path) -> int:
    """Download only the small upstream files needed for a snapshot solution."""
    destination.mkdir(parents=True, exist_ok=True)

    for name in REQUIRED_FILES:
        url = f"{RAW_ROOT}/{name}"
        path = destination / name
        path.write_bytes(_read_bytes(url))
        print(f"downloaded: {path}")

    return len(REQUIRED_FILES)


def write_snapshot_loads(destination: Path) -> Path:
    """Create loads without references to external yearly profile files."""
    source = destination / "Loads.txt"
    text = source.read_text(encoding="utf-8")

    # The upstream loads contain tokens such as "Yearly=Shape_1". Those shapes
    # require the large daily-profile directory, which a snapshot does not need.
    cleaned_lines = [
        re.sub(r"\s+Yearly=\S+", "", line, flags=re.IGNORECASE).rstrip()
        for line in text.splitlines()
    ]

    path = destination / "Loads_snapshot.dss"
    path.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")
    return path


def write_snapshot_master(destination: Path) -> Path:
    """Write a lightweight master file for one-shot snapshot calculations."""
    content = """clear
Set DefaultBaseFrequency=50
New circuit.LVTest
Edit Vsource.Source BasekV=11 pu=1.05 ISC3=3000 ISC1=5
Redirect LineCode.txt
Redirect Lines.txt
Redirect Transformers.txt
Redirect Loads_snapshot.dss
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

    count = download_required_files(args.destination)
    loads_snapshot = write_snapshot_loads(args.destination)
    snapshot_master = write_snapshot_master(args.destination)

    source_note = args.destination / "SOURCE.txt"
    source_note.write_text(
        "Source: https://github.com/tshort/OpenDSS/tree/master/Distrib/IEEETestCases/LVTestCase\n"
        "Downloaded subset: Buscoords.txt, LineCode.txt, Lines.txt, Loads.txt, Transformers.txt\n"
        "Loads_snapshot.dss is generated locally by removing Yearly=... profile references.\n",
        encoding="utf-8",
    )

    print(f"created: {loads_snapshot}")
    print(f"created: {snapshot_master}")
    print(f"\nDownloaded {count} small upstream files to {args.destination}")


if __name__ == "__main__":
    main()
