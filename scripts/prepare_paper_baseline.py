#!/usr/bin/env python3
"""Extract the 09:26 operating point used in the published PCE study.

The IEEE European LV feeder provides one-minute residential load profiles.
The paper's base scenario uses the original active-power demand of each of the
55 loads at t=09:26 as the Gaussian mean. This script fetches only the first
55 public profile files, extracts that minute, and writes a small CSV locally.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RAW_PROFILE_ROOT = (
    "https://raw.githubusercontent.com/tshort/OpenDSS/master/"
    "Distrib/IEEETestCases/LVTestCase/Daily_1min_100profiles"
)
USER_AGENT = "pce-surrogate-powerflow/0.1"
REFERENCE_HOUR = 9
REFERENCE_MINUTE = 26
# The published 09:26 peak is file row 566 (one-based), not row 567.
REFERENCE_ROW = REFERENCE_HOUR * 60 + REFERENCE_MINUTE
REFERENCE_INDEX = REFERENCE_ROW - 1
N_LOADS = 55


def _read_text(url: str, *, attempts: int = 4, timeout: int = 30) -> str:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            if attempt == attempts:
                break
            wait_s = 2 ** (attempt - 1)
            print(f"download attempt {attempt} failed; retrying in {wait_s}s: {exc}")
            time.sleep(wait_s)
    raise RuntimeError(f"Could not download {url}") from last_error


def profile_value_at_reference_minute(profile_number: int, cache: Path) -> float:
    name = f"load_profile_{profile_number}.txt"
    path = cache / name
    body = path.read_text(encoding="utf-8") if path.exists() else _read_text(f"{RAW_PROFILE_ROOT}/{name}")
    values = [float(x) for x in body.split()]
    if len(values) != 1440 or not all(math.isfinite(x) and x >= 0 for x in values):
        raise RuntimeError(f"Invalid load profile {profile_number}; expected 1440 nonnegative finite values.")
    if not path.exists():
        path.write_text(body, encoding="utf-8")
    return values[REFERENCE_INDEX]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/European_LV_Test_Feeder/baseline_loads_0926.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    cache = args.output.parent / "Daily_1min_100profiles"
    cache.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, int, float, int]] = []
    for i in range(1, N_LOADS + 1):
        value = profile_value_at_reference_minute(i, cache)
        rows.append((f"LOAD{i}", i, value, REFERENCE_ROW))
        print(f"LOAD{i:02d}: {value:.3f} kW")

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["load_name", "profile_number", "mean_kw", "profile_row"])
        writer.writerows(rows)

    values = [row[2] for row in rows]
    print("\nPaper reference operating point prepared")
    print("-" * 48)
    print("Time       : 09:26")
    print(f"Profile row: {REFERENCE_ROW} (one-based)")
    print(f"Total load : {sum(values):.4f} kW")
    print(f"Loads      : {len(values)}")
    print(f"Mean load  : {sum(values) / len(values):.4f} kW")
    print(f"Min / max  : {min(values):.4f} / {max(values):.4f} kW")
    print(f"Saved to   : {args.output}")


if __name__ == "__main__":
    main()
