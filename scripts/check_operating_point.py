#!/usr/bin/env python3
"""Check the profile time convention and peak operating point before benchmarking."""
from __future__ import annotations

import sys
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pce_powerflow.power_flow import compile_snapshot, set_load_kw, voltage_at_node_v
from prepare_paper_baseline import _read_text, RAW_PROFILE_ROOT

DATA = ROOT / "data/European_LV_Test_Feeder"
PROFILES = DATA / "Daily_1min_100profiles"


def read_profile(i):
    path = PROFILES / f"load_profile_{i}.txt"
    if not path.exists():
        body = _read_text(f"{RAW_PROFILE_ROOT}/{path.name}")
        values = np.asarray([float(x) for x in body.split()], dtype=float)
        if values.shape != (1440,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid profile {i}")
        path.write_text(body, encoding="utf-8")
    else:
        values = np.asarray([float(x) for x in path.read_text().split()], dtype=float)
    if values.shape != (1440,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid profile {i}; remove {path} and retry.")
    return values


def main():
    PROFILES.mkdir(parents=True, exist_ok=True)
    print("Checking the 55 household profiles...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        profiles = np.column_stack(list(pool.map(read_profile, range(1, 56))))
    total = profiles.sum(axis=1)
    peak = int(np.argmax(total))
    names = [f"LOAD{i}" for i in range(1, 56)]
    baseline = DATA / "baseline_loads_0926.csv"
    with baseline.open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_name = {r["load_name"].lower(): float(r["mean_kw"]) for r in rows}
    previous = np.array([by_name[n.lower()] for n in names])
    print(f"Existing baseline total: {previous.sum():.4f} kW")
    print(f"Existing baseline matches row 567: {np.allclose(previous, profiles[566])}")
    print(f"Peak total: {total[peak]:.4f} kW; file row {peak + 1}")
    print("Candidate snapshots (one-based file rows; timestamp origin not assumed):")
    print("Row      Total kW      899.1 V      899.2 V      899.3 V")
    for idx in sorted(set([564, 565, 566, 567, peak])):
        dss = compile_snapshot(DATA / "Master_snapshot.dss")
        set_load_kw(dss, names, profiles[idx])
        # Ensure fixed signed P/Q relationship rather than relying on setter side effects.
        for name, p in zip(names, profiles[idx]):
            dss.Loads.Name(name.lower())
            dss.Loads.kvar(float(p * np.tan(np.arccos(0.95))))
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError(f"Nonconvergent snapshot at row {idx + 1}")
        v = [voltage_at_node_v(dss, f"899.{phase}") for phase in (1, 2, 3)]
        print(f"{idx+1:4d}     {total[idx]:9.4f}     {v[0]:8.4f}     {v[1]:8.4f}     {v[2]:8.4f}")
    print("Diagnostic only: the existing baseline and simulation results were not changed.")


if __name__ == "__main__":
    main()
