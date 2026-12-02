#!/usr/bin/env python3
"""Run a reproducible deterministic OpenDSS check."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pce_powerflow.power_flow import (
    circuit_summary,
    compile_snapshot,
    set_load_kw,
    voltage_at_node,
    voltage_at_node_v,
)


def load_baseline_csv(path: Path) -> tuple[list[str], list[float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 55 or {r["load_name"].lower() for r in rows} != {f"load{i}" for i in range(1, 56)}:
        raise ValueError(f"Expected exactly 55 distinct feeder loads in {path}")
    if any(r.get("profile_row") != "566" for r in rows):
        raise ValueError("Stale baseline. Run python scripts/prepare_paper_baseline.py first.")
    return (
        [row["load_name"] for row in rows],
        [float(row["mean_kw"]) for row in rows],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--master",
        type=Path,
        default=ROOT / "data/European_LV_Test_Feeder/Master_snapshot.dss",
        help="Path to the feeder snapshot master",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "data/European_LV_Test_Feeder/baseline_loads_0926.csv",
        help="09:26 baseline CSV; used automatically when present",
    )
    parser.add_argument(
        "--node",
        default="899.1",
        help="OpenDSS node whose voltage should be reported; 899.1 is phase A at Bus 899",
    )
    args = parser.parse_args()

    dss = compile_snapshot(args.master)
    operating_point = "1 kW placeholder loads"

    if args.baseline.exists():
        names, values = load_baseline_csv(args.baseline)
        set_load_kw(dss, names, values, power_factor=0.95)
        dss.Solution.Solve()
        operating_point = "IEEE residential profiles at 09:26"

    summary = circuit_summary(dss)

    print("\nDeterministic IEEE European LV feeder check")
    print("-" * 48)
    print(f"Operating  : {operating_point}")
    print(f"Converged  : {summary.converged}")
    print(f"Buses      : {summary.n_buses}")
    print(f"Nodes      : {summary.n_nodes}")
    print(f"Loads      : {summary.n_loads}")

    try:
        voltage_pu = voltage_at_node(dss, args.node)
        voltage_v = voltage_at_node_v(dss, args.node)
    except KeyError as exc:
        print(f"Target     : {exc}")
    else:
        print(f"V({args.node}) : {voltage_pu:.6f} pu")
        print(f"V({args.node}) : {voltage_v:.4f} V")

    if args.node.split(".")[0] == "899":
        phase_values = []
        for phase in ("1", "2", "3"):
            phase_node = f"899.{phase}"
            try:
                phase_values.append((phase_node, voltage_at_node_v(dss, phase_node)))
            except KeyError:
                pass
        if phase_values:
            print("\nBus 899 phases")
            for phase_node, value in phase_values:
                print(f"{phase_node:>7} : {value:.4f} V")

    if not summary.converged:
        raise SystemExit("Power flow did not converge.")


if __name__ == "__main__":
    main()
