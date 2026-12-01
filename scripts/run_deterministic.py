#!/usr/bin/env python3
"""Run the first reproducible deterministic OpenDSS check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pce_powerflow.power_flow import circuit_summary, compile_snapshot, voltage_at_node  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--master",
        type=Path,
        default=ROOT / "data/European_LV_Test_Feeder/Master_snapshot.dss",
        help="Path to the feeder Master.dss",
    )
    parser.add_argument(
        "--node",
        default="899.2",
        help="OpenDSS node whose voltage should be reported, e.g. 899.2",
    )
    args = parser.parse_args()

    dss = compile_snapshot(args.master)
    summary = circuit_summary(dss)

    print("\nDeterministic IEEE European LV feeder check")
    print("-" * 48)
    print(f"Converged : {summary.converged}")
    print(f"Buses     : {summary.n_buses}")
    print(f"Nodes     : {summary.n_nodes}")
    print(f"Loads     : {summary.n_loads}")

    try:
        voltage = voltage_at_node(dss, args.node)
    except KeyError as exc:
        print(f"Target    : {exc}")
    else:
        print(f"V({args.node}) : {voltage:.6f} pu")

    if not summary.converged:
        raise SystemExit("Power flow did not converge.")


if __name__ == "__main__":
    main()
