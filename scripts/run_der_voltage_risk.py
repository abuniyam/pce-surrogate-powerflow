#!/usr/bin/env python3
"""Screen voltage risk over PV output and upstream source-voltage setpoints.

Fixed 30-host layout, independent input distributions, common LHS scenarios.
This is a snapshot screening experiment, not annual hosting capacity.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder, LOW_V, HIGH_V
from run_lhs_reference import load_baseline_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 2:
        raise ValueError("At least two samples required")
    data = ROOT / "data/European_LV_Test_Feeder"
    names, means = load_baseline_csv(data / "baseline_loads_0926.csv")
    scenario = DERScenario.create(names, means)
    z = scenario.sample(args.samples, seed=4201)
    p, q, pv = scenario.physical(z)
    feeder = DERFeeder(data / "Master_snapshot.dss", scenario)
    dss = feeder.dss
    scales = np.r_[np.linspace(0, 1, 11), 1.25, 1.5]
    sources = (1.05, 1.025, 1.00)
    risk_limit = 5.0
    rows = []
    start = time.perf_counter()
    print(f"Snapshot risk screen: {args.samples} common LHS draws per setting", flush=True)
    print("Fixed 30-PV layout; PV scale changes output, not installation count.")
    print("Source pu is a hypothetical upstream voltage setpoint, not a transformer tap change.")
    print("Voltage screens: 207-253 V; empirical joint violation criterion <=5%.")
    print("Source pu   PV scale    PV kW     Vmax P95   P(over)%  P(under)%  P(any)%  P(export)%  Loss kW")
    for source in sources:
        dss.Command(f"edit Vsource.Source pu={source}")
        dss.Vsources.Name("source")
        if not np.isclose(dss.Vsources.PU(), source, rtol=0, atol=1e-8):
            raise RuntimeError("Source voltage setpoint readback mismatch")
        group = []
        for scale in scales:
            y = np.empty((args.samples, 5))
            for i in range(args.samples):
                try:
                    y[i] = feeder.solve(p[i], q[i], pv[i] * scale)
                except RuntimeError as exc:
                    raise RuntimeError(f"source={source}, PV scale={scale}, sample={i+1}: {exc}") from exc
            over = y[:, 2] > HIGH_V
            under = y[:, 1] < LOW_V
            row = dict(source_pu=source, pv_scale=float(scale),
                       scheduled_reference_pv_kw=float(scenario.pv_reference_kw.sum()*scale),
                       samples=args.samples, seed=4201,
                       vmax_p95_v=float(np.quantile(y[:, 2], .95)),
                       vmin_p05_v=float(np.quantile(y[:, 1], .05)),
                       over_pct=float(100*over.mean()),
                       under_pct=float(100*under.mean()),
                       any_voltage_violation_pct=float(100*(over|under).mean()),
                       export_pct=float(100*(y[:, 4]<0).mean()),
                       mean_loss_kw=float(y[:, 3].mean()))
            rows.append(row)
            group.append(row)
            print(f"{source:9.3f} {scale:10.2f} {row['scheduled_reference_pv_kw']:8.3f} "
                  f"{row['vmax_p95_v']:11.3f} {row['over_pct']:10.2f} {row['under_pct']:10.2f} "
                  f"{row['any_voltage_violation_pct']:8.2f} {row['export_pct']:11.2f} "
                  f"{row['mean_loss_kw']:8.3f}", flush=True)
        feasible = [r for r in group if r["any_voltage_violation_pct"] <= risk_limit]
        if feasible:
            best = max(feasible, key=lambda r: r["pv_scale"])
            print(f"  Highest tested feasible scale: {best['pv_scale']:.2f} "
                  f"({best['scheduled_reference_pv_kw']:.3f} kW scheduled reference). "
                  "Grid-screen result, not a continuous optimum.", flush=True)
        else:
            print("  No tested PV scale meets the empirical joint voltage-risk screen.", flush=True)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    path = out / f"der_voltage_risk_sweep_{args.samples}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Completed {len(rows)*args.samples} solves in {time.perf_counter()-start:.3f} s")
    print(f"Saved {path}; existing benchmark files unchanged.")


if __name__ == "__main__":
    main()
