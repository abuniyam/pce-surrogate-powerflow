#!/usr/bin/env python3
"""Compare solver tolerance and warm-start order on the held-out design.

Does not overwrite benchmark outputs or retrain any model.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pce_powerflow.power_flow import compile_snapshot, set_load_kw, voltage_at_node_v
from run_lhs_reference import load_baseline_csv, lhs_gaussian_samples


def evaluate(master, names, samples, tight=False):
    dss = compile_snapshot(master)
    if tight:
        dss.Command("set tolerance=1e-9")
        dss.Command("set maxiterations=100")
    print(f"Solver tolerance: {dss.Solution.Convergence():.3g}", flush=True)
    y = np.empty(len(samples))
    for i, sample in enumerate(samples):
        set_load_kw(dss, names, sample, power_factor=0.95)
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError(f"Power flow did not converge for sample {i}")
        y[i] = voltage_at_node_v(dss, "899.1")
    return y


def report(label, a, b):
    delta = (a-b)*1000.0
    print(label)
    print(f"  RMS difference : {np.sqrt(np.mean(delta**2)):.6f} mV")
    print(f"  Max difference : {np.max(np.abs(delta)):.6f} mV")


def main():
    data = ROOT / "data/European_LV_Test_Feeder"
    names, means = load_baseline_csv(data/"baseline_loads_0926.csv")
    samples = lhs_gaussian_samples(means, 1000, seed=31415)
    master = data/"Master_snapshot.dss"
    default = evaluate(master, names, samples)
    tight = evaluate(master, names, samples, tight=True)
    reversed_tight = evaluate(master, names, samples[::-1], tight=True)[::-1]
    report("Default versus tight tolerance", default, tight)
    report("Tight tolerance: forward versus reverse order", tight, reversed_tight)
    print("Existing benchmark files unchanged.")


if __name__ == "__main__":
    main()
