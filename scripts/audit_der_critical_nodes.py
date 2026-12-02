#!/usr/bin/env python3
"""Diagnose direct maximum-voltage surrogate errors using saved DER results.

Replay the existing reference design to identify competing critical nodes.
No surrogate training, plotting imports or changes to existing results.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder, OUTPUTS, HIGH_V, scenario_tag
from run_lhs_reference import load_baseline_csv


def main():
    source = 1.025
    n = 10000
    data = ROOT / "data/European_LV_Test_Feeder"
    out = ROOT / "results"
    tag = scenario_tag(30, source)
    with (out / f"{tag}_surrogate_metrics_{n}.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("Recovered complete DER surrogate benchmark")
    print(f'{"Output":15s} {"N":>5s} {"Model":12s} {"Deg":>3s} {"Terms":>5s} {"RMSE":>12s} {"NRMSE %":>9s} {"KS":>9s}')
    for r in rows:
        print(f'{r["output"]:15s} {int(r["n_train"]):5d} {r["model"]:12s} '
              f'{int(r["degree"]):3d} {int(r["terms"]):5d} {float(r["rmse"]):12.6g} '
              f'{100*float(r["nrmse"]):9.3f} {float(r["ks"]):9.5f}')
        if r["reference_event_pct"]:
            print(f'  Event: reference={r["reference_event_pct"]}% surrogate={r["surrogate_event_pct"]}% '
                  f'missed={r["false_negative_pct"]}% false alarms={r["false_positive_pct"]}%')
    names, means = load_baseline_csv(data / "baseline_loads_0926.csv")
    scenario = DERScenario.create(names, means)
    with np.load(out / f"{tag}_reference_{n}.npz", allow_pickle=False) as ref:
        for key, expected in (("names", names), ("means", means), ("pv_indices", scenario.pv_indices),
                              ("pv_reference_kw", scenario.pv_reference_kw), ("outputs", OUTPUTS),
                              ("source_pu", source)):
            if not np.array_equal(ref[key], expected):
                raise ValueError(f"Reference mismatch: {key}")
        z, saved = ref["z"], ref["y"]
    if z.shape != (n, scenario.dimension) or saved.shape != (n, len(OUTPUTS)):
        raise ValueError("Invalid reference shapes")
    feeder = DERFeeder(data / "Master_snapshot.dss", scenario, source_pu=source)
    lv_names = np.asarray(feeder.nodes)[feeder.lv]
    k = len(lv_names)
    wins = np.zeros(k, dtype=int)
    near_wins = np.zeros(k, dtype=int)
    violation_wins = np.zeros(k, dtype=int)
    exceed = np.zeros(k, dtype=int)
    peak = np.full(k, -np.inf)
    gaps = np.empty(n)
    replay = np.empty(n)
    start = time.perf_counter()
    print("\nReplaying reference scenarios to identify critical voltage nodes...", flush=True)
    for i, zi in enumerate(z):
        y = feeder.evaluate(zi)
        v = np.asarray(feeder.dss.Circuit.AllBusVMag(), dtype=float)[feeder.lv]
        j = int(np.argmax(v))
        replay[i] = y[2]
        wins[j] += 1
        near_wins += v >= v[j] - 0.05
        exceed += v > HIGH_V
        if v[j] > HIGH_V:
            violation_wins[j] += 1
        peak = np.maximum(peak, v)
        gaps[i] = v[j] - np.partition(v, -2)[-2]
    print(f"Replay: {n} solves in {time.perf_counter()-start:.3f}s")
    print(f"Maximum absolute difference from saved Vmax: {np.max(np.abs(replay-saved[:,2])):.8g} V")
    if not np.allclose(replay, saved[:,2], rtol=0, atol=1e-4):
        raise RuntimeError("Reference replay differs; investigate before interpreting node statistics")
    print(f"Distinct argmax nodes: {np.count_nonzero(wins)}")
    print(f"Distinct nodes exceeding {HIGH_V:g} V: {np.count_nonzero(exceed)}")
    print(f"Median largest-to-second-largest voltage gap: {np.median(gaps):.6f} V")
    print("Argmax ties use first index; within-50mV count includes ties and nearby nodes.")
    print(f'{"Node":>10s} {"Max count":>10s} {"Within 50mV":>12s} {"Violating max":>14s} {"Exceed count":>13s} {"Peak V":>10s}')
    order = np.argsort(-wins, kind="stable")
    for j in order[:20]:
        if not (wins[j] or near_wins[j] or exceed[j]):
            continue
        print(f"{lv_names[j]:>10s} {wins[j]:10d} {near_wins[j]:12d} {violation_wins[j]:14d} {exceed[j]:13d} {peak[j]:10.4f}")
    path = out / f"{tag}_critical_nodes_{n}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["node", "argmax_count", "within_50mv_count", "violating_argmax_count", "exceed_count", "peak_v"])
        writer.writerows((lv_names[j], wins[j], near_wins[j], violation_wins[j], exceed[j], peak[j]) for j in order)
    print(f"Saved {path.name}. Existing benchmark files unchanged.")
    print("This is an exploratory diagnostic; use a fresh independent reference for any revised model.")


if __name__ == "__main__":
    main()
