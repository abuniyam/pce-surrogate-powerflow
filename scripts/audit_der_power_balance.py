#!/usr/bin/env python3
"""Check realized terminal power balance and sweep PV output at central demand.

The 30-host layout is held fixed. No reference or surrogate files are changed.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder
from run_lhs_reference import load_baseline_csv


def terminal_power(dss, element):
    if dss.Circuit.SetActiveElement(element) <= 0:
        raise RuntimeError(f"Missing element: {element}")
    powers = np.asarray(dss.CktElement.Powers(), dtype=float).reshape(-1, 2)
    return powers[:dss.CktElement.NumConductors()].sum(axis=0)


def main():
    data = ROOT / "data/European_LV_Test_Feeder"
    names, means = load_baseline_csv(data / "baseline_loads_0926.csv")
    scenario = DERScenario.create(names, means)
    feeder = DERFeeder(data / "Master_snapshot.dss", scenario)
    dss = feeder.dss
    p, q, pv = scenario.physical(np.zeros(scenario.dimension))
    print("Central snapshot audit | fixed 30-PV layout | PF=0.90")
    print("All powers in kW, voltages in V. Actual powers are terminal measurements.")
    print("PV scale   PV set   PV actual  Load set  Load actual    Loss    Import   Balance     Vmax")
    for scale in (0., .25, .5, .75, 1.):
        result = feeder.solve(p, q, pv * scale)
        actual_load = sum(terminal_power(dss, f"Load.{name}")[0] for name in feeder.load_names)
        actual_pv = -sum(terminal_power(dss, f"Generator.{name}")[0] for name in feeder.pv_names)
        loss, imp = result[3:5]
        residual = imp - (actual_load - actual_pv + loss)
        print(f"{scale:8.2f} {sum(pv)*scale:8.3f} {actual_pv:10.3f} {sum(p):9.3f} "
              f"{actual_load:12.3f} {loss:7.3f} {imp:9.3f} {residual:9.5f} {result[2]:8.3f}")
        if scale == 1:
            v = np.asarray(dss.Circuit.AllBusVMag(), dtype=float)
            i = np.flatnonzero(feeder.lv)[np.argmax(v[feeder.lv])]
            print(f"Maximum-voltage node at full PV: {feeder.nodes[i]}")
    print("Balance = transformer import - (actual load - actual PV + circuit losses).")
    print("The circuit loss scope includes the transformer; any upstream loss must also be considered.")
    print("The scale is an output multiplier, not a change to the number of PV installations.")
    print("Existing benchmark files unchanged.")


if __name__ == "__main__":
    main()
