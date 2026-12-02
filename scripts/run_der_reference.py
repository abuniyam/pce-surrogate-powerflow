#!/usr/bin/env python3
"""Generate a separate mixed-input DER reference; no plotting libraries."""
from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder, OUTPUTS, LOW_V, HIGH_V, scenario_tag
from run_lhs_reference import load_baseline_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,default=1000)
    parser.add_argument("--pv-count",type=int,default=30)
    parser.add_argument("--source-pu",type=float,default=1.05)
    args=parser.parse_args()
    if args.samples < 2:
        raise ValueError("At least two samples required")
    data=ROOT/"data/European_LV_Test_Feeder"
    names,means=load_baseline_csv(data/"baseline_loads_0926.csv")
    scenario=DERScenario.create(names,means,args.pv_count)
    feeder=DERFeeder(data/"Master_snapshot.dss",scenario,source_pu=args.source_pu)
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    tag=scenario_tag(args.pv_count,args.source_pu)
    with (out/f"{tag}_layout.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["load","bus_phase","reference_pv_kw"])
        writer.writerows((names[i],bus,p) for i,bus,p in zip(scenario.pv_indices,feeder.pv_buses,scenario.pv_reference_kw))
    print(f"DER experiment: {scenario.dimension} independent inputs; {args.pv_count} PV installations",flush=True)
    print(f"Upstream voltage setpoint: {args.source_pu:.6f} pu")
    print(f"Reference load: {means.sum():.3f} kW | reference PV: {scenario.pv_reference_kw.sum():.3f} kW")
    print(f"LV phase nodes: {int(feeder.lv.sum())} | solver tolerance: {feeder.dss.Solution.Convergence():.3g}")
    p,q,pv=scenario.physical(np.zeros(scenario.dimension))
    no_pv=feeder.solve(p,q,np.zeros_like(pv))
    with_pv=feeder.solve(p,q,pv)
    print("Central operating points (same demand and PF):")
    print(f'{"Output":<17} {"Without PV":>12} {"With PV":>12}')
    for name,a,b in zip(OUTPUTS,no_pv,with_pv):
        print(f"{name:<17} {a:12.4f} {b:12.4f}")
    if no_pv[-1] <= 0 or with_pv[-1] >= no_pv[-1]:
        raise RuntimeError("Transformer import sign / PV injection sanity check failed")
    z=scenario.sample(args.samples,seed=42)
    y=np.empty((args.samples,len(OUTPUTS)))
    start=time.perf_counter()
    for i,zi in enumerate(z):
        try:
            y[i]=feeder.evaluate(zi)
        except RuntimeError as exc:
            raise RuntimeError(f"Scenario {i+1}: {exc}") from exc
        if (i+1)%max(1,args.samples//10)==0 or i+1==args.samples:
            print(f"{i+1}/{args.samples} converged",flush=True)
    elapsed=time.perf_counter()-start
    target=out/f"{tag}_reference_{args.samples}.npz"
    np.savez_compressed(target,z=z,y=y,outputs=np.array(OUTPUTS),names=np.array(names),
                        means=means,pv_indices=scenario.pv_indices,pv_reference_kw=scenario.pv_reference_kw,
                        elapsed_s=elapsed,seed=42,source_pu=args.source_pu)
    print("\nDER probabilistic reference summary")
    print(f'{"Output":<17} {"Mean":>11} {"Std":>11} {"P05":>11} {"P95":>11}')
    for j,name in enumerate(OUTPUTS):
        a=y[:,j]
        print(f"{name:<17} {a.mean():11.4f} {a.std(ddof=1):11.4f} {np.quantile(a,.05):11.4f} {np.quantile(a,.95):11.4f}")
    print(f"Snapshot P(Vmax > {HIGH_V:g} V): {100*np.mean(y[:,2]>HIGH_V):.3f}%")
    print(f"Snapshot P(Vmin < {LOW_V:g} V): {100*np.mean(y[:,1]<LOW_V):.3f}%")
    print(f"Snapshot P(any voltage violation): {100*np.mean((y[:,2]>HIGH_V)|(y[:,1]<LOW_V)):.3f}%")
    print(f"Snapshot P(reverse transformer flow): {100*np.mean(y[:,4]<0):.3f}%")
    print(f"Negative demand draws: {np.count_nonzero(scenario.physical(z)[0]<0)}")
    print(f"Elapsed: {elapsed:.3f} s | {1000*elapsed/args.samples:.3f} ms/sample")
    print(f"Saved {target}")

if __name__=="__main__":
    main()
