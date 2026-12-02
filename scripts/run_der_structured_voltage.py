#!/usr/bin/env python3
"""Compare direct and critical-node surrogates on a fresh independent reference."""
from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder, HIGH_V, LOW_V, scenario_tag
from pce_powerflow.mixed_pce import fit_mixed_pce
from pce_powerflow.structured_voltage import select_critical_nodes, overvoltage_metrics
from run_lhs_reference import load_baseline_csv

TEST_SEED=73021
ALPHAS=[1e-8,1e-6,1e-4,.01,.1,1,10]


def lv_voltages(feeder, z):
    y=feeder.evaluate(z)
    v=np.asarray(feeder.dss.Circuit.AllBusVMag(),dtype=float)[feeder.lv]
    if not np.isfinite(v).all() or not np.isclose(v.max(),y[2],rtol=0,atol=1e-9):
        raise RuntimeError("Inconsistent LV voltages")
    return v


def fit_one(z,y,scenario,scale,kind):
    if kind=="ridge":
        model=RidgeCV(alphas=ALPHAS).fit(z*scale,y)
        return lambda x:model.predict(x*scale),1,scenario.dimension
    model=fit_mixed_pce(z,y,scenario)
    if model is None:
        raise RuntimeError("PCE fit failed to select a model")
    return model.predict,model.degree,len(model.terms)


def predict_max(predictors,z):
    return np.concatenate([
        np.column_stack([f(z[i:i+4096]) for f in predictors]).max(axis=1)
        for i in range(0,len(z),4096)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,default=10000)
    parser.add_argument("--training",type=int,nargs="+",default=[250,800])
    args=parser.parse_args()
    if args.samples < 2 or any(n<10 for n in args.training) or len(set(args.training))!=len(args.training):
        raise ValueError("Use >=2 reference samples and distinct training budgets >=10")
    data=ROOT/"data/European_LV_Test_Feeder"
    names,means=load_baseline_csv(data/"baseline_loads_0926.csv")
    scenario=DERScenario.create(names,means)
    source=1.025
    feeder=DERFeeder(data/"Master_snapshot.dss",scenario,source_pu=source)
    lv_names=np.asarray(feeder.nodes)[feeder.lv]
    scale=np.array([1.0 if f=="normal" else np.sqrt(3) for f in scenario.families])
    trained=[]
    selected={}
    solve_times={}
    node_rows=[]
    print("Structured overvoltage benchmark | 140 inputs | source 1.025 pu",flush=True)
    for n in args.training:
        z=scenario.sample(n,seed=1000+n)
        start=time.perf_counter()
        v=np.array([lv_voltages(feeder,zi) for zi in z])
        solve_times[n]=time.perf_counter()-start
        chosen=select_critical_nodes(v)
        selected[n]=chosen
        print(f"N={n}: {len(chosen)} training-selected critical nodes: {', '.join(lv_names[chosen])}",flush=True)
        for structure, targets in (("Direct",v.max(axis=1)[:,None]),("Node-wise",v[:,chosen])):
            for kind in ("ridge","PCE"):
                start=time.perf_counter()
                predictors=[]
                with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    for j in range(targets.shape[1]):
                        predict,degree,terms=fit_one(z,targets[:,j],scenario,scale,kind)
                        predictors.append(predict)
                        node_rows.append(dict(n_train=n,structure=structure,model=kind,
                            target="Vmax" if structure=="Direct" else str(lv_names[chosen[j]]),
                            degree=degree,terms=terms))
                fit_s=time.perf_counter()-start
                if caught:
                    print(f"  {structure} {kind}: {len(caught)} fitting warnings; first: {caught[0].message}",flush=True)
                trained.append((n,structure,kind,predictors,fit_s,len(caught)))
                print(f"  Fitted {structure} {kind}: {len(predictors)} model(s)",flush=True)

    # No held-out voltages or diagnostic-selected nodes enter model fitting.
    zr=scenario.sample(args.samples,seed=TEST_SEED)
    truth=np.empty(len(zr))
    vmin=np.empty(len(zr))
    oracle={n:np.empty(len(zr)) for n in selected}
    start=time.perf_counter()
    for i,zi in enumerate(zr):
        v=lv_voltages(feeder,zi)
        truth[i]=v.max()
        vmin[i]=v.min()
        for n,chosen in selected.items():
            oracle[n][i]=v[chosen].max()
    reference_s=time.perf_counter()-start
    print(f"Fresh reference: {len(zr)} solves in {reference_s:.3f}s (seed {TEST_SEED})",flush=True)
    print(f"Reference overvoltage: {100*np.mean(truth>HIGH_V):.3f}% | P95={np.quantile(truth,.95):.6f} V")
    print(f"Reference undervoltage: {100*np.mean(vmin<LOW_V):.3f}% (not modelled in this experiment)")
    for n,chosen in selected.items():
        gap=truth-oracle[n]
        lost=np.sum((truth>HIGH_V)&(oracle[n]<=HIGH_V))
        print(f"N={n} screening-only audit: {len(chosen)} nodes | max omitted-node gap={gap.max():.6f} V | "
              f"missed violations with exact selected-node voltages={lost}/{len(zr)}")

    rows=[]
    arrays=dict(z=zr,reference_vmax=truth,reference_vmin=vmin,reference_seed=TEST_SEED,
                source_pu=source,reference_s=reference_s)
    for n,chosen in selected.items():
        arrays[f"nodes_{n}"]=lv_names[chosen]
        arrays[f"oracle_{n}"]=oracle[n]
    print("\nPaired validation summary (overvoltage only)")
    print(f'{"N":>5} {"Structure":<10} {"Model":<6} {"RMSE mV":>10} {"NRMSE %":>9} {"KS":>8} {"Risk %":>8} {"Missed %":>9} {"False %":>9}')
    for n,structure,kind,predictors,fit_s,nwarn in trained:
        start=time.perf_counter()
        with threadpool_limits(limits=1):
            pred=predict_max(predictors,zr)
        predict_s=time.perf_counter()-start
        m=overvoltage_metrics(truth,pred,HIGH_V)
        row=dict(n_train=n,structure=structure,model=kind,n_models=len(predictors),
                 training_s=solve_times[n],fit_s=fit_s,predict_s=predict_s,
                 fit_warnings=nwarn,reference_seed=TEST_SEED,reference_s=reference_s,**m)
        rows.append(row)
        arrays[f"{structure}_{kind}_{n}"]=pred
        print(f"{n:5d} {structure:<10} {kind:<6} {1000*m['rmse_v']:10.3f} {m['nrmse_pct']:9.3f} "
              f"{m['ks']:8.5f} {m['predicted_risk_pct']:8.3f} {m['missed_pct']:9.3f} {m['false_alarm_pct']:9.3f}")
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    stem=f"{scenario_tag(30,source)}_structured_{args.samples}_seed{TEST_SEED}_n{'-'.join(map(str,args.training))}"
    for suffix,records in (("metrics",rows),("models",node_rows)):
        with (out/f"{stem}_{suffix}.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    np.savez_compressed(out/f"{stem}_predictions.npz",**arrays)
    print(f"Saved {stem}_metrics.csv, _models.csv and _predictions.npz")
    print("Existing direct-surrogate and reference results unchanged.")


if __name__=="__main__":
    main()
