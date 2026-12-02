#!/usr/bin/env python3
"""Compare linear ridge and mixed PCE for the independent DER scenario."""
from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import RidgeCV
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pce_powerflow.der_scenario import DERScenario, DERFeeder, OUTPUTS, LOW_V, HIGH_V, scenario_tag
from pce_powerflow.mixed_pce import fit_mixed_pce
from run_lhs_reference import load_baseline_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-samples",type=int,default=10000)
    parser.add_argument("--pv-count",type=int,default=30)
    parser.add_argument("--source-pu",type=float,default=1.05)
    parser.add_argument("--training",type=int,nargs="+",default=[250,800])
    args=parser.parse_args()
    if any(n<10 for n in args.training):
        raise ValueError("Training budgets must be at least 10")
    data=ROOT/"data/European_LV_Test_Feeder"
    out=ROOT/"results"
    names,means=load_baseline_csv(data/"baseline_loads_0926.csv")
    scenario=DERScenario.create(names,means,args.pv_count)
    tag=scenario_tag(args.pv_count,args.source_pu)
    with np.load(out/f"{tag}_reference_{args.reference_samples}.npz",allow_pickle=False) as ref:
        for key,expected in (("names",names),("means",means),("pv_indices",scenario.pv_indices),
                             ("pv_reference_kw",scenario.pv_reference_kw),("outputs",OUTPUTS)):
            if not np.array_equal(ref[key],expected):
                raise ValueError(f"Reference mismatch: {key}")
        source=float(ref["source_pu"]) if "source_pu" in ref else 1.05
        if source != args.source_pu:
            raise ValueError("Reference source voltage mismatch")
        zr,yr=ref["z"],ref["y"]
    if zr.shape!=(args.reference_samples,scenario.dimension) or yr.shape!=(args.reference_samples,len(OUTPUTS)):
        raise ValueError("Invalid saved reference shape")
    feeder=DERFeeder(data/"Master_snapshot.dss",scenario,source_pu=args.source_pu)
    if not np.isfinite(zr).all() or not np.isfinite(yr).all():
        raise ValueError("Nonfinite reference data")
    print(f"Independent reference: {len(zr)} scenarios | source={args.source_pu:.6f} pu", flush=True)
    rows=[]
    scale=np.array([1.0 if f=="normal" else np.sqrt(3) for f in scenario.families])
    for n in args.training:
        z=scenario.sample(n,seed=1000+n)
        start=time.perf_counter()
        y=np.array([feeder.evaluate(zi) for zi in z])
        solve_s=time.perf_counter()-start
        print(f"Training design: {n} solves in {solve_s:.3f}s",flush=True)
        paired={}
        for j,name in enumerate(OUTPUTS):
            for label in ("Linear ridge","Mixed PCE"):
                with threadpool_limits(limits=1):
                    start=time.perf_counter()
                    if label=="Linear ridge":
                        model=RidgeCV(alphas=[1e-8,1e-6,1e-4,.01,.1,1,10]).fit(z*scale,y[:,j])
                        predict=lambda x:model.predict(x*scale)
                        degree,terms=1,scenario.dimension
                    else:
                        model=fit_mixed_pce(z,y[:,j],scenario)
                        predict=model.predict
                        degree,terms=model.degree,len(model.terms)
                    fit_s=time.perf_counter()-start
                    start=time.perf_counter()
                    pred=np.concatenate([predict(zr[i:i+4096]) for i in range(0,len(zr),4096)])
                    pred_s=time.perf_counter()-start
                truth=yr[:,j]
                rmse=float(np.sqrt(np.mean((truth-pred)**2)))
                paired[label,name]=pred
                row=dict(output=name,model=label,n_train=n,degree=degree,terms=terms,source_pu=args.source_pu,
                         rmse=rmse,nrmse=rmse/np.std(truth,ddof=1),
                         ks=float(ks_2samp(truth,pred).statistic),
                         solve_s=solve_s,fit_s=fit_s,predict_s=pred_s)
                event={"vmax_lv_v":lambda a:a>HIGH_V,"vmin_lv_v":lambda a:a<LOW_V,
                       "import_kw":lambda a:a<0}.get(name)
                row["reference_event_pct"]=100*np.mean(event(truth)) if event else ""
                row["surrogate_event_pct"]=100*np.mean(event(pred)) if event else ""
                row["false_negative_pct"]=100*np.mean(event(truth)&~event(pred)) if event else ""
                row["false_positive_pct"]=100*np.mean(~event(truth)&event(pred)) if event else ""
                rows.append(row)
                print(f"{name:15s} {label:12s} degree={degree} terms={terms:4d} "
                      f"RMSE={rmse:.5g} NRMSE={100*row['nrmse']:.3f}% KS={row['ks']:.5f}",flush=True)
                if event:
                    print(f"  Event risk: reference={row['reference_event_pct']:.3f}% "
                          f"surrogate={row['surrogate_event_pct']:.3f}% "
                          f"missed={row['false_negative_pct']:.3f}% false alarms={row['false_positive_pct']:.3f}%",flush=True)
        actual=(yr[:,2]>HIGH_V)|(yr[:,1]<LOW_V)
        for label in ("Linear ridge","Mixed PCE"):
            estimate=(paired[label,"vmax_lv_v"]>HIGH_V)|(paired[label,"vmin_lv_v"]<LOW_V)
            print(f"Joint voltage risk N={n} {label}: reference={100*actual.mean():.3f}% "
                  f"surrogate={100*estimate.mean():.3f}% "
                  f"missed={100*np.mean(actual&~estimate):.3f}% "
                  f"false alarms={100*np.mean(~actual&estimate):.3f}%",flush=True)
    path=out/f"{tag}_surrogate_metrics_{args.reference_samples}.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}; reference design is independent of training.")

if __name__=="__main__":
    main()
